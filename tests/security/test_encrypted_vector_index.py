"""Persisted CKKS Encrypted Vector Index and its CKKS context store."""

from __future__ import annotations

from pathlib import Path

import pytest

from hp_rag.domain.models import (
    ClearanceLevel, DocumentChunk, Embedding, PrivacyOperation, RetrievalRequest, Role, User, VectorMetadata,
)
from hp_rag.exceptions import ConfigurationError
from hp_rag.he import CKKSContextStore, TenSEALCKKSProvider
from hp_rag.kma import LocalFileMasterKeyProvider
from hp_rag.privacy import ProtectedEmbeddingAttestor
from hp_rag.query_protection import QueryProtectionService
from hp_rag.retrieval import HybridRetrievalConfig, SecureRetrievalService
from hp_rag.vector_index import CKKSEncryptedVectorIndex, FaissProtectedVectorIndex, synchronize_encrypted_index

DIMENSION = 4


def _chunk(identifier: str) -> DocumentChunk:
    return DocumentChunk("enron", identifier, identifier, 0, "content")


def _embedding(attestor: ProtectedEmbeddingAttestor, chunk: DocumentChunk, values: tuple[float, ...]):
    operation = PrivacyOperation(f"op:{chunk.chunk_id}", "opendp_vector_laplace", 1.0, 0.0)
    embedding = Embedding(VectorMetadata(f"vector:{chunk.chunk_id}", chunk.chunk_id, "model", DIMENSION, dataset="enron", privacy_operation_id=operation.operation_id), values)
    return attestor.attest(embedding, operation)


def _faiss() -> tuple[FaissProtectedVectorIndex, ProtectedEmbeddingAttestor]:
    attestor = ProtectedEmbeddingAttestor(b"d" * 32)
    index = FaissProtectedVectorIndex(DIMENSION, attestor)
    for name, values in (("near", (0.9, 0.1, 0.0, 0.0)), ("mid", (0.5, 0.5, 0.0, 0.0)), ("far", (0.0, 0.0, 1.0, 0.0))):
        index.insert(_chunk(name), _embedding(attestor, _chunk(name), values))
    return index, attestor


def test_context_store_survives_restart_and_requires_the_same_master_key(tmp_path: Path) -> None:
    keys = LocalFileMasterKeyProvider(tmp_path / "kma" / "master.key")
    first = CKKSContextStore(tmp_path / "he" / "ckks_context.json", keys).load_or_create(DIMENSION)
    stored = first.encrypt_serialized((0.2, 0.4, 0.0, 0.0))

    restarted = CKKSContextStore(tmp_path / "he" / "ckks_context.json", keys).load_or_create(DIMENSION)
    score = restarted.refine_encrypted((1.0, 1.0, 0.0, 0.0), {"x": stored}, 1)[0].score
    assert score == pytest.approx(0.6, abs=1e-4)

    other_keys = LocalFileMasterKeyProvider(tmp_path / "other" / "master.key")
    with pytest.raises(ConfigurationError):
        CKKSContextStore(tmp_path / "he" / "ckks_context.json", other_keys).load_or_create(DIMENSION)
    with pytest.raises(ConfigurationError, match="dimension"):
        CKKSContextStore(tmp_path / "he" / "ckks_context.json", keys).load_or_create(DIMENSION + 4)


def test_encrypted_index_persists_one_ciphertext_per_chunk_and_deletes(tmp_path: Path) -> None:
    provider = TenSEALCKKSProvider(DIMENSION)
    index = CKKSEncryptedVectorIndex(provider.scorer, tmp_path / "he")
    index.insert("a", "vector:a", (0.1, 0.2, 0.3, 0.4))
    assert len(index.ciphertexts(("a",))["a"]) > 1000  # a CKKS ciphertext, not 4 plaintext floats
    reopened = CKKSEncryptedVectorIndex(provider.scorer, tmp_path / "he")
    assert reopened.indexed_chunk_ids() == ("a",) and reopened.vector_id_for("a") == "vector:a"
    assert reopened.delete("a") and not reopened.delete("a")
    assert not list((tmp_path / "he").glob("*.ckks"))
    with pytest.raises(ConfigurationError):
        reopened.ciphertexts(("a",))


def test_synchronize_backfills_from_faiss_and_prunes_orphans() -> None:
    faiss_index, _ = _faiss()
    encrypted = CKKSEncryptedVectorIndex(TenSEALCKKSProvider(DIMENSION).scorer)
    encrypted.insert("orphan", "vector:orphan", (0.0, 0.0, 0.0, 1.0))

    assert synchronize_encrypted_index(faiss_index, encrypted) == 3
    assert sorted(encrypted.indexed_chunk_ids()) == ["far", "mid", "near"]
    assert synchronize_encrypted_index(faiss_index, encrypted) == 0


def _request() -> RetrievalRequest:
    user = User("u", Role("researcher"), "research", ClearanceLevel.L2, frozenset({"enron"}), "research", "active")
    return RetrievalRequest("r", user, "question", "enron", "research", 3)


def test_retrieval_scores_against_stored_ciphertexts_and_fails_closed_when_out_of_step() -> None:
    faiss_index, attestor = _faiss()
    provider = TenSEALCKKSProvider(DIMENSION)
    encrypted = CKKSEncryptedVectorIndex(provider.scorer)
    synchronize_encrypted_index(faiss_index, encrypted)
    retrieval = SecureRetrievalService(
        QueryProtectionService(b"q" * 32), faiss_index, provider,
        configuration=HybridRetrievalConfig(bm25_enabled=False, dense_k=3, fused_k=3), encrypted_index=encrypted,
    )
    called = []
    original = provider.refine_candidates
    provider.refine_candidates = lambda *args: called.append(True) or original(*args)

    result = retrieval.retrieve(_request(), (1.0, 0.0, 0.0, 0.0))

    assert [item.chunk_id for item in result.refined_candidates] == ["near", "mid", "far"]
    assert called == []  # plaintext candidate vectors were not re-encrypted
    faiss_index.insert(_chunk("new"), _embedding(attestor, _chunk("new"), (1.0, 0.0, 0.0, 0.0)))
    with pytest.raises(ConfigurationError, match="out of step"):
        retrieval.retrieve(_request(), (1.0, 0.0, 0.0, 0.0))


def test_scorer_holds_no_secret_key_and_cannot_decrypt() -> None:
    import tenseal as ts
    from hp_rag.he import CKKSEncryptedScorer

    provider = TenSEALCKKSProvider(DIMENSION)
    scorer = provider.scorer
    assert scorer.holds_secret_key is False
    public = provider.key_holder.public_context_bytes()
    assert not ts.context_from(public).has_secret_key()
    with pytest.raises(ConfigurationError):
        CKKSEncryptedScorer(DIMENSION, provider.secret_context_bytes())

    stored = scorer.encrypt_serialized((0.2, 0.4, 0.0, 0.0))
    encrypted_score = scorer.score(provider.key_holder.encrypt_query((1.0, 1.0, 0.0, 0.0)), {"x": stored})["x"]
    with pytest.raises(Exception):
        ts.ckks_vector_from(scorer._context, encrypted_score).decrypt()  # no secret key on the search side
    assert provider.key_holder.decrypt_scores({"x": encrypted_score})["x"] == pytest.approx(0.6, abs=1e-3)


def test_vectors_encrypted_by_the_public_scorer_survive_a_restart(tmp_path: Path) -> None:
    keys = LocalFileMasterKeyProvider(tmp_path / "kma" / "master.key")
    first = CKKSContextStore(tmp_path / "he" / "ckks_context.json", keys).load_or_create(DIMENSION)
    stored = first.scorer.encrypt_serialized((0.5, 0.0, 0.5, 0.0))
    restarted = CKKSContextStore(tmp_path / "he" / "ckks_context.json", keys).load_or_create(DIMENSION)
    assert restarted.scorer is not first.scorer and restarted.scorer.holds_secret_key is False
    assert restarted.refine_encrypted((1.0, 0.0, 1.0, 0.0), {"x": stored}, 1)[0].score == pytest.approx(1.0, abs=1e-3)


def test_query_is_dp_noised_then_encrypted_and_only_the_ciphertext_is_scored() -> None:
    from hp_rag.domain.models import PrivacyOperation

    from hp_rag.retrieval.vector_index.encrypted_index import EXACT

    faiss_index, _ = _faiss()
    provider = TenSEALCKKSProvider(DIMENSION)
    encrypted = CKKSEncryptedVectorIndex(provider.scorer)
    exact_vectors = {"near": (0.9, 0.1, 0.0, 0.0), "mid": (0.5, 0.5, 0.0, 0.0), "far": (0.0, 0.0, 1.0, 0.0)}
    for chunk_id, values in exact_vectors.items():
        encrypted.insert(chunk_id, faiss_index.metadata_for(chunk_id).vector_id, values, source=EXACT)

    class ShiftPrivacy:  # deterministic stand-in for OpenDP noise
        def privatize(self, request_id, values):
            return tuple(value + 0.01 for value in values), PrivacyOperation(f"dp:query:{request_id}", "test", 0.5, 0.0)

    seen = []
    original_search = faiss_index.search
    faiss_index.search = lambda vector, *args, **kwargs: seen.append(tuple(vector)) or original_search(vector, *args, **kwargs)
    plaintext_paths = []
    provider.refine_encrypted = lambda *args: plaintext_paths.append(True)
    retrieval = SecureRetrievalService(
        QueryProtectionService(b"q" * 32, vector_privacy=ShiftPrivacy()), faiss_index, provider,
        configuration=HybridRetrievalConfig(bm25_enabled=False, dense_k=3, fused_k=3), encrypted_index=encrypted,
    )

    result = retrieval.retrieve(_request(), (1.0, 0.0, 0.0, 0.0))

    assert seen == [(1.01, 0.01, 0.01, 0.01)]  # FAISS got the DP release, not the exact query
    assert result.protected_query.query_vector_epsilon == 0.5
    assert result.protected_query.privacy_operation_id == "dp:query:r"
    assert isinstance(result.protected_query.encrypted_query, bytes) and len(result.protected_query.encrypted_query) > 1000
    assert "encrypted_query" not in repr(result.protected_query)
    assert plaintext_paths == []  # scoring used the pre-encrypted exact query only
    assert [item.chunk_id for item in result.refined_candidates] == ["near", "mid", "far"]


def test_opendp_query_vector_privacy_clips_noises_and_accounts_epsilon() -> None:
    from hp_rag.privacy import OpenDPQueryVectorPrivacy

    privacy = OpenDPQueryVectorPrivacy(epsilon=2.0, clipping_bound=1.0, sensitivity=1.0)
    values = (3.0, 1.0, 0.0, 0.0)
    first, operation = privacy.privatize("req-1", values)
    second, _ = privacy.privatize("req-2", values)

    assert len(first) == 4 and first != values and first != second
    assert operation.operation_id == "dp:query:req-1" and operation.epsilon == 2.0 and operation.delta == 0.0
    with pytest.raises(ConfigurationError):
        OpenDPQueryVectorPrivacy(epsilon=0.0, clipping_bound=1.0, sensitivity=1.0)
    with pytest.raises(ConfigurationError):
        privacy.privatize("req-3", (float("nan"), 0.0, 0.0, 0.0))


def test_exact_ciphertexts_rank_correctly_even_when_dp_vectors_are_scrambled(tmp_path: Path) -> None:
    from hp_rag.retrieval.vector_index.encrypted_index import DP_MIRROR, EXACT

    attestor = ProtectedEmbeddingAttestor(b"d" * 32)
    faiss_index = FaissProtectedVectorIndex(DIMENSION, attestor)
    # DP (FAISS) vectors are pure noise relative to the truth...
    noisy = {"near": (0.0, 0.0, 0.0, 1.0), "mid": (0.0, 0.0, 1.0, 0.0), "far": (1.0, 0.0, 0.0, 0.0)}
    exact = {"near": (0.95, 0.05, 0.0, 0.0), "mid": (0.6, 0.4, 0.0, 0.0), "far": (0.0, 0.1, 0.9, 0.0)}
    provider = TenSEALCKKSProvider(DIMENSION)
    encrypted = CKKSEncryptedVectorIndex(provider.scorer, tmp_path / "he")
    for name in noisy:
        faiss_index.insert(_chunk(name), _embedding(attestor, _chunk(name), noisy[name]))
        encrypted.insert(name, faiss_index.metadata_for(name).vector_id, exact[name], source=EXACT)
    retrieval = SecureRetrievalService(
        QueryProtectionService(b"q" * 32), faiss_index, provider,
        configuration=HybridRetrievalConfig(bm25_enabled=False, dense_k=3, fused_k=3), encrypted_index=encrypted,
    )

    result = retrieval.retrieve(_request(), (1.0, 0.0, 0.0, 0.0))

    # ...but encrypted scoring on exact vectors still ranks by true similarity.
    assert [item.chunk_id for item in result.refined_candidates] == ["near", "mid", "far"]
    reopened = CKKSEncryptedVectorIndex(provider.scorer, tmp_path / "he")
    assert reopened.source_for("near") == EXACT and reopened.legacy_count() == 0
    reopened.delete("near")
    reopened.insert("near", "vector:near", noisy["near"])
    assert reopened.source_for("near") == DP_MIRROR and reopened.legacy_count() == 1


def test_one_legacy_ciphertext_does_not_push_the_whole_pool_onto_the_dp_query(tmp_path: Path) -> None:
    from hp_rag.retrieval.vector_index.encrypted_index import DP_MIRROR, EXACT

    attestor = ProtectedEmbeddingAttestor(b"d" * 32)
    faiss_index = FaissProtectedVectorIndex(DIMENSION, attestor)
    noisy = {"near": (0.0, 0.0, 0.0, 1.0), "mid": (0.0, 0.0, 1.0, 0.0), "far": (1.0, 0.0, 0.0, 0.0), "old": (0.0, 1.0, 0.0, 0.0)}
    exact = {"near": (0.95, 0.05, 0.0, 0.0), "mid": (0.6, 0.4, 0.0, 0.0), "far": (0.0, 0.1, 0.9, 0.0)}
    provider = TenSEALCKKSProvider(DIMENSION)
    encrypted = CKKSEncryptedVectorIndex(provider.scorer, tmp_path / "he")
    for name in noisy:
        faiss_index.insert(_chunk(name), _embedding(attestor, _chunk(name), noisy[name]))
        if name in exact:
            encrypted.insert(name, faiss_index.metadata_for(name).vector_id, exact[name], source=EXACT)
        else:  # left over from before the two-track upgrade
            encrypted.insert(name, faiss_index.metadata_for(name).vector_id, noisy[name], source=DP_MIRROR)
    from hp_rag.domain.models import PrivacyOperation

    class ScramblingPrivacy:  # DP query that points somewhere else entirely
        def privatize(self, request_id, values):
            return (0.0, 1.0, 0.0, 0.0), PrivacyOperation(f"dp:query:{request_id}", "test", 0.5, 0.0)

    retrieval = SecureRetrievalService(
        QueryProtectionService(b"q" * 32, vector_privacy=ScramblingPrivacy()), faiss_index, provider,
        configuration=HybridRetrievalConfig(bm25_enabled=False, dense_k=4, fused_k=4), encrypted_index=encrypted,
    )

    result = retrieval.retrieve(_request(), (1.0, 0.0, 0.0, 0.0))

    # Exact entries keep their true order under the exact encrypted query
    # (scored with the scrambled DP query they would come out mid, far, near);
    # the legacy entry is ranked after them and falls outside top_k=3.
    assert [item.chunk_id for item in result.refined_candidates] == ["near", "mid", "far"]


def test_schema_1_manifest_is_read_as_legacy_dp_mirror(tmp_path: Path) -> None:
    import json

    provider = TenSEALCKKSProvider(DIMENSION)
    directory = tmp_path / "he"
    first = CKKSEncryptedVectorIndex(provider.scorer, directory)
    first.insert("a", "vector:a", (0.1, 0.2, 0.3, 0.4))
    (directory / "manifest.json").write_text(json.dumps({"a": "vector:a"}), encoding="utf-8")

    reopened = CKKSEncryptedVectorIndex(provider.scorer, directory)

    assert reopened.vector_id_for("a") == "vector:a" and reopened.legacy_count() == 1


def test_encrypted_full_scan_finds_chunks_the_noisy_faiss_search_missed(tmp_path: Path) -> None:
    from hp_rag.retrieval.vector_index.encrypted_index import EXACT

    attestor = ProtectedEmbeddingAttestor(b"d" * 32)
    faiss_index = FaissProtectedVectorIndex(DIMENSION, attestor)
    noisy = {"near": (0.0, 0.0, 0.0, 1.0), "mid": (0.0, 0.0, 1.0, 0.0), "far": (1.0, 0.0, 0.0, 0.0)}
    exact = {"near": (0.95, 0.05, 0.0, 0.0), "mid": (0.6, 0.4, 0.0, 0.0), "far": (0.0, 0.1, 0.9, 0.0)}
    provider = TenSEALCKKSProvider(DIMENSION)
    encrypted = CKKSEncryptedVectorIndex(provider.scorer)
    for name in noisy:
        faiss_index.insert(_chunk(name), _embedding(attestor, _chunk(name), noisy[name]))
        encrypted.insert(name, faiss_index.metadata_for(name).vector_id, exact[name], source=EXACT)

    def retrieval(limit: int) -> SecureRetrievalService:
        return SecureRetrievalService(
            QueryProtectionService(b"q" * 32), faiss_index, provider,
            configuration=HybridRetrievalConfig(bm25_enabled=False, dense_k=1, fused_k=1, he_full_scan_max_chunks=limit),
            encrypted_index=encrypted,
        )

    # dense_k=1: the noisy FAISS search proposes only "far" ...
    assert [item.chunk_id for item in retrieval(0).retrieve(_request(), (1.0, 0.0, 0.0, 0.0)).refined_candidates] == ["far"]
    # ... the encrypted full scan scores every eligible chunk and finds "near".
    assert retrieval(10).retrieve(_request(), (1.0, 0.0, 0.0, 0.0)).refined_candidates[0].chunk_id == "near"
    # Above the limit the scan is skipped instead of slowing every query.
    assert [item.chunk_id for item in retrieval(2).retrieve(_request(), (1.0, 0.0, 0.0, 0.0)).refined_candidates] == ["far"]


def test_settings_refuse_an_understated_dp_sensitivity() -> None:
    from hp_rag.config import Settings

    settings = Settings.from_environment({"HP_RAG_DATASET": "enron"})
    assert settings.dp_embedding_sensitivity == 2 * settings.dp_embedding_clipping_bound
    assert settings.retrieval_dense_k == 25 and settings.he_full_scan_max_chunks == 0
    with pytest.raises(ConfigurationError, match="at least 2 x"):
        Settings.from_environment({"HP_RAG_DATASET": "enron", "HP_RAG_DP_EMBEDDING_SENSITIVITY": "1"})
