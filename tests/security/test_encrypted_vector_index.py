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
