"""Hybrid candidate retrieval and no-plaintext-persistence tests."""

from __future__ import annotations

import pickle

import pytest

from hp_rag.domain.models import (
    CandidateChunk, ClearanceLevel, DocumentChunk, Embedding, MetadataPredicate,
    PrivacyOperation, RetrievalRequest, RetrievalScope, Role, User, VectorMetadata,
)
from hp_rag.privacy import ProtectedEmbeddingAttestor
from hp_rag.query_protection import QueryProtectionService
from hp_rag.retrieval import BM25LexicalIndex, HybridRetrievalConfig, ReciprocalRankFusion, SecureRetrievalService
from hp_rag.vector_index import FaissProtectedVectorIndex


class EchoHE:
    def refine_candidates(self, query_vector, candidate_vectors, top_k):
        return tuple(
            CandidateChunk(chunk_id, float(values[0]), f"vector:{chunk_id}")
            for chunk_id, values in sorted(candidate_vectors.items(), key=lambda item: (-item[1][0], item[0]))[:top_k]
        )


def chunk(identifier: str, content: str, company: str) -> DocumentChunk:
    return DocumentChunk("financebench", identifier, identifier, 0, content, descriptive_metadata={"company": company})


def protected_embedding(attestor: ProtectedEmbeddingAttestor, source: DocumentChunk, value: float):
    operation = PrivacyOperation(f"op:{source.chunk_id}", "opendp_vector_laplace", 1.0, 0.0)
    embedding = Embedding(
        VectorMetadata(f"vector:{source.chunk_id}", source.chunk_id, "model", 2, dataset=source.dataset, privacy_operation_id=operation.operation_id),
        (value, 0.0),
    )
    return attestor.attest(embedding, operation)


def user() -> User:
    return User("hybrid-user", Role("researcher"), "research", ClearanceLevel.L2, frozenset({"financebench"}), "research", "active")


def test_bm25_is_memory_only_and_honors_generic_metadata_scope() -> None:
    index = BM25LexicalIndex()
    alpha = chunk("alpha", "capital expenditure and cash flow", "Alpha")
    beta = chunk("beta", "capital expenditure and liabilities", "Beta")
    index.insert(alpha)
    index.insert(beta)

    results = index.search("capital expenditure", 2, RetrievalScope(dataset="financebench", predicates=(MetadataPredicate("company", "Beta"),)))

    assert [item.chunk_id for item in results] == ["beta"]
    with pytest.raises(TypeError, match="non-persistent"):
        pickle.dumps(index)
    assert not hasattr(index, "persistence_path")


def test_reciprocal_rank_fusion_deduplicates_with_deterministic_rank_metadata() -> None:
    fusion = ReciprocalRankFusion()
    config = HybridRetrievalConfig(dense_k=2, lexical_k=2, fused_k=3)

    fused = fusion.fuse(
        (CandidateChunk("a", 0.8, "v:a", dense_rank=1), CandidateChunk("b", 0.7, "v:b", dense_rank=2)),
        (CandidateChunk("b", 9.0, "lexical:b", lexical_rank=1), CandidateChunk("c", 8.0, "lexical:c", lexical_rank=2)),
        config,
    )

    assert [item.chunk_id for item in fused] == ["b", "a", "c"]
    assert fused[0].dense_rank == 2 and fused[0].lexical_rank == 1 and fused[0].fused_rank == 1


def test_secure_hybrid_retrieval_preserves_dp_faiss_and_filters_before_ckks() -> None:
    attestor = ProtectedEmbeddingAttestor(b"d" * 32)
    dense = FaissProtectedVectorIndex(2, attestor)
    lexical = BM25LexicalIndex()
    alpha = chunk("alpha", "cash flow capital expenditure", "Alpha")
    beta = chunk("beta", "liabilities and revenue", "Beta")
    dense.insert(alpha, protected_embedding(attestor, alpha, 0.9))
    dense.insert(beta, protected_embedding(attestor, beta, 0.8))
    lexical.insert(alpha)
    lexical.insert(beta)
    retrieval = SecureRetrievalService(
        QueryProtectionService(b"q" * 32), dense, EchoHE(),
        lexical_index=lexical,
        configuration=HybridRetrievalConfig(dense_k=2, lexical_k=2, fused_k=2),
    )
    request = RetrievalRequest(
        "hybrid-request", user(), "capital expenditure", "financebench", "research", 2,
        scope=RetrievalScope(dataset="financebench", predicates=(MetadataPredicate("company", "Alpha"),)),
    )

    result = retrieval.retrieve(request, (1.0, 0.0))

    assert [item.chunk_id for item in result.ann_candidates] == ["alpha"]
    assert [item.chunk_id for item in result.lexical_candidates] == ["alpha"]
    assert [item.chunk_id for item in result.fused_candidates] == ["alpha"]
    assert [item.chunk_id for item in result.refined_candidates] == ["alpha"]
    assert result.protected_query.scope == request.scope


class RecordingHE(EchoHE):
    def __init__(self):
        self.scored: set[str] = set()

    def refine_candidates(self, query_vector, candidate_vectors, top_k):
        self.scored |= set(candidate_vectors)
        return super().refine_candidates(query_vector, candidate_vectors, top_k)


def test_lexical_only_candidates_are_still_scored_by_the_he_stage() -> None:
    # Regression: BM25-only candidates carried a "lexical:" placeholder vector id,
    # so candidate_vectors dropped them and they never received an HE rank.
    attestor = ProtectedEmbeddingAttestor(b"d" * 32)
    dense = FaissProtectedVectorIndex(2, attestor)
    lexical = BM25LexicalIndex()
    alpha = chunk("alpha", "liabilities and revenue", "Alpha")
    beta = chunk("beta", "capital expenditure plan", "Beta")
    dense.insert(alpha, protected_embedding(attestor, alpha, 0.9))
    gamma = chunk("gamma", "office party friday", "Gamma")
    delta = chunk("delta", "pipeline contract renewal", "Delta")
    dense.insert(beta, protected_embedding(attestor, beta, 0.1))
    dense.insert(gamma, protected_embedding(attestor, gamma, 0.2))
    dense.insert(delta, protected_embedding(attestor, delta, 0.3))
    for item in (alpha, beta, gamma, delta):
        lexical.insert(item)
    he = RecordingHE()
    retrieval = SecureRetrievalService(
        QueryProtectionService(b"q" * 32), dense, he, lexical_index=lexical,
        configuration=HybridRetrievalConfig(dense_k=1, lexical_k=1, fused_k=2),
    )
    request = RetrievalRequest("lexical-only", user(), "capital expenditure", "financebench", "research", 2)

    result = retrieval.retrieve(request, (1.0, 0.0))

    assert [item.chunk_id for item in result.ann_candidates] == ["alpha"]
    assert [item.chunk_id for item in result.lexical_candidates] == ["beta"]
    assert he.scored == {"alpha", "beta"}
    beta_refined = next(item for item in result.refined_candidates if item.chunk_id == "beta")
    assert beta_refined.dense_rank is not None
