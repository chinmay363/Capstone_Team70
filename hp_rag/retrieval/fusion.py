"""Deterministic, range-safe rank fusion for protected candidate references."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from hp_rag.core.models import CandidateChunk
from hp_rag.core.exceptions import ConfigurationError


@dataclass(frozen=True, slots=True)
class HybridRetrievalConfig:
    dense_enabled: bool = True
    bm25_enabled: bool = True
    metadata_filtering_enabled: bool = True
    pre_search_policy_enabled: bool = True
    # Score every eligible chunk under CKKS when at most this many are
    # eligible (0 = off): exact encrypted ranking without relying on FAISS.
    he_full_scan_max_chunks: int = 0
    dense_k: int = 20
    lexical_k: int = 20
    fused_k: int = 20
    fusion_strategy: str = "reciprocal_rank_fusion"
    dense_weight: float = 1.0
    lexical_weight: float = 1.0
    rrf_rank_constant: int = 60

    def __post_init__(self) -> None:
        if not self.dense_enabled and not self.bm25_enabled:
            raise ConfigurationError("At least one retrieval branch must be enabled.")
        if self.he_full_scan_max_chunks < 0:
            raise ConfigurationError("The encrypted full-scan limit cannot be negative.")
        if min(self.dense_k, self.lexical_k, self.fused_k, self.rrf_rank_constant) <= 0:
            raise ConfigurationError("Hybrid retrieval candidate counts must be positive.")
        if self.fusion_strategy != "reciprocal_rank_fusion":
            raise ConfigurationError("Only reciprocal_rank_fusion is supported.")
        if self.dense_weight < 0 or self.lexical_weight < 0 or self.dense_weight + self.lexical_weight <= 0:
            raise ConfigurationError("Hybrid retrieval weights must be non-negative and non-zero in total.")


class ReciprocalRankFusion:
    """Combine rank lists without adding incompatible dense and BM25 scores."""

    def fuse(
        self,
        dense_candidates: Sequence[CandidateChunk],
        lexical_candidates: Sequence[CandidateChunk],
        configuration: HybridRetrievalConfig,
        *,
        limit: int | None = None,
    ) -> tuple[CandidateChunk, ...]:
        merged: dict[str, dict[str, object]] = {}
        self._accumulate(merged, dense_candidates, configuration.dense_weight, configuration.rrf_rank_constant, "dense")
        self._accumulate(merged, lexical_candidates, configuration.lexical_weight, configuration.rrf_rank_constant, "lexical")
        ranked = sorted(merged.values(), key=lambda item: (-float(item["score"]), str(item["chunk_id"])))
        maximum = limit or configuration.fused_k
        result: list[CandidateChunk] = []
        for fused_rank, item in enumerate(ranked[:maximum], start=1):
            result.append(
                CandidateChunk(
                    str(item["chunk_id"]),
                    float(item["score"]),
                    str(item["vector_id"]),
                    dense_rank=item["dense_rank"] if isinstance(item["dense_rank"], int) else None,
                    lexical_rank=item["lexical_rank"] if isinstance(item["lexical_rank"], int) else None,
                    fused_rank=fused_rank,
                )
            )
        return tuple(result)

    @staticmethod
    def _accumulate(
        merged: dict[str, dict[str, object]],
        candidates: Sequence[CandidateChunk],
        weight: float,
        rank_constant: int,
        source: str,
    ) -> None:
        for ordinal, candidate in enumerate(candidates, start=1):
            rank = candidate.dense_rank if source == "dense" else candidate.lexical_rank
            rank = ordinal if rank is None else rank
            item = merged.setdefault(
                candidate.chunk_id,
                {
                    "chunk_id": candidate.chunk_id,
                    "score": 0.0,
                    "vector_id": candidate.vector_id,
                    "dense_rank": None,
                    "lexical_rank": None,
                },
            )
            item["score"] = float(item["score"]) + weight / (rank_constant + rank)
            item[f"{source}_rank"] = rank
            if source == "dense":
                item["vector_id"] = candidate.vector_id
