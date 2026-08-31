"""Cross-encoder reranking constrained to already-authorized plaintext."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Sequence

from hp_rag.core.models import DocumentChunk, LifecycleStatus
from hp_rag.core.exceptions import ConfigurationError, ExternalServiceError


@dataclass(frozen=True, slots=True)
class RerankingConfiguration:
    enabled: bool = False
    model: str | None = None
    top_k: int = 5
    allow_fallback: bool = False

    def __post_init__(self) -> None:
        if self.top_k <= 0:
            raise ConfigurationError("Reranking top_k must be positive.")
        if self.enabled and (self.model is None or not self.model.strip()):
            raise ConfigurationError("Enabled reranking requires a configured local model.")


@dataclass(frozen=True, slots=True)
class RerankedChunk:
    chunk_id: str
    score: float


class Reranker(ABC):
    """Rank authorized chunk text for one query without persistence."""

    @abstractmethod
    def rerank(self, query: str, authorized_chunks: Sequence[DocumentChunk]) -> Sequence[RerankedChunk]:
        """Return a score for each submitted authorized chunk."""


class SentenceTransformersCrossEncoderReranker(Reranker):
    """Lazy local cross-encoder provider that never downloads a model."""

    def __init__(self, model: str) -> None:
        if not model.strip():
            raise ConfigurationError("A local cross-encoder model is required.")
        self._model_name = model.strip()
        self._model = None

    def rerank(self, query: str, authorized_chunks: Sequence[DocumentChunk]) -> Sequence[RerankedChunk]:
        if not query.strip() or not authorized_chunks:
            raise ConfigurationError("Cross-encoder reranking requires a query and authorized chunks.")
        model = self._load()
        try:
            scores = model.predict([(query, chunk.content) for chunk in authorized_chunks], show_progress_bar=False)
        except Exception as exc:
            raise ExternalServiceError("Configured cross-encoder reranker failed.") from exc
        if len(scores) != len(authorized_chunks):
            raise ExternalServiceError("Cross-encoder reranker returned an invalid score count.")
        try:
            return tuple(RerankedChunk(chunk.chunk_id, float(score)) for chunk, score in zip(authorized_chunks, scores, strict=True))
        except (TypeError, ValueError) as exc:
            raise ExternalServiceError("Cross-encoder reranker returned invalid scores.") from exc

    def _load(self):
        if self._model is not None:
            return self._model
        try:
            from sentence_transformers import CrossEncoder
            self._model = CrossEncoder(self._model_name, local_files_only=True)
        except Exception as exc:
            raise ExternalServiceError(
                "Configured cross-encoder model is unavailable locally; no model download was attempted."
            ) from exc
        return self._model


class AuthorizationSafeReranker:
    """Validate the authorization handoff immediately before plaintext reranking."""

    def __init__(self, configuration: RerankingConfiguration, provider: Reranker | None = None) -> None:
        self._configuration = configuration
        self._provider = provider

    def rerank(
        self,
        query: str,
        authorized_chunks: Sequence[DocumentChunk],
        authorized_chunk_ids: Sequence[str],
    ) -> tuple[DocumentChunk, ...]:
        chunks = tuple(authorized_chunks)
        self._validate_handoff(chunks, authorized_chunk_ids)
        if not self._configuration.enabled:
            return chunks[: self._configuration.top_k]
        if self._provider is None:
            return self._fallback_or_raise("No reranker provider is configured.", chunks)
        try:
            scores = tuple(self._provider.rerank(query, chunks))
            by_id = {item.chunk_id: item.score for item in scores}
            if len(by_id) != len(chunks) or set(by_id) != {chunk.chunk_id for chunk in chunks}:
                raise ExternalServiceError("Reranker output must cover exactly the authorized chunk set.")
            return tuple(sorted(chunks, key=lambda chunk: (-by_id[chunk.chunk_id], chunk.chunk_id)))[: self._configuration.top_k]
        except Exception as exc:
            if self._configuration.allow_fallback:
                return chunks[: self._configuration.top_k]
            if isinstance(exc, ExternalServiceError):
                raise
            raise ExternalServiceError("Authorized reranking failed.") from exc

    def _fallback_or_raise(self, message: str, chunks: tuple[DocumentChunk, ...]) -> tuple[DocumentChunk, ...]:
        if self._configuration.allow_fallback:
            return chunks[: self._configuration.top_k]
        raise ExternalServiceError(message)

    @staticmethod
    def _validate_handoff(chunks: tuple[DocumentChunk, ...], authorized_chunk_ids: Sequence[str]) -> None:
        expected = tuple(authorized_chunk_ids)
        actual = tuple(chunk.chunk_id for chunk in chunks)
        if len(expected) != len(set(expected)) or len(actual) != len(set(actual)):
            raise ConfigurationError("Authorized reranking requires unique chunk identities.")
        if actual != expected:
            raise ConfigurationError("Reranker input is not exactly the authorization-approved chunk sequence.")
        if any(chunk.lifecycle_status is not LifecycleStatus.ACTIVE for chunk in chunks):
            raise ConfigurationError("Reranker cannot receive inactive chunks.")
