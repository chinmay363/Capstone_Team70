"""Ollama-backed embeddings for the trusted offline indexing path."""

from __future__ import annotations

import json
import math
import os
import time
from collections.abc import Sequence
from typing import Any
from urllib import error, request
from uuid import uuid4

from hp_rag.core.models import DocumentChunk, Embedding, VectorMetadata, utc_now
from hp_rag.core.exceptions import ConfigurationError, ExternalServiceError
from hp_rag.core.protocols import EmbeddingProvider


class OllamaEmbeddingProvider(EmbeddingProvider):
    """Create batch embeddings through Ollama's local `/api/embed` endpoint.

    Plaintext is sent only from the trusted offline indexing process. The
    provider does not persist chunk content, request bodies, or raw responses.
    """

    def __init__(
        self,
        base_url: str,
        model: str,
        expected_dimension: int | None = None,
        timeout_seconds: float | None = None,
        batch_size: int | None = None,
        max_attempts: int = 3,
    ) -> None:
        if timeout_seconds is None:
            timeout_seconds = float(os.environ.get("HP_RAG_OLLAMA_EMBED_TIMEOUT_SECONDS", "120"))
        if batch_size is None:
            batch_size = int(os.environ.get("HP_RAG_OLLAMA_EMBED_BATCH_SIZE", "64"))
        if batch_size <= 0:
            raise ConfigurationError("Ollama embedding batch size must be greater than zero.")
        if max_attempts <= 0:
            raise ConfigurationError("Ollama embedding attempts must be greater than zero.")
        normalized_base_url = base_url.rstrip("/")
        if not normalized_base_url.startswith(("http://", "https://")):
            raise ConfigurationError("Ollama base URL must use HTTP or HTTPS.")
        if not model.strip():
            raise ConfigurationError("An Ollama embedding model is required.")
        if expected_dimension is not None and expected_dimension <= 0:
            raise ConfigurationError("Expected embedding dimension must be greater than zero.")
        if timeout_seconds <= 0:
            raise ConfigurationError("Ollama embedding timeout must be greater than zero.")
        self._base_url = normalized_base_url
        self._model = model.strip()
        self._expected_dimension = expected_dimension
        self._timeout_seconds = timeout_seconds
        self._batch_size = batch_size
        self._max_attempts = max_attempts

    def embed(self, chunks: Sequence[DocumentChunk]) -> Sequence[Embedding]:
        if not chunks:
            return ()
        # Large corpora are sent in bounded batches: one request for every chunk
        # exceeds the HTTP timeout once the corpus reaches a few thousand emails.
        embeddings: list[Embedding] = []
        for start in range(0, len(chunks), self._batch_size):
            embeddings.extend(self._embed_batch(chunks[start:start + self._batch_size]))
        return tuple(embeddings)

    def _embed_batch(self, chunks: Sequence[DocumentChunk]) -> Sequence[Embedding]:
        inputs = [self._validated_content(chunk) for chunk in chunks]
        payload: dict[str, Any] = {"model": self._model, "input": inputs, "truncate": True}
        if self._expected_dimension is not None:
            payload["dimensions"] = self._expected_dimension
        response = self._request_embeddings(payload)
        vectors = response.get("embeddings")
        if not isinstance(vectors, list) or len(vectors) != len(chunks):
            raise ExternalServiceError("Ollama returned an invalid embedding batch.")
        returned_model = response.get("model")
        model = returned_model if isinstance(returned_model, str) and returned_model else self._model
        created_at = utc_now()
        embeddings: list[Embedding] = []
        for chunk, vector in zip(chunks, vectors, strict=True):
            values = self._validated_vector(vector)
            if self._expected_dimension is not None and len(values) != self._expected_dimension:
                raise ExternalServiceError("Ollama returned an unexpected embedding dimension.")
            metadata = VectorMetadata(
                vector_id=f"embedding:{uuid4()}",
                chunk_id=chunk.chunk_id,
                embedding_model=model,
                dimension=len(values),
                dataset=chunk.dataset,
                created_at=created_at,
                configuration=self._metadata_configuration(),
            )
            embeddings.append(Embedding(metadata, values))
        return tuple(embeddings)

    def _request_embeddings(self, payload: dict[str, Any]) -> dict[str, Any]:
        for attempt in range(1, self._max_attempts + 1):
            try:
                return self._request_embeddings_once(payload)
            except ExternalServiceError:
                if attempt == self._max_attempts:
                    raise
                time.sleep(2.0 * attempt)
        raise ExternalServiceError("Ollama embedding service is unavailable or returned invalid data.")

    def _request_embeddings_once(self, payload: dict[str, Any]) -> dict[str, Any]:
        body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        request_object = request.Request(
            f"{self._base_url}/api/embed",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with request.urlopen(request_object, timeout=self._timeout_seconds) as response:
                parsed = json.loads(response.read().decode("utf-8"))
        except (error.URLError, error.HTTPError, TimeoutError, OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ExternalServiceError("Ollama embedding service is unavailable or returned invalid data.") from exc
        if not isinstance(parsed, dict):
            raise ExternalServiceError("Ollama returned an invalid embedding response.")
        return parsed

    @staticmethod
    def _validated_content(chunk: DocumentChunk) -> str:
        if not chunk.content.strip():
            raise ConfigurationError(f"Chunk {chunk.chunk_id} has no plaintext content to embed.")
        return chunk.content

    @staticmethod
    def _validated_vector(vector: object) -> tuple[float, ...]:
        if not isinstance(vector, list) or not vector:
            raise ExternalServiceError("Ollama returned an empty or malformed embedding vector.")
        values: list[float] = []
        for value in vector:
            if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value):
                raise ExternalServiceError("Ollama returned a non-finite embedding value.")
            values.append(float(value))
        return tuple(values)

    def _metadata_configuration(self) -> dict[str, str]:
        configuration = {
            "provider": "ollama",
            "base_url": self._base_url,
            "truncate": "true",
        }
        if self._expected_dimension is not None:
            configuration["requested_dimension"] = str(self._expected_dimension)
        return configuration
