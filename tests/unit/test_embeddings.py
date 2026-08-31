"""Tests for the trusted plaintext-to-embedding boundary."""

from __future__ import annotations

import json
from dataclasses import replace

import pytest

from hp_rag.domain.models import DocumentChunk, Embedding, LifecycleStatus, VectorMetadata
from hp_rag.embeddings import EmbeddingService, OllamaEmbeddingProvider
from hp_rag.exceptions import ConfigurationError, ExternalServiceError
from hp_rag.interfaces.providers import EmbeddingProvider


def chunk(chunk_id: str = "doc-1:chunk:0") -> DocumentChunk:
    return DocumentChunk("enron", "doc-1", chunk_id, 0, "Transient plaintext email content")


class StubEmbeddingProvider(EmbeddingProvider):
    def embed(self, chunks: tuple[DocumentChunk, ...]) -> tuple[Embedding, ...]:
        return tuple(
            Embedding(
                VectorMetadata(
                    vector_id=f"embedding:{source.chunk_id}",
                    chunk_id=source.chunk_id,
                    embedding_model="test-model",
                    dimension=2,
                    dataset=source.dataset,
                    configuration={"provider": "test"},
                ),
                (0.1, 0.2),
            )
            for source in chunks
        )


class FakeResponse:
    def __init__(self, payload: dict[str, object]) -> None:
        self._payload = payload

    def __enter__(self) -> "FakeResponse":
        return self

    def __exit__(self, *arguments: object) -> None:
        return None

    def read(self) -> bytes:
        return json.dumps(self._payload).encode("utf-8")


def test_ollama_provider_records_complete_embedding_metadata(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, object] = {}

    def fake_urlopen(request_object: object, timeout: float) -> FakeResponse:
        captured["url"] = request_object.full_url  # type: ignore[attr-defined]
        captured["body"] = json.loads(request_object.data.decode("utf-8"))  # type: ignore[attr-defined]
        captured["timeout"] = timeout
        return FakeResponse({"model": "embeddinggemma", "embeddings": [[0.2, -0.4, 0.6]]})

    monkeypatch.setattr("hp_rag.retrieval.dense.ollama.request.urlopen", fake_urlopen)
    provider = OllamaEmbeddingProvider("http://127.0.0.1:11434", "embeddinggemma", expected_dimension=3)

    embedding = provider.embed((chunk(),))[0]

    assert captured["url"] == "http://127.0.0.1:11434/api/embed"
    assert captured["body"] == {
        "model": "embeddinggemma",
        "input": ["Transient plaintext email content"],
        "truncate": False,
        "dimensions": 3,
    }
    assert embedding.metadata.embedding_model == "embeddinggemma"
    assert embedding.metadata.dimension == 3
    assert embedding.metadata.dataset == "enron"
    assert embedding.metadata.created_at.tzinfo is not None
    assert embedding.metadata.configuration["provider"] == "ollama"
    assert embedding.values == (0.2, -0.4, 0.6)


def test_embedding_service_associates_transient_embeddings_without_storage() -> None:
    source = chunk()
    result = EmbeddingService(StubEmbeddingProvider()).embed_chunks((source,))

    assert result.chunks[0].embedding_id == result.embeddings[0].metadata.vector_id
    assert result.chunks[0].content == source.content
    assert result.embeddings[0].metadata.configuration == {"provider": "test"}


def test_embedding_service_rejects_inactive_chunks() -> None:
    inactive_chunk = replace(chunk(), lifecycle_status=LifecycleStatus.PENDING_DELETION)

    with pytest.raises(ConfigurationError):
        EmbeddingService(StubEmbeddingProvider()).embed_chunks((inactive_chunk,))


def test_ollama_provider_rejects_malformed_vectors(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "hp_rag.retrieval.dense.ollama.request.urlopen",
        lambda *arguments, **keywords: FakeResponse({"embeddings": [[float("nan")]]}),
    )

    with pytest.raises(ExternalServiceError):
        OllamaEmbeddingProvider("http://127.0.0.1:11434", "embeddinggemma").embed((chunk(),))
