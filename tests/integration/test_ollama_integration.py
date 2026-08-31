"""Optional smoke test against a configured, real local Ollama embedding service."""

from __future__ import annotations

import json
import os
from math import isfinite
from urllib import request

import pytest

from hp_rag.domain.models import DocumentChunk
from hp_rag.embeddings import OllamaEmbeddingProvider


pytestmark = pytest.mark.integration


def _configured_models(base_url: str) -> set[str]:
    with request.urlopen(f"{base_url.rstrip('/')}/api/tags", timeout=10) as response:
        payload = response.read().decode("utf-8")
    parsed = json.loads(payload)
    models = parsed.get("models") if isinstance(parsed, dict) else None
    if not isinstance(models, list):
        return set()
    return {
        item["name"]
        for item in models
        if isinstance(item, dict) and isinstance(item.get("name"), str)
    }


@pytest.mark.skipif(
    os.environ.get("HP_RAG_RUN_OLLAMA_INTEGRATION") != "1",
    reason="Set HP_RAG_RUN_OLLAMA_INTEGRATION=1 with a local Ollama embedding model to run this smoke test.",
)
def test_real_ollama_embedding_smoke() -> None:
    model = os.environ.get("HP_RAG_EMBEDDING_MODEL")
    base_url = os.environ.get("HP_RAG_OLLAMA_BASE_URL", "http://127.0.0.1:11434")
    if not model:
        pytest.skip("HP_RAG_EMBEDDING_MODEL is required for the real Ollama integration test.")
    assert model in _configured_models(base_url)

    provider = OllamaEmbeddingProvider(base_url, model)
    result = provider.embed((DocumentChunk("enron", "smoke", "smoke:0", 0, "HP-RAG embedding smoke test."),))

    assert len(result) == 1
    embedding = result[0]
    assert embedding.values and all(isfinite(value) for value in embedding.values)
    assert embedding.metadata.embedding_model == model
    assert embedding.metadata.dimension == len(embedding.values)
    assert embedding.metadata.configuration["provider"] == "ollama"
    # Embeddings remain transient here; persistence only occurs after the DP stage.
    assert not hasattr(provider, "_repository")
    assert not hasattr(provider, "_storage")
