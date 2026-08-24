"""Optional smoke test against a configured, real local Ollama embedding service."""

from __future__ import annotations

import os

import pytest

from hp_rag.domain.models import DocumentChunk
from hp_rag.embeddings import OllamaEmbeddingProvider


pytestmark = pytest.mark.integration


@pytest.mark.skipif(
    os.environ.get("HP_RAG_RUN_OLLAMA_INTEGRATION") != "1",
    reason="Set HP_RAG_RUN_OLLAMA_INTEGRATION=1 with a local Ollama embedding model to run this smoke test.",
)
def test_real_ollama_embedding_smoke() -> None:
    model = os.environ.get("HP_RAG_EMBEDDING_MODEL")
    base_url = os.environ.get("HP_RAG_OLLAMA_BASE_URL", "http://127.0.0.1:11434")
    if not model:
        pytest.skip("HP_RAG_EMBEDDING_MODEL is required for the real Ollama integration test.")
    result = OllamaEmbeddingProvider(base_url, model).embed((DocumentChunk("enron", "smoke", "smoke:0", 0, "HP-RAG embedding smoke test."),))
    assert len(result) == 1 and result[0].values
