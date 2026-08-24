"""Opt-in smoke test for the real local Ollama generation endpoint."""

from __future__ import annotations

import json
import os
from dataclasses import replace
from urllib import request

import pytest

from hp_rag.domain.models import ClearanceLevel, ContextCitation, DocumentChunk, GenerationRequest, PrivacyBudget, Role, User
from hp_rag.generation import OllamaLLMProvider, ResponsePrivacyService
from hp_rag.privacy import OpenDPOutputPrivacyProvider, OutputPrivacyConfiguration, PrivacyBudgetManager


pytestmark = pytest.mark.integration


def _configured_models(base_url: str) -> set[str]:
    with request.urlopen(f"{base_url.rstrip('/')}/api/tags", timeout=10) as response:
        parsed = json.loads(response.read().decode("utf-8"))
    models = parsed.get("models") if isinstance(parsed, dict) else None
    return {
        item["name"]
        for item in models
        if isinstance(item, dict) and isinstance(item.get("name"), str)
    } if isinstance(models, list) else set()


@pytest.mark.skipif(
    os.environ.get("HP_RAG_RUN_OLLAMA_GENERATION_INTEGRATION") != "1",
    reason="Set HP_RAG_RUN_OLLAMA_GENERATION_INTEGRATION=1 with a local Ollama generation model to run this smoke test.",
)
def test_real_ollama_generation_with_output_privacy_smoke() -> None:
    model = os.environ.get("HP_RAG_OLLAMA_MODEL")
    base_url = os.environ.get("HP_RAG_OLLAMA_BASE_URL", "http://127.0.0.1:11434")
    if not model:
        pytest.skip("HP_RAG_OLLAMA_MODEL is required for the real Ollama generation integration test.")
    assert model in _configured_models(base_url)
    identity = User("generation-smoke", Role("researcher"), "research", ClearanceLevel.L2, frozenset({"enron"}), "research", "active")
    context = DocumentChunk("enron", "generation-smoke", "generation-smoke:0", 0, "The verified status is green.")

    generated = OllamaLLMProvider(base_url, model).generate(
        GenerationRequest("generation-smoke", identity, "What is the verified status?", (context,))
    )
    citation = ContextCitation(context.dataset, context.document_id, context.chunk_id, context.chunk_index, context.version)
    result = ResponsePrivacyService(
        OpenDPOutputPrivacyProvider(),
        PrivacyBudgetManager((PrivacyBudget("output:enron", "output", 2.0, delta_limit=0.0),)),
        OutputPrivacyConfiguration(1.0, 3, 4000),
    ).protect(replace(generated, citations=(citation,)), (context,), "enron")

    assert result.response
    assert result.model_identifier == model
    assert result.privacy_operations[-1].operation_type == "opendp_randomized_response_release_gate"
    assert result.citations in {(), (citation,)}
