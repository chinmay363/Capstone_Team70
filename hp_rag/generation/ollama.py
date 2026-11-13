"""Ollama generation provider for already-authorized HP-RAG context."""

from __future__ import annotations

import json
import os
from typing import Any
from urllib import error, request

from hp_rag.domain.models import GenerationRequest, GenerationResult
from hp_rag.exceptions import ConfigurationError, ExternalServiceError
from hp_rag.interfaces.providers import LLMProvider

# Answer-style instruction shared by E0 and E4/E5 (kept identical in
# baselines/enron/generator.py and hp_rag/generation/ollama.py so the stages
# differ only by privacy). Select with HP_RAG_EVAL_ANSWER_STYLE; "concise" is
# the v7 setting.
ANSWER_STYLE_INSTRUCTIONS = {
    "concise": "Answer in a single, concise sentence.",
    "complete": (
        "Answer in one complete sentence that states every specific detail the question asks for "
        "(such as names, dates, times, amounts and reasons)."
    ),
}


def answer_style_instruction() -> str:
    style = os.environ.get("HP_RAG_EVAL_ANSWER_STYLE", "concise").strip().lower() or "concise"
    if style not in ANSWER_STYLE_INSTRUCTIONS:
        raise ValueError(f"HP_RAG_EVAL_ANSWER_STYLE must be one of {sorted(ANSWER_STYLE_INSTRUCTIONS)}.")
    return ANSWER_STYLE_INSTRUCTIONS[style]


class OllamaLLMProvider(LLMProvider):
    """Invoke local Ollama `/api/generate` without persisting prompts or output."""

    def __init__(self, base_url: str, model: str, timeout_seconds: float = 60.0, *, concise: bool = False, options: dict[str, Any] | None = None) -> None:
        """``concise`` adds the E0 baseline's "single, concise sentence" instruction
        so stagewise answer scores compare like with like."""
        normalized_base_url = base_url.rstrip("/")
        if not normalized_base_url.startswith(("http://", "https://")):
            raise ConfigurationError("Ollama base URL must use HTTP or HTTPS.")
        if not model.strip():
            raise ConfigurationError("An Ollama generation model is required.")
        if timeout_seconds <= 0:
            raise ConfigurationError("Ollama generation timeout must be greater than zero.")
        self._base_url = normalized_base_url
        self._model = model.strip()
        self._timeout_seconds = timeout_seconds
        self._concise = concise
        # Ollama model options (temperature, num_ctx, num_predict). The stagewise
        # eval pins the same values as the E0 baseline so generation is comparable.
        self._options = dict(options) if options else None

    def generate(self, request_data: GenerationRequest) -> GenerationResult:
        if not request_data.question.strip():
            raise ConfigurationError("A generation question is required.")
        if not request_data.authorized_context:
            raise ConfigurationError("Ollama generation requires authorized context.")
        prompt = self._prompt_for(request_data, concise=self._concise)
        payload: dict[str, Any] = {
            "model": self._model,
            "prompt": prompt,
            "stream": False,
        }
        if self._options:
            payload["options"] = self._options
        body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        request_object = request.Request(
            f"{self._base_url}/api/generate",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with request.urlopen(request_object, timeout=self._timeout_seconds) as response:
                parsed = json.loads(response.read().decode("utf-8"))
        except (error.URLError, error.HTTPError, TimeoutError, OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ExternalServiceError("Ollama generation service is unavailable or returned invalid data.") from exc
        if not isinstance(parsed, dict):
            raise ExternalServiceError("Ollama returned an invalid generation response.")
        response_text = parsed.get("response")
        if not isinstance(response_text, str) or not response_text.strip():
            raise ExternalServiceError("Ollama returned an empty generation response.")
        returned_model = parsed.get("model")
        model = returned_model if isinstance(returned_model, str) and returned_model else self._model
        return GenerationResult(request_data.request_id, response_text.strip(), model)

    @staticmethod
    def _prompt_for(request_data: GenerationRequest, concise: bool = False) -> str:
        context = "\n\n".join(
            "[source "
            f"dataset={chunk.dataset} document_id={chunk.document_id} "
            f"chunk_id={chunk.chunk_id} chunk_index={chunk.chunk_index} version={chunk.version}]\n"
            f"{chunk.content}"
            for chunk in request_data.authorized_context
        )
        return (
            "Answer using only the authorized source excerpts below. "
            "If the answer is not present, say 'I don't know.' "
            "Do not infer or reveal information outside these excerpts.\n"
            + (answer_style_instruction() + "\n" if concise else "")
            + "\n"
            f"Authorized source excerpts:\n{context}\n\n"
            f"Question: {request_data.question}\nAnswer:"
        )
