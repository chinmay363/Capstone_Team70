"""Neutral plaintext embedding providers for baseline retrieval."""
from __future__ import annotations
import json, math
from typing import Protocol, Sequence
from urllib import error, request
import numpy as np

class EmbeddingProvider(Protocol):
    provider_name: str
    model_name: str
    def embed_documents(self, texts: Sequence[str]) -> np.ndarray: ...
    def embed_query(self, text: str) -> np.ndarray: ...

class LocalHuggingFaceEmbeddingProvider:
    provider_name = "local_huggingface"
    def __init__(self, model_name: str, normalize: bool = True) -> None:
        self.model_name, self.normalize, self._model = model_name, normalize, None
    def _load(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(self.model_name, local_files_only=True)
        return self._model
    def embed_documents(self, texts):
        return np.asarray(self._load().encode(list(texts), batch_size=32, show_progress_bar=True, normalize_embeddings=self.normalize), dtype="float32")
    def embed_query(self, text):
        return np.asarray(self._load().encode([text], normalize_embeddings=self.normalize), dtype="float32")

class OllamaEmbeddingProvider:
    provider_name = "ollama"
    def __init__(self, model_name: str, base_url: str = "http://127.0.0.1:11434", timeout_seconds: float = 120.0, batch_size: int = 16) -> None:
        if not model_name.strip() or timeout_seconds <= 0: raise ValueError("Ollama embedding model and positive timeout are required.")
        self.model_name, self.base_url, self.timeout_seconds, self.batch_size = model_name.strip(), base_url.rstrip("/"), timeout_seconds, batch_size
    def embed_documents(self, texts):
        values = list(texts)
        return np.vstack([self._embed(values[position:position + self.batch_size]) for position in range(0, len(values), self.batch_size)])
    def embed_query(self, text): return self._embed([text])
    def _embed(self, texts):
        body = json.dumps({"model": self.model_name, "input": texts, "truncate": False}).encode()
        try:
            with request.urlopen(request.Request(self.base_url + "/api/embed", data=body, headers={"Content-Type":"application/json"}, method="POST"), timeout=self.timeout_seconds) as response:
                value = json.loads(response.read().decode())
        except (error.URLError, error.HTTPError, TimeoutError, OSError, ValueError, json.JSONDecodeError) as exc:
            raise RuntimeError("Ollama embedding service is unavailable or returned invalid data.") from exc
        vectors = value.get("embeddings") if isinstance(value, dict) else None
        if not isinstance(vectors, list) or len(vectors) != len(texts): raise RuntimeError("Ollama returned an invalid embedding batch.")
        result = np.asarray(vectors, dtype="float32")
        if result.ndim != 2 or result.shape[1] == 0 or not np.isfinite(result).all(): raise RuntimeError("Ollama returned invalid embedding vectors.")
        return result


def create_embedding_provider(
    provider: str,
    model_name: str,
    *,
    ollama_base_url: str = "http://127.0.0.1:11434",
    timeout_seconds: float = 120.0,
    batch_size: int = 16,
    normalize: bool = True,
) -> EmbeddingProvider:
    """Create a baseline embedding provider without a hidden provider fallback.

    In particular, selecting ``ollama`` never imports sentence-transformers.
    This is important for controlled stagewise comparisons: an unavailable
    Ollama model must be reported as unavailable, not replaced with BGE.
    """
    if provider == "ollama":
        return OllamaEmbeddingProvider(model_name, ollama_base_url, timeout_seconds, batch_size)
    if provider == "local_huggingface":
        return LocalHuggingFaceEmbeddingProvider(model_name, normalize)
    raise ValueError("Embedding provider must be 'ollama' or 'local_huggingface'.")
