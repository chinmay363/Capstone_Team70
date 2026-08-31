"""Trusted offline semantic embedding services."""

from hp_rag.retrieval.dense.ollama import OllamaEmbeddingProvider
from hp_rag.retrieval.dense.service import EmbeddingBatch, EmbeddingService

__all__ = ["EmbeddingBatch", "EmbeddingService", "OllamaEmbeddingProvider"]
