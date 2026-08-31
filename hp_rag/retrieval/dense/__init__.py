"""Trusted offline semantic embedding services."""

from hp_rag.embeddings.ollama import OllamaEmbeddingProvider
from hp_rag.embeddings.service import EmbeddingBatch, EmbeddingService

__all__ = ["EmbeddingBatch", "EmbeddingService", "OllamaEmbeddingProvider"]
