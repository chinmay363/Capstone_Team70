"""Differential privacy services for HP-RAG representations."""

from hp_rag.privacy.budgets import PrivacyBudgetManager
from hp_rag.privacy.configuration import AdaptiveEmbeddingPrivacyConfiguration, EmbeddingPrivacyConfiguration
from hp_rag.privacy.opendo_provider import OpenDPEmbeddingPrivacyProvider
from hp_rag.privacy.service import EmbeddingPrivacyService
from hp_rag.privacy.protected_embedding import ProtectedEmbedding, ProtectedEmbeddingAttestor

__all__ = ["AdaptiveEmbeddingPrivacyConfiguration", "EmbeddingPrivacyConfiguration", "EmbeddingPrivacyService", "OpenDPEmbeddingPrivacyProvider", "PrivacyBudgetManager", "ProtectedEmbedding", "ProtectedEmbeddingAttestor"]
