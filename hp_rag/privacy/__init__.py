"""Differential privacy services for HP-RAG representations."""

from hp_rag.privacy.budgets import PrivacyBudgetManager
from hp_rag.privacy.configuration import AdaptiveEmbeddingPrivacyConfiguration, EmbeddingPrivacyConfiguration, OutputPrivacyConfiguration
from hp_rag.privacy.opendo_provider import OpenDPEmbeddingPrivacyProvider
from hp_rag.privacy.output import OpenDPOutputPrivacyProvider
from hp_rag.privacy.query import OpenDPHETrackPrivacy, OpenDPQueryVectorPrivacy
from hp_rag.privacy.service import EmbeddingPrivacyService
from hp_rag.privacy.protected_embedding import ProtectedEmbedding, ProtectedEmbeddingAttestor

__all__ = ["AdaptiveEmbeddingPrivacyConfiguration", "EmbeddingPrivacyConfiguration", "EmbeddingPrivacyService", "OpenDPEmbeddingPrivacyProvider", "OpenDPOutputPrivacyProvider", "OpenDPHETrackPrivacy", "OpenDPQueryVectorPrivacy", "OutputPrivacyConfiguration", "PrivacyBudgetManager", "ProtectedEmbedding", "ProtectedEmbeddingAttestor"]
