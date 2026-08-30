"""Tests for fail-closed protected HP-RAG runtime composition."""

from __future__ import annotations

import pytest

from hp_rag.application import HP_RAGApplication
from hp_rag.composition import ProtectedRuntimeFactory, RuntimeSecrets
from hp_rag.config.settings import Settings
from hp_rag.embeddings import OllamaEmbeddingProvider
from hp_rag.exceptions import ConfigurationError
from hp_rag.generation import GenerationService
from hp_rag.identity import InMemoryUserRepository
from hp_rag.ingestion import ChunkingConfiguration, DocumentIngestionService, TextChunker
from hp_rag.kma import InMemoryProtectedKeyRepository
from hp_rag.policy import InMemoryPolicyRepository, PolicyEnforcementPoint
from hp_rag.encryption import EncryptedChunkStorageService


class FakeMinio:
    pass


def protected_ingestion() -> DocumentIngestionService:
    # Factory composition does not execute ingestion; Phase 18 tests exercise
    # the concrete classification/policy pipeline independently.
    return DocumentIngestionService(TextChunker(ChunkingConfiguration(1)), object(), object())  # type: ignore[arg-type]


def protected_settings(tmp_path):
    return Settings.from_environment(
        {
            "HP_RAG_PROTECTED_MODE": "true",
            "HP_RAG_STORAGE_PROVIDER": "minio",
            "HP_RAG_MINIO_ENDPOINT": "minio.local:9000",
            "HP_RAG_MINIO_BUCKET": "hp-rag",
            "HP_RAG_OPENABE_IMAGE": "hp-rag-openabe-tool:local",
            "HP_RAG_OPENABE_AUTHORITY_DIRECTORY": str(tmp_path / "openabe-authority"),
            "HP_RAG_HE_PROVIDER": "tenseal",
            "HP_RAG_OLLAMA_BASE_URL": "http://127.0.0.1:11434",
            "HP_RAG_OLLAMA_MODEL": "generation-model",
            "HP_RAG_EMBEDDING_MODEL": "embedding-model",
            "HP_RAG_EMBEDDING_DIMENSION": "2",
        },
        repository_root=tmp_path,
    )


def secrets() -> RuntimeSecrets:
    return RuntimeSecrets(
        b"i" * 32,
        b"a" * 32,
        b"d" * 32,
        b"q" * 32,
        audit_pseudonymization_key=b"o" * 32,
    )


def test_protected_mode_never_reports_foundation_ready(tmp_path) -> None:
    with pytest.raises(ConfigurationError):
        HP_RAGApplication(protected_settings(tmp_path)).start()


def test_factory_requires_real_provider_configuration(tmp_path) -> None:
    settings = protected_settings(tmp_path)
    runtime = ProtectedRuntimeFactory.create(
        settings,
        secrets(),
        InMemoryUserRepository(()),
        InMemoryProtectedKeyRepository(),
        FakeMinio(),
        InMemoryPolicyRepository(),
        protected_ingestion(),
    )
    assert isinstance(runtime.pep, PolicyEnforcementPoint)
    assert isinstance(runtime.storage, EncryptedChunkStorageService)
    assert isinstance(runtime.embeddings._provider, OllamaEmbeddingProvider)
    assert runtime.context_reconstruction is not None
    assert runtime.response_privacy is not None
    assert isinstance(runtime.generation, GenerationService)


def test_factory_rejects_unprotected_storage_selection(tmp_path) -> None:
    source = {"HP_RAG_PROTECTED_MODE": "true", "HP_RAG_STORAGE_PROVIDER": "filesystem"}
    with pytest.raises(ConfigurationError):
        ProtectedRuntimeFactory.create(
            Settings.from_environment(source, repository_root=tmp_path),
            secrets(),
            InMemoryUserRepository(()),
            InMemoryProtectedKeyRepository(),
            FakeMinio(),
            InMemoryPolicyRepository(),
        )


def test_factory_requires_assigned_policy_repository(tmp_path) -> None:
    with pytest.raises(ConfigurationError):
        ProtectedRuntimeFactory.create(
            protected_settings(tmp_path),
            secrets(),
            InMemoryUserRepository(()),
            InMemoryProtectedKeyRepository(),
            FakeMinio(),
        )


def test_factory_rejects_an_output_budget_smaller_than_one_configured_operation(tmp_path) -> None:
    source = {
        "HP_RAG_PROTECTED_MODE": "true",
        "HP_RAG_STORAGE_PROVIDER": "minio",
        "HP_RAG_MINIO_ENDPOINT": "minio.local:9000",
        "HP_RAG_MINIO_BUCKET": "hp-rag",
        "HP_RAG_OPENABE_IMAGE": "hp-rag-openabe-tool:local",
        "HP_RAG_OPENABE_AUTHORITY_DIRECTORY": str(tmp_path / "openabe-authority"),
        "HP_RAG_HE_PROVIDER": "tenseal",
        "HP_RAG_OLLAMA_BASE_URL": "http://127.0.0.1:11434",
        "HP_RAG_OLLAMA_MODEL": "generation-model",
        "HP_RAG_EMBEDDING_MODEL": "embedding-model",
        "HP_RAG_EMBEDDING_DIMENSION": "2",
        "HP_RAG_DP_OUTPUT_EPSILON": "1.0",
        "HP_RAG_DP_OUTPUT_BUDGET_EPSILON": "0.5",
    }

    with pytest.raises(ConfigurationError, match="output privacy budget"):
        ProtectedRuntimeFactory.create(
            Settings.from_environment(source, repository_root=tmp_path),
            secrets(),
            InMemoryUserRepository(()),
            InMemoryProtectedKeyRepository(),
            FakeMinio(),
            InMemoryPolicyRepository(),
        )
