from pathlib import Path

import pytest

from hp_rag.application import HP_RAGApplication
from hp_rag.config.settings import Settings
from hp_rag.domain.models import (
    ClearanceLevel,
    Document,
    DocumentChunk,
    Role,
    User,
)
from hp_rag.exceptions import ConfigurationError


def test_settings_selects_dataset_through_environment(tmp_path: Path) -> None:
    settings = Settings.from_environment(
        {
            "HP_RAG_DATASET": "enron",
            "HP_RAG_DATA_ROOT": "datasets",
            "HP_RAG_STORAGE_ROOT": "runtime",
            "HP_RAG_AUDIT_LOG": "runtime/audit/events.jsonl",
        },
        repository_root=tmp_path,
    )

    assert settings.dataset_root == tmp_path / "datasets" / "enron"
    assert settings.kma_provider == "unconfigured"


def test_settings_reads_optional_embedding_dimension(tmp_path: Path) -> None:
    settings = Settings.from_environment({"HP_RAG_EMBEDDING_DIMENSION": "768"}, repository_root=tmp_path)

    assert settings.embedding_dimension == 768


def test_settings_rejects_invalid_privacy_parameter(tmp_path: Path) -> None:
    with pytest.raises(ConfigurationError):
        Settings.from_environment(
            {"HP_RAG_DP_QUERY_EPSILON": "0"}, repository_root=tmp_path
        )


def test_document_and_chunk_keep_dataset_identity() -> None:
    document = Document("enron", "doc-1", "sample/email", "Body")
    chunk = DocumentChunk("enron", document.document_id, "doc-1:0", 0, "Body")

    assert document.dataset == chunk.dataset == "enron"
    assert chunk.document_id == document.document_id


def test_user_attribute_projection_contains_required_policy_inputs() -> None:
    user = User(
        user_id="usr-001",
        role=Role("researcher"),
        department="research",
        clearance_level=ClearanceLevel.L2,
        dataset_scope=frozenset({"enron"}),
        purpose="research",
        status="active",
    )

    attributes = user.attribute_map()
    assert attributes["role"] == "researcher"
    assert attributes["clearance_level"] == "L2"
    assert attributes["dataset_scope"] == ("enron",)


def test_application_starts_without_contacting_external_services(tmp_path: Path) -> None:
    settings = Settings.from_environment(
        {
            "HP_RAG_DATA_ROOT": "data",
            "HP_RAG_STORAGE_ROOT": "var",
            "HP_RAG_AUDIT_LOG": "var/audit/events.jsonl",
        },
        repository_root=tmp_path,
    )

    status = HP_RAGApplication(settings).start()

    assert status.status == "foundation_ready"
    assert (tmp_path / "data" / "enron" / "raw").is_dir()
    assert (tmp_path / "var" / "audit").is_dir()
