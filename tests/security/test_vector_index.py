"""Tests for the DP-protected HP-RAG FAISS boundary."""

from dataclasses import fields

import pytest

from hp_rag.domain.models import DocumentChunk, Embedding, LifecycleStatus, PrivacyOperation, VectorMetadata
from hp_rag.exceptions import ConfigurationError
from hp_rag.vector_index import FaissProtectedVectorIndex, IndexedVectorMetadata
from hp_rag.privacy import ProtectedEmbeddingAttestor


def chunk(identifier: str = "chunk:1", version: int = 1, lifecycle: LifecycleStatus = LifecycleStatus.ACTIVE) -> DocumentChunk:
    return DocumentChunk("enron", "doc:1", identifier, 0, "not retained", lifecycle_status=lifecycle, version=version)


ATTESTOR = ProtectedEmbeddingAttestor(b"a" * 32)


def embedding(identifier: str = "chunk:1", values: tuple[float, ...] = (1.0, 0.0), protected: bool = True):
    operation = PrivacyOperation("dp:" + identifier, "opendp_vector_laplace", 1.0, 0.0)
    raw = Embedding(VectorMetadata("vector:" + identifier, identifier, "model", 2, dataset="enron", privacy_operation_id=operation.operation_id if protected else None), values)
    return ATTESTOR.attest(raw, operation) if protected else raw


def test_dp_vector_insert_retrieval_metadata_and_update() -> None:
    index = FaissProtectedVectorIndex(2, ATTESTOR)
    index.insert(chunk(), embedding())
    index.insert(chunk("chunk:2"), embedding("chunk:2", (0.0, 1.0)))
    result = index.search((1.0, 0.0), 2)
    assert [item.chunk_id for item in result] == ["chunk:1", "chunk:2"]
    assert index.metadata_for("chunk:1").document_id == "doc:1"  # type: ignore[union-attr]
    index.insert(chunk(version=2), embedding(values=(-1.0, 0.0)))
    assert index.search((1.0, 0.0), 2)[0].chunk_id == "chunk:2"
    assert index.metadata_for("chunk:1").version == 2  # type: ignore[union-attr]


def test_delete_lifecycle_empty_and_invalid_vectors_fail_safely() -> None:
    index = FaissProtectedVectorIndex(2, ATTESTOR)
    assert index.search((1.0, 0.0), 1) == ()
    with pytest.raises(ConfigurationError): index.insert(chunk(lifecycle=LifecycleStatus.DELETED), embedding())
    with pytest.raises(ConfigurationError): index.insert(chunk(), embedding(protected=False))
    with pytest.raises(ConfigurationError): index.search((1.0,), 1)
    index.insert(chunk(), embedding())
    assert index.delete("chunk:1")
    assert index.search((1.0, 0.0), 1) == ()


def test_index_metadata_has_no_content_or_key_material_fields() -> None:
    names = {field.name for field in fields(IndexedVectorMetadata)}
    assert not {"content", "dek", "master_key", "abe_secret"}.intersection(names)


def test_optional_local_snapshot_restores_only_dp_vectors_and_metadata(tmp_path) -> None:
    path = tmp_path / "faiss" / "protected_dp_vectors.json"
    index = FaissProtectedVectorIndex(2, ATTESTOR, path)
    index.insert(chunk(), embedding())
    stored = path.read_text(encoding="utf-8")
    assert "not retained" not in stored
    assert "master_key" not in stored and "abe_secret" not in stored
    reopened = FaissProtectedVectorIndex(2, ATTESTOR, path)
    assert reopened.search((1.0, 0.0), 1)[0].chunk_id == "chunk:1"
    assert reopened.delete("chunk:1")
    assert FaissProtectedVectorIndex(2, ATTESTOR, path).search((1.0, 0.0), 1) == ()
