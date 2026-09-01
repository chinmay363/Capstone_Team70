from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from hp_rag.api.preparation import BackendReadiness, ProtectedCorpusBootstrapper
from hp_rag.core.models import Document
from hp_rag.exceptions import ConfigurationError, ExternalServiceError


class _Adapter:
    dataset_name = "enron"
    def __init__(self, documents): self._documents = tuple(documents)
    def iter_documents(self): return iter(self._documents)


class _Storage:
    def __init__(self): self.records = []
    def list_metadata(self): return tuple(self.records)


class _Index:
    def __init__(self): self.ids = []
    def indexed_chunk_ids(self): return tuple(self.ids)


class _Continual:
    def __init__(self, storage, index): self.storage, self.index, self.calls = storage, index, []
    def ingest(self, _request_id, document, _actor, _credential):
        self.calls.append(document)
        self.storage.records[:] = [item for item in self.storage.records if item.document_id != document.document_id]
        self.index.ids[:] = [item for item in self.index.ids if not item.startswith(f"{document.document_id}:v")]
        chunk_id = f"{document.document_id}:v{document.version}:chunk:0"
        self.storage.records.append(SimpleNamespace(dataset=document.dataset, document_id=document.document_id, version=document.version, chunk_id=chunk_id))
        self.index.ids.append(chunk_id)
        return SimpleNamespace(document_id=document.document_id, version=document.version, chunk_ids=(chunk_id,))


def _runtime():
    storage, index = _Storage(), _Index()
    continual = _Continual(storage, index)
    return SimpleNamespace(storage=storage, index=index, continual_learning=continual)


def _prepare(tmp_path: Path, runtime, *, model="embed-v1", rebuild=False):
    documents = (Document("enron", "one", "local", "one content"), Document("enron", "two", "local", "two content"))
    return ProtectedCorpusBootstrapper(tmp_path / "manifest.json", chunk_size_words=120, chunk_overlap_words=20).prepare(
        _Adapter(documents), runtime, "demo-admin", "credential", embedding_model=model,
        embedding_dimension=2, dp_configuration_id="dp-config", rebuild=rebuild,
    )


def test_fresh_bootstrap_ingests_and_writes_non_secret_manifest(tmp_path: Path) -> None:
    runtime = _runtime()
    manifest = _prepare(tmp_path, runtime)
    stored = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))
    assert len(runtime.continual_learning.calls) == 2
    assert manifest.chunk_count == 2 and stored["embedding_model"] == "embed-v1"
    assert "one content" not in repr(stored) and "credential" not in repr(stored)


def test_repeat_bootstrap_reuses_valid_prepared_state(tmp_path: Path) -> None:
    runtime = _runtime(); _prepare(tmp_path, runtime)
    runtime.continual_learning.calls.clear()
    manifest = _prepare(tmp_path, runtime)
    assert manifest.document_count == 2
    assert runtime.continual_learning.calls == []


def test_incompatible_prepared_state_fails_without_silent_reingestion(tmp_path: Path) -> None:
    runtime = _runtime(); _prepare(tmp_path, runtime)
    with pytest.raises(ConfigurationError, match="embedding_model"):
        _prepare(tmp_path, runtime, model="embed-v2")


def test_explicit_rebuild_supersedes_document_versions(tmp_path: Path) -> None:
    runtime = _runtime(); _prepare(tmp_path, runtime)
    runtime.continual_learning.calls.clear()
    _prepare(tmp_path, runtime, rebuild=True)
    assert {document.version for document in runtime.continual_learning.calls} == {2}


def test_readiness_rejects_queries_until_marked_ready() -> None:
    readiness = BackendReadiness()
    assert readiness.snapshot()["status"] == "INITIALIZING"
    with pytest.raises(ExternalServiceError):
        readiness.require_ready()
    readiness.ready()
    readiness.require_ready()
