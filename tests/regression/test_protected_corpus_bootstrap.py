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


def _admin_add(runtime, document_id: str) -> None:
    runtime.continual_learning.ingest("admin-request", Document("enron", document_id, "local-demo", "admin content"), "demo-admin", "credential")


def test_admin_added_document_without_manifest_refresh_blocks_next_start(tmp_path: Path) -> None:
    runtime = _runtime(); _prepare(tmp_path, runtime)
    _admin_add(runtime, "admin-doc")
    with pytest.raises(ConfigurationError, match="does not match its manifest"):
        _prepare(tmp_path, runtime)


def test_recorded_admin_add_and_delete_allow_next_start_to_reuse_corpus(tmp_path: Path) -> None:
    runtime = _runtime(); _prepare(tmp_path, runtime)
    bootstrapper = ProtectedCorpusBootstrapper(tmp_path / "manifest.json", chunk_size_words=120, chunk_overlap_words=20)
    _admin_add(runtime, "admin-doc")
    assert bootstrapper.record_corpus_change(runtime).chunk_count == 3
    runtime.storage.records[:] = [item for item in runtime.storage.records if item.document_id != "one"]
    runtime.index.ids[:] = [item for item in runtime.index.ids if not item.startswith("one:")]
    assert bootstrapper.record_corpus_change(runtime).chunk_count == 2
    runtime.continual_learning.calls.clear()
    manifest = _prepare(tmp_path, runtime)
    assert manifest.chunk_count == 2 and runtime.continual_learning.calls == []


def test_corpus_change_refuses_to_record_storage_and_index_divergence(tmp_path: Path) -> None:
    runtime = _runtime(); _prepare(tmp_path, runtime)
    bootstrapper = ProtectedCorpusBootstrapper(tmp_path / "manifest.json", chunk_size_words=120, chunk_overlap_words=20)
    before = (tmp_path / "manifest.json").read_text(encoding="utf-8")
    runtime.index.ids.append("orphan:v1:chunk:0")
    with pytest.raises(ExternalServiceError):
        bootstrapper.record_corpus_change(runtime)
    assert (tmp_path / "manifest.json").read_text(encoding="utf-8") == before


def test_rebuild_keeps_admin_added_documents_and_next_start_reuses(tmp_path: Path) -> None:
    runtime = _runtime(); _prepare(tmp_path, runtime)
    _admin_add(runtime, "admin-doc")
    manifest = _prepare(tmp_path, runtime, rebuild=True)
    assert manifest.chunk_count == 3
    runtime.continual_learning.calls.clear()
    assert _prepare(tmp_path, runtime).chunk_count == 3
    assert runtime.continual_learning.calls == []


def _runtime_with_lexical_index():
    from hp_rag.core.models import LifecycleStatus
    from hp_rag.retrieval.lexical import BM25LexicalIndex

    runtime = _runtime()
    contents: dict[str, str] = {}
    original_ingest = runtime.continual_learning.ingest

    def ingest(request_id, document, actor, credential):
        result = original_ingest(request_id, document, actor, credential)
        for record in runtime.storage.records:
            record.lifecycle_status = LifecycleStatus.ACTIVE
        contents[result.chunk_ids[0]] = document.content
        return result

    authorized: list[str] = []
    runtime.continual_learning.ingest = ingest
    runtime.lexical_index = BM25LexicalIndex()
    runtime.iam = SimpleNamespace(authenticate=lambda credential: SimpleNamespace(user_id="demo-admin", purpose="research"))
    runtime.policies = SimpleNamespace(get=lambda policy_id: f"policy-for:{policy_id}")
    runtime.pep = SimpleNamespace(authorize=lambda user, resource, attributes, policy: authorized.append(resource.chunk_id) or f"grant:{resource.chunk_id}")

    def resource(chunk_id):
        return SimpleNamespace(chunk_id=chunk_id, access_policy_id=f"policy:{chunk_id}")

    def decrypt(chunk_id, grant):
        assert grant == f"grant:{chunk_id}"
        record = next(item for item in runtime.storage.records if item.chunk_id == chunk_id)
        return SimpleNamespace(
            dataset=record.dataset, document_id=record.document_id, chunk_id=chunk_id,
            content=contents[chunk_id], lifecycle_status=LifecycleStatus.ACTIVE, descriptive_metadata={},
        )

    runtime.storage.authorization_resource = resource
    runtime.storage.decrypt_authorized = decrypt
    return runtime, authorized


def test_reused_corpus_rebuilds_bm25_through_authorized_decryption(tmp_path: Path) -> None:
    from hp_rag.retrieval.lexical import BM25LexicalIndex

    runtime, authorized = _runtime_with_lexical_index()
    _prepare(tmp_path, runtime)
    runtime.lexical_index = BM25LexicalIndex()  # simulates a backend restart
    authorized.clear()

    _prepare(tmp_path, runtime)

    assert sorted(authorized) == ["one:v1:chunk:0", "two:v1:chunk:0"]
    assert all(runtime.lexical_index.metadata_for(chunk_id) is not None for chunk_id in authorized)
    assert runtime.lexical_index.search("content", 5)


def test_bm25_rebuild_skips_chunks_already_indexed(tmp_path: Path) -> None:
    runtime, authorized = _runtime_with_lexical_index()
    _prepare(tmp_path, runtime)
    assert len(authorized) == 2  # the fake ingestion leaves BM25 empty, so preparation fills it
    authorized.clear()
    _prepare(tmp_path, runtime)
    assert authorized == []
