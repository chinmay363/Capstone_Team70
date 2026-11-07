"""Idempotent protected-corpus preparation for the normal local backend path."""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from threading import RLock
from typing import Any, Iterable

from hp_rag.core.exceptions import ConfigurationError, ExternalServiceError
from hp_rag.core.models import Document
from hp_rag.datasets.ingestion import DatasetIngestionRunner


@dataclass(frozen=True, slots=True)
class PreparationManifest:
    dataset: str
    dataset_version: str
    corpus_fingerprint: str
    chunking_configuration: dict[str, int]
    document_count: int
    chunk_count: int
    chunk_ids_sha256: str
    embedding_provider: str
    embedding_model: str
    embedding_dimension: int
    dp_configuration_id: str
    index_version: str
    prepared_at_utc: str

    def as_dict(self) -> dict[str, object]:
        return {
            "schema_version": 1, "dataset": self.dataset, "dataset_version": self.dataset_version,
            "corpus_fingerprint": self.corpus_fingerprint, "chunking_configuration": self.chunking_configuration,
            "document_count": self.document_count, "chunk_count": self.chunk_count,
            "chunk_ids_sha256": self.chunk_ids_sha256, "embedding_provider": self.embedding_provider,
            "embedding_model": self.embedding_model, "embedding_dimension": self.embedding_dimension,
            "dp_configuration_id": self.dp_configuration_id, "index_version": self.index_version,
            "prepared_at_utc": self.prepared_at_utc,
        }

    @classmethod
    def load(cls, path: Path) -> "PreparationManifest | None":
        if not path.is_file():
            return None
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(value, dict) or value.get("schema_version") != 1:
                raise ValueError
            return cls(
                str(value["dataset"]), str(value["dataset_version"]), str(value["corpus_fingerprint"]),
                {str(key): int(item) for key, item in dict(value["chunking_configuration"]).items()},
                int(value["document_count"]), int(value["chunk_count"]), str(value["chunk_ids_sha256"]),
                str(value["embedding_provider"]), str(value["embedding_model"]), int(value["embedding_dimension"]),
                str(value["dp_configuration_id"]), str(value["index_version"]), str(value["prepared_at_utc"]),
            )
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise ConfigurationError("Protected corpus preparation manifest is malformed.") from exc

    def write(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(self.as_dict(), sort_keys=True, indent=2), encoding="utf-8")
        os.replace(temporary, path)


class BackendReadiness:
    """Non-secret readiness state consulted before frontend query execution."""

    def __init__(self) -> None:
        self._state, self._reason, self._lock = "INITIALIZING", None, RLock()

    def ready(self) -> None:
        with self._lock: self._state, self._reason = "READY", None

    def failed(self, reason: str) -> None:
        with self._lock: self._state, self._reason = "FAILED", reason

    def snapshot(self) -> dict[str, str | None]:
        with self._lock: return {"status": self._state, "reason": self._reason}

    def require_ready(self) -> None:
        if self.snapshot()["status"] != "READY":
            raise ExternalServiceError("Protected corpus initialization is not complete.")


class ProtectedCorpusBootstrapper:
    """Validate/reuse or populate a real protected runtime with a dataset adapter."""

    def __init__(self, manifest_path: Path, *, chunk_size_words: int, chunk_overlap_words: int) -> None:
        self._manifest_path = manifest_path
        self._chunking = {"chunk_size_words": chunk_size_words, "chunk_overlap_words": chunk_overlap_words}
        self._lock = RLock()

    def record_corpus_change(self, runtime: Any) -> PreparationManifest | None:
        """Refresh the manifest's chunk inventory after an authorized admin add/update/delete.

        Admin document operations legitimately change the encrypted corpus and
        protected FAISS index after preparation. Without this refresh the next
        ``serve`` would see a chunk inventory that no longer matches the stored
        hash and refuse to start. Only the chunk count and chunk-ID hash change;
        the source-corpus fingerprint and runtime configuration stay as prepared,
        and encrypted storage must still agree with the FAISS index.
        """
        with self._lock:
            existing = PreparationManifest.load(self._manifest_path)
            if existing is None:
                return None
            chunk_ids = tuple(sorted(item.chunk_id for item in runtime.storage.list_metadata() if item.dataset == existing.dataset))
            if tuple(sorted(runtime.index.indexed_chunk_ids())) != chunk_ids:
                raise ExternalServiceError("Protected FAISS index does not match encrypted corpus metadata after a document change.")
            updated = replace(existing, chunk_count=len(chunk_ids), chunk_ids_sha256=self._ids_hash(chunk_ids))
            updated.write(self._manifest_path)
            return updated

    def prepare(self, adapter: Any, runtime: Any, actor_id: str, credential: str, *, embedding_model: str, embedding_dimension: int, dp_configuration_id: str, rebuild: bool = False) -> PreparationManifest:
        fingerprint, document_count = self._corpus_fingerprint(adapter.iter_documents())
        if document_count == 0:
            raise ConfigurationError("Configured dataset contains no documents for protected preparation.")
        existing = PreparationManifest.load(self._manifest_path)
        expected = self._expected(adapter.dataset_name, fingerprint, document_count, embedding_model, embedding_dimension, dp_configuration_id)
        if existing is not None and not rebuild:
            self._validate_compatible(existing, expected)
            self._validate_runtime_state(existing, runtime)
            self._synchronize_encrypted_index(runtime)
            self._backfill_access_attributes(runtime)
            self._rehydrate_lexical_index(adapter.dataset_name, runtime, credential)
            return existing
        if existing is None and not rebuild and self._has_existing_dataset_state(adapter.dataset_name, runtime):
            raise ConfigurationError("Protected corpus state exists without a preparation manifest; run serve --rebuild after verifying the configured dataset.")
        prepared_adapter = _RebuildAdapter(adapter, runtime) if rebuild else adapter
        result = DatasetIngestionRunner().ingest(prepared_adapter, runtime.continual_learning, actor_id, credential)
        metadata = tuple(item for item in runtime.storage.list_metadata() if item.dataset == adapter.dataset_name)
        chunk_ids = tuple(sorted(item.chunk_id for item in metadata))
        # Documents added through the admin API are not part of the source
        # corpus, so they survive a rebuild untouched. Every ingested source
        # document must be stored, but the stored inventory may be larger.
        stored_documents = {item.document_id for item in metadata}
        if len(chunk_ids) < result.chunk_count or not set(result.document_ids) <= stored_documents:
            raise ExternalServiceError("Protected corpus preparation did not persist the expected encrypted chunk metadata.")
        index_ids = tuple(sorted(runtime.index.indexed_chunk_ids()))
        if chunk_ids != index_ids:
            raise ExternalServiceError("Protected FAISS persistence does not match encrypted corpus metadata.")
        self._synchronize_encrypted_index(runtime)
        self._backfill_access_attributes(runtime)
        manifest = replace(expected, chunk_count=len(chunk_ids), chunk_ids_sha256=self._ids_hash(chunk_ids), prepared_at_utc=datetime.now(timezone.utc).isoformat())
        manifest.write(self._manifest_path)
        self._rehydrate_lexical_index(adapter.dataset_name, runtime, credential)
        return manifest

    @staticmethod
    def _synchronize_encrypted_index(runtime: Any) -> int:
        """Backfill/prune the CKKS Encrypted Vector Index so it mirrors FAISS.

        Corpora prepared before the encrypted index existed are upgraded in
        place from the stored DP vectors, without re-embedding or a rebuild.
        """
        encrypted_index = getattr(runtime, "encrypted_index", None)
        if encrypted_index is None:
            return 0
        from hp_rag.retrieval.vector_index.encrypted_index import synchronize_encrypted_index
        written = synchronize_encrypted_index(runtime.index, encrypted_index)
        if tuple(sorted(encrypted_index.indexed_chunk_ids())) != tuple(sorted(runtime.index.indexed_chunk_ids())):
            raise ExternalServiceError("Encrypted vector index does not match the protected FAISS index.")
        counts = encrypted_index.source_counts() if hasattr(encrypted_index, "source_counts") else {}
        if len(counts) > 1 or "dp" in counts:
            import sys
            summary = ", ".join(f"{source}={count}" for source, count in sorted(counts.items()))
            print(
                f"Note: encrypted vector index holds mixed vector kinds ({summary}). Run start-backend.ps1 -Rebuild "
                "and re-upload admin documents so every entry matches the current HE-track setting "
                "('dp' entries are pre-upgrade copies of FAISS vectors).",
                file=sys.stderr,
            )
        return written

    @staticmethod
    def _backfill_access_attributes(runtime: Any) -> int:
        """Give FAISS entries written before the pre-search policy check
        their access attributes, from the non-content storage metadata."""
        index = runtime.index
        if not hasattr(index, "missing_access_chunk_ids"):
            return 0
        missing = set(index.missing_access_chunk_ids())
        if not missing:
            return 0
        from hp_rag.retrieval.access_filter import AccessAttributes
        updates = {
            item.chunk_id: AccessAttributes.from_resource(item)
            for item in runtime.storage.list_metadata() if item.chunk_id in missing
        }
        return index.set_access(updates)

    @staticmethod
    def _rehydrate_lexical_index(dataset: str, runtime: Any, credential: str) -> int:
        """Rebuild the in-memory BM25 branch when an existing corpus is reused.

        BM25 tokens are deliberately never persisted, so a restarted backend
        starts with an empty lexical index. Every chunk not already indexed is
        re-read through the normal authorization path (IAM, PEP grant, KMA and
        CP-ABE decryption) and tokenized in memory only. Plaintext is never
        written anywhere. Any authorization or decryption failure aborts the
        start rather than serving a silently degraded lexical branch.
        """
        lexical_index = getattr(runtime, "lexical_index", None)
        if lexical_index is None:
            return 0
        from hp_rag.core.models import LifecycleStatus
        pending = [
            item for item in runtime.storage.list_metadata()
            if item.dataset == dataset and item.lifecycle_status is LifecycleStatus.ACTIVE
            and lexical_index.metadata_for(item.chunk_id) is None
        ]
        if not pending:
            return 0
        user = runtime.iam.authenticate(credential)
        for item in pending:
            resource = runtime.storage.authorization_resource(item.chunk_id)
            policy = runtime.policies.get(resource.access_policy_id) if resource.access_policy_id else None
            if policy is None:
                raise ConfigurationError("A protected chunk has no assigned policy; lexical index cannot be rebuilt.")
            attributes = {"dataset": dataset, "purpose": user.purpose or "", "request_id": f"bm25-rehydrate:{item.chunk_id}"}
            grant = runtime.pep.authorize(user, resource, attributes, policy)
            lexical_index.insert(runtime.storage.decrypt_authorized(item.chunk_id, grant))
        return len(pending)

    def _expected(self, dataset: str, fingerprint: str, document_count: int, embedding_model: str, embedding_dimension: int, dp_configuration_id: str) -> PreparationManifest:
        return PreparationManifest(dataset, "normalized_adapter_v1", fingerprint, self._chunking, document_count, 0, "", "ollama", embedding_model, embedding_dimension, dp_configuration_id, "faiss_protected_v1", "")

    @staticmethod
    def _corpus_fingerprint(documents: Iterable[Document]) -> tuple[str, int]:
        digest, count = hashlib.sha256(), 0
        for document in documents:
            digest.update("\t".join((document.dataset, document.document_id, str(document.version), hashlib.sha256(document.content.encode("utf-8")).hexdigest())).encode("utf-8"))
            digest.update(b"\n")
            count += 1
        return digest.hexdigest(), count

    @staticmethod
    def _ids_hash(ids: Iterable[str]) -> str:
        return hashlib.sha256("\n".join(ids).encode("utf-8")).hexdigest()

    def _validate_compatible(self, stored: PreparationManifest, expected: PreparationManifest) -> None:
        fields = ("dataset", "dataset_version", "corpus_fingerprint", "chunking_configuration", "embedding_provider", "embedding_model", "embedding_dimension", "dp_configuration_id", "index_version")
        mismatches = [field for field in fields if getattr(stored, field) != getattr(expected, field)]
        if mismatches:
            raise ConfigurationError("Prepared protected corpus is incompatible with the configured dataset/runtime: " + ", ".join(mismatches) + ". Use serve --rebuild to create a new protected version.")

    def _validate_runtime_state(self, manifest: PreparationManifest, runtime: Any) -> None:
        metadata = tuple(item for item in runtime.storage.list_metadata() if item.dataset == manifest.dataset)
        chunk_ids = tuple(sorted(item.chunk_id for item in metadata))
        if len(chunk_ids) != manifest.chunk_count or self._ids_hash(chunk_ids) != manifest.chunk_ids_sha256:
            raise ConfigurationError("Prepared encrypted corpus does not match its manifest; use serve --rebuild after investigating persistent state.")
        if tuple(sorted(runtime.index.indexed_chunk_ids())) != chunk_ids:
            raise ConfigurationError("Persisted protected FAISS index does not match encrypted corpus metadata; use serve --rebuild after investigating persistent state.")

    @staticmethod
    def _has_existing_dataset_state(dataset: str, runtime: Any) -> bool:
        return any(item.dataset == dataset for item in runtime.storage.list_metadata()) or bool(runtime.index.indexed_chunk_ids())

class _RebuildAdapter:
    """Stream source documents with safe successor versions for explicit rebuild."""

    def __init__(self, adapter: Any, runtime: Any) -> None:
        self.dataset_name = adapter.dataset_name
        self._adapter = adapter
        self._versions = {item.document_id: item.version for item in runtime.storage.list_metadata()}

    def iter_documents(self) -> Iterable[Document]:
        for document in self._adapter.iter_documents():
            yield replace(document, version=max(document.version, self._versions.get(document.document_id, 0) + 1))
