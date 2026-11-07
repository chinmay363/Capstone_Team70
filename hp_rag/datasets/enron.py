"""Enron dataset adapter that converts local records to the common model."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Iterable, Mapping

from hp_rag.core.models import DeletionResult, Document, DocumentChunk
from hp_rag.core.exceptions import DatasetError
from hp_rag.core.protocols import DatasetAdapter


class EnronAdapter(DatasetAdapter):
    """Reads local Enron records without coupling other modules to their schema.

    Supported records are JSON Lines or JSON lists in `raw/` or the adapter
    root. Each record must have an identifier (`document_id`, `doc_id`, or
    `path`) and content (`content`, `text`, or `email`).
    """

    _identifier_fields = ("document_id", "doc_id", "path")
    _content_fields = ("content", "text", "email")
    _security_fields = frozenset({
        "security_label", "security_labels", "policy_id", "access_policy",
        "required_clearance", "allowed_roles", "allowed_departments",
    })
    _query_metadata_fields = frozenset({
        "sender", "recipients", "cc", "bcc", "subject", "mailbox",
        "department", "timestamp", "date", "thread_id", "source_file",
    })

    def __init__(self, dataset_path: Path):
        self._dataset_path = dataset_path

    @property
    def dataset_name(self) -> str:
        return "enron"

    def iter_documents(self) -> Iterable[Document]:
        paths = self._source_paths()
        if not paths:
            raise DatasetError(f"No supported Enron source files exist under '{self._dataset_path}'.")
        yielded_identifiers: set[str] = set()
        for path in paths:
            for record in self._read_records(path):
                document = self.normalize_document(self.parse_document(record, str(path)))
                if document.document_id in yielded_identifiers:
                    continue
                yielded_identifiers.add(document.document_id)
                yield document

    def normalize_document(self, document: Document) -> Document:
        lines = []
        for line in document.content.replace("\r\n", "\n").replace("\r", "\n").split("\n"):
            if line.startswith("File:"):
                continue
            lines.append(re.sub(r"[ \t]+", " ", line).rstrip())
        normalized_content = "\n".join(lines).strip()
        return Document(
            dataset=document.dataset,
            document_id=document.document_id,
            source_reference=document.source_reference,
            content=normalized_content,
            metadata=document.metadata,
            version=document.version,
            security_metadata=document.security_metadata,
        )

    def normalize_query_metadata(self, metadata: Mapping[str, str]) -> Mapping[str, str]:
        return {
            key: value.strip()
            for key, value in metadata.items()
            if key in self._query_metadata_fields and isinstance(value, str) and value.strip()
        }

    def build_citation_metadata(self, chunk: DocumentChunk) -> Mapping[str, str]:
        fields = ("dataset", "message_id", "source_file", "mailbox", "thread_id", "subject")
        return {
            key: value
            for key, value in chunk.descriptive_metadata.items()
            if key in fields and value
        }

    def deletion_result_for(self, document_id: str) -> DeletionResult | None:
        # Source-dataset deletion is not implemented in the current phase.
        return None

    def _source_paths(self) -> tuple[Path, ...]:
        roots = (self._dataset_path / "raw", self._dataset_path)
        paths = {
            path
            for root in roots
            if root.exists()
            for suffix in ("*.jsonl", "*.json")
            for path in root.rglob(suffix)
            # Evaluation QA pairs (question/answer/gold_doc_id) live alongside the
            # document corpus but are not document records; exclude them here so
            # ingestion does not try to parse them as documents.
            if not path.name.endswith("_qa.json") and not path.name.endswith("_qa.jsonl")
        }
        return tuple(sorted(paths))

    @staticmethod
    def _read_records(path: Path) -> Iterable[dict[str, Any]]:
        try:
            if path.suffix == ".jsonl":
                for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
                    if not line.strip():
                        continue
                    record = json.loads(line)
                    if not isinstance(record, dict):
                        raise DatasetError(f"{path}:{line_number} must contain a JSON object.")
                    yield record
            else:
                data = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    data = data.get("documents", [])
                if not isinstance(data, list):
                    raise DatasetError(f"{path} must contain a JSON list or a documents list.")
                for record in data:
                    if not isinstance(record, dict):
                        raise DatasetError(f"{path} must contain only JSON objects.")
                    yield record
        except (OSError, json.JSONDecodeError) as exc:
            raise DatasetError(f"Unable to parse Enron source file '{path}'.") from exc

    def parse_document(self, record: Mapping[str, object], source_reference: str) -> Document:
        document_id = self._first_nonempty(record, self._identifier_fields)
        content = self._first_nonempty(record, self._content_fields)
        if document_id is None or content is None:
            raise DatasetError(f"Enron record in '{source_reference}' lacks required identity or content fields.")
        resolved_source = str(record.get("source_reference") or record.get("path") or source_reference)
        return Document(
            dataset=self.dataset_name,
            document_id=document_id,
            source_reference=resolved_source,
            content=content,
            metadata=self.extract_metadata(record, resolved_source),
            security_metadata=self._extract_security_metadata(record),
        )

    def extract_metadata(self, record: Mapping[str, object], source_reference: str) -> Mapping[str, str]:
        aliases = {
            "message_id": ("message_id", "message-id"),
            "sender": ("sender", "from"),
            "recipients": ("recipients", "to"),
            "cc": ("cc",),
            "bcc": ("bcc",),
            "subject": ("subject",),
            "mailbox": ("mailbox", "user"),
            "department": ("department",),
            "timestamp": ("timestamp", "date"),
            "thread_id": ("thread_id", "thread", "conversation_id"),
        }
        excluded = set(self._identifier_fields) | set(self._content_fields) | {"source_reference"} | self._security_fields
        metadata: dict[str, str] = {
            "dataset": self.dataset_name,
            "source_file": source_reference,
            **{
                key: str(value)
                for key, value in record.items()
                if key not in excluded and value is not None and not isinstance(value, (dict, list))
            },
        }
        for name, fields in aliases.items():
            value = self._first_nonempty(record, fields)
            if value is not None:
                metadata[name] = value
        return metadata

    def _extract_security_metadata(self, record: Mapping[str, object]) -> Mapping[str, str]:
        return {
            key: self._stringify(value)
            for key, value in record.items()
            if key in self._security_fields and value is not None
        }

    @staticmethod
    def _first_nonempty(record: Mapping[str, object], fields: tuple[str, ...]) -> str | None:
        for field in fields:
            value = record.get(field)
            if isinstance(value, str) and value.strip():
                return value
        return None

    @staticmethod
    def _stringify(value: object) -> str:
        if isinstance(value, str):
            return value
        if isinstance(value, (int, float, bool)):
            return str(value)
        return repr(value)
