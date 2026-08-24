"""Enron dataset adapter that converts local records to the common model."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Iterable

from hp_rag.domain.models import DeletionResult, Document
from hp_rag.exceptions import DatasetError
from hp_rag.interfaces.providers import DatasetAdapter


class EnronAdapter(DatasetAdapter):
    """Reads local Enron records without coupling other modules to their schema.

    Supported records are JSON Lines or JSON lists in `raw/` or the adapter
    root. Each record must have an identifier (`document_id`, `doc_id`, or
    `path`) and content (`content`, `text`, or `email`).
    """

    _identifier_fields = ("document_id", "doc_id", "path")
    _content_fields = ("content", "text", "email")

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
                document = self.normalize(self._to_document(record, path))
                if document.document_id in yielded_identifiers:
                    continue
                yielded_identifiers.add(document.document_id)
                yield document

    def normalize(self, document: Document) -> Document:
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
        )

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

    def _to_document(self, record: dict[str, Any], path: Path) -> Document:
        document_id = self._first_nonempty(record, self._identifier_fields)
        content = self._first_nonempty(record, self._content_fields)
        if document_id is None or content is None:
            raise DatasetError(f"Enron record in '{path}' lacks required identity or content fields.")
        source_reference = str(record.get("source_reference") or record.get("path") or path)
        excluded = set(self._identifier_fields) | set(self._content_fields) | {"source_reference"}
        metadata = {
            key: str(value)
            for key, value in record.items()
            if key not in excluded and value is not None and not isinstance(value, (dict, list))
        }
        return Document(
            dataset=self.dataset_name,
            document_id=document_id,
            source_reference=source_reference,
            content=content,
            metadata=metadata,
        )

    @staticmethod
    def _first_nonempty(record: dict[str, Any], fields: tuple[str, ...]) -> str | None:
        for field in fields:
            value = record.get(field)
            if isinstance(value, str) and value.strip():
                return value
        return None
