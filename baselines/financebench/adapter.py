"""FinanceBench-specific plaintext parsing and benchmark metadata."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Iterable

from baselines.common.models import BaselineDocument, BaselineQuestion, RetrievalScope

FinanceBenchQuestion = BaselineQuestion


class FinanceBenchAdapter:
    """Read benchmark evidence without importing HP-RAG dataset adapters."""

    def __init__(self, dataset_path: Path) -> None:
        self.dataset_path = dataset_path

    def iter_questions(self) -> Iterable[FinanceBenchQuestion]:
        for record in self._records():
            yield BaselineQuestion(
                str(record["financebench_id"]), str(record["question"]), str(record["answer"]), str(record["doc_name"]),
                {"source_document_id": str(record["doc_name"])},
            )

    def iter_documents(self) -> Iterable[BaselineDocument]:
        seen: set[tuple[str, str]] = set()
        for record in self._records():
            source = str(record["doc_name"])
            for evidence in record.get("evidence", []):
                if not isinstance(evidence, dict):
                    continue
                page = str(evidence.get("evidence_page_num", "unknown"))
                content = evidence.get("evidence_text_full_page") or evidence.get("evidence_text")
                if not isinstance(content, str) or not content.strip() or (source, page) in seen:
                    continue
                seen.add((source, page))
                yield BaselineDocument(f"{source}:page:{page}", _normalize(content), {"source_document_id": source, "page": page})

    def document_scope_for(self, question: FinanceBenchQuestion) -> RetrievalScope:
        return RetrievalScope(question.source_document_id)

    def _records(self) -> Iterable[dict[str, object]]:
        path = next((root / "financebench_open_source.jsonl" for root in (self.dataset_path / "data", self.dataset_path / "raw", self.dataset_path) if (root / "financebench_open_source.jsonl").is_file()), None)
        if path is None:
            raise FileNotFoundError("FinanceBench open-source metadata is unavailable.")
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                value = json.loads(line)
                if not isinstance(value, dict):
                    raise ValueError("FinanceBench records must be JSON objects.")
                yield value


def _normalize(value: str) -> str:
    return "\n".join(re.sub(r"[ \t]+", " ", line).rstrip() for line in value.replace("\r", "").split("\n")).strip()
