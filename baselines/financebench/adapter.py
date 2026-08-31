"""FinanceBench-specific plaintext parsing, metadata, and chunk preparation."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Iterable, Mapping

from baselines.common.models import BaselineChunk, BaselineDocument, BaselineQuestion, RetrievalScope

FinanceBenchQuestion = BaselineQuestion


class FinanceBenchAdapter:
    """Read supplied evidence pages or optional local PDF text without HP-RAG."""

    def __init__(self, dataset_path: Path, source_mode: str = "evidence") -> None:
        if source_mode not in {"evidence", "pdf", "auto"}:
            raise ValueError("FinanceBench source mode must be evidence, pdf, or auto.")
        self.dataset_path = dataset_path
        self.source_mode = source_mode

    def iter_questions(self) -> Iterable[FinanceBenchQuestion]:
        information = self._document_information()
        for record in self._records():
            source = self._required(record, "doc_name")
            metadata = self._metadata({**information.get(source, {}), **record, "source_document_id": source})
            yield BaselineQuestion(self._required(record, "financebench_id"), self._required(record, "question"), self._required(record, "answer"), source, metadata)

    def iter_documents(self) -> Iterable[BaselineDocument]:
        if self.source_mode in {"evidence", "auto"}:
            yielded = False
            information = self._document_information()
            seen: set[tuple[str, str]] = set()
            for record in self._records():
                source = self._required(record, "doc_name")
                for evidence in record.get("evidence", []):
                    if not isinstance(evidence, dict):
                        continue
                    page = str(evidence.get("evidence_page_num", "unknown"))
                    content = evidence.get("evidence_text_full_page") or evidence.get("evidence_text")
                    if not isinstance(content, str) or not content.strip() or (source, page) in seen:
                        continue
                    seen.add((source, page))
                    yielded = True
                    metadata = self._metadata({**information.get(source, {}), **record, **evidence, "source_document_id": source, "page": page})
                    yield BaselineDocument(f"{source}:page:{page}", _normalize(content), metadata)
            if yielded or self.source_mode == "evidence":
                return
        yield from self._pdf_documents()

    def iter_chunks(self, chunk_size_words: int, chunk_overlap_words: int) -> Iterable[BaselineChunk]:
        if chunk_size_words <= 0 or not 0 <= chunk_overlap_words < chunk_size_words:
            raise ValueError("FinanceBench chunk sizing is invalid.")
        stride = chunk_size_words - chunk_overlap_words
        for document in self.iter_documents():
            words = re.findall(r"\S+", document.content)
            for index, position in enumerate(range(0, len(words), stride)):
                content = " ".join(words[position : position + chunk_size_words])
                if content:
                    yield BaselineChunk(f"{document.document_id}:chunk:{index}", document.document_id, content, document.metadata)

    def document_scope_for(self, question: FinanceBenchQuestion) -> RetrievalScope:
        return RetrievalScope(question.source_document_id)

    def _pdf_documents(self) -> Iterable[BaselineDocument]:
        try:
            from pypdf import PdfReader
        except ImportError as exc:
            raise RuntimeError("FinanceBench PDF source mode requires pypdf.") from exc
        for source, info in self._document_information().items():
            path = next((root / f"{source}.pdf" for root in (self.dataset_path / "pdfs", self.dataset_path / "raw" / "pdfs") if (root / f"{source}.pdf").is_file()), None)
            if path is None:
                continue
            for page_number, page in enumerate(PdfReader(str(path)).pages, start=1):
                content = page.extract_text() or ""
                if content.strip():
                    yield BaselineDocument(f"{source}:page:{page_number}", _normalize(content), self._metadata({**info, "source_document_id": source, "page": str(page_number)}))

    def _records(self) -> Iterable[dict[str, object]]:
        path = self._find_file("financebench_open_source.jsonl")
        if path is None:
            raise FileNotFoundError("FinanceBench open-source metadata is unavailable.")
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                value = json.loads(line)
                if not isinstance(value, dict):
                    raise ValueError("FinanceBench records must be JSON objects.")
                yield value

    def _document_information(self) -> Mapping[str, Mapping[str, object]]:
        path = self._find_file("financebench_document_information.jsonl")
        if path is None:
            return {}
        result: dict[str, Mapping[str, object]] = {}
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                record = json.loads(line)
                if isinstance(record, dict) and isinstance(record.get("doc_name"), str):
                    result[record["doc_name"]] = record
        return result

    def _find_file(self, name: str) -> Path | None:
        return next((root / name for root in (self.dataset_path / "data", self.dataset_path / "raw", self.dataset_path) if (root / name).is_file()), None)

    @staticmethod
    def _required(record: Mapping[str, object], field: str) -> str:
        value = record.get(field)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"FinanceBench record requires {field}.")
        return value.strip()

    @staticmethod
    def _metadata(record: Mapping[str, object]) -> dict[str, str]:
        aliases = {"company": ("company",), "year": ("fiscal_year", "filing_year", "doc_period"), "report_type": ("report_type", "doc_type"), "source_document_id": ("source_document_id", "doc_name"), "page": ("page", "evidence_page_num"), "section": ("section", "header")}
        result: dict[str, str] = {}
        for key, names in aliases.items():
            for name in names:
                value = record.get(name)
                if value is not None and str(value).strip():
                    result[key] = str(value).strip()
                    break
        return result


def _normalize(value: str) -> str:
    return "\n".join(re.sub(r"[ \t]+", " ", line).rstrip() for line in value.replace("\r", "").split("\n")).strip()
