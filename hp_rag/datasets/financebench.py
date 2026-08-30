"""FinanceBench source adaptation without coupling retrieval to benchmark fields."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping

from hp_rag.domain.models import Document, DocumentChunk, MetadataPredicate, RetrievalScope
from hp_rag.exceptions import DatasetError
from hp_rag.interfaces.providers import DatasetAdapter


@dataclass(frozen=True, slots=True)
class FinanceBenchQuestion:
    """Benchmark record retained by evaluation code, not by the retrieval index."""

    question_id: str
    question: str
    answer: str
    source_document_id: str
    evidence_pages: tuple[str, ...]
    metadata: Mapping[str, str]


class FinanceBenchDatasetAdapter(DatasetAdapter):
    """Map supplied FinanceBench evidence or optional PDF text into Documents.

    Evidence-page text is the default because it is supplied by the benchmark
    and includes page references.  ``source_mode='pdf'`` extracts page text
    from locally supplied PDFs with pypdf; it does not introduce OCR.
    """

    _query_metadata_fields = frozenset({
        "company", "ticker", "fiscal_year", "filing_year", "report_type",
        "source_document_id", "page", "section",
    })

    def __init__(self, dataset_path: Path, source_mode: str = "evidence") -> None:
        if source_mode not in {"evidence", "pdf", "auto"}:
            raise DatasetError("FinanceBench source mode must be evidence, pdf, or auto.")
        self._dataset_path = dataset_path
        self._source_mode = source_mode

    @property
    def dataset_name(self) -> str:
        return "financebench"

    def iter_documents(self) -> Iterable[Document]:
        document_info = self._document_information()
        evidence_path = self._find_file("financebench_open_source.jsonl")
        if self._source_mode in {"evidence", "auto"} and evidence_path is not None:
            yielded = False
            for document in self._evidence_documents(evidence_path, document_info):
                yielded = True
                yield self.normalize_document(document)
            if yielded or self._source_mode == "evidence":
                return
        if self._source_mode == "evidence":
            raise DatasetError("FinanceBench evidence JSONL is required for evidence ingestion.")
        yield from (self.normalize_document(document) for document in self._pdf_documents(document_info))

    def iter_questions(self) -> Iterable[FinanceBenchQuestion]:
        path = self._find_file("financebench_open_source.jsonl")
        if path is None:
            raise DatasetError("FinanceBench open-source question metadata is unavailable.")
        information = self._document_information()
        for line_number, record in self._read_jsonl(path):
            question_id = self._required_text(record, "financebench_id", path, line_number)
            question = self._required_text(record, "question", path, line_number)
            answer = self._required_text(record, "answer", path, line_number)
            source_document_id = self._required_text(record, "doc_name", path, line_number)
            metadata = dict(self.extract_metadata({**information.get(source_document_id, {}), **record}, str(path)))
            metadata["source_document_id"] = source_document_id
            pages = tuple(
                str(item["evidence_page_num"])
                for item in record.get("evidence", ())
                if isinstance(item, dict) and item.get("evidence_page_num") is not None
            )
            yield FinanceBenchQuestion(question_id, question, answer, source_document_id, pages, metadata)

    def document_scope_for(self, question: FinanceBenchQuestion) -> RetrievalScope:
        """Restrict to a benchmark-linked source document without changing global mode."""
        return RetrievalScope(
            dataset=self.dataset_name,
            predicates=(MetadataPredicate("source_document_id", question.source_document_id),),
        )

    def parse_document(self, record: Mapping[str, object], source_reference: str) -> Document:
        document_id = self._text(record, "document_id") or self._text(record, "doc_name")
        content = (
            self._text(record, "content")
            or self._text(record, "text")
            or self._text(record, "evidence_text_full_page")
            or self._text(record, "evidence_text")
        )
        if document_id is None or content is None:
            raise DatasetError("FinanceBench document records require an identity and text content.")
        return Document(
            dataset=self.dataset_name,
            document_id=document_id,
            source_reference=source_reference,
            content=content,
            metadata=self.extract_metadata(record, source_reference),
        )

    def extract_metadata(self, record: Mapping[str, object], source_reference: str) -> Mapping[str, str]:
        aliases = {
            "company": ("company",),
            "ticker": ("ticker",),
            "fiscal_year": ("fiscal_year", "doc_period"),
            "filing_year": ("filing_year",),
            "report_type": ("report_type", "doc_type"),
            "source_document_id": ("source_document_id", "doc_name"),
            "page": ("page", "evidence_page_num"),
            "section": ("section", "header"),
        }
        metadata: dict[str, str] = {"dataset": self.dataset_name, "source_file": source_reference}
        for name, fields in aliases.items():
            for field in fields:
                value = record.get(field)
                if value is not None and str(value).strip():
                    metadata[name] = str(value).strip()
                    break
        return metadata

    def normalize_document(self, document: Document) -> Document:
        lines = [re.sub(r"[ \t]+", " ", line).rstrip() for line in document.content.replace("\r", "").split("\n")]
        content = "\n".join(lines).strip()
        if not content:
            raise DatasetError("FinanceBench source text is empty after normalization.")
        return Document(
            dataset=document.dataset,
            document_id=document.document_id,
            source_reference=document.source_reference,
            content=content,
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
        fields = (
            "dataset", "company", "ticker", "fiscal_year", "filing_year",
            "report_type", "source_document_id", "page", "section", "source_file",
        )
        return {
            key: value
            for key, value in chunk.descriptive_metadata.items()
            if key in fields and value
        }

    def deletion_result_for(self, document_id: str):
        return None

    def _evidence_documents(
        self, path: Path, document_info: Mapping[str, Mapping[str, object]]
    ) -> Iterable[Document]:
        yielded: set[tuple[str, str]] = set()
        for line_number, record in self._read_jsonl(path):
            source_document_id = self._required_text(record, "doc_name", path, line_number)
            info = document_info.get(source_document_id, {})
            evidence = record.get("evidence", ())
            if not isinstance(evidence, list):
                raise DatasetError(f"{path}:{line_number} evidence must be a list.")
            for item in evidence:
                if not isinstance(item, dict):
                    raise DatasetError(f"{path}:{line_number} evidence must contain objects.")
                content = self._text(item, "evidence_text_full_page") or self._text(item, "evidence_text")
                if content is None:
                    continue
                page = item.get("evidence_page_num")
                page_text = str(page).strip() if page is not None else "unknown"
                identity = (source_document_id, page_text)
                if identity in yielded:
                    continue
                yielded.add(identity)
                source_file = self._pdf_path(source_document_id)
                record_metadata = {**info, **record, **item, "source_document_id": source_document_id, "page": page_text}
                yield Document(
                    dataset=self.dataset_name,
                    document_id=f"{source_document_id}:page:{page_text}",
                    source_reference=str(source_file if source_file is not None else path),
                    content=content,
                    metadata=self.extract_metadata(record_metadata, str(source_file if source_file is not None else path)),
                )

    def _pdf_documents(self, document_info: Mapping[str, Mapping[str, object]]) -> Iterable[Document]:
        try:
            from pypdf import PdfReader
        except ImportError as exc:
            raise DatasetError("FinanceBench PDF ingestion requires the existing pypdf dependency.") from exc
        yielded = False
        for source_document_id, info in sorted(document_info.items()):
            path = self._pdf_path(source_document_id)
            if path is None:
                continue
            try:
                reader = PdfReader(str(path))
                for position, page in enumerate(reader.pages, start=1):
                    content = page.extract_text() or ""
                    if not content.strip():
                        continue
                    yielded = True
                    record = {**info, "source_document_id": source_document_id, "page": position}
                    yield Document(
                        dataset=self.dataset_name,
                        document_id=f"{source_document_id}:page:{position}",
                        source_reference=str(path),
                        content=content,
                        metadata=self.extract_metadata(record, str(path)),
                    )
            except OSError as exc:
                raise DatasetError(f"Unable to read FinanceBench PDF '{path}'.") from exc
        if not yielded:
            raise DatasetError("No readable FinanceBench PDF text was found.")

    def _document_information(self) -> Mapping[str, Mapping[str, object]]:
        path = self._find_file("financebench_document_information.jsonl")
        if path is None:
            return {}
        result: dict[str, Mapping[str, object]] = {}
        for line_number, record in self._read_jsonl(path):
            document_id = self._required_text(record, "doc_name", path, line_number)
            result[document_id] = record
        return result

    def _find_file(self, name: str) -> Path | None:
        for root in (self._dataset_path / "data", self._dataset_path / "raw", self._dataset_path):
            candidate = root / name
            if candidate.is_file():
                return candidate
        return None

    def _pdf_path(self, source_document_id: str) -> Path | None:
        for root in (self._dataset_path / "pdfs", self._dataset_path / "raw" / "pdfs"):
            candidate = root / f"{source_document_id}.pdf"
            if candidate.is_file():
                return candidate
        return None

    @staticmethod
    def _read_jsonl(path: Path) -> Iterable[tuple[int, Mapping[str, object]]]:
        try:
            for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
                if not line.strip():
                    continue
                record = json.loads(line)
                if not isinstance(record, dict):
                    raise DatasetError(f"{path}:{line_number} must contain a JSON object.")
                yield line_number, record
        except (OSError, json.JSONDecodeError) as exc:
            raise DatasetError(f"Unable to parse FinanceBench source file '{path}'.") from exc

    @staticmethod
    def _required_text(record: Mapping[str, object], field: str, path: Path, line_number: int) -> str:
        value = FinanceBenchDatasetAdapter._text(record, field)
        if value is None:
            raise DatasetError(f"{path}:{line_number} requires a non-empty {field}.")
        return value

    @staticmethod
    def _text(record: Mapping[str, object], field: str) -> str | None:
        value = record.get(field)
        return value.strip() if isinstance(value, str) and value.strip() else None
