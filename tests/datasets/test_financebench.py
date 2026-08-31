"""FinanceBench adapter and document-aware chunking tests."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from hp_rag.datasets import DatasetIngestionRunner, FinanceBenchDatasetAdapter
from hp_rag.domain.models import Document
from hp_rag.exceptions import DatasetError
from hp_rag.ingestion import ChunkingConfiguration, TextChunker


def write_financebench_fixture(root: Path) -> None:
    data = root / "data"
    data.mkdir(parents=True)
    (data / "financebench_document_information.jsonl").write_text(
        json.dumps({"doc_name": "Example_2023_10K", "company": "Example Co", "doc_type": "10k", "doc_period": 2023}) + "\n",
        encoding="utf-8",
    )
    (data / "financebench_open_source.jsonl").write_text(
        json.dumps(
            {
                "financebench_id": "financebench_id_1",
                "company": "Example Co",
                "doc_name": "Example_2023_10K",
                "question": "What was revenue?",
                "answer": "$100",
                "evidence": [{"evidence_page_num": 7, "evidence_text_full_page": "Revenue was 100.\n\nCash was 25."}],
            }
        ) + "\n",
        encoding="utf-8",
    )


def test_financebench_evidence_adapter_preserves_available_metadata(tmp_path: Path) -> None:
    write_financebench_fixture(tmp_path)
    adapter = FinanceBenchDatasetAdapter(tmp_path)

    documents = tuple(adapter.iter_documents())
    question = next(adapter.iter_questions())

    assert documents[0].document_id == "Example_2023_10K:page:7"
    assert documents[0].metadata == {
        "dataset": "financebench",
        "source_file": str(tmp_path / "data" / "financebench_open_source.jsonl"),
        "company": "Example Co",
        "fiscal_year": "2023",
        "report_type": "10k",
        "source_document_id": "Example_2023_10K",
        "page": "7",
    }
    assert question.evidence_pages == ("7",)
    assert adapter.document_scope_for(question).matches("financebench", documents[0].document_id, documents[0].metadata)
    assert adapter.build_citation_metadata(
        TextChunker(ChunkingConfiguration(20)).chunk(documents[0])[0]
    )["page"] == "7"


def test_financebench_adapter_rejects_malformed_question_records(tmp_path: Path) -> None:
    data = tmp_path / "data"
    data.mkdir()
    (data / "financebench_open_source.jsonl").write_text(json.dumps({"financebench_id": "bad"}) + "\n", encoding="utf-8")

    with pytest.raises(DatasetError, match="question"):
        tuple(FinanceBenchDatasetAdapter(tmp_path).iter_questions())


def test_chunker_copies_descriptive_and_security_metadata_without_mixing_them() -> None:
    document = Document(
        "financebench", "example", "source.pdf", "Section heading\n\nRevenue was 100.",
        metadata={"company": "Example Co", "page": "7"},
        security_metadata={"security_label": "restricted"},
    )

    chunks = TextChunker(ChunkingConfiguration(20)).chunk(document)

    assert len(chunks) == 1
    assert chunks[0].descriptive_metadata == {"company": "Example Co", "page": "7"}
    assert chunks[0].source_security_metadata == {"security_label": "restricted"}


def test_dataset_ingestion_runner_uses_stable_identity_only_request_ids(tmp_path: Path) -> None:
    write_financebench_fixture(tmp_path)

    class Continual:
        def __init__(self) -> None:
            self.requests = []

        def ingest(self, request_id, document, requested_by, credential):
            self.requests.append((request_id, document.document_id, requested_by, credential))
            return type("Result", (), {"document_id": document.document_id, "chunk_ids": ("chunk:1",)})()

    continual = Continual()
    result = DatasetIngestionRunner().ingest(FinanceBenchDatasetAdapter(tmp_path), continual, "admin", "credential")

    assert result.document_count == result.chunk_count == 1
    assert continual.requests[0][0].startswith("dataset-ingest:financebench:")
