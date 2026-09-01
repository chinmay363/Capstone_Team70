"""Canonical, non-oracle source units for stagewise controls.

The independent Enron hybrid baseline remains untouched.  This module defines
the dense-only corpus shared by the separate stagewise E0--E5 control.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

from hp_rag.core.exceptions import ConfigurationError
from hp_rag.core.models import Document
from hp_rag.ingestion import ChunkingConfiguration, TextChunker

from evaluation.stagewise.manifests import enron_question_id
from evaluation.stagewise.parity import corpus_fingerprint


@dataclass(frozen=True, slots=True)
class StagewiseQuestion:
    question_id: str
    question: str
    answer: str
    gold_document_id: str
    user_id: str


@dataclass(frozen=True, slots=True)
class CanonicalStagewiseCorpus:
    dataset: str
    source_corpus_version: str
    documents: tuple[Document, ...]
    questions: tuple[StagewiseQuestion, ...]
    corpus_fingerprint: str
    chunk_ids_sha256: str
    chunking: str = "full_email_one_chunk"
    chunk_id_scheme: str = "{document_id}:v1:chunk:0"
    chunk_size_words: int = 1_000_000
    chunk_overlap_words: int = 0


def _full_email_document(record: Mapping[str, object]) -> Document:
    document_id, text = str(record["doc_id"]), str(record["text"])
    if not text.strip():
        raise ConfigurationError("Stagewise control corpus contains an empty Enron email.")
    return Document("enron", document_id, f"enron:{document_id}", text, metadata={"user_id": str(record.get("user_id", ""))})


def _fingerprints(documents: Sequence[Document], chunk_size_words: int, chunk_overlap_words: int) -> tuple[str, str]:
    rows = []
    chunk_ids = []
    chunker = TextChunker(ChunkingConfiguration(chunk_size_words, chunk_overlap_words, prefer_paragraph_boundaries=False))
    for document in documents:
        for chunk in chunker.chunk(document):
            rows.append((document.dataset, document.document_id, chunk.chunk_id, document.version, hashlib.sha256(chunk.content.encode("utf-8")).hexdigest()))
            chunk_ids.append(chunk.chunk_id)
    return corpus_fingerprint(rows), hashlib.sha256("\n".join(chunk_ids).encode("utf-8")).hexdigest()


def load_enron_stagewise_control(
    data_dir: Path,
    question_ids: Sequence[str],
    *,
    corpus_file: str = "train_documents.json",
    questions_file: str = "dev_qa.json",
    source_corpus_version: str = "enron_train_full_email_v1",
) -> CanonicalStagewiseCorpus:
    """Load every canonical corpus email independently of selected questions.

    The manifest is used solely to select evaluation questions.  It never
    selects, truncates, or otherwise narrows the retrieval corpus.
    """
    documents_raw = json.loads((data_dir / corpus_file).read_text(encoding="utf-8"))
    questions_raw = json.loads((data_dir / questions_file).read_text(encoding="utf-8"))
    if not isinstance(documents_raw, list) or not isinstance(questions_raw, list):
        raise ConfigurationError("Stagewise Enron source artifacts must be JSON lists.")
    documents = tuple(_full_email_document(record) for record in documents_raw)
    if len({document.document_id for document in documents}) != len(documents):
        raise ConfigurationError("Stagewise control corpus has duplicate Enron document identifiers.")
    by_question_id = {enron_question_id(record): record for record in questions_raw}
    selected: list[StagewiseQuestion] = []
    corpus_ids = {document.document_id for document in documents}
    for question_id in question_ids:
        record = by_question_id.get(question_id)
        if record is None:
            raise ConfigurationError("Stagewise manifest references an unavailable Enron question.")
        gold_document_id = str(record["gold_doc_id"])
        if gold_document_id not in corpus_ids:
            raise ConfigurationError("Stagewise manifest gold document is absent from the canonical control corpus.")
        selected.append(StagewiseQuestion(question_id, str(record["question"]), str(record["answer"]), gold_document_id, str(record["user_id"])))
    fingerprint, chunks = _fingerprints(documents, 1_000_000, 0)
    return CanonicalStagewiseCorpus("enron", source_corpus_version, documents, tuple(selected), fingerprint, chunks)


def load_financebench_stagewise_control(
    dataset_path: Path,
    question_ids: Sequence[str],
    *,
    source_corpus_version: str = "financebench_full_pdf_pages_v1",
    chunk_size_words: int = 240,
    chunk_overlap_words: int = 40,
) -> CanonicalStagewiseCorpus:
    """Load every available PDF page, independently of question evidence.

    FinanceBench's ordinary baseline can use supplied evidence pages.  Those
    pages originate in the question dataset, so a parity control instead uses
    the complete local-PDF page corpus.  Questions supply only evaluation IDs,
    answers and their report identifier for scoring.
    """
    from baselines.financebench.adapter import FinanceBenchAdapter

    questions = {question.question_id: question for question in FinanceBenchAdapter(dataset_path, "evidence").iter_questions()}
    selected: list[StagewiseQuestion] = []
    for question_id in question_ids:
        question = questions.get(question_id)
        if question is None:
            raise ConfigurationError("Stagewise manifest references an unavailable FinanceBench question.")
        selected.append(StagewiseQuestion(question.question_id, question.question, question.answer, question.source_document_id, "financebench-researcher"))
    pages = tuple(FinanceBenchAdapter(dataset_path, "pdf").iter_documents())
    if not pages:
        raise ConfigurationError("FinanceBench parity control requires local PDF pages, not question evidence.")
    documents = tuple(Document("financebench", page.document_id, f"financebench:{page.document_id}", page.content, metadata=dict(page.metadata)) for page in pages)
    if len({document.document_id for document in documents}) != len(documents):
        raise ConfigurationError("FinanceBench parity corpus has duplicate page identifiers.")
    source_reports = {str(document.metadata.get("source_document_id", document.document_id.split(":page:", 1)[0])) for document in documents}
    if any(question.gold_document_id not in source_reports for question in selected):
        raise ConfigurationError("Stagewise manifest references a report absent from the canonical FinanceBench PDF corpus.")
    fingerprint, chunks = _fingerprints(documents, chunk_size_words, chunk_overlap_words)
    return CanonicalStagewiseCorpus(
        "financebench", source_corpus_version, documents, tuple(selected), fingerprint, chunks,
        chunking=f"pdf_page_word_window_{chunk_size_words}_{chunk_overlap_words}",
        chunk_id_scheme="{report}:page:{page}:v1:chunk:{index}",
        chunk_size_words=chunk_size_words,
        chunk_overlap_words=chunk_overlap_words,
    )
