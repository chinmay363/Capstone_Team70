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


def _full_email_document(record: Mapping[str, object]) -> Document:
    document_id, text = str(record["doc_id"]), str(record["text"])
    if not text.strip():
        raise ConfigurationError("Stagewise control corpus contains an empty Enron email.")
    return Document("enron", document_id, f"enron:{document_id}", text, metadata={"user_id": str(record.get("user_id", ""))})


def _fingerprints(documents: Sequence[Document]) -> tuple[str, str]:
    rows = []
    chunk_ids = []
    for document in documents:
        chunk_id = f"{document.document_id}:v{document.version}:chunk:0"
        rows.append((document.dataset, document.document_id, chunk_id, document.version, hashlib.sha256(document.content.encode("utf-8")).hexdigest()))
        chunk_ids.append(chunk_id)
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
    fingerprint, chunks = _fingerprints(documents)
    return CanonicalStagewiseCorpus("enron", source_corpus_version, documents, tuple(selected), fingerprint, chunks)
