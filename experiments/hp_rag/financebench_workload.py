"""FinanceBench bridge into the existing protected experiment workload."""
from __future__ import annotations

from pathlib import Path
from typing import Sequence

from experiments.hp_rag.workload import WorkloadItem
from hp_rag.datasets.financebench import FinanceBenchDatasetAdapter
from hp_rag.exceptions import ConfigurationError


def load_financebench_workload_for_question_ids(dataset_path: Path, question_ids: Sequence[str]) -> tuple[WorkloadItem, ...]:
    """Select evidence-backed protected Documents for a stagewise manifest.

    This uses the HP-RAG dataset adapter, not the plaintext baseline adapter.
    The same `run_real_variant` composition then supplies storage, policy,
    OpenDP, CKKS, and generation services.
    """
    adapter = FinanceBenchDatasetAdapter(dataset_path, "evidence")
    documents = tuple(adapter.iter_documents())
    by_source: dict[str, object] = {}
    for document in documents:
        source = document.metadata.get("source_document_id", document.document_id.split(":page:", 1)[0])
        by_source.setdefault(source, document)
    questions = {question.question_id: question for question in adapter.iter_questions()}
    selected = []
    for question_id in question_ids:
        question = questions.get(question_id)
        if question is None or question.source_document_id not in by_source:
            raise ConfigurationError("Stagewise FinanceBench manifest references unavailable protected evidence.")
        selected.append(WorkloadItem(by_source[question.source_document_id], question.question, question.answer))
    return tuple(selected)
