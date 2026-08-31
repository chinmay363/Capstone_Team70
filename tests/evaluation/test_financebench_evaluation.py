"""FinanceBench evaluation modes and metrics stay explicitly separate."""

from __future__ import annotations

import json
from pathlib import Path

from hp_rag.datasets import FinanceBenchDatasetAdapter
from evaluation.financebench import RETRIEVAL_ABLATIONS, FinanceBenchCaseResult, FinanceBenchEvaluator, FinanceBenchRetrievalMode, score_predictions


def write_fixture(root: Path) -> None:
    data = root / "data"
    data.mkdir()
    (data / "financebench_open_source.jsonl").write_text(
        json.dumps({
            "financebench_id": "q1", "company": "Example", "doc_name": "Example_2023_10K",
            "question": "What was revenue?", "answer": "$100", "evidence": [],
        }) + "\n",
        encoding="utf-8",
    )


def test_global_and_document_scoped_modes_are_evaluated_separately(tmp_path: Path) -> None:
    write_fixture(tmp_path)
    adapter = FinanceBenchDatasetAdapter(tmp_path)
    seen_scopes = []

    def runner(question, scope):
        seen_scopes.append(scope)
        return FinanceBenchCaseResult(question.question_id, "$100", ("Example_2023_10K:page:7",), 0.01, 0.002, 0.003, 0.004)

    global_result = FinanceBenchEvaluator().evaluate(adapter, runner, FinanceBenchRetrievalMode.GLOBAL_RETRIEVAL)
    scoped_result = FinanceBenchEvaluator().evaluate(adapter, runner, FinanceBenchRetrievalMode.DOCUMENT_SCOPED_RETRIEVAL)

    assert global_result.mode is FinanceBenchRetrievalMode.GLOBAL_RETRIEVAL
    assert scoped_result.mode is FinanceBenchRetrievalMode.DOCUMENT_SCOPED_RETRIEVAL
    assert global_result.metrics["recall_at_1"] == scoped_result.metrics["recall_at_1"] == 1.0
    assert seen_scopes[0] is None
    assert seen_scopes[1] is not None
    assert "answer" not in scoped_result.as_dict()["records"][0]


def test_prediction_scoring_reports_numeric_and_retrieval_metrics_without_answer_text(tmp_path: Path) -> None:
    write_fixture(tmp_path)
    adapter = FinanceBenchDatasetAdapter(tmp_path)
    result = score_predictions(
        adapter,
        {"q1": {"answer": "$100.00", "retrieved_document_ids": ["Example_2023_10K:page:1"], "timings": {"retrieval_seconds": 0.01}}},
        FinanceBenchRetrievalMode.GLOBAL_RETRIEVAL,
    )

    assert result.metrics["numeric_answer_accuracy"] == 1.0
    assert result.metrics["evidence_retrieval_success"] == 1.0
    assert {item.identifier for item in RETRIEVAL_ABLATIONS} == {
        "dense_only", "bm25_only", "dense_bm25", "dense_bm25_metadata",
        "dense_bm25_reranker", "optimized_baseline", "full_hp_rag",
    }
