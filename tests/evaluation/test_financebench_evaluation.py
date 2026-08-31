"""FinanceBench evaluation modes and metrics stay explicitly separate."""

from __future__ import annotations

import ast
import json
from pathlib import Path

from baselines.financebench import FinanceBenchAdapter
from baselines.financebench.runner import run_questions
from baselines.common.pipeline import BaselineRAGPipeline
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
    adapter = FinanceBenchAdapter(tmp_path)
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
    adapter = FinanceBenchAdapter(tmp_path)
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


def test_financebench_baseline_runner_uses_shared_plaintext_pipeline(tmp_path: Path) -> None:
    write_fixture(tmp_path)

    class Retriever:
        def retrieve(self, _query, k=None, **options):
            assert k == 5
            assert options == {"scope": FinanceBenchAdapter(tmp_path).document_scope_for(next(FinanceBenchAdapter(tmp_path).iter_questions()))}
            return [{"doc_id": "Example_2023_10K:page:1"}]

    class Generator:
        def answer(self, _question, _documents): return "$100"

    predictions = run_questions(FinanceBenchAdapter(tmp_path), BaselineRAGPipeline(Retriever(), Generator()), document_scoped=True)
    assert predictions["q1"]["retrieved_document_ids"] == ["Example_2023_10K:page:1"]


def test_financebench_baseline_and_evaluation_do_not_import_hp_rag() -> None:
    root = Path(__file__).resolve().parents[2]
    modules = tuple((root / "baselines" / "common").glob("*.py")) + tuple(
        (root / "baselines" / "financebench").glob("*.py")
    ) + tuple((root / "evaluation" / "financebench").glob("*.py"))
    for module in modules:
        imports = (
            node for node in ast.walk(ast.parse(module.read_text(encoding="utf-8")))
            if isinstance(node, (ast.Import, ast.ImportFrom))
        )
        assert all(
            not (
                isinstance(node, ast.ImportFrom)
                and node.module is not None
                and node.module.startswith("hp_rag")
            )
            and all(not name.name.startswith("hp_rag") for name in node.names)
            for node in imports
        )
