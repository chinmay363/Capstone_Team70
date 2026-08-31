"""Score artifacts emitted by ``baselines.financebench`` or HP-RAG runs."""

from __future__ import annotations

import argparse
import json
import math
import re
from dataclasses import asdict, dataclass, field
from enum import Enum
from pathlib import Path
from statistics import mean, median
from time import perf_counter
from typing import Callable, Iterable, Mapping, Sequence

from baselines.common.models import RetrievalScope
from baselines.financebench.adapter import FinanceBenchAdapter, FinanceBenchQuestion


class FinanceBenchRetrievalMode(str, Enum):
    GLOBAL_RETRIEVAL = "global_retrieval"
    DOCUMENT_SCOPED_RETRIEVAL = "document_scoped_retrieval"


@dataclass(frozen=True, slots=True)
class FinanceBenchAblation:
    identifier: str
    dense_enabled: bool
    bm25_enabled: bool
    metadata_filtering_enabled: bool
    reranking_enabled: bool
    protected: bool


RETRIEVAL_ABLATIONS = (
    FinanceBenchAblation("dense_only", True, False, False, False, False),
    FinanceBenchAblation("bm25_only", False, True, False, False, False),
    FinanceBenchAblation("dense_bm25", True, True, False, False, False),
    FinanceBenchAblation("dense_bm25_metadata", True, True, True, False, False),
    FinanceBenchAblation("dense_bm25_reranker", True, True, False, True, False),
    FinanceBenchAblation("optimized_baseline", True, True, True, True, False),
    FinanceBenchAblation("full_hp_rag", True, True, True, True, True),
)


@dataclass(frozen=True, slots=True)
class FinanceBenchCaseResult:
    question_id: str
    answer: str
    retrieved_document_ids: tuple[str, ...]
    retrieval_latency_seconds: float
    reranking_latency_seconds: float = 0.0
    generation_latency_seconds: float = 0.0
    privacy_overhead_seconds: float = 0.0


@dataclass(frozen=True, slots=True)
class FinanceBenchEvaluationResult:
    mode: FinanceBenchRetrievalMode
    sample_size: int
    metrics: Mapping[str, float]
    records: tuple[Mapping[str, float | int | str | bool], ...] = ()

    def as_dict(self) -> dict[str, object]:
        return {
            "schema_version": 1,
            "dataset": "financebench",
            "mode": self.mode.value,
            "sample_size": self.sample_size,
            "metrics": dict(self.metrics),
            "records": [dict(record) for record in self.records],
        }


CaseRunner = Callable[[FinanceBenchQuestion, RetrievalScope | None], FinanceBenchCaseResult]


class FinanceBenchEvaluator:
    """Evaluate matching retrieval modes without mixing their metrics."""

    def evaluate(
        self,
        adapter: FinanceBenchAdapter,
        runner: CaseRunner,
        mode: FinanceBenchRetrievalMode,
        *,
        max_questions: int | None = None,
    ) -> FinanceBenchEvaluationResult:
        questions = tuple(adapter.iter_questions())
        if max_questions is not None:
            if max_questions <= 0:
                raise ValueError("FinanceBench max_questions must be positive.")
            questions = questions[:max_questions]
        if not questions:
            raise ValueError("FinanceBench evaluation requires at least one question.")
        records: list[dict[str, float | int | str | bool]] = []
        for question in questions:
            scope = adapter.document_scope_for(question) if mode is FinanceBenchRetrievalMode.DOCUMENT_SCOPED_RETRIEVAL else None
            started = perf_counter()
            result = runner(question, scope)
            elapsed = perf_counter() - started
            if result.question_id != question.question_id:
                raise ValueError("FinanceBench runner returned a result for the wrong question.")
            ranking = _ranking_metrics(result.retrieved_document_ids, question.source_document_id)
            normalized_exact = _normalized_exact_match(result.answer, question.answer)
            numeric_accuracy = _numeric_accuracy(result.answer, question.answer)
            records.append({
                "question_id": question.question_id,
                **ranking,
                "normalized_exact_match": normalized_exact,
                "token_f1": _token_f1(result.answer, question.answer),
                "numeric_answer_accuracy": numeric_accuracy,
                "answer_accuracy": max(normalized_exact, numeric_accuracy),
                "retrieval_latency_seconds": result.retrieval_latency_seconds,
                "reranking_latency_seconds": result.reranking_latency_seconds,
                "generation_latency_seconds": result.generation_latency_seconds,
                "privacy_overhead_seconds": result.privacy_overhead_seconds,
                "end_to_end_latency_seconds": max(
                    elapsed,
                    result.retrieval_latency_seconds + result.reranking_latency_seconds
                    + result.generation_latency_seconds + result.privacy_overhead_seconds,
                ),
            })
        return FinanceBenchEvaluationResult(mode, len(records), _summary(records), tuple(records))


def score_predictions(
    adapter: FinanceBenchAdapter,
    predictions: Mapping[str, Mapping[str, object]],
    mode: FinanceBenchRetrievalMode,
    *,
    max_questions: int | None = None,
) -> FinanceBenchEvaluationResult:
    """Score an externally run baseline or HP-RAG prediction artifact safely."""

    artifact_predictions = predictions.get("predictions")
    if isinstance(artifact_predictions, Mapping):
        predictions = artifact_predictions

    def runner(question: FinanceBenchQuestion, _scope: RetrievalScope | None) -> FinanceBenchCaseResult:
        value = predictions.get(question.question_id)
        if not isinstance(value, Mapping):
            raise ValueError(f"Prediction artifact lacks FinanceBench question '{question.question_id}'.")
        answer = value.get("answer")
        retrieved = value.get("retrieved_document_ids", ())
        timings = value.get("timings", {})
        if not isinstance(answer, str) or not isinstance(retrieved, list) or any(not isinstance(item, str) for item in retrieved):
            raise ValueError("Prediction entries require answer text and a document-id list.")
        if not isinstance(timings, Mapping):
            raise ValueError("Prediction timings must be an object.")
        return FinanceBenchCaseResult(
            question.question_id,
            answer,
            tuple(retrieved),
            _duration(timings, "retrieval_seconds"),
            _duration(timings, "reranking_seconds"),
            _duration(timings, "generation_seconds"),
            _duration(timings, "privacy_overhead_seconds"),
        )

    return FinanceBenchEvaluator().evaluate(adapter, runner, mode, max_questions=max_questions)


def _ranking_metrics(retrieved: Sequence[str], source_document_id: str) -> dict[str, float | int | bool]:
    rank = next((position for position, item in enumerate(retrieved, start=1) if _matches_source_document(item, source_document_id)), None)
    values: dict[str, float | int | bool] = {"evidence_retrieval_success": rank is not None}
    for k in (1, 3, 5, 10):
        values[f"recall_at_{k}"] = float(rank is not None and rank <= k)
    values["mrr"] = 0.0 if rank is None else 1.0 / rank
    values["ndcg_at_10"] = 0.0 if rank is None or rank > 10 else 1.0 / math.log2(rank + 1)
    return values


def _matches_source_document(candidate: str, source_document_id: str) -> bool:
    return candidate == source_document_id or candidate.startswith(f"{source_document_id}:page:")


def _normalized_exact_match(answer: str, expected: str) -> float:
    return float(_normalized(answer) == _normalized(expected))


def _token_f1(answer: str, expected: str) -> float:
    actual_tokens, expected_tokens = _normalized(answer).split(), _normalized(expected).split()
    if not actual_tokens or not expected_tokens:
        return 0.0
    overlap = sum(min(actual_tokens.count(token), expected_tokens.count(token)) for token in set(actual_tokens))
    precision, recall = overlap / len(actual_tokens), overlap / len(expected_tokens)
    return 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)


def _numeric_accuracy(answer: str, expected: str) -> float:
    actual, target = _first_number(answer), _first_number(expected)
    if actual is None or target is None:
        return 0.0
    tolerance = max(0.01, abs(target) * 0.01)
    return float(abs(actual - target) <= tolerance)


def _first_number(value: str) -> float | None:
    match = re.search(r"-?\d+(?:,\d{3})*(?:\.\d+)?", value)
    return float(match.group(0).replace(",", "")) if match else None


def _normalized(value: str) -> str:
    return " ".join(re.findall(r"[a-z0-9.]+", value.lower()))


def _summary(records: Sequence[Mapping[str, float | int | str | bool]]) -> dict[str, float]:
    numeric_fields = (
        "recall_at_1", "recall_at_3", "recall_at_5", "recall_at_10", "mrr", "ndcg_at_10",
        "normalized_exact_match", "token_f1", "numeric_answer_accuracy", "answer_accuracy",
        "retrieval_latency_seconds", "reranking_latency_seconds", "generation_latency_seconds",
        "privacy_overhead_seconds", "end_to_end_latency_seconds",
    )
    summary = {field: mean(float(record[field]) for record in records) for field in numeric_fields}
    end_to_end = sorted(float(record["end_to_end_latency_seconds"]) for record in records)
    summary["latency_median_seconds"] = median(end_to_end)
    summary["latency_p95_seconds"] = end_to_end[max(0, math.ceil(len(end_to_end) * 0.95) - 1)]
    summary["evidence_retrieval_success"] = mean(float(bool(record["evidence_retrieval_success"])) for record in records)
    return summary


def _duration(timings: Mapping[str, object], key: str) -> float:
    value = timings.get(key, 0.0)
    if not isinstance(value, (int, float)) or isinstance(value, bool) or value < 0:
        raise ValueError(f"Prediction timing {key} must be a non-negative number.")
    return float(value)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Score a FinanceBench baseline or HP-RAG prediction artifact.")
    parser.add_argument("--dataset-path", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--mode", choices=[item.value for item in FinanceBenchRetrievalMode], required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-questions", type=int)
    args = parser.parse_args(argv)
    try:
        predictions = json.loads(args.predictions.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError("FinanceBench predictions must be a JSON object.") from exc
    if not isinstance(predictions, dict):
        raise ValueError("FinanceBench predictions must be a JSON object keyed by question ID.")
    result = score_predictions(
        FinanceBenchAdapter(args.dataset_path), predictions,
        FinanceBenchRetrievalMode(args.mode), max_questions=args.max_questions,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result.as_dict(), indent=2, sort_keys=True), encoding="utf-8")
    print(args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
