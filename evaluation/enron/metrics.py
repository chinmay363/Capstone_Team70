"""Reusable, non-private evaluation metrics for the Enron baseline.

This module deliberately depends only on standard-library code.  It evaluates
records emitted by ``evaluate.py`` and never participates in retrieval or
generation, keeping experiment instrumentation separate from the baseline RAG
path.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass
from math import log2
from statistics import mean
from typing import Any

from evaluation.enron import scoring


@dataclass(frozen=True)
class EvaluationResult:
    metric_name: str
    metric_value: float | None
    unit: str
    status: str = "AVAILABLE"
    notes: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


class EvaluationMetric(ABC):
    """A metric independently executable over baseline evaluation records."""

    @abstractmethod
    def evaluate(self, records: list[dict]) -> EvaluationResult:
        raise NotImplementedError


def _mean(records: list[dict], key: str) -> float:
    if not records:
        raise ValueError("Cannot evaluate an empty record set.")
    return mean(float(record[key]) for record in records)


class RecallAtK(EvaluationMetric):
    def evaluate(self, records: list[dict]) -> EvaluationResult:
        return EvaluationResult("retrieval_recall_at_k", _mean(records, "recall_hit"), "ratio")


class PrecisionAtK(EvaluationMetric):
    def evaluate(self, records: list[dict]) -> EvaluationResult:
        return EvaluationResult("retrieval_precision_at_k", _mean(records, "precision_at_k"), "ratio")


class MeanReciprocalRank(EvaluationMetric):
    def evaluate(self, records: list[dict]) -> EvaluationResult:
        return EvaluationResult("retrieval_mrr", _mean(records, "reciprocal_rank"), "ratio")


class NormalizedDiscountedCumulativeGain(EvaluationMetric):
    def evaluate(self, records: list[dict]) -> EvaluationResult:
        return EvaluationResult("retrieval_ndcg_at_k", _mean(records, "ndcg_at_k"), "ratio")


class ExactMatch(EvaluationMetric):
    def evaluate(self, records: list[dict]) -> EvaluationResult:
        value = mean(scoring.exact_match(record["answer"], record["gold_answer"]) for record in records)
        return EvaluationResult("answer_exact_match", value, "ratio")


class MeanTokenF1(EvaluationMetric):
    def evaluate(self, records: list[dict]) -> EvaluationResult:
        return EvaluationResult("answer_token_f1", _mean(records, "answer_f1"), "ratio")


class ThresholdAnswerAccuracy(EvaluationMetric):
    def evaluate(self, records: list[dict]) -> EvaluationResult:
        return EvaluationResult("answer_threshold_accuracy", _mean(records, "judge_correct"), "ratio")


class KeyFactAnswerAccuracy(EvaluationMetric):
    def evaluate(self, records: list[dict]) -> EvaluationResult:
        if not records or any("question" not in record for record in records):
            return EvaluationResult("answer_fact_accuracy", None, "not_applicable", "NOT_APPLICABLE", "Records carry no question text.")
        value = mean(float(scoring.is_correct_key_fact(record["answer"], record["gold_answer"], record["question"])) for record in records)
        return EvaluationResult("answer_fact_accuracy", value, "ratio", notes="Threshold accuracy, or the answer holds >=60% of the gold's key-fact tokens (gold words not restated from the question).")


class MeanLatency(EvaluationMetric):
    def __init__(self, key: str, name: str):
        self.key = key
        self.name = name

    def evaluate(self, records: list[dict]) -> EvaluationResult:
        return EvaluationResult(self.name, _mean(records, self.key), "seconds")


class P95Latency(EvaluationMetric):
    def __init__(self, key: str, name: str):
        self.key = key
        self.name = name

    def evaluate(self, records: list[dict]) -> EvaluationResult:
        values = sorted(float(record[self.key]) for record in records)
        index = max(0, min(len(values) - 1, int(0.95 * len(values)) - 1))
        return EvaluationResult(self.name, values[index], "seconds")


class NotApplicableMetric(EvaluationMetric):
    def __init__(self, name: str, notes: str):
        self.name = name
        self.notes = notes

    def evaluate(self, records: list[dict]) -> EvaluationResult:
        return EvaluationResult(self.name, None, "not_applicable", "NOT_APPLICABLE", self.notes)


class EvaluationSuite:
    """The baseline's structured suite; extend it without touching RAG code."""

    def __init__(self, metrics: tuple[EvaluationMetric, ...] | None = None):
        self.metrics = metrics or (
            RecallAtK(), PrecisionAtK(), MeanReciprocalRank(),
            NormalizedDiscountedCumulativeGain(), ExactMatch(), MeanTokenF1(),
            ThresholdAnswerAccuracy(), KeyFactAnswerAccuracy(), MeanLatency("timing.retrieval_s", "latency_retrieval_mean_s"),
            MeanLatency("timing.generation_s", "latency_generation_mean_s"),
            MeanLatency("timing.total_s", "latency_end_to_end_mean_s"),
            P95Latency("timing.total_s", "latency_end_to_end_p95_s"),
            NotApplicableMetric("answer_faithfulness", "EnronQA has no independent grounding annotations."),
            NotApplicableMetric("process_memory", "No portable full-process memory sampler is configured."),
        )

    @staticmethod
    def _materialize_timing_keys(records: list[dict]) -> list[dict]:
        """Expose nested timing values to metrics without changing records."""
        materialized = []
        for record in records:
            copied = dict(record)
            copied["timing.retrieval_s"] = record["timing"]["retrieval_s"]
            copied["timing.generation_s"] = record["timing"]["generation_s"]
            copied["timing.total_s"] = record["timing"]["total_s"]
            materialized.append(copied)
        return materialized

    def evaluate(self, records: list[dict]) -> list[EvaluationResult]:
        if not records:
            raise ValueError("Cannot evaluate an empty record set.")
        materialized = self._materialize_timing_keys(records)
        return [metric.evaluate(materialized) for metric in self.metrics]


def rank_metrics(relevant_rank: int | None, k: int) -> dict[str, float]:
    """Metrics for one query with one gold source document."""
    if relevant_rank is None or relevant_rank > k:
        return {"recall_hit": 0.0, "precision_at_k": 0.0, "reciprocal_rank": 0.0, "ndcg_at_k": 0.0}
    return {
        "recall_hit": 1.0,
        "precision_at_k": 1.0 / k,
        "reciprocal_rank": 1.0 / relevant_rank,
        "ndcg_at_k": 1.0 / log2(relevant_rank + 1),
    }
