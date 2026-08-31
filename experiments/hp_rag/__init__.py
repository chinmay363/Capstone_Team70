"""Immutable, experiment-only configuration for HP-RAG ablation studies."""

# Keep this package initializer import-free so ``python -m
# hp_rag.experiments.ablations`` executes without a runpy double-import warning.
__all__: list[str] = []
"""Experiment runners and immutable result helpers."""

from hp_rag.experiments.financebench import (
    RETRIEVAL_ABLATIONS,
    FinanceBenchAblation,
    FinanceBenchCaseResult,
    FinanceBenchEvaluationResult,
    FinanceBenchEvaluator,
    FinanceBenchRetrievalMode,
    score_predictions,
)

__all__ = [
    "RETRIEVAL_ABLATIONS", "FinanceBenchAblation", "FinanceBenchCaseResult",
    "FinanceBenchEvaluationResult", "FinanceBenchEvaluator", "FinanceBenchRetrievalMode",
    "score_predictions",
]
