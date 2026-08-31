"""Run FinanceBench questions through the shared plaintext baseline pipeline."""

from __future__ import annotations

from collections.abc import Mapping

from baselines.common.pipeline import BaselineRAGPipeline
from baselines.financebench.adapter import FinanceBenchAdapter
from baselines.financebench.config import TOP_K


def run_questions(
    adapter: FinanceBenchAdapter, pipeline: BaselineRAGPipeline, *, document_scoped: bool = False
) -> dict[str, Mapping[str, object]]:
    """Return the prediction artifact consumed by ``evaluation.financebench``.

    The caller supplies a non-private retriever/generator composition. The
    runner passes a benchmark document scope only when explicitly selected;
    it does not construct HP-RAG policy, privacy, or protected storage.
    """

    predictions: dict[str, Mapping[str, object]] = {}
    for question in adapter.iter_questions():
        options = {"scope": adapter.document_scope_for(question)} if document_scoped else {}
        result = pipeline.run(question.question, k=TOP_K, **options)
        timings = result["timing"]
        predictions[question.question_id] = {
            "answer": result["answer"],
            "retrieved_document_ids": result["retrieved_doc_ids"],
            "timings": {
                "retrieval_seconds": timings["retrieval_s"],
                "generation_seconds": timings["generation_s"],
            },
        }
    return predictions
