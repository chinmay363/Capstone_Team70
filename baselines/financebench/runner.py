"""CLI and artifact writer for the end-to-end plaintext FinanceBench baseline."""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path
from typing import Mapping, Sequence

from baselines.common.pipeline import BaselineRAGPipeline
from baselines.financebench.adapter import FinanceBenchAdapter
from baselines.financebench.config import FinanceBenchBaselineConfig, from_environment
from baselines.financebench.pipeline import FinanceBenchBaselinePipeline


def run_questions(
    adapter: FinanceBenchAdapter,
    pipeline: FinanceBenchBaselinePipeline | BaselineRAGPipeline | None = None,
    *,
    document_scoped: bool = False,
    limit: int | None = None,
) -> dict[str, Mapping[str, object]]:
    """Run questions and return prediction entries accepted by FinanceBench scoring."""
    active_pipeline = pipeline or FinanceBenchBaselinePipeline(
        FinanceBenchBaselineConfig(dataset_path=adapter.dataset_path, source_mode=adapter.source_mode), adapter=adapter
    )
    predictions: dict[str, Mapping[str, object]] = {}
    for index, question in enumerate(adapter.iter_questions()):
        if limit is not None and index >= limit:
            break
        if isinstance(active_pipeline, FinanceBenchBaselinePipeline):
            result = active_pipeline.run(question, document_scoped=document_scoped)
            predictions[question.question_id] = result
        else:
            result = active_pipeline.run(question.question, k=5, **({"scope": adapter.document_scope_for(question)} if document_scoped else {}))
            predictions[question.question_id] = {
                "question_id": question.question_id,
                "question": question.question,
                "answer": result["answer"],
                "source_document_id": question.source_document_id,
                "retrieved_document_ids": result["retrieved_doc_ids"],
                "citations": [],
                "retrieval_mode": "document_scoped_retrieval" if document_scoped else "global_retrieval",
                "model": "injected-test-provider",
                "timings": {
                    "retrieval_seconds": result["timing"]["retrieval_s"],
                    "generation_seconds": result["timing"]["generation_s"],
                },
                "configuration": {},
            }
    return predictions


def prediction_artifact(configuration: FinanceBenchBaselineConfig, predictions: Mapping[str, Mapping[str, object]]) -> dict[str, object]:
    return {
        "schema_version": 1,
        "dataset": "financebench",
        "baseline": "plaintext_non_private",
        "configuration": configuration.summary(),
        "predictions": dict(predictions),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build/run the independent plaintext FinanceBench RAG baseline.")
    parser.add_argument("--dataset-path", type=Path)
    parser.add_argument("--index-dir", type=Path)
    parser.add_argument("--output", type=Path, default=Path("results/financebench_baseline_predictions.json"))
    parser.add_argument("--limit", type=int)
    parser.add_argument("--rebuild-index", action="store_true")
    parser.add_argument("--build-only", action="store_true", help="Create/load reusable index artifacts, then exit.")
    parser.add_argument("--retriever", choices=("dense", "bm25", "hybrid"))
    parser.add_argument("--retrieval-mode", choices=("global_retrieval", "document_scoped_retrieval"))
    parser.add_argument("--model")
    parser.add_argument("--embedding-provider", choices=("local_huggingface", "ollama"))
    parser.add_argument("--embedding-model")
    parser.add_argument("--ollama-base-url")
    parser.add_argument("--embedding-batch-size", type=int)
    parser.add_argument("--dense-k", type=int)
    parser.add_argument("--lexical-k", type=int)
    parser.add_argument("--fused-k", type=int)
    parser.add_argument("--top-k", type=int)
    parser.add_argument("--reranker", action="store_true")
    parser.add_argument("--calculator", action="store_true")
    args = parser.parse_args(argv)
    if args.limit is not None and args.limit <= 0:
        raise ValueError("FinanceBench limit must be positive.")
    base = from_environment()
    configuration = replace(
        base,
        dataset_path=args.dataset_path or base.dataset_path,
        index_dir=args.index_dir or base.index_dir,
        retrieval_backend=args.retriever or base.retrieval_backend,
        retrieval_mode=args.retrieval_mode or base.retrieval_mode,
        generator_model=args.model or base.generator_model,
        embedding_provider=args.embedding_provider or base.embedding_provider,
        embedding_model=args.embedding_model or base.embedding_model,
        ollama_base_url=args.ollama_base_url or base.ollama_base_url,
        embedding_batch_size=args.embedding_batch_size or base.embedding_batch_size,
        dense_k=args.dense_k or base.dense_k,
        lexical_k=args.lexical_k or base.lexical_k,
        fused_k=args.fused_k or base.fused_k,
        top_k=args.top_k or base.top_k,
        reranker_enabled=args.reranker or base.reranker_enabled,
        calculator_enabled=args.calculator or base.calculator_enabled,
    )
    adapter = FinanceBenchAdapter(configuration.dataset_path, configuration.source_mode)
    pipeline = FinanceBenchBaselinePipeline(configuration, adapter=adapter)
    pipeline.prepare(rebuild=args.rebuild_index)
    if args.build_only:
        print(configuration.index_dir)
        return 0
    predictions = run_questions(adapter, pipeline, document_scoped=configuration.retrieval_mode == "document_scoped_retrieval", limit=args.limit)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(prediction_artifact(configuration, predictions), indent=2, sort_keys=True), encoding="utf-8")
    print(args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
