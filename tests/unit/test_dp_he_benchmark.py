"""The DP + HE benchmark runs end to end with real CKKS on a tiny corpus."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np

from hp_rag.domain.models import DocumentChunk

_PATH = Path(__file__).resolve().parents[2] / "scripts" / "diagnostics" / "dp_he_benchmark.py"
_SPEC = importlib.util.spec_from_file_location("dp_he_benchmark", _PATH)
bench = importlib.util.module_from_spec(_SPEC)
sys.modules["dp_he_benchmark"] = bench
_SPEC.loader.exec_module(bench)  # type: ignore[union-attr]


def _corpus():
    rng = np.random.default_rng(3)
    topics = ["court hearing november", "gas pipeline contract", "quarterly earnings report", "office party friday",
              "trading desk limits", "legal settlement draft", "power plant outage", "budget approval memo"]
    chunks = tuple(DocumentChunk("enron", f"doc-{i}", f"doc-{i}:c0", 0, f"{topic} details number {i}") for i, topic in enumerate(topics))
    vectors = rng.normal(size=(len(topics), 16))
    queries = tuple(f"what about the {topic}" for topic in topics)
    gold = tuple(frozenset({chunk.chunk_id}) for chunk in chunks)
    return bench.Corpus(tuple(c.chunk_id for c in chunks), chunks, vectors, queries, vectors + 0.05 * rng.normal(size=vectors.shape), gold)


def test_benchmark_reports_quality_and_stage_latency_with_real_ckks() -> None:
    results = bench.run_benchmark(_corpus(), epsilons=(1.0, 1000.0), dense_k=3, lexical_k=2, top_k=1,
                                  full_scan_queries=2, llm_seconds=10.0)

    assert results["methods"]["plaintext_dense"]["recall_at_k"] == 1.0
    # CKKS ranking matches exact cosine on this corpus.
    assert results["methods"]["he_full_scan"]["recall_at_k"] == 1.0
    high = results["per_epsilon"][1]
    assert high["dp_bm25_he_rerank"]["recall_at_k"] >= 0.75
    for stage in ("ckks_encrypt_query", "ckks_score_candidates", "ckks_decrypt_scores", "retrieval_total_dp_bm25_he"):
        assert high["latency"][stage]["median_ms"] > 0
    assert 0 < high["he_share_of_answer"] < 1
    table = bench.markdown(results)
    assert "DP + BM25 + HE re-rank (HP-RAG)" in table and "HE overhead" in table
