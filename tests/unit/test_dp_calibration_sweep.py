"""The calibration sweep runs end to end on a small synthetic corpus."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np

from hp_rag.domain.models import DocumentChunk

_SPEC = importlib.util.spec_from_file_location("dp_calibration_sweep", Path(__file__).resolve().parents[2] / "scripts" / "diagnostics" / "dp_calibration_sweep.py")
sweep = importlib.util.module_from_spec(_SPEC)
sys.modules["dp_calibration_sweep"] = sweep
_SPEC.loader.exec_module(sweep)  # type: ignore[union-attr]


def _corpus() -> "sweep.Corpus":
    rng = np.random.default_rng(1)
    topics = ["court hearing november", "gas pipeline contract", "quarterly earnings report", "office party friday",
              "trading desk limits", "legal settlement draft", "power plant outage", "budget approval memo"]
    chunks = tuple(DocumentChunk("enron", f"doc-{i}", f"doc-{i}:c0", 0, f"{topic} details number {i}") for i, topic in enumerate(topics))
    vectors = rng.normal(size=(len(topics), 16))
    queries = tuple(f"what about the {topic}" for topic in topics)
    query_vectors = vectors + 0.05 * rng.normal(size=vectors.shape)
    gold = tuple(frozenset({chunk.chunk_id}) for chunk in chunks)
    return sweep.Corpus(tuple(chunk.chunk_id for chunk in chunks), chunks, vectors, queries, query_vectors, gold)


def test_sweep_reports_reference_rows_and_every_setting() -> None:
    results = sweep.run_sweep(_corpus(), epsilons=(1.0, 1000.0), dense_ks=(2, 4), lexical_k=2, top_k=1)

    assert results["reference"]["exact_full_scan_upper_bound"]["recall_at_k"] == 1.0
    assert len(results["sweep"]) == 2 * 2 * 2  # sensitivity modes x epsilons x dense_k
    high = [row for row in results["sweep"] if row["epsilon"] == 1000.0 and row["dense_k"] == 4]
    assert all(row["pipeline_faiss_dp_bm25_exact_rerank"]["recall_at_k"] >= 0.75 for row in high)
    assert "| sensitivity | epsilon |" in sweep.markdown(results)
