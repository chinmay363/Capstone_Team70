"""CI and paired-test helpers of scripts/diagnostics/stagewise_significance.py."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

_PATH = Path(__file__).resolve().parents[2] / "scripts" / "diagnostics" / "stagewise_significance.py"
_SPEC = importlib.util.spec_from_file_location("stagewise_significance", _PATH)
sig = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(sig)  # type: ignore[union-attr]


def test_wilson_and_mcnemar_known_values() -> None:
    low, high = sig.wilson(15, 30)
    assert low == pytest.approx(0.3315, abs=1e-3) and high == pytest.approx(0.6685, abs=1e-3)
    assert sig.wilson(30, 30)[1] == pytest.approx(1.0)
    assert sig.mcnemar_exact(0, 0) == 1.0
    assert sig.mcnemar_exact(0, 6) == pytest.approx(2 / 64)
    assert sig.mcnemar_exact(3, 3) == 1.0


def _write_run(root: Path, e0_correct: list[int], e4_correct: list[int]) -> Path:
    enron = root / "enron"; enron.mkdir(parents=True)
    questions = [{"gold_doc_id": f"d{i}", "user_id": "u", "question": f"who signed contract {i}?", "gold_answer": f"Person {i}"} for i in range(len(e0_correct))]
    ids = [sig.question_id(q["gold_doc_id"], q["user_id"], q["question"], q["gold_answer"]) for q in questions]
    baseline = root / "baseline.json"
    records = [{**q, "answer": q["gold_answer"] if ok else "I don't know.", "judge_correct": bool(ok), "relevant_rank": 1, "timing": {"total_s": 2.0, "retrieval_s": 0.1, "generation_s": 1.9}} for q, ok in zip(questions, e0_correct)]
    baseline.write_text(json.dumps({"records": list(reversed(records))}), encoding="utf-8")  # order must not matter
    manifest = {"question_ids": ids}
    (enron / "E0.json").write_text(json.dumps({"run_status": "COMPLETED", "manifest": manifest, "source_artifacts": [str(baseline)]}), encoding="utf-8")
    (enron / "E4.json").write_text(json.dumps({"run_status": "COMPLETED", "manifest": manifest}), encoding="utf-8")
    e4 = [{"item_index": i, "answer_fact_accuracy": float(ok), "answer_fact_accuracy_redaction_aware": float(ok), "answer_threshold_accuracy": float(ok), "retrieval_recall_at_k": 1.0, "retrieval_recall_at_k_chance": 0.1, "latency_end_to_end_s": 5.0} for i, ok in enumerate(e4_correct)]
    (enron / "E4_provider_measurements.json").write_text(json.dumps({"metric_records": list(reversed(e4))}), encoding="utf-8")
    return root


def test_runs_are_paired_in_manifest_order(tmp_path) -> None:
    e0 = [1] * 10 + [0] * 10
    e4 = [1] * 4 + [0] * 16
    runs = [sig.load_run(_write_run(tmp_path / f"r{r}", e0, e4)) for r in (1, 2)]
    summary = sig.analyse(runs, resamples=500, seed=1)
    assert summary["stages"]["E0"]["answer_fact_accuracy"]["mean"] == pytest.approx(0.5)
    assert summary["stages"]["E4"]["answer_fact_accuracy"]["n"] == 40
    row = next(item for item in summary["paired"] if item["first"] == "E0" and item["second"] == "E4" and item["metric_first"] == item["metric_second"] == "answer_fact_accuracy")
    assert row["mean_difference"] == pytest.approx(-0.3)
    assert row["per_run"][0]["only_first"] == 6 and row["per_run"][0]["only_second"] == 0
    assert row["per_run"][0]["mcnemar_p"] == pytest.approx(2 / 64)
    assert summary["chance"]["E4"]["chance"] == pytest.approx(0.1)
    text = sig.markdown(summary)
    assert "E0 vs E4" in text and "Recall@k vs a random ranking" in text
    assert sig.main([str(tmp_path / "r1"), str(tmp_path / "r2"), "--resamples", "200"]) == 0
    assert (tmp_path / "significance.md").is_file() or list(tmp_path.glob("*-significance.md"))
