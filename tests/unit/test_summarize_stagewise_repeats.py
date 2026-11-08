import importlib.util
import json
import sys
from pathlib import Path

_SPEC = importlib.util.spec_from_file_location("summarize_stagewise_repeats", Path(__file__).resolve().parents[2] / "scripts" / "diagnostics" / "summarize_stagewise_repeats.py")
summary = importlib.util.module_from_spec(_SPEC)
sys.modules["summarize_stagewise_repeats"] = summary
_SPEC.loader.exec_module(summary)  # type: ignore[union-attr]


def _write(folder: Path, stage: str, recall: float, status: str = "COMPLETED") -> None:
    (folder / "enron").mkdir(parents=True, exist_ok=True)
    (folder / "enron" / f"{stage}.json").write_text(json.dumps({"run_status": status, "metrics": {"retrieval_recall_at_k": {"value": recall}}}), encoding="utf-8")


def test_mean_and_spread_skip_blocked_runs(tmp_path: Path) -> None:
    for index, recall in enumerate((0.7, 0.9, 0.8), start=1):
        _write(tmp_path / f"run-r{index}", "E3", recall)
    _write(tmp_path / "run-r3", "E2", 0.5, status="BLOCKED")
    values = summary.collect([tmp_path / f"run-r{i}" for i in (1, 2, 3)])
    assert values["E3"]["retrieval_recall_at_k"] == [0.7, 0.9, 0.8]
    assert values["E2"]["retrieval_recall_at_k"] == []
    table = summary.markdown(values, 3)
    assert "| E3 | 0.800 ± 0.100" in table


def test_e0_latency_uses_the_baseline_metric_names(tmp_path: Path) -> None:
    (tmp_path / "r1" / "enron").mkdir(parents=True)
    (tmp_path / "r1" / "enron" / "E0.json").write_text(json.dumps({"run_status": "COMPLETED", "metrics": {
        "latency_end_to_end_mean_s": {"value": 4.6}, "latency_retrieval_mean_s": {"value": 2.25}}}), encoding="utf-8")
    values = summary.collect([tmp_path / "r1"])
    assert values["E0"]["end_to_end_latency_seconds"] == [4.6]
    assert values["E0"]["retrieval_latency_seconds"] == [2.25]
