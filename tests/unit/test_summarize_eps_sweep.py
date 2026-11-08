import importlib.util
import json
import sys
from pathlib import Path

_SPEC = importlib.util.spec_from_file_location("summarize_eps_sweep", Path(__file__).resolve().parents[2] / "scripts" / "diagnostics" / "summarize_eps_sweep.py")
sweep = importlib.util.module_from_spec(_SPEC)
sys.modules["summarize_eps_sweep"] = sweep
_SPEC.loader.exec_module(sweep)  # type: ignore[union-attr]


def _write(folder: Path, released: float) -> None:
    (folder / "enron").mkdir(parents=True)
    (folder / "enron" / "E4.json").write_text(json.dumps({"run_status": "COMPLETED", "metrics": {
        "legitimate_answer_retention_rate": {"value": released}}}), encoding="utf-8")


def test_sweep_table_orders_epsilons_and_includes_the_baseline(tmp_path: Path) -> None:
    _write(tmp_path / "main-r1", 0.7)
    _write(tmp_path / "main-r2", 0.8)
    _write(tmp_path / "sw-eps3-r1", 0.95)
    _write(tmp_path / "sw-eps2-r1", 0.9)
    points = sweep.sweep_points(tmp_path / "main", tmp_path / "sw")
    assert list(points) == [1.0, 2.0, 3.0]
    table = sweep.markdown(points)
    assert "| 1 | 0.731 | 0.750 ± 0.071" in table
    assert "| 3 | 0.953 | 0.950" in table
