"""Phase 22 performance artifact and runtime-isolation tests."""

from __future__ import annotations

import json

import pytest

from hp_rag.config.settings import Settings
from hp_rag.exceptions import ConfigurationError
from experiments.hp_rag.performance import (
    LatencySummary,
    PerformanceResult,
    PerformanceResultRepository,
    import_historical_baseline,
)


def _result() -> PerformanceResult:
    return PerformanceResult(
        "phase22_baseline_abc123", "baseline", 2, 22,
        {"phase": 22, "provider": "historical"},
        {"baseline_end_to_end": LatencySummary.from_values((0.1, 0.2))},
        {"query_throughput_per_second": 6.0}, {"retrieval_recall_at_k": 0.5},
        "Numeric-only test observation.",
    )


def test_latency_summary_reports_descriptive_statistics() -> None:
    summary = LatencySummary.from_values((0.1, 0.2, 0.3, 0.4))
    assert summary.count == 4
    assert summary.mean_s == pytest.approx(0.25)
    assert summary.median_s == pytest.approx(0.25)
    assert summary.p95_s == pytest.approx(0.4)


def test_performance_artifact_is_append_only_and_content_free(tmp_path) -> None:
    repository = PerformanceResultRepository(tmp_path)
    path = repository.write(_result())
    payload = path.read_text(encoding="utf-8")
    assert "secret" not in payload.lower()
    assert "prompt" not in payload.lower()
    with pytest.raises(FileExistsError):
        repository.write(_result())


def test_historical_baseline_is_read_only_and_preserves_actual_timings(tmp_path) -> None:
    source = tmp_path / "baseline.json"
    original = {
        "summary": {"run_name": "historical", "retrieval_recall_at_k": 0.5, "accuracy": 0.25},
        "records": [
            {"timing": {"retrieval_s": 0.1, "generation_s": 0.2, "total_s": 0.3}},
            {"timing": {"retrieval_s": 0.2, "generation_s": 0.4, "total_s": 0.6}},
        ],
    }
    source.write_text(json.dumps(original), encoding="utf-8")
    result = import_historical_baseline(source)
    assert result.sample_size == 2
    assert result.latency_summaries["baseline_end_to_end"].median_s == pytest.approx(0.45)
    assert json.loads(source.read_text(encoding="utf-8")) == original


def test_normal_runtime_rejects_performance_experiment_marker(tmp_path) -> None:
    with pytest.raises(ConfigurationError, match="experiment-only"):
        Settings.from_environment({"HP_RAG_PERFORMANCE_EXPERIMENT": "phase22"}, repository_root=tmp_path)
