"""Fast stage-runner orchestration tests using only deterministic artifacts."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from evaluation.stagewise import runner
from evaluation.stagewise.default_live_adapter import DefaultLiveModuleAdapter
from evaluation.stagewise.live import LiveModuleRequest, run_live_module
from evaluation.stagewise.manifests import EvaluationManifest
from evaluation.stagewise.metrics import ckks_score_metrics, percentile95, top_k_overlap
from evaluation.stagewise.stages import Stage


def _manifest(dataset: str) -> EvaluationManifest:
    return EvaluationManifest(dataset, (f"{dataset}-question",), "fixture", "a" * 64, 42 if dataset == "enron" else None, "dev" if dataset == "enron" else None)


def _completed(dataset: str, stage: Stage, manifest: EvaluationManifest) -> dict:
    return runner._base_artifact(
        dataset, stage, manifest,
        runner._reserved_metrics(stage, status="NOT_MEASURED", reason="fixture"),
        run_status="COMPLETED", reason=None, rag_configuration={"embedding_model": "embed"},
        source_artifacts=["fixture.json"], failures={"count": 0, "rate": 0.0},
    )


def test_stage_runner_records_mocked_e0_and_protected_successes(tmp_path: Path, monkeypatch) -> None:
    enron_manifest = _manifest("enron")
    monkeypatch.setattr(runner, "build_enron_manifest", lambda *_args: enron_manifest)
    monkeypatch.setattr(runner, "_run_enron_e0", lambda manifest, *_args: (_completed("enron", Stage.E0, manifest), ["fixture-e0.json"]))

    e0 = runner.run_stage("enron", Stage.E0, 1, 42, tmp_path, "generator", embedding_model="embed")
    assert json.loads(e0.read_text(encoding="utf-8"))["run_status"] == "COMPLETED"

    monkeypatch.setattr(runner, "_run_protected", lambda dataset, stage, manifest, *_args: (_completed(dataset, stage, manifest), ["fixture-e1.json"]))
    protected = runner.run_stage("enron", Stage.E1, 1, 42, tmp_path, "generator", run_protected=True, embedding_model="embed")
    stored = json.loads(protected.read_text(encoding="utf-8"))
    assert stored["stage"] == "E1" and stored["run_status"] == "COMPLETED"
    assert (tmp_path / "module_comparison.json").is_file()
    assert (tmp_path / "fairness_report.json").is_file()


def test_stage_runner_captures_baseline_and_provider_failures_without_claiming_measurement(tmp_path: Path, monkeypatch) -> None:
    finance_manifest = _manifest("financebench")
    monkeypatch.setattr(runner, "build_financebench_manifest", lambda *_args, **_kwargs: finance_manifest)
    monkeypatch.setattr(runner, "_run_financebench_e0", lambda *_args: (_ for _ in ()).throw(RuntimeError("index absent")))

    baseline = runner.run_stage("financebench", Stage.E0, 1, 42, tmp_path, "generator", embedding_model="embed")
    baseline_payload = json.loads(baseline.read_text(encoding="utf-8"))
    assert baseline_payload["run_status"] == "BLOCKED"
    assert "index absent" in baseline_payload["reason"]

    monkeypatch.setattr(runner, "_run_protected", lambda *_args: (_ for _ in ()).throw(RuntimeError("provider absent")))
    protected = runner.run_stage("financebench", Stage.E2, 1, 42, tmp_path, "generator", run_protected=True, embedding_model="embed")
    protected_payload = json.loads(protected.read_text(encoding="utf-8"))
    assert protected_payload["run_status"] == "BLOCKED"
    assert "provider absent" in protected_payload["reason"]
    assert all(metric["value"] is None for metric in protected_payload["metrics"].values())


def test_stage_runner_dry_run_and_explicit_protected_opt_in_are_not_measurements(tmp_path: Path, monkeypatch) -> None:
    manifest = _manifest("enron")
    monkeypatch.setattr(runner, "build_enron_manifest", lambda *_args: manifest)

    dry = runner.run_stage("enron", Stage.E0, 1, 42, tmp_path, "generator", dry_run=True, embedding_model="embed")
    assert json.loads(dry.read_text(encoding="utf-8"))["run_status"] == "NOT_RUN"

    blocked = runner.run_stage("enron", Stage.E3, 1, 42, tmp_path, "generator", embedding_model="embed")
    payload = json.loads(blocked.read_text(encoding="utf-8"))
    assert payload["run_status"] == "BLOCKED"
    assert "explicit --run-protected" in payload["reason"]


def test_default_live_adapter_rejects_incomplete_provider_setup_before_workload_execution(monkeypatch) -> None:
    request = LiveModuleRequest("enron", "dp", _manifest("enron"), "local_huggingface", None, None, None)
    with pytest.raises(RuntimeError, match="explicit Ollama"):
        DefaultLiveModuleAdapter().run_live_module(request)

    request = LiveModuleRequest("enron", "dp", _manifest("enron"), "ollama", "embed", None, None)
    for name in ("HP_RAG_MINIO_ENDPOINT", "HP_RAG_MINIO_BUCKET", "HP_RAG_MINIO_ACCESS_KEY", "HP_RAG_MINIO_SECRET_KEY", "HP_RAG_OPENABE_IMAGE"):
        monkeypatch.delenv(name, raising=False)
    with pytest.raises(RuntimeError, match="Missing live provider configuration"):
        DefaultLiveModuleAdapter().run_live_module(request)


def test_live_boundary_and_metric_helpers_validate_empty_and_malformed_values() -> None:
    class BadAdapter:
        def run_live_module(self, _request):
            return {"records": "not-a-list", "metrics": []}

    with pytest.raises(ValueError):
        run_live_module(BadAdapter(), LiveModuleRequest("enron", "audit", _manifest("enron"), "ollama", "embed", None, None))
    assert percentile95(()) is None
    assert percentile95((1, 3, 2)) == 3.0
    with pytest.raises(ValueError):
        top_k_overlap(("a",), ("a",), 0)
    assert top_k_overlap(("a",), ("a",), 2) is None
    assert ckks_score_metrics((), (), (), (), 1)["ckks_score_mae"] is None
