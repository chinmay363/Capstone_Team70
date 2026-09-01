"""Normalize immutable stage artifacts into presentation-safe JSON and CSV."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Iterable

from evaluation.stagewise.stages import Stage
from evaluation.stagewise.parity import fairness_rows
from evaluation.stagewise.metric_schema import primary_metric_names


PRESENTATION_FIELDS = (
    "record_type", "dataset", "stage", "module", "metric_name", "metric_value", "sample_size", "manifest_sha256", "presentation_answer_score",
    "token_f1", "recall_at_k", "mrr", "ndcg", "mean_latency", "p95_latency",
    "unauthorized_denial_rate", "unauthorized_plaintext_exposure_rate", "dp_epsilon",
    "dp_privacy_budget_consumed", "top_k_overlap", "ckks_score_mae",
    "ckks_top_k_agreement", "pprg_sensitive_information_leakage_rate",
    "pprg_false_positive_block_rate", "audit_event_coverage", "tamper_detection_rate",
    "post_deletion_retrieval_rate", "run_status",
)


def _available(metric: dict[str, Any] | None) -> float | None:
    return None if not metric or metric.get("status") != "AVAILABLE" else metric.get("value")


def _row(artifact: dict[str, Any]) -> dict[str, Any]:
    metrics = artifact["metrics"]
    dataset = artifact["dataset"]
    def metric(*names: str) -> float | None:
        return next((value for name in names if (value := _available(metrics.get(name))) is not None), None)
    return {
        "record_type": "stage", "module": None, "metric_name": None, "metric_value": None,
        "dataset": dataset,
        "stage": artifact["stage"],
        "sample_size": artifact["sample_size"],
        "manifest_sha256": artifact["manifest"]["manifest_sha256"],
        "presentation_answer_score": metric("answer_threshold_accuracy" if dataset == "enron" else "answer_accuracy"),
        "token_f1": metric("answer_token_f1", "token_f1"),
        "recall_at_k": metric("retrieval_recall_at_k", "recall_at_5"),
        "mrr": metric("retrieval_mrr", "mrr"),
        "ndcg": metric("retrieval_ndcg_at_k", "ndcg_at_10"),
        "mean_latency": metric("end_to_end_latency_seconds", "latency_end_to_end_mean_s", "end_to_end_latency"),
        "p95_latency": metric("latency_p95_seconds", "latency_end_to_end_p95_s", "end_to_end_latency_p95"),
        "unauthorized_denial_rate": metric("unauthorized_denial_rate"),
        "unauthorized_plaintext_exposure_rate": metric("unauthorized_plaintext_exposure_rate"),
        "dp_epsilon": metric("dp_epsilon"),
        "dp_privacy_budget_consumed": metric("dp_privacy_budget_consumed"),
        "top_k_overlap": metric("dp_top_k_overlap"),
        "ckks_score_mae": metric("ckks_score_mae"),
        "ckks_top_k_agreement": metric("ckks_top_k_agreement"),
        "pprg_sensitive_information_leakage_rate": metric("sensitive_information_leakage_rate"),
        "pprg_false_positive_block_rate": metric("pprg_false_positive_block_rate"),
        "audit_event_coverage": metric("audit_event_coverage"),
        "tamper_detection_rate": metric("tamper_detection_rate"),
        "post_deletion_retrieval_rate": metric("post_deletion_retrieval_rate"),
        "run_status": artifact["run_status"],
    }


def _deltas(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_dataset: dict[str, list[dict[str, Any]]] = {}
    for row in rows: by_dataset.setdefault(str(row["dataset"]), []).append(row)
    result: list[dict[str, Any]] = []
    for dataset_rows in by_dataset.values():
        ordered = sorted(dataset_rows, key=lambda value: int(str(value["stage"])[1:]))
        baseline = ordered[0] if ordered and ordered[0]["stage"] == Stage.E0.value else None
        prior = None
        for row in ordered:
            values: dict[str, Any] = {"dataset": row["dataset"], "stage": row["stage"]}
            for field in ("presentation_answer_score", "token_f1", "recall_at_k", "mrr", "ndcg", "mean_latency"):
                value = row.get(field)
                values[f"delta_vs_previous_{field}"] = None if prior is None or value is None or prior.get(field) is None else value - prior[field]
                values[f"delta_vs_baseline_{field}"] = None if baseline is None or value is None or baseline.get(field) is None else value - baseline[field]
            result.append(values); prior = row
    return result


def _stage_summaries(artifacts: list[dict[str, Any]], output_root: Path, *, show_all_metrics: bool) -> None:
    """Write concise human-facing primary metrics without losing JSON schema."""
    summaries = []
    markdown: list[str] = ["# Stagewise primary metrics\n"]
    for artifact in artifacts:
        stage = Stage(artifact["stage"])
        metrics = artifact.get("metrics", {})
        names = tuple(metrics) if show_all_metrics else primary_metric_names(stage, metrics)
        rows = [{"metric": name, "value": metrics[name].get("value"), "status": metrics[name].get("status"), "comparability": metrics[name].get("comparability"), "metric_scope": metrics[name].get("metric_scope")} for name in names]
        counts: dict[str, int] = {}
        for metric in metrics.values():
            status = str(metric.get("status", "UNKNOWN")); counts[status] = counts.get(status, 0) + 1
        summaries.append({"dataset": artifact["dataset"], "stage": artifact["stage"], "run_status": artifact["run_status"], "primary_metrics": rows, "all_metric_status_counts": counts, "show_all_metrics": show_all_metrics})
        markdown.append(f"## {artifact['dataset']} {artifact['stage']}\n")
        markdown.append("| Metric | Value | Status | Comparability |\n|---|---:|---|---|\n")
        for row in rows:
            value = "" if row["value"] is None else str(row["value"])
            markdown.append(f"| {row['metric']} | {value} | {row['status']} | {row['comparability'] or ''} |\n")
        markdown.append("\nStatus counts: " + ", ".join(f"{name}={value}" for name, value in sorted(counts.items())) + "\n\n")
    (output_root / "stage_primary_metrics.json").write_text(json.dumps({"schema_version": 1, "show_all_metrics": show_all_metrics, "stages": summaries}, indent=2, sort_keys=True), encoding="utf-8")
    (output_root / "stage_primary_metrics.md").write_text("".join(markdown), encoding="utf-8")


def write_reports(artifact_paths: Iterable[Path], output_root: Path, *, show_all_metrics: bool = False) -> tuple[Path, Path, Path, Path]:
    artifacts = [json.loads(path.read_text(encoding="utf-8")) for path in artifact_paths]
    rows = [_row(item) for item in artifacts]
    output_root.mkdir(parents=True, exist_ok=True)
    module_paths = sorted((output_root / "modules").glob("*.json")) if (output_root / "modules").is_dir() else []
    modules = [json.loads(path.read_text(encoding="utf-8")) for path in module_paths]
    combined = {"schema_version": 1, "rows": rows, "stage_deltas": _deltas(rows), "module_benchmarks": modules, "not_applicable_representation": "null in JSON and blank in CSV"}
    json_path, csv_path = output_root / "module_comparison.json", output_root / "module_comparison.csv"
    json_path.write_text(json.dumps(combined, indent=2, sort_keys=True), encoding="utf-8")
    module_rows = [
        {"record_type": "module", "dataset": module.get("dataset"), "stage": None, "module": module.get("module"),
         "metric_name": name, "metric_value": value, "sample_size": module.get("sample_size"), "manifest_sha256": None,
         "presentation_answer_score": None, "token_f1": None, "recall_at_k": None, "mrr": None, "ndcg": None,
         "mean_latency": None, "p95_latency": None, "unauthorized_denial_rate": None,
         "unauthorized_plaintext_exposure_rate": None, "dp_epsilon": None, "dp_privacy_budget_consumed": None,
         "top_k_overlap": None, "ckks_score_mae": None, "ckks_top_k_agreement": None,
         "pprg_sensitive_information_leakage_rate": None, "pprg_false_positive_block_rate": None,
         "audit_event_coverage": None, "tamper_detection_rate": None, "post_deletion_retrieval_rate": None,
         "run_status": module.get("status")}
        for module in modules for name, value in module.get("metrics", {}).items()
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=PRESENTATION_FIELDS); writer.writeheader()
        for row in [*rows, *module_rows]: writer.writerow({field: "" if row.get(field) is None else row.get(field) for field in PRESENTATION_FIELDS})
    review_json, review_csv = output_root / "review_summary.json", output_root / "review_summary.csv"
    review_json.write_text(json.dumps({"schema_version": 1, "module_rows": rows, "stage_deltas": combined["stage_deltas"], "module_benchmarks": modules}, indent=2, sort_keys=True), encoding="utf-8")
    review_csv.write_text(csv_path.read_text(encoding="utf-8"), encoding="utf-8")
    _stage_summaries(artifacts, output_root, show_all_metrics=show_all_metrics)
    return json_path, csv_path, review_json, review_csv


def write_fairness_report(artifacts: Iterable[dict[str, Any]], output: Path) -> Path:
    rows: list[dict[str, Any]] = []
    by_dataset: dict[str, dict[str, Any]] = {}
    all_artifacts = list(artifacts)
    for artifact in all_artifacts:
        # Artifacts written before baseline_type existed are accepted only for
        # the minimal legacy schema used by unit fixtures. A recorded hybrid
        # baseline is expressly not the corpus-parity control.
        legacy_fixture = artifact.get("baseline_type") is None and "retrieval_backend" not in artifact.get("rag_configuration", {})
        if artifact.get("stage") == "E0" and (artifact.get("baseline_type") == "stagewise_dense_only_control" or legacy_fixture):
            by_dataset[str(artifact["dataset"])] = artifact
    for artifact in all_artifacts:
        baseline = by_dataset.get(str(artifact["dataset"]))
        if baseline is None:
            rows.append({"dataset": artifact["dataset"], "stage": artifact["stage"], "setting": "parity_control", "expected": None, "observed": artifact.get("baseline_type"), "classification": "NOT_APPLICABLE", "notes": "This artifact is historical/independent and is intentionally not compared with the corpus-parity control."})
            continue
        rows.extend(fairness_rows(baseline, artifact))
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps({"schema_version": 1, "rows": rows}, indent=2, sort_keys=True), encoding="utf-8")
    return output


def refresh_reports(output_root: Path) -> tuple[Path, Path, Path, Path]:
    """Refresh all aggregate artifacts after a stage or module result is written."""
    current = list(output_root.glob("enron/E*.json")) + list(output_root.glob("financebench/E*.json"))
    artifacts = [json.loads(item.read_text(encoding="utf-8")) for item in current]
    result = write_reports(current, output_root)
    write_fairness_report(artifacts, output_root / "fairness_report.json")
    return result
