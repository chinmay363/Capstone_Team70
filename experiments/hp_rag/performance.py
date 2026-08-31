"""Append-only, real-provider performance experiments for Phase 22.

This module is an experiment runner, never an HP-RAG runtime option.  It
reuses the Phase 21 workload adapter and records only numerical summaries,
configuration fingerprints, and non-secret runtime facts.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import sys
import tempfile
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean, median
from typing import Any, Mapping, Sequence
from uuid import uuid4

from hp_rag.exceptions import ConfigurationError
from experiments.hp_rag.workload import WorkloadTelemetry, load_enron_workload, run_real_variant


_PROTECTED_VARIANTS = frozenset({"baseline_abe", "baseline_abe_dp", "baseline_abe_dp_he", "full_hp_rag"})


@dataclass(frozen=True, slots=True)
class LatencySummary:
    """A descriptive summary of actual timing observations."""

    count: int
    mean_s: float
    median_s: float
    p95_s: float
    minimum_s: float
    maximum_s: float

    @classmethod
    def from_values(cls, values: Sequence[float]) -> "LatencySummary":
        if not values or any(not math.isfinite(value) or value < 0 for value in values):
            raise ConfigurationError("Performance timing observations must be non-empty finite values.")
        ordered = sorted(float(value) for value in values)
        return cls(
            len(ordered), mean(ordered), median(ordered),
            ordered[math.ceil(0.95 * len(ordered)) - 1], ordered[0], ordered[-1],
        )

    def as_dict(self) -> dict[str, float | int]:
        return {
            "count": self.count,
            "mean_s": self.mean_s,
            "median_s": self.median_s,
            "p95_s": self.p95_s,
            "minimum_s": self.minimum_s,
            "maximum_s": self.maximum_s,
        }


@dataclass(frozen=True, slots=True)
class PerformanceResult:
    """One append-only benchmark observation with no protected payload."""

    experiment_id: str
    variant_id: str
    sample_size: int
    seed: int
    configuration: Mapping[str, Any]
    latency_summaries: Mapping[str, LatencySummary]
    quantities: Mapping[str, float]
    quality_metrics: Mapping[str, float]
    notes: str
    created_at_utc: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def __post_init__(self) -> None:
        if not self.experiment_id.startswith("phase22_") or self.sample_size < 1:
            raise ConfigurationError("Performance results require a Phase 22 identifier and positive sample size.")
        if self.variant_id not in _PROTECTED_VARIANTS and self.variant_id != "baseline":
            raise ConfigurationError("Performance result has an unsupported variant.")
        if not self.latency_summaries:
            raise ConfigurationError("Performance results require at least one actual timing summary.")

    @property
    def configuration_fingerprint(self) -> str:
        canonical = json.dumps(self.configuration, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def as_dict(self) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "experiment": {
                "experiment_id": self.experiment_id,
                "variant_id": self.variant_id,
                "sample_size": self.sample_size,
                "seed": self.seed,
                "created_at_utc": self.created_at_utc,
                "configuration": dict(self.configuration),
                "configuration_fingerprint": self.configuration_fingerprint,
                "notes": self.notes,
            },
            "latency_summaries": {name: value.as_dict() for name, value in self.latency_summaries.items()},
            "quantities": dict(self.quantities),
            "quality_metrics": dict(self.quality_metrics),
        }


class PerformanceResultRepository:
    """Atomically persists a unique, immutable benchmark result."""

    def __init__(self, root: Path | str) -> None:
        self._root = Path(root)

    def write(self, result: PerformanceResult) -> Path:
        self._root.mkdir(parents=True, exist_ok=True)
        path = self._root / f"{result.experiment_id}-{result.configuration_fingerprint[:12]}.json"
        if path.exists():
            raise FileExistsError(f"Refusing to overwrite existing performance result: {path}")
        descriptor, temporary_name = tempfile.mkstemp(prefix=".performance-", suffix=".json", dir=self._root)
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
                json.dump(result.as_dict(), handle, indent=2, sort_keys=True)
                handle.write("\n")
            Path(temporary_name).replace(path)
        except Exception:
            Path(temporary_name).unlink(missing_ok=True)
            raise
        return path


def _runtime_facts() -> dict[str, str | int]:
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor() or "not_reported",
        "logical_cpu_count": os.cpu_count() or 0,
    }


def _performance_configuration(variant_id: str, sample_size: int, seed: int, *, embedding_model: str | None, generation_model: str | None) -> dict[str, Any]:
    return {
        "phase": 22,
        "variant_id": variant_id,
        "sample_size": sample_size,
        "seed": seed,
        "dataset": "enron",
        "dataset_version": "enron_qa_0922",
        "workload": {"max_source_words": 160, "chunk_size_words": 256, "top_k": 2},
        "providers": {
            "embedding_model": embedding_model or "not_applicable",
            "generation_model": generation_model or "not_applicable",
            "openabe": "real_command_provider",
            "storage": "real_minio",
            "dp": "opendp",
            "he": "tenseal_ckks",
        },
        "runtime": _runtime_facts(),
    }


def _quality_metrics(result: object) -> dict[str, float]:
    # ``AblationResult`` is deliberately duck-typed here so the performance
    # writer need not modify its Phase 21 artifact schema.
    metrics = getattr(result, "metrics")
    selected = {"retrieval_recall_at_k", "retrieval_precision_at_k", "retrieval_mrr", "retrieval_ndcg_at_k", "answer_exact_match", "answer_token_f1"}
    return {
        metric.metric_name: float(metric.metric_value)
        for metric in metrics
        if metric.metric_name in selected and metric.status == "AVAILABLE" and metric.metric_value is not None
    }


def run_protected_performance(
    variant_id: str,
    sample_size: int,
    seed: int,
    *,
    data_dir: Path,
    ollama_base_url: str,
    embedding_model: str,
    generation_model: str | None,
    minio_endpoint: str,
    minio_bucket: str,
    minio_access_key: str,
    minio_secret_key: str,
    minio_secure: bool,
    openabe_image: str,
    authority_directory: str,
) -> PerformanceResult:
    """Run one real protected condition and summarize its component timings."""
    if variant_id not in _PROTECTED_VARIANTS:
        raise ConfigurationError("Phase 22 protected performance requires a known protected variant.")
    telemetry = WorkloadTelemetry()
    try:
        result = run_real_variant(
            variant_id, load_enron_workload(data_dir, sample_size, seed),
            ollama_base_url=ollama_base_url, embedding_model=embedding_model,
            generation_model=generation_model, minio_endpoint=minio_endpoint,
            minio_bucket=minio_bucket, minio_access_key=minio_access_key,
            minio_secret_key=minio_secret_key, minio_secure=minio_secure,
            openabe_image=openabe_image, authority_directory=authority_directory,
            telemetry=telemetry, storage_prefix="phase22",
        )
    except Exception as exc:
        setattr(exc, "phase22_stage", telemetry.current_stage)
        raise
    summaries = {name: LatencySummary.from_values(values) for name, values in telemetry.timings.items()}
    end_to_end = telemetry.timings.get("end_to_end_query", [])
    quantities = dict(telemetry.quantities)
    if end_to_end:
        quantities["query_throughput_per_second"] = len(end_to_end) / sum(end_to_end)
    source_bytes = quantities.get("source_chunk_bytes", 0.0)
    encrypted_bytes = quantities.get("encrypted_storage_bytes", 0.0)
    if source_bytes:
        quantities["encrypted_storage_overhead_ratio"] = encrypted_bytes / source_bytes
    return PerformanceResult(
        f"phase22_{variant_id}_n{sample_size}_{uuid4().hex[:10]}", variant_id,
        sample_size, seed,
        _performance_configuration(variant_id, sample_size, seed, embedding_model=embedding_model, generation_model=generation_model if variant_id == "full_hp_rag" else None),
        summaries, quantities, _quality_metrics(result),
        "Real-provider Phase 22 measurement. Numeric summaries only; temporary encrypted records and KMA keys are cleaned by the shared workload runner.",
    )


def import_historical_baseline(source: Path | str) -> PerformanceResult:
    """Summarize an existing baseline result without modifying or rerunning it."""
    source_path = Path(source)
    raw = source_path.read_bytes()
    payload = json.loads(raw)
    records = payload.get("records", [])
    if not records:
        raise ConfigurationError("Historical baseline performance source has no records.")
    timings = {
        "baseline_retrieval": [float(record["timing"]["retrieval_s"]) for record in records],
        "baseline_generation": [float(record["timing"]["generation_s"]) for record in records],
        "baseline_end_to_end": [float(record["timing"]["total_s"]) for record in records],
    }
    summary = payload.get("summary", {})
    quality = {
        name: float(summary[name])
        for name in ("retrieval_recall_at_k", "accuracy") if isinstance(summary.get(name), (int, float))
    }
    configuration = {
        "phase": 22,
        "variant_id": "baseline",
        "dataset": "enron",
        "dataset_version": "enron_qa_0922",
        "source_artifact_sha256": hashlib.sha256(raw).hexdigest(),
        "source_run_name": summary.get("run_name", "not_recorded"),
        "source_model": "not_recorded_in_historical_artifact",
        "runtime": "historical artifact; runtime facts unavailable",
    }
    return PerformanceResult(
        f"phase22_baseline_n{len(records)}_{uuid4().hex[:10]}", "baseline", len(records), 0,
        configuration, {name: LatencySummary.from_values(values) for name, values in timings.items()},
        {"query_throughput_per_second": len(records) / sum(timings["baseline_end_to_end"])}, quality,
        "Read-only summary of the canonical historical baseline result; it was not rerun or altered.",
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Run append-only real-provider Phase 22 performance experiments.")
    parser.add_argument("--variant", required=True, choices=("baseline", *sorted(_PROTECTED_VARIANTS)))
    parser.add_argument("--sample-size", type=int, default=2)
    parser.add_argument("--seed", type=int, default=22)
    parser.add_argument("--data-dir", type=Path, default=Path("enron_rag/data"))
    parser.add_argument("--output-dir", type=Path, default=Path("var/experiments/phase22/results"))
    parser.add_argument("--authority-directory")
    parser.add_argument("--baseline-source", type=Path, default=Path("enron_rag/results/latency_clean.json"))
    args = parser.parse_args()
    try:
        if args.variant == "baseline":
            result = import_historical_baseline(args.baseline_source)
        else:
            required = ("HP_RAG_OLLAMA_BASE_URL", "HP_RAG_EMBEDDING_MODEL", "HP_RAG_MINIO_ENDPOINT", "HP_RAG_MINIO_BUCKET", "HP_RAG_MINIO_ACCESS_KEY", "HP_RAG_MINIO_SECRET_KEY", "HP_RAG_OPENABE_IMAGE")
            missing = [name for name in required if not os.environ.get(name)]
            if missing or not args.authority_directory:
                raise ConfigurationError("Protected performance requires provider configuration and --authority-directory.")
            result = run_protected_performance(
                args.variant, args.sample_size, args.seed, data_dir=args.data_dir,
                ollama_base_url=os.environ["HP_RAG_OLLAMA_BASE_URL"], embedding_model=os.environ["HP_RAG_EMBEDDING_MODEL"],
                generation_model=os.environ.get("HP_RAG_OLLAMA_MODEL"), minio_endpoint=os.environ["HP_RAG_MINIO_ENDPOINT"],
                minio_bucket=os.environ["HP_RAG_MINIO_BUCKET"], minio_access_key=os.environ["HP_RAG_MINIO_ACCESS_KEY"],
                minio_secret_key=os.environ["HP_RAG_MINIO_SECRET_KEY"], minio_secure=os.environ.get("HP_RAG_MINIO_SECURE", "false").lower() in {"1", "true", "yes"},
                openabe_image=os.environ["HP_RAG_OPENABE_IMAGE"], authority_directory=args.authority_directory,
            )
    except Exception as exc:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        failure = args.output_dir / f"phase22_{args.variant}_n{args.sample_size}_failure-{uuid4().hex[:12]}.json"
        failure.write_text(json.dumps({
            "schema_version": 1,
            "experiment": {"variant_id": args.variant, "sample_size": args.sample_size, "seed": args.seed},
            "failure_event": {"error_type": type(exc).__name__, "stage": getattr(exc, "phase22_stage", "setup_or_configuration")},
        }, sort_keys=True, indent=2) + "\n", encoding="utf-8")
        print(f"PHASE22_PROVIDER_FAILURE={type(exc).__name__}")
        raise
    print(PerformanceResultRepository(args.output_dir).write(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
