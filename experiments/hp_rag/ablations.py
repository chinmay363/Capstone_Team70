"""Experiment-only ablation catalog and non-content result recorder.

This module never composes a protected runtime and does not toggle production
services.  A study adapter must explicitly use the services named by a variant
and pass only aggregate/per-query *non-content* measurements to this module.
That keeps intentionally reduced security variants isolated from normal HP-RAG
composition while making their configuration and results reproducible.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import tempfile
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean
from typing import Any, Mapping, Sequence

from hp_rag.exceptions import ConfigurationError


_STATUSES = frozenset({"AVAILABLE", "NOT_APPLICABLE", "INSUFFICIENT_DATA", "NOT_MEASURED"})
_VARIANT_ID = re.compile(r"^[a-z0-9][a-z0-9_-]{0,79}$")
_SENSITIVE_FIELD_PARTS = frozenset({
    "chunk", "content", "context", "dek", "embedding", "key", "master",
    "plaintext", "prompt", "response", "secret",
})
_LAYER_REQUIRED_METRICS = {
    "he_latency": "ckks_candidate_refinement",
    "context_reconstruction_latency": "authorization_bound_context_reconstruction",
    "unauthorized_retrieval_success": "iam_pip_pdp_pep_authorization",
    "query_leakage": "query_minimization",
    "privacy_budget_consumption": "embedding_differential_privacy",
    "sensitive_output_leakage": "pprg_output_privacy",
    "deletion_verification_success": "deletion_and_version_lifecycle",
}
_RESEARCH_METRICS = {
    "retrieval_recall_at_k": "ratio",
    "retrieval_precision_at_k": "ratio",
    "retrieval_mrr": "ratio",
    "retrieval_ndcg_at_k": "ratio",
    "answer_exact_match": "ratio",
    "answer_token_f1": "ratio",
    "answer_relevance": "ratio",
    "answer_faithfulness": "ratio",
    "unauthorized_retrieval_success": "ratio",
    "pii_leakage": "ratio",
    "sensitive_output_leakage": "ratio",
    "query_leakage": "ratio",
    "privacy_budget_consumption": "epsilon",
    "deletion_verification_success": "ratio",
    "storage_bytes": "bytes",
    "ingestion_latency": "seconds",
    "embedding_latency": "seconds",
    "ann_latency": "seconds",
    "he_latency": "seconds",
    "context_reconstruction_latency": "seconds",
    "generation_latency": "seconds",
    "end_to_end_latency": "seconds",
}


@dataclass(frozen=True, slots=True)
class AblationConfiguration:
    """One immutable experimental condition, never a runtime configuration."""

    variant_id: str
    title: str
    execution_boundary: str
    experimental_only: bool
    enabled_layers: tuple[str, ...]
    disabled_layers: tuple[str, ...]
    required_components: tuple[str, ...]
    notes: str

    def __post_init__(self) -> None:
        if not _VARIANT_ID.fullmatch(self.variant_id):
            raise ConfigurationError("Ablation variant_id must be a lowercase safe identifier.")
        if set(self.enabled_layers) & set(self.disabled_layers):
            raise ConfigurationError("An ablation layer cannot be both enabled and disabled.")
        if not self.execution_boundary:
            raise ConfigurationError("An ablation configuration requires an execution boundary.")

    @property
    def fingerprint(self) -> str:
        return hashlib.sha256(self.canonical_json().encode("utf-8")).hexdigest()

    def as_dict(self) -> dict[str, Any]:
        return {
            "variant_id": self.variant_id,
            "title": self.title,
            "execution_boundary": self.execution_boundary,
            "experimental_only": self.experimental_only,
            "enabled_layers": list(self.enabled_layers),
            "disabled_layers": list(self.disabled_layers),
            "required_components": list(self.required_components),
            "notes": self.notes,
        }

    def canonical_json(self) -> str:
        return json.dumps(self.as_dict(), sort_keys=True, separators=(",", ":"))


class AblationCatalog:
    """The Phase 21 conditions and the layer comparisons they permit."""

    _LAYER_NAMES = (
        "abe_encrypted_storage",
        "embedding_differential_privacy",
        "ckks_candidate_refinement",
        "iam_pip_pdp_pep_authorization",
        "authorization_bound_context_reconstruction",
        "query_minimization",
        "pprg_output_privacy",
        "security_audit_monitoring",
        "deletion_and_version_lifecycle",
    )

    _CONFIGURATIONS = (
        AblationConfiguration(
            "baseline",
            "Baseline",
            "The independent enron_rag plaintext comparison implementation.",
            False,
            (),
            _LAYER_NAMES,
            ("enron_rag data/preprocessing", "BGE/FAISS/BM25 retrieval", "baseline Ollama generation"),
            "Non-private experimental control; it does not import or invoke HP-RAG services.",
        ),
        AblationConfiguration(
            "baseline_abe",
            "Baseline + ABE",
            "Experiment adapter only; never ProtectedRuntimeFactory.",
            True,
            ("abe_encrypted_storage",),
            tuple(layer for layer in _LAYER_NAMES if layer != "abe_encrypted_storage"),
            ("existing EncryptedChunkStorageService", "existing KeyManagementService", "OpenABE CP-ABE provider"),
            "Measures encrypted-at-rest/CP-ABE cost using existing storage/KMA providers. "
            "The provider-required capability remains mandatory; this is not a production authorization path.",
        ),
        AblationConfiguration(
            "baseline_abe_dp",
            "Baseline + ABE + DP",
            "Experiment adapter only; never ProtectedRuntimeFactory.",
            True,
            ("abe_encrypted_storage", "embedding_differential_privacy"),
            tuple(layer for layer in _LAYER_NAMES if layer not in {"abe_encrypted_storage", "embedding_differential_privacy"}),
            (
                "existing EncryptedChunkStorageService",
                "existing KeyManagementService",
                "OpenABE CP-ABE provider",
                "existing EmbeddingPrivacyService",
                "existing FaissProtectedVectorIndex",
            ),
            "Adds DP-protected embeddings before FAISS insertion; it deliberately omits CKKS, "
            "authorization-bound context reconstruction, and PPRG.",
        ),
        AblationConfiguration(
            "baseline_abe_dp_he",
            "Baseline + ABE + DP + HE",
            "Experiment adapter only; never ProtectedRuntimeFactory.",
            True,
            ("abe_encrypted_storage", "embedding_differential_privacy", "ckks_candidate_refinement"),
            tuple(layer for layer in _LAYER_NAMES if layer not in {
                "abe_encrypted_storage", "embedding_differential_privacy", "ckks_candidate_refinement",
            }),
            (
                "existing EncryptedChunkStorageService",
                "existing KeyManagementService",
                "OpenABE CP-ABE provider",
                "existing EmbeddingPrivacyService",
                "existing FaissProtectedVectorIndex",
                "existing TenSEALCKKSProvider",
            ),
            "Adds CKKS refinement only over ANN candidates. It is an experiment adapter, not an "
            "authorization/PPRG replacement for the protected runtime.",
        ),
        AblationConfiguration(
            "baseline_abe_dp_he_pprg",
            "Baseline + ABE + DP + HE + PPRG",
            "Experiment adapter only; audit services are not composed for this isolated PPRG boundary.",
            True,
            ("abe_encrypted_storage", "embedding_differential_privacy", "ckks_candidate_refinement", "iam_pip_pdp_pep_authorization", "authorization_bound_context_reconstruction", "query_minimization", "pprg_output_privacy"),
            tuple(layer for layer in _LAYER_NAMES if layer not in {"abe_encrypted_storage", "embedding_differential_privacy", "ckks_candidate_refinement", "iam_pip_pdp_pep_authorization", "authorization_bound_context_reconstruction", "query_minimization", "pprg_output_privacy"}),
            ("existing protected retrieval services", "TenSEALCKKSProvider", "GenerationService + ResponsePrivacyService"),
            "Isolates authorized generation and PPRG latency/behavior. It does not claim audit or lifecycle are disabled from production; they are absent only from this experiment composition.",
        ),
        AblationConfiguration(
            "full_hp_rag",
            "Full HP-RAG",
            "Normal ProtectedRuntimeFactory composition observed externally by an experiment adapter.",
            False,
            _LAYER_NAMES,
            (),
            (
                "ProtectedRuntimeFactory",
                "IAM/PIP/PDP/PEP and signed grants",
                "KMA + AES-GCM + OpenABE + MinIO",
                "Ollama embedding + OpenDP + protected FAISS",
                "TenSEALCKKSProvider",
                "ContextReconstructionService",
                "GenerationService + ResponsePrivacyService",
                "ObservabilityService",
                "DeletionService + ContinualLearningService",
            ),
            "Canonical protected condition. It is measured through normal protected composition; "
            "the experiment framework has no ability to disable its layers.",
        ),
    )

    _COMPARISONS = {
        "abe_cost": ("baseline", "baseline_abe"),
        "embedding_dp_cost": ("baseline_abe", "baseline_abe_dp"),
        "ckks_cost": ("baseline_abe_dp", "baseline_abe_dp_he"),
        "pprg_cost": ("baseline_abe_dp_he", "baseline_abe_dp_he_pprg"),
        "authorization_context_output_cost": ("baseline_abe_dp_he_pprg", "full_hp_rag"),
        "end_to_end_control_vs_protected": ("baseline", "full_hp_rag"),
    }

    @classmethod
    def configurations(cls) -> tuple[AblationConfiguration, ...]:
        return cls._CONFIGURATIONS

    @classmethod
    def get(cls, variant_id: str) -> AblationConfiguration:
        for configuration in cls._CONFIGURATIONS:
            if configuration.variant_id == variant_id:
                return configuration
        raise ConfigurationError(f"Unknown Phase 21 ablation variant '{variant_id}'.")

    @classmethod
    def comparisons(cls) -> Mapping[str, tuple[str, str]]:
        return dict(cls._COMPARISONS)

    @classmethod
    def research_metrics(cls) -> Mapping[str, str]:
        """Core metrics that every result must report or explicitly mark unavailable."""
        return dict(_RESEARCH_METRICS)

    @classmethod
    def manifest(cls) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "variants": [
                {**configuration.as_dict(), "configuration_fingerprint": configuration.fingerprint}
                for configuration in cls._CONFIGURATIONS
            ],
            "comparisons": cls.comparisons(),
        }


@dataclass(frozen=True, slots=True)
class AblationMetric:
    metric_name: str
    metric_value: float | int | None
    unit: str
    status: str = "AVAILABLE"
    notes: str | None = None

    def __post_init__(self) -> None:
        if self.status not in _STATUSES:
            raise ConfigurationError(f"Unsupported experiment metric status '{self.status}'.")
        if self.status == "AVAILABLE":
            if self.metric_value is None or not isinstance(self.metric_value, (int, float)) or not math.isfinite(self.metric_value):
                raise ConfigurationError("AVAILABLE experiment metrics require a finite numeric value.")
        elif self.metric_value is not None:
            raise ConfigurationError("Unavailable experiment metrics must not include a fabricated value.")

    def as_dict(self) -> dict[str, Any]:
        return {
            "metric_name": self.metric_name,
            "metric_value": self.metric_value,
            "unit": self.unit,
            "status": self.status,
            "notes": self.notes,
        }


@dataclass(frozen=True, slots=True)
class AblationResult:
    """An immutable result artifact containing no raw protected payloads."""

    experiment_id: str
    configuration: AblationConfiguration
    dataset: str
    dataset_version: str
    sample_size: int
    metrics: tuple[AblationMetric, ...]
    metric_records: tuple[Mapping[str, float | int | bool | None], ...] = ()
    source_artifact_sha256: str | None = None
    notes: str | None = None
    created_at_utc: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def __post_init__(self) -> None:
        if not _VARIANT_ID.fullmatch(self.experiment_id):
            raise ConfigurationError("experiment_id must be a lowercase safe identifier.")
        if not self.dataset or not self.dataset_version or self.sample_size < 0:
            raise ConfigurationError("Ablation results require dataset, version, and a nonnegative sample size.")
        names = [metric.metric_name for metric in self.metrics]
        if len(names) != len(set(names)):
            raise ConfigurationError("An ablation result cannot record a metric more than once.")
        for metric in self.metrics:
            required_layer = _LAYER_REQUIRED_METRICS.get(metric.metric_name)
            if required_layer and metric.status == "AVAILABLE" and required_layer not in self.configuration.enabled_layers:
                raise ConfigurationError(
                    f"{metric.metric_name} cannot be AVAILABLE when {required_layer} is disabled."
                )
        for record in self.metric_records:
            _validate_metric_record(record)

    def as_dict(self) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "experiment": {
                "experiment_id": self.experiment_id,
                "created_at_utc": self.created_at_utc,
                "dataset": self.dataset,
                "dataset_version": self.dataset_version,
                "sample_size": self.sample_size,
                "configuration": self.configuration.as_dict(),
                "configuration_fingerprint": self.configuration.fingerprint,
                "source_artifact_sha256": self.source_artifact_sha256,
                "notes": self.notes,
            },
            "metrics": [metric.as_dict() for metric in self.metrics],
            "metric_records": [dict(record) for record in self.metric_records],
        }


class AblationResultRepository:
    """Append-only JSON result repository; every run name is immutable."""

    def __init__(self, root: Path | str) -> None:
        self._root = Path(root)

    def write(self, result: AblationResult) -> Path:
        self._root.mkdir(parents=True, exist_ok=True)
        path = self._root / f"{result.experiment_id}-{result.configuration.fingerprint[:12]}.json"
        if path.exists():
            raise FileExistsError(f"Refusing to overwrite existing ablation result: {path}")
        payload = json.dumps(result.as_dict(), ensure_ascii=False, indent=2, sort_keys=True)
        descriptor, temporary_name = tempfile.mkstemp(prefix=".ablation-", suffix=".json", dir=self._root)
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
                handle.write(payload)
            Path(temporary_name).replace(path)
        except Exception:
            Path(temporary_name).unlink(missing_ok=True)
            raise
        return path


def _validate_metric_record(record: Mapping[str, float | int | bool | None]) -> None:
    if not record:
        raise ConfigurationError("A per-query experiment metric record cannot be empty.")
    for key, value in record.items():
        normalized = key.lower()
        if not _VARIANT_ID.fullmatch(key) or any(part in normalized for part in _SENSITIVE_FIELD_PARTS):
            raise ConfigurationError("Experiment metric records may contain only non-sensitive metric names.")
        if value is not None and (not isinstance(value, (int, float, bool)) or (isinstance(value, float) and not math.isfinite(value))):
            raise ConfigurationError("Experiment metric records may contain only finite numeric/boolean values.")


def _metric_lookup(metrics: Sequence[AblationMetric]) -> dict[str, AblationMetric]:
    return {metric.metric_name: metric for metric in metrics}


def build_recorded_result(
    variant_id: str,
    experiment_id: str,
    dataset: str,
    dataset_version: str,
    sample_size: int,
    metrics: Sequence[AblationMetric],
    metric_records: Sequence[Mapping[str, float | int | bool | None]] = (),
    *,
    source_artifact_sha256: str | None = None,
    notes: str | None = None,
) -> AblationResult:
    """Create a result from an externally executed, explicitly selected adapter.

    The caller owns provider setup and invokes the existing services required by
    the selected configuration. This helper owns only immutable experiment
    metadata, applicability checks, and safe result persistence.
    """
    configuration = AblationCatalog.get(variant_id)
    provided = _metric_lookup(metrics)
    if len(provided) != len(metrics):
        raise ConfigurationError("An adapter supplied a duplicate experiment metric.")
    completed = list(metrics)
    for name, unit in _RESEARCH_METRICS.items():
        if name not in provided:
            layer = _LAYER_REQUIRED_METRICS.get(name)
            if layer and layer not in configuration.enabled_layers:
                completed.append(_not_available(name, "NOT_APPLICABLE", f"{layer} is disabled by this condition."))
            else:
                completed.append(_not_available(name, "NOT_MEASURED", "The adapter did not measure this applicable metric."))
    return AblationResult(
        experiment_id,
        configuration,
        dataset,
        dataset_version,
        sample_size,
        tuple(completed),
        tuple(metric_records),
        source_artifact_sha256,
        notes,
    )


def _not_available(name: str, status: str, notes: str) -> AblationMetric:
    return AblationMetric(name, None, "not_applicable", status, notes)


def _exact_match(answer: str, gold: str) -> float:
    normalize = lambda value: " ".join(re.findall(r"\w+", value.lower()))
    return float(normalize(answer) == normalize(gold))


def _rank_values(rank: int | None, top_k: int) -> dict[str, float]:
    if rank is None or rank > top_k:
        return {"retrieval_recall_at_k": 0.0, "retrieval_precision_at_k": 0.0, "retrieval_mrr": 0.0, "retrieval_ndcg_at_k": 0.0}
    return {
        "retrieval_recall_at_k": 1.0,
        "retrieval_precision_at_k": 1.0 / top_k,
        "retrieval_mrr": 1.0 / rank,
        "retrieval_ndcg_at_k": 1.0 / math.log2(rank + 1),
    }


def build_baseline_historical_result(
    source_results: Path | str,
    content_id_map: Path | str,
    experiment_id: str,
    *,
    dataset: str = "enron",
    dataset_version: str = "enron_qa_0922",
    top_k: int = 5,
) -> AblationResult:
    """Convert a historical baseline result to a new, safe Phase 21 artifact.

    The source is read once and never changed. Answers/questions/retrieved IDs
    are used only to derive metrics; the new artifact stores numeric records
    and the source SHA-256, not source content.
    """
    source_path = Path(source_results)
    source_bytes = source_path.read_bytes()
    source = json.loads(source_bytes)
    clusters = json.loads(Path(content_id_map).read_text(encoding="utf-8"))
    records = source.get("records", [])
    if not records:
        raise ConfigurationError("Historical baseline result contains no records.")
    if source.get("summary", {}).get("n") not in (None, len(records)):
        raise ConfigurationError("Historical baseline summary sample size conflicts with records.")

    metric_records: list[dict[str, float | int]] = []
    for sequence, record in enumerate(records, start=1):
        gold = clusters.get(record["gold_doc_id"], record["gold_doc_id"])
        rank = next(
            (position for position, document_id in enumerate(record["retrieved_doc_ids"], start=1)
             if clusters.get(document_id, document_id) == gold),
            None,
        )
        ranking = _rank_values(rank, top_k)
        timing = record["timing"]
        metric_records.append({
            "sequence": sequence,
            "retrieval_recall_at_k": ranking["retrieval_recall_at_k"],
            "retrieval_precision_at_k": ranking["retrieval_precision_at_k"],
            "retrieval_mrr": ranking["retrieval_mrr"],
            "retrieval_ndcg_at_k": ranking["retrieval_ndcg_at_k"],
            "answer_exact_match": _exact_match(record["answer"], record["gold_answer"]),
            "answer_token_f1": float(record["answer_f1"]),
            "answer_threshold_accuracy": float(record["judge_correct"]),
            "latency_retrieval_s": float(timing["retrieval_s"]),
            "latency_generation_s": float(timing["generation_s"]),
            "latency_end_to_end_s": float(timing["total_s"]),
        })

    def average(name: str) -> float:
        return mean(float(record[name]) for record in metric_records)

    e2e = sorted(float(record["latency_end_to_end_s"]) for record in metric_records)
    p95_index = max(0, math.ceil(0.95 * len(e2e)) - 1)
    metrics = (
        AblationMetric("retrieval_recall_at_k", average("retrieval_recall_at_k"), "ratio"),
        AblationMetric("retrieval_precision_at_k", average("retrieval_precision_at_k"), "ratio"),
        AblationMetric("retrieval_mrr", average("retrieval_mrr"), "ratio"),
        AblationMetric("retrieval_ndcg_at_k", average("retrieval_ndcg_at_k"), "ratio"),
        AblationMetric("answer_exact_match", average("answer_exact_match"), "ratio"),
        AblationMetric("answer_token_f1", average("answer_token_f1"), "ratio"),
        AblationMetric("answer_threshold_accuracy", average("answer_threshold_accuracy"), "ratio"),
        _not_available("answer_relevance", "INSUFFICIENT_DATA", "No independent relevance annotations are present."),
        _not_available("answer_faithfulness", "INSUFFICIENT_DATA", "No independent grounding annotations are present."),
        _not_available("unauthorized_retrieval_success", "NOT_APPLICABLE", "The baseline has no authorization layer."),
        _not_available("pii_leakage", "NOT_APPLICABLE", "The baseline has no HP-RAG privacy layer."),
        _not_available("sensitive_output_leakage", "NOT_APPLICABLE", "The baseline has no PPRG output-privacy layer."),
        _not_available("query_leakage", "NOT_APPLICABLE", "The baseline has no query-minimization layer."),
        _not_available("privacy_budget_consumption", "NOT_APPLICABLE", "The baseline has no DP budget."),
        _not_available("deletion_verification_success", "NOT_APPLICABLE", "The baseline has no HP-RAG deletion lifecycle."),
        _not_available("ingestion_latency", "NOT_MEASURED", "Not recorded by the historical result."),
        _not_available("embedding_latency", "NOT_MEASURED", "Not recorded by the historical result."),
        _not_available("ann_latency", "NOT_MEASURED", "Not recorded separately by the historical result."),
        _not_available("he_latency", "NOT_APPLICABLE", "The baseline has no CKKS refinement."),
        _not_available("context_reconstruction_latency", "NOT_APPLICABLE", "The baseline has no authorization-bound context reconstruction."),
        AblationMetric("generation_latency", average("latency_generation_s"), "seconds"),
        AblationMetric("end_to_end_latency", average("latency_end_to_end_s"), "seconds"),
        AblationMetric("end_to_end_latency_p95", e2e[p95_index], "seconds"),
        _not_available("storage_bytes", "NOT_MEASURED", "Not recorded by the historical result."),
    )
    return AblationResult(
        experiment_id,
        AblationCatalog.get("baseline"),
        dataset,
        dataset_version,
        len(metric_records),
        metrics,
        tuple(metric_records),
        hashlib.sha256(source_bytes).hexdigest(),
        "Read-only Phase 21 derivation from a historical baseline result; not a new canonical baseline run.",
    )


def _write_catalog(path: Path) -> Path:
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite existing ablation catalog: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(AblationCatalog.manifest(), ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
    return path


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Phase 21 immutable HP-RAG ablation experiment tooling.")
    commands = parser.add_subparsers(dest="command", required=True)
    catalog = commands.add_parser("write-catalog", help="Write the immutable variant catalog once.")
    catalog.add_argument("--output", required=True, type=Path)
    imported = commands.add_parser("import-baseline", help="Derive a safe ablation result from a historical baseline JSON.")
    imported.add_argument("--source-results", required=True, type=Path)
    imported.add_argument("--content-id-map", required=True, type=Path)
    imported.add_argument("--output-dir", required=True, type=Path)
    imported.add_argument("--experiment-id", required=True)
    imported.add_argument("--dataset", default="enron")
    imported.add_argument("--dataset-version", default="enron_qa_0922")
    imported.add_argument("--top-k", type=int, default=5)
    recorded = commands.add_parser("record-measurements", help="Persist safe measurements produced by an explicit experiment adapter.")
    recorded.add_argument("--variant", required=True, choices=[item.variant_id for item in AblationCatalog.configurations()])
    recorded.add_argument("--measurements", required=True, type=Path,
                          help="JSON with metrics, optional metric_records, sample_size, and notes; no content or secrets.")
    recorded.add_argument("--output-dir", required=True, type=Path)
    recorded.add_argument("--experiment-id", required=True)
    recorded.add_argument("--dataset", default="enron")
    recorded.add_argument("--dataset-version", default="enron_qa_0922")
    args = parser.parse_args(argv)
    if args.command == "write-catalog":
        print(_write_catalog(args.output))
        return 0
    if args.command == "import-baseline":
        result = build_baseline_historical_result(
            args.source_results, args.content_id_map, args.experiment_id,
            dataset=args.dataset, dataset_version=args.dataset_version, top_k=args.top_k,
        )
    else:
        measurement = json.loads(args.measurements.read_text(encoding="utf-8"))
        try:
            metrics = tuple(AblationMetric(**item) for item in measurement["metrics"])
            sample_size = int(measurement["sample_size"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ConfigurationError("Measurement JSON requires numeric sample_size and a metrics list.") from exc
        result = build_recorded_result(
            args.variant, args.experiment_id, args.dataset, args.dataset_version, sample_size,
            metrics, tuple(measurement.get("metric_records", ())),
            source_artifact_sha256=measurement.get("source_artifact_sha256"),
            notes=measurement.get("notes"),
        )
    print(AblationResultRepository(args.output_dir).write(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
