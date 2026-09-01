"""Evaluation-only invariants for scientifically comparable stage artifacts.

This module deliberately contains no provider calls.  It binds a stage result
to a canonical logical corpus and validates observed execution evidence before
an immutable artifact can claim completion.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Sequence

from evaluation.stagewise.stages import Stage, definition_for


COMPARABILITY = frozenset({
    "DIRECTLY_COMPARABLE", "MODULE_SPECIFIC", "NOT_COMPARABLE",
    "NOT_APPLICABLE", "NOT_MEASURED",
})

_DIRECT_COMPARISON_FIELDS = (
    "dataset", "manifest_sha256", "question_ids", "source_corpus_version",
    "corpus_fingerprint", "chunking", "chunk_id_scheme", "embedding_provider",
    "embedding_model", "embedding_dimension", "top_k", "retrieval_backend",
)


def corpus_fingerprint(rows: Iterable[tuple[str, str, str, int, str]]) -> str:
    """Hash logical corpus identities and content hashes, never plaintext."""
    canonical = "\n".join(
        "\t".join((dataset, document_id, chunk_id, str(version), content_sha256))
        for dataset, document_id, chunk_id, version, content_sha256 in rows
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


@dataclass(frozen=True, slots=True)
class ExecutionEvidence:
    """Observed component use emitted by the isolated stagewise executor."""

    executed_components: Mapping[str, bool]
    timing_boundaries: Mapping[str, str]
    corpus_fingerprint: str
    chunk_ids_sha256: str

    def as_dict(self) -> dict[str, Any]:
        return {
            "executed_components": dict(self.executed_components),
            "timing_boundaries": dict(self.timing_boundaries),
            "corpus_fingerprint": self.corpus_fingerprint,
            "chunk_ids_sha256": self.chunk_ids_sha256,
        }


def validate_execution(stage: Stage, evidence: ExecutionEvidence) -> None:
    """Reject a COMPLETED result whose observed services disagree with its stage."""
    expected = definition_for(stage).components
    mismatched = [name for name, enabled in expected.items() if bool(evidence.executed_components.get(name, False)) != enabled]
    if mismatched:
        raise ValueError(
            "Stage execution evidence does not match declared components: "
            + ", ".join(sorted(mismatched))
        )
    if not evidence.corpus_fingerprint or not evidence.chunk_ids_sha256:
        raise ValueError("Completed stage execution requires corpus and chunk-ID fingerprints.")


def metric_comparability(stage: Stage, metric_name: str, *, parity_ok: bool, generation_active: bool) -> str:
    """Classify metrics without claiming comparability that the execution lacks."""
    if metric_name in {
        "abe_encryption_latency_seconds", "authorized_abe_decryption_latency_seconds",
        "dp_transformation_latency_seconds", "ckks_refinement_latency_seconds",
        "authorization_latency_seconds", "decryption_latency_seconds",
        "context_reconstruction_latency_seconds", "pprg_latency_seconds",
        "audit_latency_seconds", "deletion_latency_seconds",
    }:
        return "MODULE_SPECIFIC"
    if metric_name in {"answer_threshold_accuracy", "answer_token_f1", "answer_exact_match", "answer_accuracy", "normalized_exact_match", "token_f1", "numeric_answer_accuracy"}:
        return "DIRECTLY_COMPARABLE" if parity_ok and generation_active else "NOT_APPLICABLE"
    if metric_name in {"retrieval_recall_at_k", "retrieval_precision_at_k", "retrieval_mrr", "retrieval_ndcg_at_k", "recall_at_1", "recall_at_3", "recall_at_5", "recall_at_10", "mrr", "ndcg_at_10", "retrieval_search_latency_seconds"}:
        return "DIRECTLY_COMPARABLE" if parity_ok else "NOT_COMPARABLE"
    if metric_name in {"dp_epsilon", "dp_delta", "dp_privacy_budget_consumed", "dp_privacy_budget_remaining", "ckks_score_mae", "ckks_score_max_error", "ckks_top_k_agreement", "pprg_false_positive_block_rate", "audit_event_coverage", "tamper_detection_rate", "post_deletion_retrieval_rate"}:
        return "MODULE_SPECIFIC" if definition_for(stage).components else "NOT_APPLICABLE"
    return "NOT_MEASURED"


def fairness_rows(control: Mapping[str, Any], artifact: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Compare only settings that must match for direct stagewise metrics."""
    result: list[dict[str, Any]] = []
    control_config = control.get("rag_configuration", {})
    candidate_config = artifact.get("rag_configuration", {})
    control_manifest = control.get("manifest", {})
    candidate_manifest = artifact.get("manifest", {})
    for field in _DIRECT_COMPARISON_FIELDS:
        if field == "manifest_sha256":
            expected, observed = control_manifest.get(field), candidate_manifest.get(field)
        elif field == "question_ids":
            expected, observed = control_manifest.get(field), candidate_manifest.get(field)
        elif field == "dataset":
            expected, observed = control.get(field), artifact.get(field)
        else:
            expected, observed = control_config.get(field), candidate_config.get(field)
        matches = expected == observed
        result.append({
            "dataset": artifact.get("dataset"), "stage": artifact.get("stage"),
            "setting": field, "expected": expected, "observed": observed,
            "classification": "MATCH" if matches else "UNRESOLVED_MISMATCH",
            "notes": None if matches else "Directly comparable metrics are blocked until this control invariant matches.",
        })
    return result


def attach_metric_comparability(
    stage: Stage, metrics: Mapping[str, Mapping[str, Any]], *, parity_ok: bool,
    generation_active: bool,
) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for name, metric in metrics.items():
        copied = dict(metric)
        copied["comparability"] = metric_comparability(
            stage, name, parity_ok=parity_ok, generation_active=generation_active,
        )
        result[name] = copied
    return result
