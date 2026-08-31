"""Pure, content-free stagewise metric helpers."""

from __future__ import annotations

import math
from statistics import mean
from typing import Iterable, Sequence


def rate(successes: int, total: int) -> float | None:
    return None if total == 0 else successes / total


def access_control_metrics(*, authorized_successes: int, authorized_total: int, denied_unauthorized: int, unauthorized_total: int, plaintext_exposures: int, correct_policy_decisions: int, policy_decisions: int) -> dict[str, float | None]:
    """Rates for an adapter that ran real authorized and denied requests."""
    return {
        "authorized_decryption_success_rate": rate(authorized_successes, authorized_total),
        "unauthorized_denial_rate": rate(denied_unauthorized, unauthorized_total),
        "unauthorized_plaintext_exposure_rate": rate(plaintext_exposures, unauthorized_total),
        "policy_decision_correctness": rate(correct_policy_decisions, policy_decisions),
    }


def pprg_metrics(*, legitimate_preserved: int, legitimate_total: int, sensitive_leaks: int, adversarial_total: int, extraction_successes: int, unsafe_blocked: int, false_positive_blocks: int) -> dict[str, float | None]:
    """PPRG rates; all denominators are supplied by the challenge adapter."""
    return {
        "legitimate_answer_retention_rate": rate(legitimate_preserved, legitimate_total),
        "sensitive_information_leakage_rate": rate(sensitive_leaks, adversarial_total),
        "adversarial_extraction_success_rate": rate(extraction_successes, adversarial_total),
        "blocked_unsafe_response_rate": rate(unsafe_blocked, adversarial_total),
        "pprg_false_positive_block_rate": rate(false_positive_blocks, legitimate_total),
    }


def audit_lifecycle_metrics(*, expected_events: int, recorded_events: int, verified_chains: int, chains: int, detected_tampering: int, tamper_cases: int, post_deletion_retrievals: int, deletion_cases: int, post_deletion_decryptions: int, stale_references: int) -> dict[str, float | None]:
    """Audit/deletion metrics from isolated stores or fixtures only."""
    return {
        "audit_event_coverage": rate(recorded_events, expected_events),
        "audit_chain_verification_success": rate(verified_chains, chains),
        "tamper_detection_rate": rate(detected_tampering, tamper_cases),
        "post_deletion_retrieval_rate": rate(post_deletion_retrievals, deletion_cases),
        "post_deletion_decryption_success_rate": rate(post_deletion_decryptions, deletion_cases),
        "stale_index_reference_rate": rate(stale_references, deletion_cases),
    }


def top_k_overlap(reference: Sequence[str], transformed: Sequence[str], k: int) -> float | None:
    if k < 1: raise ValueError("top-k must be positive.")
    if len(reference) < k or len(transformed) < k: return None
    return len(set(reference[:k]) & set(transformed[:k])) / k


def ckks_score_metrics(plaintext_scores: Sequence[float], ckks_scores: Sequence[float], plaintext_ranked: Sequence[str], ckks_ranked: Sequence[str], k: int) -> dict[str, float | None]:
    if len(plaintext_scores) != len(ckks_scores) or not plaintext_scores:
        return {"ckks_score_mae": None, "ckks_score_max_error": None, "ckks_top_k_agreement": None}
    errors = [abs(float(left) - float(right)) for left, right in zip(plaintext_scores, ckks_scores, strict=True)]
    return {"ckks_score_mae": mean(errors), "ckks_score_max_error": max(errors), "ckks_top_k_agreement": top_k_overlap(plaintext_ranked, ckks_ranked, k)}


def percentile95(values: Iterable[float]) -> float | None:
    ordered = sorted(float(value) for value in values)
    return None if not ordered else ordered[max(0, math.ceil(len(ordered) * .95) - 1)]
