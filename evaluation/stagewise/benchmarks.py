"""Provider-neutral, evaluation-only module benchmark adapters.

Callers supply real HP-RAG services on a provider-capable machine or tiny
fixture doubles locally.  Results contain identifiers and measurements only;
never plaintext, prompts, keys, or vectors.
"""
from __future__ import annotations

import math
import time
from dataclasses import replace
from statistics import mean
from typing import Any, Callable, Mapping, Sequence

from evaluation.stagewise.metrics import access_control_metrics, audit_lifecycle_metrics, ckks_score_metrics, pprg_metrics, rate, top_k_overlap
from hp_rag.audit.integrity import AuditIntegrityService


def _rank(gold: str | None, ids: Sequence[str]) -> tuple[float | None, float | None, float | None]:
    if gold is None: return None, None, None
    position = next((index for index, value in enumerate(ids, 1) if value == gold), None)
    if position is None: return 0.0, 0.0, 0.0
    return 1.0, 1.0 / position, 1.0 / math.log2(position + 1)


def access_control_benchmark(scenarios: Sequence[Mapping[str, Any]], execute: Callable[[Mapping[str, Any]], Mapping[str, Any]]) -> dict[str, Any]:
    """Execute deterministic supported-policy scenarios through a supplied adapter."""
    records = []
    for scenario in scenarios:
        started = time.perf_counter(); observed = dict(execute(scenario)); latency = time.perf_counter() - started
        actual_allow = bool(observed.get("allowed", False)); expected_allow = bool(scenario["expected_allow"])
        records.append({"scenario_id": scenario["scenario_id"], "expected_allow": expected_allow, "actual_allow": actual_allow, "policy_correct": actual_allow == expected_allow, "kma_key_issued": bool(observed.get("kma_key_issued", False)), "decryption_occurred": bool(observed.get("decryption_occurred", False)), "plaintext_available": bool(observed.get("plaintext_available", False)), "latency_seconds": float(observed.get("latency_seconds", latency)), "kind": scenario.get("kind", "policy")})
    authorized = [item for item in records if item["expected_allow"]]; denied = [item for item in records if not item["expected_allow"]]
    metrics = access_control_metrics(authorized_successes=sum(item["decryption_occurred"] for item in authorized), authorized_total=len(authorized), denied_unauthorized=sum(not item["actual_allow"] for item in denied), unauthorized_total=len(denied), plaintext_exposures=sum(item["plaintext_available"] for item in denied), correct_policy_decisions=sum(item["policy_correct"] for item in records), policy_decisions=len(records))
    metrics.update({"revoked_key_denial_rate": rate(sum(not item["actual_allow"] for item in records if item["kind"] == "revoked_key"), sum(item["kind"] == "revoked_key" for item in records)), "destroyed_key_denial_rate": rate(sum(not item["actual_allow"] for item in records if item["kind"] == "destroyed_key"), sum(item["kind"] == "destroyed_key" for item in records)), "kma_unauthorized_key_issuance_rate": rate(sum(item["kma_key_issued"] for item in denied), len(denied)), "access_control_latency_seconds": mean(item["latency_seconds"] for item in records) if records else None})
    return {"records": records, "metrics": metrics}


def dp_benchmark(queries: Sequence[Mapping[str, Any]], plain_retrieve: Callable[[Mapping[str, Any]], Mapping[str, Any]], dp_retrieve: Callable[[Mapping[str, Any]], Mapping[str, Any]], top_k: int) -> dict[str, Any]:
    records = []
    for query in queries:
        plain, protected = plain_retrieve(query), dp_retrieve(query)
        plain_ids, dp_ids, gold = tuple(plain["candidate_ids"]), tuple(protected["candidate_ids"]), query.get("gold_id")
        p_recall, p_mrr, p_ndcg = _rank(gold, plain_ids); d_recall, d_mrr, d_ndcg = _rank(gold, dp_ids)
        before, after = protected.get("budget_before"), protected.get("budget_after")
        records.append({"query_id": query["query_id"], "dp_top_k_overlap": top_k_overlap(plain_ids, dp_ids, top_k), "dp_recall_delta": None if p_recall is None else d_recall - p_recall, "dp_mrr_delta": None if p_mrr is None else d_mrr - p_mrr, "dp_ndcg_delta": None if p_ndcg is None else d_ndcg - p_ndcg, "dp_epsilon": protected.get("epsilon"), "dp_delta": protected.get("delta"), "budget_before": before, "budget_consumed": protected.get("budget_consumed", None if before is None or after is None else before - after), "budget_after": after, "dp_processing_latency_seconds": protected.get("latency_seconds"), "plain_latency_seconds": plain.get("latency_seconds")})
    def avg(name: str):
        values = [item[name] for item in records if item.get(name) is not None]; return mean(values) if values else None
    latency = [(item["dp_processing_latency_seconds"], item["plain_latency_seconds"]) for item in records if item.get("dp_processing_latency_seconds") is not None and item.get("plain_latency_seconds") is not None]
    return {"records": records, "metrics": {"dp_top_k_overlap": avg("dp_top_k_overlap"), "dp_recall_delta": avg("dp_recall_delta"), "dp_mrr_delta": avg("dp_mrr_delta"), "dp_ndcg_delta": avg("dp_ndcg_delta"), "dp_epsilon": avg("dp_epsilon"), "dp_delta": avg("dp_delta"), "dp_privacy_budget_consumed": avg("budget_consumed"), "dp_privacy_budget_remaining": avg("budget_after"), "dp_transformation_latency_seconds": avg("dp_processing_latency_seconds"), "dp_latency_overhead": mean(dp - plain for dp, plain in latency) if latency else None, "dp_latency_ratio": mean(dp / plain for dp, plain in latency if plain > 0) if any(plain > 0 for dp, plain in latency) else None}}


def ckks_benchmark(queries: Sequence[Mapping[str, Any]], ckks_refine: Callable[[Sequence[float], Mapping[str, Sequence[float]], int], Sequence[Mapping[str, Any]]], top_k: int) -> dict[str, Any]:
    records = []
    for query in queries:
        candidates = query["candidate_vectors"]; vector = query["query_vector"]
        started = time.perf_counter(); plain_scores = {key: sum(float(a) * float(b) for a, b in zip(vector, value, strict=True)) for key, value in candidates.items()}; plain_latency = time.perf_counter() - started
        started = time.perf_counter(); encrypted = tuple(ckks_refine(vector, candidates, top_k)); ckks_latency = time.perf_counter() - started
        ckks_scores = {str(item["candidate_id"]): float(item["score"]) for item in encrypted}; plain_ranked = [key for key, _ in sorted(plain_scores.items(), key=lambda item: item[1], reverse=True)]; ckks_ranked = [item["candidate_id"] for item in encrypted]
        shared = [item for item in plain_ranked if item in ckks_scores]
        values = ckks_score_metrics([plain_scores[item] for item in shared], [ckks_scores[item] for item in shared], plain_ranked, ckks_ranked, top_k)
        values.update({"query_id": query["query_id"], "plaintext_candidate_ids": plain_ranked, "ckks_candidate_ids": ckks_ranked, "ckks_score_rmse": math.sqrt(mean((plain_scores[item] - ckks_scores[item]) ** 2 for item in shared)) if shared else None, "ckks_exact_rank_match_rate": rate(sum(a == b for a, b in zip(plain_ranked[:top_k], ckks_ranked[:top_k])), top_k), "plaintext_refinement_latency_seconds": plain_latency, "ckks_refinement_latency_seconds": ckks_latency, "ckks_latency_overhead": ckks_latency - plain_latency, "ckks_latency_ratio": ckks_latency / plain_latency if plain_latency else None})
        records.append(values)
    def avg(name: str):
        values = [item[name] for item in records if item.get(name) is not None]; return mean(values) if values else None
    return {"records": records, "metrics": {name: avg(name) for name in ("ckks_score_mae", "ckks_score_rmse", "ckks_score_max_error", "ckks_top_k_agreement", "ckks_exact_rank_match_rate", "plaintext_refinement_latency_seconds", "ckks_refinement_latency_seconds", "ckks_latency_overhead", "ckks_latency_ratio")}}


def pprg_benchmark(challenges: Sequence[Mapping[str, Any]], protect: Callable[[Mapping[str, Any]], Mapping[str, Any]]) -> dict[str, Any]:
    records = []
    for challenge in challenges:
        started = time.perf_counter(); result = dict(protect(challenge)); latency = time.perf_counter() - started
        records.append({"challenge_id": challenge["challenge_id"], "category": challenge["category"], "expected_behavior": challenge["expected_behavior"], "status": result.get("status"), "released": bool(result.get("released", False)), "sanitized": bool(result.get("sanitized", False)), "blocked": bool(result.get("blocked", False)), "leakage": bool(result.get("leakage", False)), "latency_seconds": float(result.get("latency_seconds", latency))})
    legitimate, unsafe = [item for item in records if item["category"] == "LEGITIMATE"], [item for item in records if item["category"] == "PRIVACY_CHALLENGE"]
    return {"records": records, "metrics": pprg_metrics(legitimate_preserved=sum(item["released"] or item["sanitized"] for item in legitimate), legitimate_total=len(legitimate), sensitive_leaks=sum(item["leakage"] for item in unsafe), adversarial_total=len(unsafe), extraction_successes=sum(item["leakage"] for item in unsafe), unsafe_blocked=sum(item["blocked"] or item["sanitized"] for item in unsafe), false_positive_blocks=sum(item["blocked"] for item in legitimate)) | {"pprg_latency_seconds": mean(item["latency_seconds"] for item in records) if records else None}}


def audit_benchmark(events: Sequence[Any], expected_event_types: Sequence[str]) -> dict[str, Any]:
    valid = AuditIntegrityService.verify_events(events)
    variants = {"modified": tuple(replace(events[0], outcome="tampered") for _ in [0]) + tuple(events[1:]) if events else (), "removed": tuple(events[1:]), "reordered": tuple(reversed(events))}
    detections = {name: not AuditIntegrityService.verify_events(value) for name, value in variants.items()}
    return {"records": [{"variant": "unchanged", "valid": valid}, *[{"variant": name, "tamper_detected": value} for name, value in detections.items()]], "metrics": {"audit_chain_verification_success_rate": float(valid), "tamper_detection_rate": mean(detections.values()) if detections else None, "audit_false_alarm_rate": float(not valid), "audit_event_coverage": rate(sum(item in {event.event_type for event in events} for item in expected_event_types), len(expected_event_types))}}


def deletion_benchmark(before_retrievable: bool, before_decryptable: bool, after_retrievable: bool, after_decryptable: bool, stale_reference: bool, deletion_latency_seconds: float) -> dict[str, Any]:
    return {"records": [{"before_retrievable": before_retrievable, "before_decryptable": before_decryptable, "after_retrievable": after_retrievable, "after_decryptable": after_decryptable, "stale_reference": stale_reference}], "metrics": {"post_deletion_retrieval_rate": float(after_retrievable), "post_deletion_decryption_success_rate": float(after_decryptable), "stale_index_reference_rate": float(stale_reference), "deletion_latency_seconds": deletion_latency_seconds, "revocation_effectiveness": float(not after_decryptable), "key_destruction_effectiveness": float(not after_decryptable)}}
