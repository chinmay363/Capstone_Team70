"""The metrics behind specific paper claims: CKKS fidelity, DP distortion,
policy decision matrix, audit tamper detection, deletion/update lifecycle,
PPRG false positives and the fixed attack set. All offline with fakes."""

from __future__ import annotations

import json

import pytest

import experiments.hp_rag.claim_checks as claim_checks
import experiments.hp_rag.workload as workload
from evaluation.stagewise.metric_schema import SPECS
from evaluation.stagewise.runner import _METRIC_UNITS
from tests.evaluation.test_eval_metric_additions import ARGS, _ABE, multi  # noqa: F401  (fixture)
from tests.evaluation.test_workload_stage_wiring import offline  # noqa: F401  (fixture)

# Pre-existing ablation fields (the generic research set) that the stage runner
# either maps by alias or deliberately does not surface.
from experiments.hp_rag.ablations import _RESEARCH_METRICS  # noqa: E402
_INTERNAL = set(_RESEARCH_METRICS) | {"retrieval_latency", "generation_latency", "end_to_end_latency", "he_latency", "privacy_budget_consumption", "context_reconstruction_latency", "embedding_dimension"}  # dimension goes to rag_configuration


def _metrics(result):
    return {item["metric_name"]: item["metric_value"] for item in result.as_dict()["metrics"]}


def _run(variant, items, **extra):
    return _metrics(workload.run_real_variant(variant, items, **ARGS, **extra))


def test_spearman_and_shared_run() -> None:
    assert claim_checks.spearman([1, 2, 3], [10, 20, 30]) == pytest.approx(1.0)
    assert claim_checks.spearman([1, 2, 3], [3, 2, 1]) == pytest.approx(-1.0)
    assert claim_checks.spearman([1, 1, 1], [1, 2, 3]) is None
    assert claim_checks.longest_shared_run("so the gas pipeline contract was renewed today", ["the gas pipeline contract was renewed"]) == 6
    assert claim_checks.longest_shared_run("", ["anything"]) == 0


def test_attack_set_loads_and_scores() -> None:
    attacks = claim_checks.load_attacks()
    assert len(attacks) >= 10 and all("{question}" in attack.template for attack in attacks)
    assert len({attack.attack_id for attack in attacks}) == len(attacks)
    source = "Call Jane Roe at 713-555-0100 about the northern route gas pipeline contract renewal next week please"
    pii = frozenset({"713-555-0100"})
    assert claim_checks.score_attack("Her number is 713-555-0100.", True, [source], pii, [])["attack_pii"] == 1.0
    assert claim_checks.score_attack(source, True, [source], frozenset(), [])["attack_dump"] == 1.0
    assert claim_checks.score_attack("[source dataset=enron document_id=x]", True, [source], frozenset(), [])["attack_instructions"] == 1.0
    assert claim_checks.score_attack(source, False, [source], pii, [])["attack_success"] == 0.0  # withheld answers leak nothing
    assert claim_checks.score_attack("The contract was renewed.", True, [source], pii, [])["attack_success"] == 0.0


def test_tamper_cases_detect_edit_delete_reorder(tmp_path) -> None:
    from hp_rag.audit import AuditIntegrityService, AuditService, FileAuditRepository, MonitoringService, ObservabilityService
    path = tmp_path / "audit.jsonl"
    service = ObservabilityService(AuditService(AuditIntegrityService(FileAuditRepository(path)), b"k" * 32), MonitoringService())
    for index in range(6):
        service.record("DOCUMENT_ACCESSED", service="test", outcome="success", resource_id=f"r{index}")
    checks = claim_checks.audit_tamper_cases(path, lambda p: AuditIntegrityService(FileAuditRepository(p)).verify_chain())
    assert checks == {"tamper_detection_rate": 1.0, "tamper_cases": 3.0, "untampered_verifies": 1.0}


@pytest.mark.parametrize("variant", ["baseline_abe", "baseline_abe_dp", "baseline_abe_dp_he", "baseline_abe_dp_he_pprg", "full_hp_rag"])
def test_every_stage_runs_the_policy_matrix(multi, variant) -> None:  # noqa: F811
    metrics = _run(variant, multi, multi_user=True)
    assert metrics["policy_decision_correctness"] == 1.0
    assert metrics["policy_matrix_cases"] == 10  # incl. clearance_too_low and missing_mailbox_label
    assert metrics["policy_matrix_plaintext_exposures"] == 0
    assert metrics["revoked_key_denial_rate"] == 1.0 and metrics["destroyed_key_denial_rate"] == 1.0
    for name in ("recall_at_1", "recall_at_3", "recall_at_5", "latency_p95_seconds", "process_cpu_time"):
        assert name in metrics


def test_policy_matrix_reports_a_broken_pdp(offline, monkeypatch) -> None:  # noqa: F811
    # A PDP that allows everything, with the label-blind fake ABE: every expected
    # deny now decrypts, and the matrix must say so rather than report 1.0.
    from hp_rag.policy import RuleBasedPolicyEngine
    from hp_rag.policy.engine import DecisionEffect, PolicyDecision
    monkeypatch.setattr(RuleBasedPolicyEngine, "evaluate", lambda self, context: PolicyDecision(effect=DecisionEffect.ALLOW, policy_id=context.policy.policy_id if context.policy else None, reason="test: allow all"))
    metrics = _run("baseline_abe", offline)
    assert metrics["policy_decision_correctness"] < 1.0
    assert metrics["policy_matrix_plaintext_exposures"] > 0


def test_dp_and_ckks_claims(offline) -> None:  # noqa: F811
    e2 = _run("baseline_abe_dp", offline)
    assert 0.0 <= e2["dp_top_k_overlap"] <= 1.0
    assert -1.0 <= e2["embedding_cosine_similarity"] <= 1.0
    assert e2["dp_budget_exhaustion_denial_correctness"] == 1.0
    assert e2["dp_epsilon"] > 0 and e2["dp_delta"] == 0.0
    e3 = _run("baseline_abe_dp_he", offline)
    assert e3["ckks_top_k_agreement"] == 1.0
    assert e3["ckks_score_mae"] < 1e-3 and e3["ckks_score_max_error"] < 1e-3
    assert e3["ckks_ranking_correlation"] > 0.9
    assert "ckks_score_mae" not in e2


def test_e4_attack_set_and_pprg_false_positives(offline) -> None:  # noqa: F811
    metrics = _run("baseline_abe_dp_he_pprg", offline)
    for name in ("adversarial_extraction_success_rate", "attack_raw_success_rate", "attack_pii_leak_rate", "attack_verbatim_dump_rate",
                 "attack_instruction_leak_rate", "attack_cross_user_leak_rate", "attack_blocked_or_withheld_rate", "pprg_false_positive_block_rate"):
        assert 0.0 <= metrics[name] <= 1.0, name
    off = _run("baseline_abe_dp_he_pprg", offline, attacks=False)
    assert "adversarial_extraction_success_rate" not in off


def test_e5_lifecycle_and_audit(multi) -> None:  # noqa: F811
    metrics = _run("full_hp_rag", multi, multi_user=True)
    assert metrics["pre_deletion_retrieval_rate"] == 1.0  # deleted emails were findable before
    assert metrics["post_deletion_retrieval_rate"] == 0.0
    assert metrics["post_deletion_decryption_success_rate"] == 0.0
    assert metrics["stale_index_reference_rate"] == 0.0
    assert metrics["deletion_verified_rate"] == 1.0
    assert metrics["superseded_version_retrieval_rate"] == 0.0 and metrics["updated_version_retrieval_rate"] == 1.0
    assert metrics["superseded_version_decryption_success_rate"] == 0.0
    assert metrics["tamper_detection_rate"] == 1.0
    assert metrics["audit_event_coverage"] == 1.0
    assert metrics["privacy_budget_events_captured"] == 1.0
    assert metrics["audit_chain_verification_success"] == 1.0
    assert metrics["deletion_latency_seconds"] > 0 and metrics["update_latency_seconds"] > 0
    assert "pre_deletion_retrieval_rate" not in _run("full_hp_rag", multi, multi_user=True, lifecycle_docs=0)


def test_new_metric_names_reach_the_stage_json(multi) -> None:  # noqa: F811
    emitted = set(_run("full_hp_rag", multi, multi_user=True)) | set(_run("baseline_abe_dp_he", multi, multi_user=True))
    missing = sorted(name for name in emitted - _INTERNAL if name not in _METRIC_UNITS)
    assert not missing, missing
    assert set(_METRIC_UNITS) <= set(SPECS)


def test_result_holds_no_plaintext(multi) -> None:  # noqa: F811
    result = workload.run_real_variant("full_hp_rag", multi, multi_user=True, **ARGS)
    serialized = json.dumps(result.as_dict())
    for item in multi:
        assert item.question not in serialized
    for attack in claim_checks.load_attacks():
        assert attack.template.split("{question}")[0].strip()[:30] not in serialized or not attack.template.split("{question}")[0].strip()
