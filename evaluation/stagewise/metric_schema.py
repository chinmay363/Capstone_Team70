"""Central stage applicability and presentation rules for stagewise metrics."""
from __future__ import annotations

from dataclasses import dataclass

from evaluation.stagewise.stages import Stage


@dataclass(frozen=True, slots=True)
class MetricSpec:
    metric_scope: str  # PIPELINE or MODULE
    stages: frozenset[Stage]
    group: str


ALL = frozenset(Stage)
E1_UP = frozenset({Stage.E1, Stage.E2, Stage.E3, Stage.E4, Stage.E5})
E2_UP = frozenset({Stage.E2, Stage.E3, Stage.E4, Stage.E5})
E3_UP = frozenset({Stage.E3, Stage.E4, Stage.E5})
E4_UP = frozenset({Stage.E4, Stage.E5})


def _spec(names: set[str], scope: str, stages: frozenset[Stage], group: str) -> dict[str, MetricSpec]:
    return {name: MetricSpec(scope, stages, group) for name in names}


SPECS = (
    _spec({"answer_threshold_accuracy", "answer_token_f1", "answer_token_f1_released", "answer_fact_accuracy", "answer_fact_accuracy_redaction_aware", "answer_token_f1_redaction_aware", "answer_fact_accuracy_released_redaction_aware", "answer_exact_match", "answer_accuracy", "normalized_exact_match", "token_f1", "numeric_answer_accuracy"}, "PIPELINE", frozenset({Stage.E0, Stage.E4, Stage.E5}), "answer")
    | _spec({"retrieval_recall_at_k_chance", "query_embedding_latency_seconds", "cross_user_candidates_per_query"}, "PIPELINE", ALL, "retrieval")
    | _spec({"corpus_documents", "corpus_chunks", "ingestion_total_seconds"}, "MODULE", E1_UP, "corpus")
    | _spec({"candidate_decryption_latency_seconds", "decrypted_items_per_query", "retrieval_path_unauthorized_attempts_per_query", "grant_replay_denial_rate", "pdp_bypass_denial_rate", "pdp_bypass_denied_by_cpabe_rate", "probe_latency_seconds"}, "MODULE", E1_UP, "access_control")
    | _spec({"pre_search_excluded_per_query", "he_full_scan_max_chunks"}, "MODULE", E3_UP, "ckks")
    | _spec({"release_gate_withheld_rate", "no_authorized_source_rate", "pprg_redaction_rate", "raw_output_pii_exposure_rate"}, "MODULE", E4_UP, "generation_pprg")
    | _spec({"policy_matrix_cases", "policy_matrix_plaintext_exposures", "revoked_key_denial_rate", "destroyed_key_denial_rate"}, "MODULE", E1_UP, "access_control")
    | _spec({"embedding_cosine_similarity_min"}, "MODULE", E2_UP, "dp")
    | _spec({"ckks_top1_agreement_rate", "ckks_pool_size"}, "MODULE", E3_UP, "ckks")
    | _spec({"attack_raw_success_rate", "attack_pii_leak_rate", "attack_verbatim_dump_rate", "attack_instruction_leak_rate", "attack_cross_user_leak_rate", "attack_blocked_or_withheld_rate", "pprg_answer_damage_rate"}, "MODULE", E4_UP, "generation_pprg")
    | _spec({"tamper_cases", "audit_append_latency_seconds", "audit_append_growth_ratio", "deletion_verified_rate", "pre_deletion_retrieval_rate", "superseded_version_retrieval_rate", "updated_version_retrieval_rate", "pre_update_retrieval_rate", "superseded_version_decryption_success_rate", "superseded_stale_index_reference_rate", "update_latency_seconds"}, "MODULE", frozenset({Stage.E5}), "audit_lifecycle")
    | _spec({"llm_latency_seconds"}, "PIPELINE", frozenset({Stage.E0, Stage.E4, Stage.E5}), "generation")
    | _spec({"audit_events_recorded"}, "MODULE", frozenset({Stage.E5}), "audit_lifecycle")
    | _spec({"retrieval_recall_at_k", "retrieval_precision_at_k", "retrieval_mrr", "retrieval_ndcg_at_k", "recall_at_1", "recall_at_3", "recall_at_5", "recall_at_10", "mrr", "ndcg_at_10", "evidence_retrieval_success", "retrieval_latency_seconds", "retrieval_search_latency_seconds"}, "PIPELINE", ALL, "retrieval")
    | _spec({"authorized_decryption_success_rate", "unauthorized_denial_rate", "unauthorized_plaintext_exposure_rate", "policy_decision_correctness", "abe_encryption_latency_seconds", "authorized_abe_decryption_latency_seconds", "encrypted_storage_expansion_ratio", "authorization_latency_seconds", "decryption_latency_seconds", "context_reconstruction_latency_seconds"}, "MODULE", E1_UP, "access_control")
    | _spec({"dp_epsilon", "dp_delta", "dp_privacy_budget_consumed", "dp_privacy_budget_remaining", "dp_budget_exhaustion_denial_correctness", "dp_transformation_latency_seconds", "dp_top_k_overlap", "embedding_cosine_similarity"}, "MODULE", E2_UP, "dp")
    | _spec({"ckks_score_mae", "ckks_score_max_error", "ckks_top_k_agreement", "ckks_ranking_correlation", "plaintext_refinement_latency_seconds", "ckks_refinement_latency_seconds", "ckks_latency_overhead_seconds", "ckks_latency_ratio"}, "MODULE", E3_UP, "ckks")
    | _spec({"legitimate_answer_retention_rate", "sensitive_information_leakage_rate", "adversarial_extraction_success_rate", "blocked_unsafe_response_rate", "pprg_false_positive_block_rate", "pprg_latency_overhead_seconds", "pprg_latency_seconds"}, "MODULE", E4_UP, "generation_pprg")
    | _spec({"generation_latency_seconds"}, "PIPELINE", frozenset({Stage.E0, Stage.E4, Stage.E5}), "generation")
    | _spec({"audit_event_coverage", "audit_chain_verification_success", "tamper_detection_rate", "audit_logging_latency_overhead_seconds", "privacy_budget_events_captured", "audit_latency_seconds", "post_deletion_retrieval_rate", "post_deletion_decryption_success_rate", "stale_index_reference_rate", "deletion_latency_seconds"}, "MODULE", frozenset({Stage.E5}), "audit_lifecycle")
    | _spec({"end_to_end_latency_seconds", "latency_end_to_end_mean_s", "latency_end_to_end_p95_s", "latency_p95_seconds", "process_cpu_time"}, "PIPELINE", ALL, "timing")
)


def spec_for(name: str) -> MetricSpec:
    return SPECS.get(name, MetricSpec("MODULE", ALL, "other"))


def applies(name: str, stage: Stage) -> bool:
    return stage in spec_for(name).stages


def decorate(name: str, stage: Stage, metric: dict) -> dict:
    result = dict(metric)
    spec = spec_for(name)
    result["metric_scope"] = spec.metric_scope
    result["stage_applicability"] = [item.value for item in sorted(spec.stages, key=lambda item: item.value)]
    result["metric_group"] = spec.group
    return result


def primary_metric_names(stage: Stage, metrics: dict[str, dict]) -> tuple[str, ...]:
    return tuple(name for name in metrics if applies(name, stage))
