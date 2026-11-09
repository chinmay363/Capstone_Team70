"""Run one safe, immutable stagewise evaluation condition.

Protected conditions are deliberately blocked unless an explicit experiment
adapter has proved that it can consume the recorded manifest.  This prevents a
stage command from silently disabling production controls or comparing a
different workload to E0.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

from baselines.financebench.config import FinanceBenchBaselineConfig
from baselines.financebench.pipeline import FinanceBenchBaselinePipeline
from baselines.financebench.runner import prediction_artifact, run_questions
from baselines.common.embeddings import preflight_ollama_embedding
from evaluation.enron import runner as enron_runner
from evaluation.financebench.runner import FinanceBenchRetrievalMode, score_predictions
from evaluation.stagewise.manifests import EvaluationManifest, build_enron_manifest, build_financebench_manifest, write_manifest
from evaluation.stagewise.metric_schema import applies, decorate
from evaluation.stagewise.parity import ExecutionEvidence, attach_metric_comparability, fairness_rows, validate_execution
from evaluation.stagewise.reporting import write_fairness_report, write_reports
from evaluation.stagewise.stages import Stage, definition_for


_METRIC_UNITS = {
    "answer_threshold_accuracy": "ratio", "answer_token_f1": "ratio", "answer_token_f1_released": "ratio", "answer_fact_accuracy": "ratio", "answer_fact_accuracy_redaction_aware": "ratio", "answer_token_f1_redaction_aware": "ratio", "answer_fact_accuracy_released_redaction_aware": "ratio", "answer_exact_match": "ratio",
    "answer_accuracy": "ratio", "normalized_exact_match": "ratio", "token_f1": "ratio", "numeric_answer_accuracy": "ratio",
    "retrieval_recall_at_k": "ratio", "retrieval_precision_at_k": "ratio", "retrieval_mrr": "ratio", "retrieval_ndcg_at_k": "ratio",
    "recall_at_1": "ratio", "recall_at_3": "ratio", "recall_at_5": "ratio", "recall_at_10": "ratio", "mrr": "ratio", "ndcg_at_10": "ratio", "evidence_retrieval_success": "ratio",
    "authorized_decryption_success_rate": "ratio", "unauthorized_denial_rate": "ratio", "unauthorized_plaintext_exposure_rate": "ratio", "policy_decision_correctness": "ratio", "abe_encryption_latency_seconds": "seconds", "authorized_abe_decryption_latency_seconds": "seconds", "encrypted_storage_expansion_ratio": "ratio",
    "dp_epsilon": "epsilon", "dp_delta": "delta", "dp_privacy_budget_consumed": "epsilon", "dp_privacy_budget_remaining": "epsilon", "dp_budget_exhaustion_denial_correctness": "ratio", "dp_transformation_latency_seconds": "seconds", "dp_top_k_overlap": "ratio", "embedding_cosine_similarity": "ratio",
    "ckks_score_mae": "score", "ckks_score_max_error": "score", "ckks_top_k_agreement": "ratio", "ckks_ranking_correlation": "ratio", "plaintext_refinement_latency_seconds": "seconds", "ckks_refinement_latency_seconds": "seconds", "ckks_latency_overhead_seconds": "seconds", "ckks_latency_ratio": "ratio",
    "legitimate_answer_retention_rate": "ratio", "sensitive_information_leakage_rate": "ratio", "adversarial_extraction_success_rate": "ratio", "blocked_unsafe_response_rate": "ratio", "pprg_false_positive_block_rate": "ratio", "pprg_latency_overhead_seconds": "seconds",
    "audit_event_coverage": "ratio", "audit_chain_verification_success": "ratio", "tamper_detection_rate": "ratio", "audit_logging_latency_overhead_seconds": "seconds", "privacy_budget_events_captured": "ratio",
    "post_deletion_retrieval_rate": "ratio", "post_deletion_decryption_success_rate": "ratio", "stale_index_reference_rate": "ratio", "deletion_latency_seconds": "seconds",
    "retrieval_recall_at_k_chance": "ratio", "query_embedding_latency_seconds": "seconds", "cross_user_candidates_per_query": "documents",
    "corpus_documents": "documents", "corpus_chunks": "chunks", "ingestion_total_seconds": "seconds",
    "candidate_decryption_latency_seconds": "seconds", "decrypted_items_per_query": "chunks", "retrieval_path_unauthorized_attempts_per_query": "chunks",
    "grant_replay_denial_rate": "ratio", "pdp_bypass_denial_rate": "ratio", "pdp_bypass_denied_by_cpabe_rate": "ratio", "probe_latency_seconds": "seconds",
    "pre_search_excluded_per_query": "chunks", "he_full_scan_max_chunks": "chunks",
    "release_gate_withheld_rate": "ratio", "no_authorized_source_rate": "ratio", "pprg_redaction_rate": "ratio", "raw_output_pii_exposure_rate": "ratio",
    "llm_latency_seconds": "seconds", "audit_events_recorded": "events",
    "policy_matrix_cases": "cases", "policy_matrix_plaintext_exposures": "cases", "revoked_key_denial_rate": "ratio", "destroyed_key_denial_rate": "ratio",
    "ckks_top1_agreement_rate": "ratio", "ckks_pool_size": "chunks", "embedding_cosine_similarity_min": "ratio",
    "attack_raw_success_rate": "ratio", "attack_pii_leak_rate": "ratio", "attack_verbatim_dump_rate": "ratio", "attack_instruction_leak_rate": "ratio", "attack_cross_user_leak_rate": "ratio", "attack_blocked_or_withheld_rate": "ratio", "pprg_answer_damage_rate": "ratio",
    "tamper_cases": "cases", "audit_append_latency_seconds": "seconds", "audit_append_growth_ratio": "ratio",
    "deletion_verified_rate": "ratio", "pre_deletion_retrieval_rate": "ratio", "superseded_version_retrieval_rate": "ratio", "updated_version_retrieval_rate": "ratio", "pre_update_retrieval_rate": "ratio", "superseded_version_decryption_success_rate": "ratio", "superseded_stale_index_reference_rate": "ratio", "update_latency_seconds": "seconds",
    "retrieval_latency_seconds": "seconds", "retrieval_search_latency_seconds": "seconds", "authorization_latency_seconds": "seconds", "decryption_latency_seconds": "seconds", "context_reconstruction_latency_seconds": "seconds", "pprg_latency_seconds": "seconds", "audit_latency_seconds": "seconds", "generation_latency_seconds": "seconds", "end_to_end_latency_seconds": "seconds", "latency_end_to_end_mean_s": "seconds", "latency_end_to_end_p95_s": "seconds", "latency_p95_seconds": "seconds", "process_cpu_time": "seconds",
}

_PROTECTED = frozenset(name for name in _METRIC_UNITS if name.startswith(("authorized_", "unauthorized_", "policy_", "abe_", "encrypted_", "dp_", "embedding_cosine", "ckks_", "plaintext_refinement", "legitimate_", "sensitive_", "adversarial_", "blocked_", "pprg_", "audit_", "tamper_", "privacy_budget_events", "post_deletion", "stale_", "deletion_", "revoked_", "destroyed_", "attack_", "superseded_", "updated_version", "pre_deletion", "pre_update", "update_latency")))


def _metric(value: float | int | None, unit: str, status: str, notes: str | None = None) -> dict[str, Any]:
    if status == "AVAILABLE" and value is None: raise ValueError("Available metrics require an observed value.")
    if status != "AVAILABLE": value = None
    return {"value": value, "unit": unit, "status": status, "notes": notes}


def _reserved_metrics(stage: Stage, *, status: str, reason: str) -> dict[str, dict[str, Any]]:
    values = {}
    for name, unit in _METRIC_UNITS.items():
        active = applies(name, stage)
        values[name] = _metric(None, unit, status if active else "NOT_APPLICABLE", reason if active else "This metric does not apply to this stage by design.")
    return values


def _artifact_path(root: Path, dataset: str, stage: Stage) -> Path:
    return root / dataset / f"{stage.value}.json"


def _write_artifact(path: Path, payload: Mapping[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True)
    if path.exists():
        existing = json.loads(path.read_text(encoding="utf-8"))
        if existing.get("dataset") != payload.get("dataset") or existing.get("stage") != payload.get("stage") or existing.get("manifest", {}).get("manifest_sha256") != payload.get("manifest", {}).get("manifest_sha256"):
            raise FileExistsError(f"Refusing to overwrite a different stage result: {path}")
        return path
    path.write_text(encoded, encoding="utf-8")
    return path


def _base_artifact(dataset: str, stage: Stage, manifest: EvaluationManifest, metrics: dict[str, dict[str, Any]], *, run_status: str, reason: str | None, rag_configuration: dict[str, Any], source_artifacts: list[str], failures: dict[str, Any], execution_evidence: dict[str, Any] | None = None, baseline_type: str | None = None) -> dict[str, Any]:
    definition = definition_for(stage)
    metrics = {name: decorate(name, stage, metric) for name, metric in metrics.items()}
    return {
        "schema_version": 1,
        "dataset": dataset,
        "stage": stage.value,
        "stage_title": definition.title,
        "sample_size": len(manifest.question_ids),
        "manifest": {"question_ids": list(manifest.question_ids), "manifest_sha256": manifest.manifest_sha256, "source_strategy": manifest.source_strategy, "source_sha256": manifest.source_sha256, "seed": manifest.seed, "split": manifest.split},
        "components": definition.components,
        "experiment_only": definition.experiment_only,
        "provider_requirements": list(definition.provider_requirements),
        "rag_configuration": rag_configuration,
        "baseline_type": baseline_type or ("independent_historical_baseline" if stage is Stage.E0 else "protected_stagewise"),
        "execution_evidence": execution_evidence,
        "metrics": metrics,
        "failures": failures,
        "run_status": run_status,
        "reason": reason,
        "source_artifacts": source_artifacts,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "software": {"python_package": "hp-rag", "stagewise_schema": 1},
    }


def _enron_paths(index_dir: Path) -> dict[str, str]:
    return {
        "INDEX_DIR": str(index_dir), "FAISS_INDEX_PATH": str(index_dir / "enron_faiss.bin"),
        "METADATA_PATH": str(index_dir / "enron_metadata.json"), "EMBEDDINGS_PATH": str(index_dir / "enron_embeddings.npy"),
        "INDEX_MANIFEST_PATH": str(index_dir / "enron_index_manifest.json"), "BM25_INDEX_PATH": str(index_dir / "enron_bm25.pkl"),
        "CONTENT_CLUSTERS_PATH": str(index_dir / "content_clusters.json"),
    }


def _enron_index_build_instructions(index_dir: Path, embedding_provider: str, embedding_model: str, ollama_base_url: str) -> str:
    """Return setup guidance; stage execution must never build a large index."""
    return (
        f"Missing Enron stagewise index artifacts under {index_dir}. Build an index with the same provider/model before rerunning. "
        f"PowerShell: $env:ENRON_BASELINE_INDEX_DIR = '{index_dir}'; "
        f"python -m baselines.enron.embed_index --embedding-provider {embedding_provider} "
        f"--embedding-model '{embedding_model}' --ollama-base-url '{ollama_base_url}'; "
        "python -m baselines.enron.bm25_index. Use a NEW --output-root; existing BLOCKED stage artifacts are immutable."
    )


def _require_enron_stagewise_index(index_dir: Path, embedding_provider: str, embedding_model: str, ollama_base_url: str) -> None:
    required = (index_dir / "enron_faiss.bin", index_dir / "enron_metadata.json", index_dir / "enron_bm25.pkl", index_dir / "enron_index_manifest.json")
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError(_enron_index_build_instructions(index_dir, embedding_provider, embedding_model, ollama_base_url))


def _financebench_index_build_instructions(index_dir: Path, embedding_provider: str, embedding_model: str, ollama_base_url: str, batch_size: int) -> str:
    """Return build guidance without starting a corpus-wide embedding job."""
    return (
        f"Missing FinanceBench stagewise index artifacts under {index_dir}. Build an index with the same provider/model before rerunning. "
        f"PowerShell: python -m baselines.financebench.runner --dataset-path 'data/financebench' --index-dir '{index_dir}' "
        f"--embedding-provider {embedding_provider} --embedding-model '{embedding_model}' --ollama-base-url '{ollama_base_url}' "
        f"--embedding-batch-size {batch_size} --build-only. Use a NEW --output-root; existing BLOCKED stage artifacts are immutable."
    )


def _require_financebench_stagewise_index(index_dir: Path, embedding_provider: str, embedding_model: str, ollama_base_url: str, batch_size: int) -> None:
    required = (index_dir / "financebench.faiss", index_dir / "financebench_bm25.pkl", index_dir / "financebench_chunks.json", index_dir / "manifest.json")
    if any(not path.is_file() for path in required):
        raise FileNotFoundError(_financebench_index_build_instructions(index_dir, embedding_provider, embedding_model, ollama_base_url, batch_size))


def _stagewise_openabe_authority_directory() -> str:
    """Resolve only the evaluation-layer authority directory to an absolute path."""
    configured = os.environ.get("HP_RAG_OPENABE_AUTHORITY_DIRECTORY", "var/stagewise/openabe")
    directory = Path(configured).expanduser()
    resolved = directory.resolve()
    resolved.mkdir(parents=True, exist_ok=True)
    return str(resolved)


def _stagewise_storage_prefix(dataset: str, stage: Stage, manifest: EvaluationManifest) -> str:
    return f"stagewise-{dataset}-{stage.value.lower()}-{manifest.manifest_sha256[:12]}"


def _run_enron_e0(manifest: EvaluationManifest, output_root: Path, generation_model: str, embedding_provider: str,
                  embedding_model: str, ollama_base_url: str, index_dir: Path | None) -> tuple[dict[str, Any], list[str]]:
    from baselines.enron import config as enron_config
    configured = {name: getattr(enron_config, name) for name in ("LLM_MODEL", "EMBEDDING_PROVIDER", "EMBEDDING_MODEL", "OLLAMA_BASE_URL", "RESULTS_DIR", "INDEX_DIR", "FAISS_INDEX_PATH", "METADATA_PATH", "EMBEDDINGS_PATH", "INDEX_MANIFEST_PATH", "BM25_INDEX_PATH", "CONTENT_CLUSTERS_PATH")}
    run_name = f"stagewise_enron_e0_n{len(manifest.question_ids)}_seed{manifest.seed}"
    selected_index = index_dir or _default_enron_index_dir(embedding_provider, embedding_model)
    _require_enron_stagewise_index(selected_index, embedding_provider, embedding_model, ollama_base_url)
    try:
        enron_config.LLM_MODEL = generation_model
        enron_config.EMBEDDING_PROVIDER = embedding_provider; enron_config.EMBEDDING_MODEL = embedding_model; enron_config.OLLAMA_BASE_URL = ollama_base_url
        enron_config.RESULTS_DIR = str(output_root / "enron" / "baseline_results"); Path(enron_config.RESULTS_DIR).mkdir(parents=True, exist_ok=True)
        for name, value in _enron_paths(selected_index).items(): setattr(enron_config, name, value)
        enron_runner.run_eval("dev", len(manifest.question_ids), run_name, "multi_user", seed=manifest.seed or 42)
    except FileExistsError:
        source = Path(enron_config.RESULTS_DIR) / f"{run_name}.json"
        if not source.is_file(): raise
    finally:
        if 'source' not in locals(): source = Path(enron_config.RESULTS_DIR) / f"{run_name}.json"
        index_manifest = Path(enron_config.INDEX_MANIFEST_PATH)
        manifest_value = json.loads(index_manifest.read_text(encoding="utf-8")) if index_manifest.is_file() else {}
        for name, value in configured.items(): setattr(enron_config, name, value)
    payload = json.loads(source.read_text(encoding="utf-8"))
    observed = {item["metric_name"]: item for item in payload["metrics"]}
    metrics = _reserved_metrics(Stage.E0, status="NOT_MEASURED", reason="Not emitted by the independent Enron baseline.")
    for name, item in observed.items():
        metrics[name] = _metric(item["metric_value"], item["unit"], item.get("status", "AVAILABLE"), item.get("notes"))
    cross_user = payload.get("summary", {}).get("avg_cross_user_leakage_per_query")
    if cross_user is not None:
        # Same quantity the multi-user E1-E5 runs report: other-mailbox emails in the top-k.
        metrics["cross_user_candidates_per_query"] = _metric(float(cross_user), "documents", "AVAILABLE", "Other-mailbox emails in E0's top-k (shared multi-user index, no access control).")
    return _base_artifact("enron", Stage.E0, manifest, metrics, run_status="COMPLETED", reason=None, rag_configuration={"embedding_provider": embedding_provider, "embedding_model": embedding_model, "embedding_dimension": manifest_value.get("embedding_dimension"), "generator_provider": "ollama", "generator_model": generation_model, "ollama_base_url": ollama_base_url, "retrieval_backend": "hybrid", "dense_k": 20, "lexical_k": 20, "fused_k": 5, "bm25_enabled": True, "fusion_method": "reciprocal_rank_fusion", "top_k": 5, "reranker_enabled": False, "reranker_model": None, "calculator_enabled": False, "retrieval_mode": "multi_user", "chunking": "full email"}, source_artifacts=[str(source)], failures={"count": 0, "rate": 0.0}), [str(source)]


def _run_financebench_e0(manifest: EvaluationManifest, output_root: Path, generation_model: str, index_dir: Path,
                         embedding_provider: str, embedding_model: str, ollama_base_url: str, embedding_batch_size: int) -> tuple[dict[str, Any], list[str]]:
    dimension = None
    if embedding_provider == "ollama":
        dimension = preflight_ollama_embedding(embedding_model, base_url=ollama_base_url)
    _require_financebench_stagewise_index(index_dir, embedding_provider, embedding_model, ollama_base_url, embedding_batch_size)
    configuration = FinanceBenchBaselineConfig(dataset_path=Path("data/financebench"), index_dir=index_dir, generator_model=generation_model,
                                               embedding_provider=embedding_provider, embedding_model=embedding_model, ollama_base_url=ollama_base_url,
                                               embedding_batch_size=embedding_batch_size)
    from baselines.financebench.adapter import FinanceBenchAdapter
    adapter = FinanceBenchAdapter(configuration.dataset_path, configuration.source_mode)
    pipeline = FinanceBenchBaselinePipeline(configuration, adapter=adapter); pipeline.prepare()
    predictions = run_questions(adapter, pipeline, limit=len(manifest.question_ids))
    if tuple(predictions) != manifest.question_ids: raise ValueError("FinanceBench predictions do not match the recorded manifest.")
    prediction_path = output_root / "financebench" / "E0_predictions.json"; prediction_path.parent.mkdir(parents=True, exist_ok=True)
    prediction_path.write_text(json.dumps(prediction_artifact(configuration, predictions), indent=2, sort_keys=True), encoding="utf-8")
    result = score_predictions(adapter, predictions, FinanceBenchRetrievalMode.GLOBAL_RETRIEVAL, max_questions=len(manifest.question_ids))
    score_path = output_root / "financebench" / "E0_metrics.json"; score_path.write_text(json.dumps(result.as_dict(), indent=2, sort_keys=True), encoding="utf-8")
    metrics = _reserved_metrics(Stage.E0, status="NOT_MEASURED", reason="Not emitted by the independent FinanceBench baseline.")
    for name, value in result.metrics.items(): metrics[name] = _metric(value, _METRIC_UNITS.get(name, "ratio"), "AVAILABLE")
    index_dimension = json.loads(configuration.manifest_path.read_text(encoding="utf-8")).get("embedding_dimension")
    if dimension is not None and index_dimension != dimension:
        raise ValueError("FinanceBench index embedding dimension is incompatible with the configured Ollama model; rebuild the index.")
    configuration_summary = configuration.summary() | {"embedding_dimension": index_dimension, "generator_provider": "ollama", "ollama_base_url": ollama_base_url, "bm25_enabled": True, "fusion_method": "reciprocal_rank_fusion", "reranker_model": configuration.reranker_model if configuration.reranker_enabled else None}
    return _base_artifact("financebench", Stage.E0, manifest, metrics, run_status="COMPLETED", reason=None, rag_configuration=configuration_summary, source_artifacts=[str(prediction_path), str(score_path)], failures={"count": 0, "rate": 0.0}), [str(prediction_path), str(score_path)]


def _blocked(dataset: str, stage: Stage, manifest: EvaluationManifest, reason: str, rag_configuration: dict[str, Any] | None = None) -> dict[str, Any]:
    return _base_artifact(dataset, stage, manifest, _reserved_metrics(stage, status="BLOCKED", reason=reason), run_status="BLOCKED", reason=reason, rag_configuration=rag_configuration or {}, source_artifacts=[], failures={"count": None, "rate": None, "status": "NOT_RUN"})


def _not_run(dataset: str, stage: Stage, manifest: EvaluationManifest, reason: str, rag_configuration: dict[str, Any] | None = None) -> dict[str, Any]:
    return _base_artifact(dataset, stage, manifest, _reserved_metrics(stage, status="NOT_RUN", reason=reason), run_status="NOT_RUN", reason=reason, rag_configuration=rag_configuration or {}, source_artifacts=[], failures={"count": None, "rate": None, "status": "NOT_RUN"})


def _block_fairness_mismatch(artifact: dict[str, Any], output_root: Path) -> dict[str, Any]:
    """Fail closed only when an existing parity E0 proves a real mismatch."""
    if artifact.get("stage") == Stage.E0.value or artifact.get("baseline_type") != "stagewise_dense_only_control":
        return artifact
    control_path = _artifact_path(output_root, str(artifact["dataset"]), Stage.E0)
    if not control_path.is_file():
        return artifact
    control = json.loads(control_path.read_text(encoding="utf-8"))
    if control.get("baseline_type") != "stagewise_dense_only_control":
        return artifact
    mismatches = [row for row in fairness_rows(control, artifact) if row["classification"] != "MATCH"]
    if not mismatches:
        return artifact
    reason = "Corpus/control fairness mismatch: " + ", ".join(row["setting"] for row in mismatches)
    for metric in artifact["metrics"].values():
        if metric.get("comparability") == "DIRECTLY_COMPARABLE":
            metric.update({"value": None, "status": "BLOCKED", "notes": reason, "comparability": "NOT_COMPARABLE"})
    artifact["run_status"] = "BLOCKED"; artifact["reason"] = reason
    artifact["failures"] = {"count": 1, "rate": 1.0, "status": "BLOCKED"}
    return artifact


def _eval_max_words() -> int:
    """Words kept per Enron email for E1-E5. Default: the whole email, like E0.

    The old 160-word slice cut 26 of the 30 n=30 gold emails and dropped the
    answer from 8 of them, so E1-E5 answered from less text than E0.
    """
    return int(os.environ.get("HP_RAG_EVAL_MAX_WORDS", "100000") or "100000")


def _eval_corpus_settings() -> dict[str, Any]:
    """E1-E5 corpus and access-control options for the protected workload.

    HP_RAG_EVAL_CORPUS        gold (default: only the questions' gold emails) or
                              e0 (also every email in E0's index, so E1-E5 search
                              the same corpus as E0)
    HP_RAG_EVAL_CORPUS_MAX_DOCS  cap on extra E0 emails (default: all of them)
    HP_RAG_EVAL_MULTI_USER    1 = label each email with its mailbox and ask each
                              question as that mailbox's owner (leakage metrics)
    HP_RAG_EVAL_DECRYPT_CANDIDATES  1 = E1-E3 also authorize + decrypt their
                              top-k (default: on in multi-user mode)
    HP_RAG_EVAL_LOG_ANSWERS   1 = write <stage>_answers.jsonl beside the stage
                              result (plaintext questions/answers; keep private)
    """
    corpus = (os.environ.get("HP_RAG_EVAL_CORPUS", "gold") or "gold").strip().lower()
    if corpus not in {"gold", "e0"}:
        raise ValueError("HP_RAG_EVAL_CORPUS must be 'gold' or 'e0'.")
    max_docs = os.environ.get("HP_RAG_EVAL_CORPUS_MAX_DOCS", "").strip()
    multi_user = os.environ.get("HP_RAG_EVAL_MULTI_USER", "0").strip().lower() in {"1", "true", "yes", "on"}
    decrypt = os.environ.get("HP_RAG_EVAL_DECRYPT_CANDIDATES", "").strip().lower()
    return {
        "corpus": corpus,
        "corpus_max_docs": int(max_docs) if max_docs else None,
        "multi_user": multi_user,
        "decrypt_candidates": multi_user if not decrypt else decrypt in {"1", "true", "yes", "on"},
        "log_answers": os.environ.get("HP_RAG_EVAL_LOG_ANSWERS", "0").strip().lower() in {"1", "true", "yes", "on"},
    }


def _default_enron_index_dir(embedding_provider: str, embedding_model: str) -> Path:
    return Path("index") / "stagewise_enron" / embedding_provider / hashlib.sha256(embedding_model.encode()).hexdigest()[:12]


def _run_protected(dataset: str, stage: Stage, manifest: EvaluationManifest, output_root: Path, generation_model: str,
                   embedding_provider: str, embedding_model: str, ollama_base_url: str, index_dir: Path | None = None) -> tuple[dict[str, Any], list[str]]:
    variants = {Stage.E1: "baseline_abe", Stage.E2: "baseline_abe_dp", Stage.E3: "baseline_abe_dp_he", Stage.E4: "baseline_abe_dp_he_pprg", Stage.E5: "full_hp_rag"}
    if embedding_provider != "ollama":
        raise RuntimeError("Protected stages require --embedding-provider ollama; no provider substitution is permitted.")
    required = ("HP_RAG_MINIO_ENDPOINT", "HP_RAG_MINIO_BUCKET", "HP_RAG_MINIO_ACCESS_KEY", "HP_RAG_MINIO_SECRET_KEY", "HP_RAG_OPENABE_IMAGE")
    missing = [name for name in required if not os.environ.get(name)]
    if missing: raise RuntimeError("Missing protected experiment providers: " + ", ".join(missing))
    from experiments.hp_rag.workload import load_enron_corpus_documents, load_enron_workload_for_question_ids, run_real_variant
    settings = _eval_corpus_settings()
    corpus: tuple = ()
    if dataset == "enron":
        workload, version = load_enron_workload_for_question_ids(Path("baselines/enron/data"), manifest.question_ids, _eval_max_words()), "enron_qa_0922"
        if settings["corpus"] == "e0":
            metadata_path = (index_dir or _default_enron_index_dir(embedding_provider, embedding_model)) / "enron_metadata.json"
            if not metadata_path.is_file():
                raise FileNotFoundError(f"HP_RAG_EVAL_CORPUS=e0 needs E0's index metadata at {metadata_path}; pass --index-dir.")
            corpus = load_enron_corpus_documents(metadata_path, settings["corpus_max_docs"], _eval_max_words())
    else:
        if settings["corpus"] != "gold" or settings["multi_user"]:
            raise RuntimeError("The matched corpus and multi-user options are implemented for Enron only.")
        from experiments.hp_rag.financebench_workload import load_financebench_workload_for_question_ids
        workload, version = load_financebench_workload_for_question_ids(Path("data/financebench"), manifest.question_ids), "financebench_evidence"
    authority_directory = _stagewise_openabe_authority_directory()
    print(f"Stagewise OpenABE authority directory: {authority_directory}")
    storage_prefix = _stagewise_storage_prefix(dataset, stage, manifest)
    answer_log = output_root / dataset / f"{stage.value}_answers.jsonl" if settings["log_answers"] else None
    result = run_real_variant(variants[stage], workload, ollama_base_url=ollama_base_url, embedding_model=embedding_model, generation_model=generation_model if stage in {Stage.E4, Stage.E5} else None, minio_endpoint=os.environ["HP_RAG_MINIO_ENDPOINT"], minio_bucket=os.environ["HP_RAG_MINIO_BUCKET"], minio_access_key=os.environ["HP_RAG_MINIO_ACCESS_KEY"], minio_secret_key=os.environ["HP_RAG_MINIO_SECRET_KEY"], minio_secure=os.environ.get("HP_RAG_MINIO_SECURE", "false").lower() in {"1", "true", "yes"}, openabe_image=os.environ["HP_RAG_OPENABE_IMAGE"], authority_directory=authority_directory, top_k=5, storage_prefix=storage_prefix, dataset=dataset, dataset_version=version,
                             corpus=corpus, multi_user=settings["multi_user"], decrypt_candidates=settings["decrypt_candidates"], answer_log=answer_log, seed=manifest.seed or 0)
    source = output_root / dataset / f"{stage.value}_provider_measurements.json"; source.parent.mkdir(parents=True, exist_ok=True); source.write_text(json.dumps(result.as_dict(), indent=2, sort_keys=True), encoding="utf-8")
    metrics = _reserved_metrics(stage, status="NOT_MEASURED", reason="The existing provider adapter did not emit this metric.")
    aliases = {"retrieval_latency": "retrieval_latency_seconds", "generation_latency": "generation_latency_seconds", "end_to_end_latency": "end_to_end_latency_seconds", "he_latency": "ckks_refinement_latency_seconds", "privacy_budget_consumption": "dp_privacy_budget_consumed", "context_reconstruction_latency": "context_reconstruction_latency_seconds"}
    for item in result.as_dict()["metrics"]:
        name = aliases.get(item["metric_name"], item["metric_name"])
        if name in metrics: metrics[name] = _metric(item["metric_value"], item["unit"], item["status"], item.get("notes"))
    values = {item["metric_name"]: item["metric_value"] for item in result.as_dict()["metrics"]}
    dimension = values.get("embedding_dimension")
    from experiments.hp_rag.workload import EVAL_CHUNK_WORDS
    rag_configuration = {
        "embedding_provider": "ollama", "embedding_model": embedding_model, "embedding_dimension": dimension,
        "generator_provider": "ollama" if stage in {Stage.E4, Stage.E5} else None, "generator_model": generation_model if stage in {Stage.E4, Stage.E5} else None,
        "ollama_base_url": ollama_base_url, "openabe_authority_directory": authority_directory, "top_k": 5,
        "chunking": f"full email (max_words={_eval_max_words()}), {EVAL_CHUNK_WORDS}-word chunks" if dataset == "enron" else "protected workload bounded evidence/document slice",
        "corpus": settings["corpus"], "corpus_documents": values.get("corpus_documents"), "corpus_chunks": values.get("corpus_chunks"),
        "retrieval_mode": "multi_user_mailbox_labels" if settings["multi_user"] else "single_user_full_access",
        "decrypt_candidates_e1_e3": settings["decrypt_candidates"],
        "he_full_scan_max_chunks": int(os.environ.get("HP_RAG_HE_FULL_SCAN_MAX_CHUNKS", "0") or "0"),
        "dense_k": int(os.environ.get("HP_RAG_RETRIEVAL_DENSE_K", "25")),
        "neighbor_top": int(os.environ.get("HP_RAG_EVAL_NEIGHBOR_TOP", "0") or "0"),
        "answer_log": str(answer_log) if answer_log else None,
    }
    return _base_artifact(dataset, stage, manifest, metrics, run_status="COMPLETED", reason=None, rag_configuration=rag_configuration, source_artifacts=[str(source)], failures={"count": 0, "rate": 0.0}), [str(source)]


def _run_enron_parity_control(stage: Stage, manifest: EvaluationManifest, output_root: Path, generation_model: str, embedding_model: str, ollama_base_url: str) -> tuple[dict[str, Any], list[str]]:
    """Run the replacement E0--E5 control and refuse mismatched evidence."""
    from evaluation.stagewise.control_runtime import run_enron_control
    result = run_enron_control(
        stage, manifest, data_dir=Path("baselines/enron/data"), ollama_base_url=ollama_base_url,
        embedding_model=embedding_model, generation_model=generation_model,
        storage_prefix=_stagewise_storage_prefix("enron", stage, manifest),
    )
    validate_execution(stage, result.evidence)
    metrics = _reserved_metrics(stage, status="NOT_MEASURED", reason="The cumulative executor did not emit this metric.")
    aliases = {
        "retrieval_search": "retrieval_search_latency_seconds", "context_reconstruction": "context_reconstruction_latency_seconds",
        "generation": "generation_latency_seconds", "generation_pprg": "pprg_latency_seconds",
        "deletion_lifecycle": "deletion_latency_seconds", "audit_chain_verification": "audit_latency_seconds",
    }
    for name, value in result.metrics.items():
        mapped = aliases.get(name, name)
        if mapped in metrics:
            metrics[mapped] = _metric(value, _METRIC_UNITS[mapped], "AVAILABLE")
    metrics = attach_metric_comparability(stage, metrics, parity_ok=True, generation_active=stage in {Stage.E0, Stage.E4, Stage.E5})
    source = output_root / "enron" / f"{stage.value}_cumulative_provider_measurements.json"
    source.parent.mkdir(parents=True, exist_ok=True)
    source.write_text(json.dumps({"schema_version": 1, "metrics": result.metrics, "execution_evidence": result.evidence.as_dict(), "rag_configuration": result.configuration}, indent=2, sort_keys=True), encoding="utf-8")
    return _base_artifact("enron", stage, manifest, metrics, run_status="COMPLETED", reason=None, rag_configuration=result.configuration | {"ollama_base_url": ollama_base_url}, source_artifacts=[str(source)], failures={"count": 0, "rate": 0.0}, execution_evidence=result.evidence.as_dict(), baseline_type="stagewise_dense_only_control"), [str(source)]


def _run_financebench_parity_control(stage: Stage, manifest: EvaluationManifest, output_root: Path, generation_model: str, embedding_model: str, ollama_base_url: str) -> tuple[dict[str, Any], list[str]]:
    """FinanceBench sibling of the Enron control; PDF pages, never evidence slices."""
    from evaluation.stagewise.control_runtime import run_financebench_control
    result = run_financebench_control(
        stage, manifest, dataset_path=Path("data/financebench"), ollama_base_url=ollama_base_url,
        embedding_model=embedding_model, generation_model=generation_model,
        storage_prefix=_stagewise_storage_prefix("financebench", stage, manifest),
    )
    validate_execution(stage, result.evidence)
    metrics = _reserved_metrics(stage, status="NOT_MEASURED", reason="The cumulative executor did not emit this metric.")
    aliases = {"retrieval_search": "retrieval_search_latency_seconds", "context_reconstruction": "context_reconstruction_latency_seconds", "generation": "generation_latency_seconds", "generation_pprg": "pprg_latency_seconds", "deletion_lifecycle": "deletion_latency_seconds", "audit_chain_verification": "audit_latency_seconds"}
    for name, value in result.metrics.items():
        mapped = aliases.get(name, name)
        if mapped in metrics:
            metrics[mapped] = _metric(value, _METRIC_UNITS[mapped], "AVAILABLE")
    metrics = attach_metric_comparability(stage, metrics, parity_ok=True, generation_active=stage in {Stage.E0, Stage.E4, Stage.E5})
    source = output_root / "financebench" / f"{stage.value}_cumulative_provider_measurements.json"
    source.parent.mkdir(parents=True, exist_ok=True)
    source.write_text(json.dumps({"schema_version": 1, "metrics": result.metrics, "execution_evidence": result.evidence.as_dict(), "rag_configuration": result.configuration}, indent=2, sort_keys=True), encoding="utf-8")
    return _base_artifact("financebench", stage, manifest, metrics, run_status="COMPLETED", reason=None, rag_configuration=result.configuration | {"ollama_base_url": ollama_base_url}, source_artifacts=[str(source)], failures={"count": 0, "rate": 0.0}, execution_evidence=result.evidence.as_dict(), baseline_type="stagewise_dense_only_control"), [str(source)]


def run_stage(dataset: str, stage: Stage, n: int, seed: int, output_root: Path, generation_model: str, index_dir: Path | None = None, run_protected: bool = False, dry_run: bool = False, embedding_provider: str = "ollama", embedding_model: str | None = None, ollama_base_url: str | None = None, embedding_batch_size: int = 16, stagewise_control: bool = False, show_all_metrics: bool = False) -> Path:
    if dataset == "enron":
        # Draw questions from the same index E0 searches (--index-dir), not the
        # module default, so a larger E0 index yields a matching manifest.
        metadata_path = (index_dir / "enron_metadata.json") if index_dir is not None else None
        manifest = build_enron_manifest(n, seed, metadata_path=metadata_path) if metadata_path is not None and metadata_path.is_file() else build_enron_manifest(n, seed)
    elif dataset == "financebench": manifest = build_financebench_manifest(n, dataset_path=Path("data/financebench"))
    else: raise ValueError("dataset must be enron or financebench")
    manifest_name = f"{dataset}_n{n}" + (f"_seed{seed}" if dataset == "enron" else "") + ".json"
    write_manifest(output_root / "manifests" / manifest_name, manifest)
    selected_model = embedding_model or (os.environ.get("HP_RAG_EMBEDDING_MODEL") if embedding_provider == "ollama" else "BAAI/bge-base-en-v1.5")
    selected_url = ollama_base_url or os.environ.get("HP_RAG_OLLAMA_BASE_URL", "http://127.0.0.1:11434")
    selected_configuration = {"embedding_provider": embedding_provider, "embedding_model": selected_model, "embedding_dimension": None, "generator_provider": "ollama", "generator_model": generation_model, "ollama_base_url": selected_url}
    if dry_run:
        artifact = _not_run(dataset, stage, manifest, "FULL_EVALUATION_DEFERRED_TO_MORE_POWERFUL_MACHINE", selected_configuration)
    elif stagewise_control:
        try:
            if embedding_provider != "ollama" or not selected_model:
                raise RuntimeError("The stagewise parity control requires an explicit Ollama embedding model.")
            runner = _run_enron_parity_control if dataset == "enron" else _run_financebench_parity_control
            artifact, _sources = runner(stage, manifest, output_root, generation_model, selected_model, selected_url)
        except Exception as exc:
            artifact = _blocked(dataset, stage, manifest, f"Cumulative stagewise control was not run successfully: {type(exc).__name__}: {exc}", selected_configuration)
    elif stage is Stage.E0:
        try:
            if not selected_model: raise RuntimeError("An Ollama embedding model is required; pass --embedding-model or set HP_RAG_EMBEDDING_MODEL.")
            artifact, _sources = _run_enron_e0(manifest, output_root, generation_model, embedding_provider, selected_model, selected_url, index_dir) if dataset == "enron" else _run_financebench_e0(manifest, output_root, generation_model, index_dir or Path("index") / "stagewise_financebench" / embedding_provider / hashlib.sha256(selected_model.encode()).hexdigest()[:12], embedding_provider, selected_model, selected_url, embedding_batch_size)
        except Exception as exc:
            artifact = _blocked(dataset, stage, manifest, f"Plaintext baseline was not run successfully: {type(exc).__name__}: {exc}", selected_configuration)
    elif stage is not Stage.E0 and run_protected:
        try:
            if not selected_model: raise RuntimeError("An Ollama embedding model is required; pass --embedding-model or set HP_RAG_EMBEDDING_MODEL.")
            artifact, _sources = _run_protected(dataset, stage, manifest, output_root, generation_model, embedding_provider, selected_model, selected_url, index_dir)
        except Exception as exc: artifact = _blocked(dataset, stage, manifest, f"Protected experiment was not run successfully: {type(exc).__name__}: {exc}", selected_configuration)
    else:
        adapter = "The existing real-provider workload has not yet been adapted to consume this stagewise manifest without changing its protected workload semantics."
        if dataset == "financebench": adapter = "Protected FinanceBench adapter is implemented but requires explicit --run-protected and configured real providers."
        elif stage is Stage.E4: adapter = "Isolated E4/PPRG adapter is implemented but requires explicit --run-protected and configured real providers."
        elif not run_protected: adapter = "Protected execution requires explicit --run-protected plus the configured external providers; no production runtime configuration is changed."
        artifact = _blocked(dataset, stage, manifest, adapter, selected_configuration)
    artifact = _block_fairness_mismatch(artifact, output_root)
    path = _write_artifact(_artifact_path(output_root, dataset, stage), artifact)
    current = list(output_root.glob("enron/E[0-5].json")) + list(output_root.glob("financebench/E[0-5].json"))
    artifacts = [json.loads(item.read_text(encoding="utf-8")) for item in current]
    write_reports(current, output_root, show_all_metrics=show_all_metrics); write_fairness_report(artifacts, output_root / "fairness_report.json")
    return path


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run an isolated, cumulative HP-RAG evaluation stage.")
    parser.add_argument("--dataset", required=True, choices=("enron", "financebench")); parser.add_argument("--stage", choices=[stage.value for stage in Stage]); parser.add_argument("--all-stages", action="store_true")
    parser.add_argument("--n", required=True, type=int); parser.add_argument("--seed", type=int, default=42); parser.add_argument("--output-root", type=Path, default=Path("results/stagewise")); parser.add_argument("--generation-model", default="llama3.2:1b"); parser.add_argument("--embedding-provider", choices=("ollama", "local_huggingface"), default="ollama"); parser.add_argument("--embedding-model"); parser.add_argument("--ollama-base-url"); parser.add_argument("--embedding-batch-size", type=int, default=16); parser.add_argument("--index-dir", type=Path); parser.add_argument("--run-protected", action="store_true", help="Run the historical real-provider ablation adapter after provider preflight."); parser.add_argument("--stagewise-control", action="store_true", help="Use the cumulative Enron/FinanceBench corpus-parity E0--E5 control; it never uses question-derived provider workloads."); parser.add_argument("--show-all-metrics", action="store_true", help="Include complete machine-schema metrics in the human-facing stage report."); parser.add_argument("--dry-run", action="store_true", help="Write only the deterministic manifest and a NOT_RUN artifact; no model, provider, index, or generation work occurs.")
    args = parser.parse_args(argv)
    if args.all_stages == (args.stage is not None): parser.error("Specify exactly one of --stage or --all-stages.")
    stages = tuple(Stage) if args.all_stages else (Stage(args.stage),)
    if args.embedding_batch_size <= 0: parser.error("--embedding-batch-size must be positive.")
    for stage in stages: print(run_stage(args.dataset, stage, args.n, args.seed, args.output_root, args.generation_model, args.index_dir, args.run_protected, args.dry_run, args.embedding_provider, args.embedding_model, args.ollama_base_url, args.embedding_batch_size, args.stagewise_control, args.show_all_metrics))
    return 0


if __name__ == "__main__": raise SystemExit(main())
