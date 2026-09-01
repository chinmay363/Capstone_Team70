from __future__ import annotations

import json
import math
from pathlib import Path
from urllib import error

from evaluation.stagewise.manifests import build_financebench_manifest, load_manifest, write_manifest
from evaluation.stagewise.metrics import access_control_metrics, ckks_score_metrics, pprg_metrics, top_k_overlap
from evaluation.stagewise.reporting import write_reports
from evaluation.stagewise.reporting import write_fairness_report
from baselines.common.embeddings import OllamaEmbeddingPreflightError, create_embedding_provider, preflight_ollama_embedding
from baselines.enron.retriever import EnronRetriever
from baselines.enron import config as enron_config
from evaluation.stagewise.runner import _enron_index_build_instructions, _financebench_index_build_instructions, _not_run, _require_enron_stagewise_index, _require_financebench_stagewise_index, _stagewise_openabe_authority_directory, _stagewise_storage_prefix
from evaluation.stagewise.stages import Stage, definition_for


def test_stages_are_cumulative_and_do_not_describe_production_toggles():
    assert not definition_for(Stage.E0).components["dp"]
    assert definition_for(Stage.E1).components["abe"]
    assert definition_for(Stage.E2).components["dp"]
    assert definition_for(Stage.E3).components["ckks"]
    assert definition_for(Stage.E4).components["pprg"]
    assert definition_for(Stage.E5).components["audit"]
    assert definition_for(Stage.E5).components["deletion"]
    assert definition_for(Stage.E1).experiment_only


def test_financebench_manifest_is_a_stable_ordered_prefix(tmp_path: Path):
    data = tmp_path / "data"; data.mkdir(parents=True)
    records = [
        {"financebench_id": "q1", "question": "one", "answer": "a", "doc_name": "doc", "evidence": []},
        {"financebench_id": "q2", "question": "two", "answer": "b", "doc_name": "doc", "evidence": []},
        {"financebench_id": "q3", "question": "three", "answer": "c", "doc_name": "doc", "evidence": []},
    ]
    (data / "financebench_open_source.jsonl").write_text("\n".join(json.dumps(item) for item in records), encoding="utf-8")
    manifest = build_financebench_manifest(2, dataset_path=tmp_path)
    assert manifest.question_ids == ("q1", "q2")
    path = write_manifest(tmp_path / "manifest.json", manifest)
    assert load_manifest(path).manifest_sha256 == manifest.manifest_sha256


def test_privacy_utility_metric_helpers():
    assert top_k_overlap(("a", "b", "c"), ("a", "c", "d"), 3) == 2 / 3
    measured = ckks_score_metrics((.2, .5), (.21, .47), ("a", "b"), ("a", "b"), 2)
    assert math.isclose(measured["ckks_score_mae"] or 0, .02)
    assert math.isclose(measured["ckks_score_max_error"] or 0, .03)
    assert measured["ckks_top_k_agreement"] == 1.0
    assert access_control_metrics(authorized_successes=2, authorized_total=2, denied_unauthorized=3, unauthorized_total=3, plaintext_exposures=0, correct_policy_decisions=5, policy_decisions=5)["unauthorized_plaintext_exposure_rate"] == 0.0
    assert pprg_metrics(legitimate_preserved=2, legitimate_total=2, sensitive_leaks=0, adversarial_total=3, extraction_successes=0, unsafe_blocked=3, false_positive_blocks=0)["blocked_unsafe_response_rate"] == 1.0


def test_reporting_preserves_not_available_as_blank_csv(tmp_path: Path):
    artifact = {
        "dataset": "enron", "stage": "E0", "sample_size": 2, "run_status": "COMPLETED",
        "manifest": {"manifest_sha256": "a"},
        "rag_configuration": {"embedding_model": "x", "generator_model": "y", "retrieval_backend": "hybrid", "top_k": 5, "reranker_enabled": False, "calculator_enabled": False, "retrieval_mode": "multi_user", "chunking": "email"},
        "metrics": {
            "answer_threshold_accuracy": {"value": .5, "status": "AVAILABLE"},
            "answer_token_f1": {"value": .4, "status": "AVAILABLE"},
            "retrieval_recall_at_k": {"value": .7, "status": "AVAILABLE"},
            "retrieval_mrr": {"value": .6, "status": "AVAILABLE"},
            "retrieval_ndcg_at_k": {"value": .6, "status": "AVAILABLE"},
            "latency_end_to_end_mean_s": {"value": 1., "status": "AVAILABLE"},
            "latency_end_to_end_p95_s": {"value": 2., "status": "AVAILABLE"},
            "unauthorized_denial_rate": {"value": None, "status": "NOT_APPLICABLE"},
        },
    }
    source = tmp_path / "E0.json"; source.write_text(json.dumps(artifact), encoding="utf-8")
    _, csv_path, _, _ = write_reports((source,), tmp_path / "out")
    row = csv_path.read_text(encoding="utf-8").splitlines()[1]
    assert "NOT_APPLICABLE" not in row


def test_dry_run_artifact_is_not_a_fake_measurement(tmp_path: Path):
    data = tmp_path / "data"; data.mkdir(parents=True)
    (data / "financebench_open_source.jsonl").write_text(json.dumps({"financebench_id": "q1", "question": "one", "answer": "a", "doc_name": "doc", "evidence": []}), encoding="utf-8")
    artifact = _not_run("financebench", Stage.E0, build_financebench_manifest(1, dataset_path=tmp_path), "FULL_EVALUATION_DEFERRED_TO_MORE_POWERFUL_MACHINE")
    assert artifact["run_status"] == "NOT_RUN"
    assert artifact["metrics"]["answer_accuracy"]["value"] is None


def test_ollama_selection_does_not_construct_a_huggingface_provider():
    provider = create_embedding_provider("ollama", "test-embed", ollama_base_url="http://127.0.0.1:9")
    assert provider.provider_name == "ollama"
    assert provider.model_name == "test-embed"


def test_fairness_report_marks_embedding_mismatch(tmp_path: Path):
    manifest = {"manifest_sha256": "same", "question_ids": ["q1"]}
    base = {"dataset": "enron", "sample_size": 1, "manifest": manifest, "metrics": {}, "rag_configuration": {"embedding_provider": "ollama", "embedding_model": "one", "generator_model": "g", "top_k": 5}}
    write_fairness_report(({**base, "stage": "E0"}, {**base, "stage": "E1", "rag_configuration": {**base["rag_configuration"], "embedding_model": "two"}}), tmp_path / "fairness.json")
    rows = json.loads((tmp_path / "fairness.json").read_text(encoding="utf-8"))["rows"]
    assert next(row for row in rows if row["stage"] == "E1" and row["setting"] == "embedding_model")["classification"] == "UNRESOLVED_MISMATCH"


def test_enron_index_rejects_provider_model_or_dimension_mismatch(tmp_path: Path, monkeypatch):
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"embedding_provider": "ollama", "embedding_model": "other", "embedding_dimension": 3}), encoding="utf-8")
    monkeypatch.setattr(enron_config, "INDEX_MANIFEST_PATH", str(manifest))
    retriever = object.__new__(EnronRetriever)
    retriever.embedding_provider = create_embedding_provider("ollama", "selected")
    retriever.index = type("Index", (), {"d": 3})()
    try:
        retriever._require_compatible_index()
        assert False, "provider/model mismatch must fail"
    except ValueError as exc:
        assert "incompatible" in str(exc)
    manifest.write_text(json.dumps({"embedding_provider": "ollama", "embedding_model": "selected", "embedding_dimension": 2}), encoding="utf-8")
    try:
        retriever._require_compatible_index()
        assert False, "dimension mismatch must fail"
    except ValueError as exc:
        assert "dimension" in str(exc)


def test_enron_missing_stagewise_index_has_reproducible_provider_matched_setup(tmp_path: Path):
    model = "hf.co/CompendiumLabs/bge-base-en-v1.5-gguf:latest"
    try:
        _require_enron_stagewise_index(tmp_path / "index", "ollama", model, "http://127.0.0.1:11434")
        assert False, "missing stagewise artifacts must fail before baseline execution"
    except FileNotFoundError as exc:
        assert "--embedding-provider ollama" in str(exc)
        assert model in str(exc)
        assert "bm25_index" in str(exc)


def test_stagewise_openabe_authority_default_is_absolute_and_created(tmp_path: Path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("HP_RAG_OPENABE_AUTHORITY_DIRECTORY", raising=False)
    resolved = Path(_stagewise_openabe_authority_directory())
    assert resolved.is_absolute() and resolved.is_dir()


class _Response:
    def __init__(self, payload: object): self._payload = json.dumps(payload).encode("utf-8")
    def read(self): return self._payload
    def __enter__(self): return self
    def __exit__(self, *_args): return False


def test_financebench_ollama_preflight_captures_dimension(monkeypatch):
    import baselines.common.embeddings as embeddings
    responses = iter((_Response({"models": [{"name": "embed"}]}), _Response({"embeddings": [[1.0, 2.0, 3.0]]})))
    monkeypatch.setattr(embeddings.request, "urlopen", lambda *_args, **_kwargs: next(responses))
    assert preflight_ollama_embedding("embed", base_url="http://ollama") == 3


def test_financebench_ollama_preflight_rejects_unreachable_unavailable_and_invalid_responses(monkeypatch):
    import baselines.common.embeddings as embeddings
    monkeypatch.setattr(embeddings.request, "urlopen", lambda *_args, **_kwargs: (_ for _ in ()).throw(error.URLError("offline")))
    try:
        preflight_ollama_embedding("embed", base_url="http://ollama")
        assert False, "unreachable Ollama must fail closed"
    except OllamaEmbeddingPreflightError as exc:
        assert exc.reason == "OLLAMA_UNREACHABLE"
    monkeypatch.setattr(embeddings.request, "urlopen", lambda *_args, **_kwargs: _Response({"models": [{"name": "other"}]}))
    try:
        preflight_ollama_embedding("embed", base_url="http://ollama")
        assert False, "an unavailable model must fail closed"
    except OllamaEmbeddingPreflightError as exc:
        assert exc.reason == "EMBEDDING_MODEL_UNAVAILABLE"
    monkeypatch.setattr(embeddings.request, "urlopen", lambda *_args, **_kwargs: _Response({"models": "invalid"}))
    try:
        preflight_ollama_embedding("embed", base_url="http://ollama")
        assert False, "an invalid registry response must fail closed"
    except OllamaEmbeddingPreflightError as exc:
        assert exc.reason == "EMBEDDING_ENDPOINT_INVALID_RESPONSE"
    responses = iter((_Response({"models": [{"name": "embed"}]}), _Response({"embeddings": ["not-a-vector"]})))
    monkeypatch.setattr(embeddings.request, "urlopen", lambda *_args, **_kwargs: next(responses))
    try:
        preflight_ollama_embedding("embed", base_url="http://ollama")
        assert False, "an invalid embedding response must fail closed"
    except OllamaEmbeddingPreflightError as exc:
        assert exc.reason in {"EMBEDDING_ENDPOINT_INVALID_RESPONSE", "EMBEDDING_DIMENSION_INVALID"}


def test_financebench_missing_stagewise_index_has_provider_matched_setup(tmp_path: Path):
    model = "hf.co/CompendiumLabs/bge-base-en-v1.5-gguf:latest"
    try:
        _require_financebench_stagewise_index(tmp_path / "index", "ollama", model, "http://127.0.0.1:11434", 8)
        assert False, "missing stagewise artifacts must fail before baseline execution"
    except FileNotFoundError as exc:
        assert "baselines.financebench.runner" in str(exc)
        assert "--build-only" in str(exc)
        assert model in str(exc)
    assert "embedding-batch-size 8" in _financebench_index_build_instructions(tmp_path / "index", "ollama", model, "http://127.0.0.1:11434", 8)


def test_protected_stage_storage_namespaces_are_distinct_for_the_same_manifest(tmp_path: Path):
    data = tmp_path / "data"; data.mkdir(parents=True)
    (data / "financebench_open_source.jsonl").write_text(json.dumps({"financebench_id": "q1", "question": "one", "answer": "a", "doc_name": "doc", "evidence": []}), encoding="utf-8")
    manifest = build_financebench_manifest(1, dataset_path=tmp_path)
    assert _stagewise_storage_prefix("financebench", Stage.E1, manifest) != _stagewise_storage_prefix("financebench", Stage.E2, manifest)
