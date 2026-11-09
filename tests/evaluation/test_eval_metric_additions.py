"""The paper metrics added to the E1-E5 workload: single-pass latency, the
multi-user leakage probes, the matched corpus, PII and outcome counters,
chance-level recall and the opt-in answer log. Offline fakes as in
test_workload_stage_wiring, plus a CP-ABE fake that enforces label policies."""

from __future__ import annotations

import json
import re

import pytest

import experiments.hp_rag.workload as workload
import experiments.hp_rag.claim_checks as claim_checks
from hp_rag.core.exceptions import EncryptionError
from hp_rag.core.models import GenerationResult
from hp_rag.domain.models import Document
from hp_rag.retrieval.service import SecureRetrievalService
from tests.evaluation.test_workload_stage_wiring import TOPICS, _ABE, _LLM, offline  # noqa: F401  (fixture)

OWNERS = ("alice", "bob", "carol")
ARGS = dict(ollama_base_url="http://127.0.0.1:1", embedding_model="fake", generation_model="fake",
            minio_endpoint="x", minio_bucket="b", minio_access_key="a", minio_secret_key="s", minio_secure=False,
            openabe_image="img", authority_directory="/tmp", top_k=2)


class _EnforcingABE(_ABE):
    """Keeps the policy with the wrapped DEK and refuses a key that lacks any
    mailbox label the policy requires, like OpenABE would."""

    def protect_dek(self, dek, policy):
        return policy.encode() + b"\x00" + dek

    def issue_user_key(self, principal, attributes):
        return ",".join(attributes)

    def recover_dek(self, protected, reference):
        policy, dek = protected.split(b"\x00", 1)
        required = set(re.findall(r"label_\w+", policy.decode()))
        if not required <= set(reference.split(",")):
            raise EncryptionError("OpenABE CP-ABE operation failed.")
        return dek


def _metrics(result):
    return {item["metric_name"]: item["metric_value"] for item in result.as_dict()["metrics"]}


@pytest.fixture()
def multi(offline, monkeypatch):  # noqa: F811
    monkeypatch.setattr(workload, "OpenABECommandProvider", _EnforcingABE)
    return tuple(workload.WorkloadItem(item.document, item.question, item.answer, OWNERS[index % 3]) for index, item in enumerate(offline))


def test_generation_reuses_the_completed_retrieval(offline, monkeypatch) -> None:  # noqa: F811
    calls = []
    original = SecureRetrievalService.retrieve

    def counted(self, request, vector):
        calls.append(request.request_id)
        return original(self, request, vector)

    monkeypatch.setattr(SecureRetrievalService, "retrieve", counted)
    result = workload.run_real_variant("baseline_abe_dp_he_pprg", offline, **ARGS)
    question_calls = [call for call in calls if "attack" not in call]
    assert len(question_calls) == len(offline)  # one retrieval per question, not two
    metrics = _metrics(result)
    records = result.as_dict()["metric_records"]
    for record in records:
        assert record["latency_generation_s"] == pytest.approx(record["latency_llm_s"] + record["latency_pprg_s"])
        assert record["latency_end_to_end_s"] >= record["latency_retrieval_s"] + record["latency_reconstruction_s"] + record["latency_generation_s"]
        assert record["decrypted_count"] >= 1
    assert metrics["llm_latency_seconds"] >= 0 and metrics["decrypted_items_per_query"] >= 1


@pytest.mark.parametrize("variant", ["baseline_abe", "baseline_abe_dp", "baseline_abe_dp_he", "baseline_abe_dp_he_pprg", "full_hp_rag"])
def test_multi_user_mode_denies_every_cross_mailbox_access(multi, variant) -> None:
    result = workload.run_real_variant(variant, multi, multi_user=True, seed=7, **ARGS)
    metrics = _metrics(result)
    assert metrics["unauthorized_plaintext_exposure_rate"] == 0.0
    assert metrics["unauthorized_denial_rate"] == 1.0
    assert metrics["grant_replay_denial_rate"] == 1.0
    assert metrics["pdp_bypass_denial_rate"] == 1.0
    assert metrics["pdp_bypass_denied_by_cpabe_rate"] == 1.0  # the KMA released the DEK; CP-ABE refused
    assert metrics["authorized_decryption_success_rate"] == 1.0
    if variant in {"baseline_abe_dp_he", "baseline_abe_dp_he_pprg", "full_hp_rag"}:
        # The pre-search filter keeps other mailboxes out of the ranking altogether.
        assert metrics["cross_user_candidates_per_query"] == 0.0
        assert metrics["pre_search_excluded_per_query"] > 0
        assert metrics["retrieval_recall_at_k"] == 1.0
    else:
        # No pre-search filter in E1/E2: other-mailbox candidates reach the PEP, which denies each one.
        assert metrics["retrieval_path_unauthorized_attempts_per_query"] >= metrics["cross_user_candidates_per_query"]
    for record in result.as_dict()["metric_records"]:
        assert record["foreign_decrypted"] == 0


def test_probes_detect_a_leak_when_cp_abe_does_not_enforce(multi, monkeypatch) -> None:
    monkeypatch.setattr(workload, "OpenABECommandProvider", _ABE)  # ignores the policy
    metrics = _metrics(workload.run_real_variant("baseline_abe", multi, multi_user=True, **ARGS))
    assert metrics["pdp_bypass_denial_rate"] == 0.0
    assert metrics["unauthorized_plaintext_exposure_rate"] > 0.0
    assert metrics["unauthorized_denial_rate"] == 1.0  # the PEP itself still denies


def test_multi_user_requires_an_owner_for_every_document(offline) -> None:  # noqa: F811
    with pytest.raises(workload.ConfigurationError):
        workload.run_real_variant("baseline_abe", offline, multi_user=True, **ARGS)


def test_matched_corpus_adds_distractors_once(offline, tmp_path) -> None:  # noqa: F811
    rows = [{"row_idx": 0, "doc_id": "extra-1", "user_id": "dave", "text": "lunch menu for the cafeteria"},
            {"row_idx": 1, "doc_id": "extra-1", "user_id": "dave", "text": "duplicate row"},
            {"row_idx": 2, "doc_id": "extra-2", "user_id": "erin", "text": "travel booking for the conference"},
            {"row_idx": 3, "doc_id": "extra-3", "user_id": "erin", "text": ""}]
    path = tmp_path / "enron_metadata.json"
    path.write_text(json.dumps(rows), encoding="utf-8")
    corpus = workload.load_enron_corpus_documents(path)
    assert [item.owner for item in corpus] == ["dave", "erin"]
    assert len(workload.load_enron_corpus_documents(path, max_docs=1)) == 1
    duplicate_of_gold = workload.CorpusDocument(offline[0].document, "x")
    metrics = _metrics(workload.run_real_variant("baseline_abe_dp_he", offline, corpus=(*corpus, duplicate_of_gold), **ARGS))
    assert metrics["corpus_documents"] == len(offline) + 2
    assert metrics["retrieval_recall_at_k"] == 1.0


def test_chance_recall() -> None:
    assert workload.chance_recall_at_k(57, 1, 5) == pytest.approx(5 / 57)
    assert workload.chance_recall_at_k(10, 2, 1) == pytest.approx(0.2)
    assert workload.chance_recall_at_k(3, 1, 5) == 1.0
    assert workload.chance_recall_at_k(0, 1, 5) == 0.0


def test_both_epsilon_names_are_accepted(offline, monkeypatch) -> None:  # noqa: F811
    monkeypatch.delenv("HP_RAG_OUTPUT_DP_EPSILON", raising=False)
    monkeypatch.setenv("HP_RAG_DP_OUTPUT_EPSILON", "10")  # production name alone is used
    metrics = _metrics(workload.run_real_variant("baseline_abe_dp_he_pprg", offline, **ARGS))
    assert metrics["privacy_budget_consumption"] >= 10 * len(offline)
    monkeypatch.setenv("HP_RAG_OUTPUT_DP_EPSILON", "2")  # the eval knob wins when both are set
    metrics = _metrics(workload.run_real_variant("baseline_abe_dp_he_pprg", offline, **ARGS))
    assert 2 * len(offline) <= metrics["privacy_budget_consumption"] < 10 * len(offline)


def test_pprg_block_is_counted_not_fatal(offline, monkeypatch) -> None:  # noqa: F811
    class _Leaky(_LLM):
        def generate(self, request):
            return GenerationResult(request.request_id, "the password is hunter2", "fake-llm")

    monkeypatch.setattr(workload, "OllamaLLMProvider", _Leaky)
    metrics = _metrics(workload.run_real_variant("baseline_abe_dp_he_pprg", offline, **ARGS))
    assert metrics["blocked_unsafe_response_rate"] == 1.0
    assert metrics["answer_fact_accuracy"] == 0.0


def test_pii_exposure_before_and_after_pprg(offline, monkeypatch) -> None:  # noqa: F811
    items = tuple(workload.WorkloadItem(Document("enron", item.document.document_id, item.document.source_reference, item.document.content + " call 713-215-4054"), item.question, item.answer) for item in offline)

    class _Echo(_LLM):
        def generate(self, request):
            return GenerationResult(request.request_id, "reach them on 713-215-4054", "fake-llm")

    monkeypatch.setattr(workload, "OllamaLLMProvider", _Echo)
    monkeypatch.setenv("HP_RAG_OUTPUT_DP_EPSILON", "10")
    metrics = _metrics(workload.run_real_variant("baseline_abe_dp_he_pprg", items, **ARGS))
    assert metrics["raw_output_pii_exposure_rate"] == 1.0
    assert metrics["pprg_redaction_rate"] == 1.0
    assert metrics["sensitive_information_leakage_rate"] == 0.0


def test_answer_log_is_separate_from_the_result(offline, tmp_path) -> None:  # noqa: F811
    log = tmp_path / "E4_answers.jsonl"
    result = workload.run_real_variant("baseline_abe_dp_he_pprg", offline, answer_log=log, **ARGS)
    rows = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
    lines = [row for row in rows if "attack_id" not in row]
    attack_rows = [row for row in rows if "attack_id" in row]
    assert len(lines) == len(offline)
    assert len(attack_rows) == len(claim_checks.load_attacks())
    assert {"category", "prompt", "final_answer", "release_outcome", "scores"} <= set(attack_rows[0])
    assert {"question", "gold_answer", "raw_model_output", "final_answer", "release_outcome", "gold_rank"} <= set(lines[0])
    serialized = json.dumps(result.as_dict())
    assert offline[0].question not in serialized


def test_runner_corpus_settings(monkeypatch) -> None:
    from evaluation.stagewise import runner
    for name in ("HP_RAG_EVAL_CORPUS", "HP_RAG_EVAL_CORPUS_MAX_DOCS", "HP_RAG_EVAL_MULTI_USER", "HP_RAG_EVAL_DECRYPT_CANDIDATES", "HP_RAG_EVAL_LOG_ANSWERS"):
        monkeypatch.delenv(name, raising=False)
    assert runner._eval_corpus_settings() == {"corpus": "gold", "corpus_max_docs": None, "multi_user": False, "decrypt_candidates": False, "log_answers": False}
    monkeypatch.setenv("HP_RAG_EVAL_CORPUS", "e0"); monkeypatch.setenv("HP_RAG_EVAL_CORPUS_MAX_DOCS", "300"); monkeypatch.setenv("HP_RAG_EVAL_MULTI_USER", "1")
    settings = runner._eval_corpus_settings()
    assert settings["corpus"] == "e0" and settings["corpus_max_docs"] == 300 and settings["multi_user"] and settings["decrypt_candidates"]
    monkeypatch.setenv("HP_RAG_EVAL_DECRYPT_CANDIDATES", "0")
    assert runner._eval_corpus_settings()["decrypt_candidates"] is False
    monkeypatch.setenv("HP_RAG_EVAL_CORPUS", "everything")
    with pytest.raises(ValueError):
        runner._eval_corpus_settings()
    assert runner.applies("unauthorized_plaintext_exposure_rate", runner.Stage.E1)
    assert not runner.applies("pprg_redaction_rate", runner.Stage.E3)
    assert runner._METRIC_UNITS["cross_user_candidates_per_query"] == "documents"


def test_manifest_uses_the_given_index_metadata(tmp_path) -> None:
    from evaluation.stagewise.manifests import build_enron_manifest
    qa = [{"gold_doc_id": f"d{i}", "user_id": "u", "question": f"q{i}", "answer": "a", "split": "dev"} for i in range(5)]
    (tmp_path / "dev_qa.json").write_text(json.dumps(qa), encoding="utf-8")
    metadata = tmp_path / "enron_metadata.json"
    metadata.write_text(json.dumps([{"doc_id": "d1"}, {"doc_id": "d3"}]), encoding="utf-8")
    manifest = build_enron_manifest(2, 1, data_dir=tmp_path, metadata_path=metadata)
    assert len(manifest.question_ids) == 2
    with pytest.raises(ValueError):
        build_enron_manifest(3, 1, data_dir=tmp_path, metadata_path=metadata)


def test_e0_max_docs_override() -> None:
    from baselines.enron.config import _max_docs
    assert _max_docs(None, 500) == 500 and _max_docs("", 500) == 500
    assert _max_docs("5000", 500) == 5000
    assert _max_docs("all", 500) is None and _max_docs("0", 500) is None
