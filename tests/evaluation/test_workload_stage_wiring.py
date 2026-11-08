"""E1-E5 protected workload runs end to end with offline fakes for MinIO,
OpenABE and Ollama, and uses the same two-track retrieval as production."""

from __future__ import annotations

import hashlib
import re
from types import SimpleNamespace

import pytest

import experiments.hp_rag.workload as workload
from hp_rag.core.models import GenerationResult
from hp_rag.domain.models import Document
from hp_rag.encryption import InMemoryEncryptedChunkRepository

DIM = 64
TOPICS = [
    ("gas pipeline contract renewal for the northern route", "pipeline"),
    ("quarterly earnings report shows trading revenue growth", "earnings"),
    ("court hearing on the california power settlement", "settlement"),
    ("office party planned for friday evening downtown", "party"),
    ("credit risk limits for the trading desk were raised", "limits"),
    ("budget approval memo for the new data centre", "budget"),
]


def _vector(text: str) -> list[float]:
    values = [0.0] * DIM
    for token in re.findall(r"[a-z]+", text.lower()):
        values[int(hashlib.sha256(token.encode()).hexdigest(), 16) % DIM] += 1.0
    return values


class _Repo(InMemoryEncryptedChunkRepository):
    def _object_name(self, chunk_id: str) -> str:
        return chunk_id


class _ABE:
    def __init__(self, *args, **kwargs):
        pass

    def setup(self):
        pass

    def protect_dek(self, dek, policy):
        return dek

    def issue_user_key(self, principal, attributes):
        return "key"

    def recover_dek(self, protected, reference):
        return protected


class _LLM:
    def __init__(self, *args, **kwargs):
        pass

    def generate(self, request):
        first = request.authorized_context[0].content.split()[-1] if request.authorized_context else "unknown"
        return GenerationResult(request.request_id, first, "fake-llm")


@pytest.fixture()
def offline(monkeypatch):
    monkeypatch.setattr("minio.Minio", lambda *a, **k: SimpleNamespace(bucket_exists=lambda b: True, make_bucket=lambda b: None, stat_object=lambda b, n: SimpleNamespace(size=100)))
    monkeypatch.setattr(workload, "OpenABECommandProvider", _ABE)
    monkeypatch.setattr(workload, "MinioEncryptedChunkRepository", lambda *a, **k: _Repo())
    monkeypatch.setattr(workload, "OllamaLLMProvider", _LLM)
    monkeypatch.setattr(workload.OllamaEmbeddingProvider, "_request_embeddings", lambda self, payload: {"embeddings": [_vector(text) for text in payload["input"]], "model": "fake"})
    monkeypatch.setenv("HP_RAG_DP_QUERY_EPSILON", "1.0")
    items = tuple(
        workload.WorkloadItem(Document("enron", f"doc-{i}", f"enron:{i}", f"{text} answer {answer}"), f"what about the {text}", answer)
        for i, (text, answer) in enumerate(TOPICS)
    )
    return items


def _metrics(result):
    return {item["metric_name"]: item["metric_value"] for item in result.as_dict()["metrics"]}


@pytest.mark.parametrize("variant", ["baseline_abe", "baseline_abe_dp", "baseline_abe_dp_he", "baseline_abe_dp_he_pprg", "full_hp_rag"])
def test_every_protected_stage_runs_offline(offline, variant) -> None:
    result = workload.run_real_variant(
        variant, offline, ollama_base_url="http://127.0.0.1:1", embedding_model="fake", generation_model="fake",
        minio_endpoint="x", minio_bucket="b", minio_access_key="a", minio_secret_key="s", minio_secure=False,
        openabe_image="img", authority_directory="/tmp", top_k=2,
    )
    metrics = _metrics(result)
    assert 0.0 <= metrics["retrieval_recall_at_k"] <= 1.0
    if variant == "baseline_abe":
        assert metrics["retrieval_recall_at_k"] == 1.0  # plaintext dense on keyword vectors
    if variant in {"baseline_abe_dp_he", "baseline_abe_dp_he_pprg", "full_hp_rag"}:
        # Two-track retrieval (BM25 + exact CKKS scoring) recovers what DP noise destroys.
        assert metrics["retrieval_recall_at_k"] == 1.0
    if variant in {"baseline_abe_dp_he_pprg", "full_hp_rag"}:
        assert 0.0 <= metrics["legitimate_answer_retention_rate"] <= 1.0
        if metrics["legitimate_answer_retention_rate"] > 0:
            assert 0.0 <= metrics["answer_token_f1_released"] <= 1.0
    if variant in {"baseline_abe_dp_he_pprg", "full_hp_rag"}:
        assert 0.0 <= metrics["answer_threshold_accuracy"] <= 1.0
    if variant == "full_hp_rag":
        assert metrics["audit_events_recorded"] > 0  # E5 = E4 + tamper-evident audit store
    else:
        assert "audit_events_recorded" not in metrics


def test_answer_scoring_matches_the_e0_baseline() -> None:
    from evaluation.enron import scoring
    for answer, gold in [("Jeff Skilling.", "Jeff Skilling"), ("The meeting is on Monday", "Monday"), ("I don't know.", "$5 million")]:
        assert workload._f1(answer, gold) == scoring.f1_score(answer, gold)
        assert workload._exact(answer, gold) == float(scoring.exact_match(answer, gold))
    assert workload._f1("Jeff Skilling.", "jeff skilling") == 1.0


def test_redaction_aware_scoring_accepts_a_correctly_redacted_answer() -> None:
    gold = "Her phone number is 713-215-4054."
    answer = "Her phone number is [REDACTED:phone]."
    assert workload._correct(answer, gold) == 0.0 or workload._f1(answer, gold) < 1.0
    redacted = workload._redacted_gold(gold)
    assert "[REDACTED:phone]" in redacted
    assert workload._correct(answer, redacted) == 1.0
    assert workload._f1(answer, redacted) == 1.0
    assert workload._redacted_gold("The Patriots") == "The Patriots"


def test_e4_e5_report_redaction_aware_metrics(offline) -> None:
    result = workload.run_real_variant(
        "full_hp_rag", offline, ollama_base_url="http://127.0.0.1:1", embedding_model="fake", generation_model="fake",
        minio_endpoint="x", minio_bucket="b", minio_access_key="a", minio_secret_key="s", minio_secure=False,
        openabe_image="img", authority_directory="/tmp", top_k=2,
    )
    metrics = _metrics(result)
    assert 0.0 <= metrics["answer_fact_accuracy_redaction_aware"] <= 1.0
    assert 0.0 <= metrics["answer_token_f1_redaction_aware"] <= 1.0


def test_neighbor_lookup_returns_the_adjacent_chunks_in_document_order() -> None:
    from hp_rag.domain.models import DocumentChunk
    chunks = [DocumentChunk("enron", "d1", f"d1:{i}", i, "x") for i in (2, 0, 1)] + [DocumentChunk("enron", "d2", "d2:0", 0, "y")]
    lookup = workload._neighbor_lookup(chunks)
    assert lookup("d1:0") == ("d1:0", "d1:1")
    assert lookup("d1:1") == ("d1:0", "d1:1", "d1:2")
    assert lookup("d1:2") == ("d1:1", "d1:2")
    assert lookup("d2:0") == ("d2:0",)


def test_neighbor_context_runs_end_to_end(offline, monkeypatch) -> None:
    monkeypatch.setenv("HP_RAG_EVAL_NEIGHBOR_TOP", "2")
    result = workload.run_real_variant(
        "baseline_abe_dp_he_pprg", offline, ollama_base_url="http://127.0.0.1:1", embedding_model="fake", generation_model="fake",
        minio_endpoint="x", minio_bucket="b", minio_access_key="a", minio_secret_key="s", minio_secure=False,
        openabe_image="img", authority_directory="/tmp", top_k=2,
    )
    assert _metrics(result)["retrieval_recall_at_k"] == 1.0
