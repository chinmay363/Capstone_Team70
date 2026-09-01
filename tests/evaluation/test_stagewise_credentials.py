"""Focused, provider-free credential and E4/E5 control tests."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

import pytest

from evaluation.stagewise import runner
from evaluation.stagewise.control_runtime import (
    CumulativeStageResult,
    STAGEWISE_CREDENTIAL_TTL,
    StagewiseEvaluationCredentialSession,
)
from evaluation.stagewise.manifests import EvaluationManifest
from evaluation.stagewise.parity import ExecutionEvidence, validate_execution
from evaluation.stagewise.stages import Stage, definition_for
from hp_rag.domain.models import ClearanceLevel, Role, User
from hp_rag.exceptions import AuthenticationError
from hp_rag.identity import HMACTokenCodec, IAMService, InMemoryUserRepository


def _user() -> User:
    return User("stagewise-user", Role("researcher"), "research", ClearanceLevel.L4, frozenset({"enron"}), "research", "active")


def _session(signing_key: bytes = b"a" * 32) -> tuple[StagewiseEvaluationCredentialSession, IAMService]:
    user = _user()
    iam = IAMService(
        InMemoryUserRepository((user,)),
        HMACTokenCodec(signing_key, "stagewise-test", STAGEWISE_CREDENTIAL_TTL),
    )
    return StagewiseEvaluationCredentialSession(iam, user.user_id), iam


def _manifest() -> EvaluationManifest:
    return EvaluationManifest("enron", ("q-1",), "fixture", "a" * 64, 42, "dev")


def _control_result(stage: Stage) -> CumulativeStageResult:
    evidence = ExecutionEvidence(definition_for(stage).components, {"fixture": "mocked control boundary"}, "c" * 64, "d" * 64)
    return CumulativeStageResult(
        {"retrieval_search": 0.01, "context_reconstruction": 0.02, "generation_pprg": 0.03, "deletion_lifecycle": 0.04, "audit_chain_verification": 0.001, "audit_event_coverage": 1.0, "audit_chain_verification_success": 1.0, "post_deletion_retrieval_rate": 0.0, "post_deletion_decryption_success_rate": 0.0, "stale_index_reference_rate": 0.0},
        evidence,
        {"source_corpus_version": "fixture", "corpus_fingerprint": "c" * 64, "chunking": "fixture", "chunk_id_scheme": "fixture", "embedding_provider": "ollama", "embedding_model": "fixture", "embedding_dimension": 2, "generator_provider": "ollama", "generator_model": "fixture", "top_k": 5, "retrieval_backend": "dense_only", "credential_scope": "stagewise_evaluation", "credential_refresh_strategy": "per_query_and_lifecycle_operation", "credential_ttl_seconds": 300},
    )


def test_fresh_stagewise_credential_authenticates_and_exposes_safe_metadata() -> None:
    session, iam = _session()
    credential = session.issue_fresh()

    assert iam.authenticate(credential).user_id == "stagewise-user"
    assert session.metadata() == {
        "credential_scope": "stagewise_evaluation",
        "credential_refresh_strategy": "per_query_and_lifecycle_operation",
        "credential_ttl_seconds": 300,
    }


def test_genuinely_expired_credential_still_fails() -> None:
    codec = HMACTokenCodec(b"a" * 32, "stagewise-test", timedelta(seconds=1))
    credential, _ = codec.issue("stagewise-user", now=datetime(2026, 1, 1, tzinfo=timezone.utc))

    with pytest.raises(AuthenticationError, match="Credential has expired"):
        codec.subject(credential, now=datetime(2026, 1, 1, 0, 0, 2, tzinfo=timezone.utc))


def test_stagewise_refresh_does_not_disable_production_codec_expiry_validation() -> None:
    # The evaluation session only calls IAM.issue_token; it never changes the
    # production HMACTokenCodec subject/expiry validation path.
    codec = HMACTokenCodec(b"p" * 32, "production", timedelta(seconds=1))
    credential, _ = codec.issue("production-user", now=datetime(2026, 1, 1, tzinfo=timezone.utc))

    with pytest.raises(AuthenticationError, match="Credential has expired"):
        codec.subject(credential, now=datetime(2026, 1, 1, 0, 0, 1, tzinfo=timezone.utc))


def test_stage_credentials_are_isolated_between_e4_and_e5_sessions() -> None:
    e4, _ = _session(b"4" * 32)
    _e5, e5_iam = _session(b"5" * 32)

    with pytest.raises(AuthenticationError, match="signature"):
        e5_iam.authenticate(e4.issue_fresh())


def test_long_running_bounded_stage_requests_fresh_credentials_without_reusing_a_cached_value() -> None:
    class FakeIAM:
        def __init__(self) -> None:
            self.issued = 0

        def issue_token(self, _user_id: str):
            self.issued += 1
            return type("Issued", (), {"access_token": f"opaque-{self.issued}"})()

    iam = FakeIAM()
    session = StagewiseEvaluationCredentialSession(iam, "stagewise-user")

    assert (session.issue_fresh(), session.issue_fresh(), session.issue_fresh()) == ("opaque-1", "opaque-2", "opaque-3")
    assert iam.issued == 3


def test_e4_mocked_control_completes_only_with_matching_execution_evidence(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    import evaluation.stagewise.control_runtime as control_runtime

    monkeypatch.setattr(runner, "build_enron_manifest", lambda *_args: _manifest())
    monkeypatch.setattr(control_runtime, "run_enron_control", lambda stage, *_args, **_kwargs: _control_result(stage))
    path = runner.run_stage("enron", Stage.E4, 1, 42, tmp_path, "fixture", embedding_model="fixture", stagewise_control=True)

    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["run_status"] == "COMPLETED"
    assert payload["execution_evidence"]["executed_components"]["citations"] is True


def test_e5_mocked_control_completes_only_with_matching_execution_evidence(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    import evaluation.stagewise.control_runtime as control_runtime

    monkeypatch.setattr(runner, "build_enron_manifest", lambda *_args: _manifest())
    monkeypatch.setattr(control_runtime, "run_enron_control", lambda stage, *_args, **_kwargs: _control_result(stage))
    path = runner.run_stage("enron", Stage.E5, 1, 42, tmp_path, "fixture", embedding_model="fixture", stagewise_control=True)

    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["run_status"] == "COMPLETED"
    assert all(payload["execution_evidence"]["executed_components"][name] is True for name in ("audit", "monitoring", "revocation", "deletion", "lifecycle"))
    assert payload["metrics"]["audit_event_coverage"]["status"] == "AVAILABLE"
    assert payload["metrics"]["post_deletion_decryption_success_rate"]["value"] == 0.0
    assert payload["rag_configuration"]["credential_scope"] == "stagewise_evaluation"
    assert "token" not in payload["rag_configuration"]


def test_expired_credential_blocks_stage_with_a_precise_reason(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    import evaluation.stagewise.control_runtime as control_runtime

    monkeypatch.setattr(runner, "build_enron_manifest", lambda *_args: _manifest())
    monkeypatch.setattr(control_runtime, "run_enron_control", lambda *_args, **_kwargs: (_ for _ in ()).throw(AuthenticationError("Credential has expired.")))
    path = runner.run_stage("enron", Stage.E4, 1, 42, tmp_path, "fixture", embedding_model="fixture", stagewise_control=True)

    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["run_status"] == "BLOCKED"
    assert "AuthenticationError: Credential has expired." in payload["reason"]
    assert payload["metrics"]["pprg_latency_seconds"]["status"] == "BLOCKED"
    assert payload["metrics"]["audit_event_coverage"]["status"] == "NOT_APPLICABLE"


def test_e4_rejects_missing_authorized_generation_evidence() -> None:
    observed = {**definition_for(Stage.E4).components, "citations": False}

    with pytest.raises(ValueError, match="citations"):
        validate_execution(Stage.E4, ExecutionEvidence(observed, {}, "c" * 64, "d" * 64))


def test_e5_rejects_missing_lifecycle_execution_evidence() -> None:
    observed = {**definition_for(Stage.E5).components, "deletion": False}

    with pytest.raises(ValueError, match="deletion"):
        validate_execution(Stage.E5, ExecutionEvidence(observed, {}, "c" * 64, "d" * 64))
