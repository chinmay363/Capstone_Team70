"""Phase 14 unit and security tests for authorized Ollama generation."""

from __future__ import annotations

import json
from dataclasses import replace
from datetime import timedelta

import pytest

from hp_rag.domain.models import (
    ClearanceLevel,
    CandidateChunk,
    DecisionEffect,
    DocumentChunk,
    GenerationRequest,
    GenerationResult,
    PrivacyBudget,
    PrivacyOperation,
    Policy,
    PolicyDecision,
    PolicyRule,
    RetrievalRequest,
    Role,
    User,
)
from hp_rag.encryption import EncryptedChunkStorageService, InMemoryEncryptedChunkRepository
from hp_rag.exceptions import AuthorizationDeniedError, ConfigurationError, ExternalServiceError
from hp_rag.generation import GenerationService, OllamaLLMProvider
from hp_rag.identity import HMACTokenCodec, IAMService, InMemoryUserRepository
from hp_rag.interfaces.providers import LLMProvider
from hp_rag.kma import InMemoryProtectedKeyRepository, KeyManagementService, LocalFileMasterKeyProvider
from hp_rag.policy import (
    AuthorizationGrantIssuer,
    InMemoryPolicyRepository,
    PolicyEnforcementPoint,
    PolicyInformationPoint,
    RuleBasedPolicyEngine,
)
from hp_rag.retrieval import ContextReconstructionResult, ContextReconstructionService, ProtectedRetrieval
from hp_rag.query_protection import ProtectedQuery
from hp_rag.privacy import OutputPrivacyConfiguration, PrivacyBudgetManager
from hp_rag.generation import ResponsePrivacyService


def user() -> User:
    return User("usr-generation", Role("researcher"), "research", ClearanceLevel.L2, frozenset({"enron"}), "research", "active")


def chunk(chunk_id: str = "chunk:authorized", content: str = "Authorized source statement.") -> DocumentChunk:
    return DocumentChunk("enron", "doc-generation", chunk_id, 3, content, version=4)


def retrieval_request() -> RetrievalRequest:
    return RetrievalRequest("request-generation", user(), "What is the statement?", "enron", "research", 2)


class FakeResponse:
    def __init__(self, payload: dict[str, object]) -> None:
        self._payload = payload

    def __enter__(self) -> "FakeResponse":
        return self

    def __exit__(self, *arguments: object) -> None:
        return None

    def read(self) -> bytes:
        return json.dumps(self._payload).encode("utf-8")


class StubContextReconstruction:
    def __init__(self, result: ContextReconstructionResult | Exception) -> None:
        self._result = result
        self.calls: list[tuple[RetrievalRequest, str, tuple[float, ...]]] = []

    def retrieve_and_reconstruct(
        self,
        request: RetrievalRequest,
        credential: str,
        query_vector: tuple[float, ...],
    ) -> ContextReconstructionResult:
        self.calls.append((request, credential, query_vector))
        if isinstance(self._result, Exception):
            raise self._result
        return self._result


class CapturingProvider(LLMProvider):
    def __init__(self) -> None:
        self.requests: list[GenerationRequest] = []

    def generate(self, request_data: GenerationRequest) -> GenerationResult:
        self.requests.append(request_data)
        return GenerationResult(request_data.request_id, "Generated from authorized context.", "test-model")


class ReleasingOutputPrivacyProvider:
    def protect_output(self, result: GenerationResult, budget) -> tuple[GenerationResult, PrivacyOperation]:
        return result, PrivacyOperation("test:output", "test_output_privacy", budget.epsilon_remaining, 0.0)


def response_privacy() -> ResponsePrivacyService:
    return ResponsePrivacyService(
        ReleasingOutputPrivacyProvider(),  # type: ignore[arg-type]
        PrivacyBudgetManager((PrivacyBudget("output:enron", "output", 10.0, delta_limit=0.0),)),
        OutputPrivacyConfiguration(1.0, 3, 4000),
    )


class StaticSecureRetrieval:
    def __init__(self, candidate_ids: tuple[str, ...]) -> None:
        self._candidate_ids = candidate_ids

    def retrieve(self, request_data: RetrievalRequest, query_vector: tuple[float, ...]) -> ProtectedRetrieval:
        protected = ProtectedQuery(
            request_data.request_id,
            request_data.user.user_id,
            request_data.dataset,
            request_data.purpose,
            request_data.top_k,
            "opaque-generation-query",
            None,
        )
        candidates = tuple(CandidateChunk(chunk_id, 1.0, f"vector:{chunk_id}") for chunk_id in self._candidate_ids)
        return ProtectedRetrieval(protected, candidates, candidates)


def test_ollama_generation_provider_sends_only_authorized_prompt_and_validates_response(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, object] = {}

    def fake_urlopen(request_object: object, timeout: float) -> FakeResponse:
        captured["url"] = request_object.full_url  # type: ignore[attr-defined]
        captured["body"] = json.loads(request_object.data.decode("utf-8"))  # type: ignore[attr-defined]
        captured["timeout"] = timeout
        return FakeResponse({"model": "llama3.2:1b", "response": "The authorized statement."})

    monkeypatch.setattr("hp_rag.generation.ollama.request.urlopen", fake_urlopen)
    result = OllamaLLMProvider("http://127.0.0.1:11434", "llama3.2:1b").generate(
        GenerationRequest("request-generation", user(), "What is the statement?", (chunk(),))
    )

    assert captured["url"] == "http://127.0.0.1:11434/api/generate"
    payload = captured["body"]
    assert isinstance(payload, dict)
    assert payload["model"] == "llama3.2:1b"
    assert payload["stream"] is False
    assert "Authorized source statement." in payload["prompt"]
    assert "chunk:authorized" in payload["prompt"]
    assert result.response == "The authorized statement."
    assert result.model_identifier == "llama3.2:1b"


def test_ollama_generation_provider_fails_closed_for_invalid_context_or_service(monkeypatch: pytest.MonkeyPatch) -> None:
    provider = OllamaLLMProvider("http://127.0.0.1:11434", "llama3.2:1b")
    with pytest.raises(ConfigurationError):
        provider.generate(GenerationRequest("request-generation", user(), "question", ()))
    monkeypatch.setattr("hp_rag.generation.ollama.request.urlopen", lambda *args, **kwargs: (_ for _ in ()).throw(OSError("offline")))
    with pytest.raises(ExternalServiceError):
        provider.generate(GenerationRequest("request-generation", user(), "question", (chunk(),)))


def test_generation_service_uses_only_phase13_context_and_returns_provenance() -> None:
    allowed = chunk()
    unauthorized = chunk("chunk:unauthorized", "Unauthorized plaintext must not reach Ollama.")
    reconstruction = StubContextReconstruction(
        ContextReconstructionResult("request-generation", (allowed.chunk_id,), (allowed,))
    )
    provider = CapturingProvider()
    service = GenerationService(reconstruction, provider, response_privacy())  # type: ignore[arg-type]

    result = service.generate(retrieval_request(), "credential", (1.0, 0.0))

    assert len(provider.requests) == 1
    assert tuple(item.chunk_id for item in provider.requests[0].authorized_context) == (allowed.chunk_id,)
    assert tuple(item.content for item in provider.requests[0].authorized_context) == (allowed.content,)
    assert unauthorized.content not in repr(provider.requests[0])
    assert result.citations[0].chunk_id == allowed.chunk_id
    assert result.citations[0].document_id == allowed.document_id
    assert result.citations[0].version == allowed.version


def test_generation_service_never_calls_ollama_without_phase13_authorized_context() -> None:
    reconstruction = StubContextReconstruction(ContextReconstructionResult("request-generation", (), ()))
    provider = CapturingProvider()
    service = GenerationService(reconstruction, provider, response_privacy())  # type: ignore[arg-type]

    result = service.generate(retrieval_request(), "credential", (1.0, 0.0))

    assert result.response == "I don't know."
    assert result.model_identifier == "not-invoked"
    assert result.citations == ()
    assert provider.requests == []


def test_generation_service_propagates_phase13_authorization_failure_without_provider_call() -> None:
    reconstruction = StubContextReconstruction(AuthorizationDeniedError("candidate denied"))
    provider = CapturingProvider()
    service = GenerationService(reconstruction, provider, response_privacy())  # type: ignore[arg-type]

    with pytest.raises(AuthorizationDeniedError):
        service.generate(retrieval_request(), "credential", (1.0, 0.0))
    assert provider.requests == []


def test_generation_service_integrates_iam_pep_kma_context_before_provider(tmp_path) -> None:
    identity = user()
    allowed = replace(
        chunk("chunk:allowed", "Authorized generation context."),
        access_policy_id="policy:allowed",
        required_clearance=ClearanceLevel.L2,
        allowed_roles=frozenset({"researcher"}),
        allowed_departments=frozenset({"research"}),
        purpose="research",
    )
    denied = replace(
        chunk("chunk:denied", "Unauthorized generation context."),
        access_policy_id="policy:denied",
        required_clearance=ClearanceLevel.L2,
        allowed_roles=frozenset({"legal"}),
        allowed_departments=frozenset({"research"}),
        purpose="research",
    )
    issuer = AuthorizationGrantIssuer(b"a" * 32)
    pep = PolicyEnforcementPoint(PolicyInformationPoint(), RuleBasedPolicyEngine(), issuer)
    repository = InMemoryEncryptedChunkRepository()
    storage = EncryptedChunkStorageService(
        KeyManagementService(
            LocalFileMasterKeyProvider(tmp_path / "kma" / "master.key"),
            InMemoryProtectedKeyRepository(),
            issuer,
        ),
        repository,
    )
    for resource in (allowed, denied):
        storage.encrypt_and_store(
            resource,
            issuer.issue(identity, resource, PolicyDecision(DecisionEffect.ALLOW, resource.access_policy_id, "indexing authorization")),
        )
    denied_record = repository.get(denied.chunk_id)
    repository._records[denied.chunk_id] = replace(denied_record, ciphertext=b"tampered-denied-ciphertext")
    iam = IAMService(InMemoryUserRepository((identity,)), HMACTokenCodec(b"i" * 32, "issuer", timedelta(minutes=5)))
    policies = InMemoryPolicyRepository(
        (
            Policy(allowed.access_policy_id or "", "allowed", (PolicyRule("request.dataset", "equals", "enron"), PolicyRule("request.purpose", "equals", "research"))),
            Policy(denied.access_policy_id or "", "denied", (PolicyRule("request.dataset", "equals", "enron"), PolicyRule("request.purpose", "equals", "research"))),
        )
    )
    context = ContextReconstructionService(
        iam,
        StaticSecureRetrieval((allowed.chunk_id, denied.chunk_id)),  # type: ignore[arg-type]
        pep,
        storage,
        policies,
    )
    provider = CapturingProvider()
    service = GenerationService(context, provider, response_privacy())

    result = service.generate(retrieval_request(), iam.issue_token(identity.user_id).access_token, (1.0, 0.0))

    assert tuple(item.chunk_id for item in provider.requests[0].authorized_context) == (allowed.chunk_id,)
    assert tuple(item.content for item in provider.requests[0].authorized_context) == (allowed.content,)
    assert denied.content not in repr(provider.requests[0])
    assert result.citations == (result.citations[0],)
    assert result.citations[0].chunk_id == allowed.chunk_id


def test_concise_prompt_matches_the_e0_baseline_instruction() -> None:
    from hp_rag.domain.models import ClearanceLevel, DocumentChunk, GenerationRequest, Role, User
    from hp_rag.generation.ollama import OllamaLLMProvider

    user = User("u", Role("researcher"), "research", ClearanceLevel.L2, frozenset({"enron"}), "research", "active")
    request = GenerationRequest("r", user, "Who?", (DocumentChunk("enron", "d", "d:0", 0, "text"),))
    assert "single, concise sentence" in OllamaLLMProvider._prompt_for(request, concise=True)
    assert "single, concise sentence" not in OllamaLLMProvider._prompt_for(request)


def test_generation_options_are_sent_and_match_the_e0_baseline(monkeypatch) -> None:
    import json as _json
    from hp_rag.domain.models import ClearanceLevel, DocumentChunk, GenerationRequest, Role, User
    from hp_rag.generation import ollama as module
    import experiments.hp_rag.workload as workload
    from baselines.enron import config as baseline

    sent = {}

    class _Response:
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def read(self): return _json.dumps({"response": "Houston.", "model": "m"}).encode()

    def fake_urlopen(req, timeout):
        sent.update(_json.loads(req.data)); return _Response()

    monkeypatch.setattr(module.request, "urlopen", fake_urlopen)
    options = workload._baseline_generation_options()
    assert options == {"temperature": baseline.LLM_TEMPERATURE, "num_predict": baseline.GEN_NUM_PREDICT, "num_ctx": baseline.GEN_NUM_CTX}
    user = User("u", Role("researcher"), "research", ClearanceLevel.L2, frozenset({"enron"}), "research", "active")
    request_data = GenerationRequest("r", user, "Who?", (DocumentChunk("enron", "d", "d:0", 0, "text"),))
    module.OllamaLLMProvider("http://127.0.0.1:1", "m", options=options).generate(request_data)
    assert sent["options"] == options
    sent.clear()
    module.OllamaLLMProvider("http://127.0.0.1:1", "m").generate(request_data)
    assert "options" not in sent
