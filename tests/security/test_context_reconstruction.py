"""Phase 13 tests for chunk-level authorization and minimal plaintext context."""

from __future__ import annotations

from dataclasses import replace
from datetime import timedelta

import pytest

from hp_rag.domain.models import (
    ClearanceLevel,
    CandidateChunk,
    DecisionEffect,
    DocumentChunk,
    Embedding,
    LifecycleStatus,
    Policy,
    PolicyDecision,
    PolicyRule,
    PrivacyBudget,
    PrivacyLevel,
    RetrievalRequest,
    Role,
    User,
    VectorMetadata,
)
from hp_rag.encryption import EncryptedChunkStorageService, InMemoryEncryptedChunkRepository
from hp_rag.exceptions import AuthenticationError, AuthorizationDeniedError
from hp_rag.he import TenSEALCKKSProvider
from hp_rag.identity import HMACTokenCodec, IAMService, InMemoryUserRepository
from hp_rag.kma import InMemoryProtectedKeyRepository, KeyManagementService, LocalFileMasterKeyProvider
from hp_rag.policy import (
    AuthorizationGrantIssuer,
    InMemoryPolicyRepository,
    PolicyEnforcementPoint,
    PolicyInformationPoint,
    RuleBasedPolicyEngine,
)
from hp_rag.privacy import (
    AdaptiveEmbeddingPrivacyConfiguration,
    EmbeddingPrivacyConfiguration,
    EmbeddingPrivacyService,
    OpenDPEmbeddingPrivacyProvider,
    PrivacyBudgetManager,
    ProtectedEmbeddingAttestor,
)
from hp_rag.query_protection import ProtectedQuery, QueryProtectionService
from hp_rag.retrieval import ContextReconstructionService, ProtectedRetrieval, SecureRetrievalService
from hp_rag.vector_index import FaissProtectedVectorIndex


class _UnusedRetrieval:
    def retrieve(self, request: RetrievalRequest, query_vector: tuple[float, ...]) -> ProtectedRetrieval:
        raise AssertionError("This test supplies an already completed protected retrieval.")


def user(**changes: object) -> User:
    value = User(
        "usr-context",
        Role("researcher"),
        "research",
        ClearanceLevel.L2,
        frozenset({"enron"}),
        "research",
        "active",
    )
    return replace(value, **changes)


def chunk(chunk_id: str, content: str, **changes: object) -> DocumentChunk:
    value = DocumentChunk(
        "enron",
        "doc-context",
        chunk_id,
        0,
        content,
        required_clearance=ClearanceLevel.L2,
        allowed_roles=frozenset({"researcher"}),
        allowed_departments=frozenset({"research"}),
        purpose="research",
        access_policy_id=f"policy:{chunk_id}",
    )
    return replace(value, **changes)


def policy(resource: DocumentChunk) -> Policy:
    return Policy(
        resource.access_policy_id or "",
        f"policy for {resource.chunk_id}",
        (
            PolicyRule("request.dataset", "equals", resource.dataset),
            PolicyRule("request.purpose", "equals", resource.purpose or ""),
        ),
    )


def request(identity: User, **changes: object) -> RetrievalRequest:
    value = RetrievalRequest("request-context", identity, "salary information", "enron", "research", 2)
    return replace(value, **changes)


def protected_retrieval(value: RetrievalRequest, chunk_ids: tuple[str, ...]) -> ProtectedRetrieval:
    protected = ProtectedQuery(
        value.request_id,
        value.user.user_id,
        value.dataset,
        value.purpose,
        value.top_k,
        "opaque-query-reference",
        None,
    )
    candidates = tuple(CandidateChunk(chunk_id, 1.0, f"vector:{chunk_id}") for chunk_id in chunk_ids)
    return ProtectedRetrieval(protected, candidates, candidates)


def services(
    tmp_path,
    resources: tuple[DocumentChunk, ...],
    identities: tuple[User, ...] = (),
    include_policies: bool = True,
):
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
    seed = user()
    for resource in resources:
        storage.encrypt_and_store(
            resource,
            issuer.issue(seed, resource, PolicyDecision(DecisionEffect.ALLOW, resource.access_policy_id, "indexing authorization")),
        )
    all_identities = (seed, *identities)
    iam = IAMService(InMemoryUserRepository(all_identities), HMACTokenCodec(b"i" * 32, "issuer", timedelta(minutes=5)))
    context = ContextReconstructionService(
        iam,
        _UnusedRetrieval(),
        pep,
        storage,
        InMemoryPolicyRepository(tuple(policy(resource) for resource in resources) if include_policies else ()),
    )
    return context, iam, repository, storage


def test_context_reconstructs_only_authorized_chunks_and_never_decrypts_denied_candidate(tmp_path) -> None:
    allowed = chunk("chunk:allowed", "authorized context")
    denied = chunk("chunk:denied", "denied plaintext", allowed_roles=frozenset({"legal"}))
    context, iam, repository, _ = services(tmp_path, (allowed, denied))
    denied_record = repository.get(denied.chunk_id)
    repository._records[denied.chunk_id] = replace(denied_record, ciphertext=b"tampered-denied-ciphertext")
    identity = user()
    value = request(identity)

    result = context.reconstruct(
        value,
        iam.issue_token(identity.user_id).access_token,
        protected_retrieval(value, (allowed.chunk_id, denied.chunk_id)),
    )

    assert result.authorized_chunk_ids == (allowed.chunk_id,)
    assert tuple(chunk.content for chunk in result.chunks) == ("authorized context",)
    assert "denied plaintext" not in repr(result)


@pytest.mark.parametrize(
    "resource_changes,identity_changes,request_changes",
    [
        ({"allowed_roles": frozenset({"legal"})}, {}, {}),
        ({"allowed_departments": frozenset({"legal"})}, {}, {}),
        ({"required_clearance": ClearanceLevel.L3}, {}, {}),
        ({}, {}, {"purpose": "operations"}),
        ({}, {"dataset_scope": frozenset({"other"})}, {}),
        ({"lifecycle_status": LifecycleStatus.DELETED}, {}, {}),
    ],
)
def test_context_enforces_each_chunk_constraint_before_decryption(
    tmp_path,
    resource_changes: dict[str, object],
    identity_changes: dict[str, object],
    request_changes: dict[str, object],
) -> None:
    resource = chunk("chunk:restricted", "must never be decrypted", **resource_changes)
    identity = user(**identity_changes)
    context, iam, repository, _ = services(tmp_path, (resource,), (identity,))
    record = repository.get(resource.chunk_id)
    repository._records[resource.chunk_id] = replace(record, ciphertext=b"tampered-restricted-ciphertext")
    value = request(identity, **request_changes)

    result = context.reconstruct(
        value,
        iam.issue_token(identity.user_id).access_token,
        protected_retrieval(value, (resource.chunk_id,)),
    )

    assert result.chunks == ()
    assert result.authorized_chunk_ids == ()


def test_context_rejects_identity_or_retrieval_binding_mismatch_before_decryption(tmp_path) -> None:
    resource = chunk("chunk:bound", "bound plaintext")
    alternate = user(user_id="usr-alternate")
    context, iam, _, _ = services(tmp_path, (resource,), (alternate,))
    identity = user()
    value = request(identity)
    retrieval = protected_retrieval(value, (resource.chunk_id,))

    with pytest.raises(AuthenticationError):
        context.reconstruct(request(alternate), iam.issue_token(identity.user_id).access_token, retrieval)
    with pytest.raises(AuthorizationDeniedError):
        context.reconstruct(
            value,
            iam.issue_token(identity.user_id).access_token,
            replace(retrieval, protected_query=replace(retrieval.protected_query, purpose="operations")),
        )


def test_context_fails_closed_when_candidate_policy_is_unavailable(tmp_path) -> None:
    resource = chunk("chunk:missing-policy", "must not enter context")
    context, iam, repository, _ = services(tmp_path, (resource,), include_policies=False)
    record = repository.get(resource.chunk_id)
    repository._records[resource.chunk_id] = replace(record, ciphertext=b"tampered-missing-policy-ciphertext")
    identity = user()
    value = request(identity)

    result = context.reconstruct(
        value,
        iam.issue_token(identity.user_id).access_token,
        protected_retrieval(value, (resource.chunk_id,)),
    )

    assert result.chunks == ()


def test_faiss_ckks_candidates_flow_to_authorized_context_reconstruction(tmp_path) -> None:
    allowed = chunk("chunk:retrieval-allowed", "authorized retrieval context")
    denied = chunk("chunk:retrieval-denied", "unauthorized retrieval context", allowed_roles=frozenset({"legal"}))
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
    seed = user()
    for resource in (allowed, denied):
        storage.encrypt_and_store(
            resource,
            issuer.issue(seed, resource, PolicyDecision(DecisionEffect.ALLOW, resource.access_policy_id, "indexing authorization")),
        )
    identity = user()
    iam = IAMService(InMemoryUserRepository((identity,)), HMACTokenCodec(b"i" * 32, "issuer", timedelta(minutes=5)))
    attestor = ProtectedEmbeddingAttestor(b"d" * 32)
    privacy = EmbeddingPrivacyService(
        OpenDPEmbeddingPrivacyProvider(1.0, 1.0),
        PrivacyBudgetManager((PrivacyBudget("embedding:enron", "embedding", 5.0, delta_limit=0.0),)),
        AdaptiveEmbeddingPrivacyConfiguration({level: EmbeddingPrivacyConfiguration(1.0, 0.0, 1.0, 1.0) for level in PrivacyLevel}),
        attestor,
    )
    index = FaissProtectedVectorIndex(2, attestor)
    index.insert(allowed, privacy.protect(Embedding(VectorMetadata("v-allowed", allowed.chunk_id, "test", 2, dataset="enron"), (1.0, 0.0)), PrivacyLevel.LOW))
    index.insert(denied, privacy.protect(Embedding(VectorMetadata("v-denied", denied.chunk_id, "test", 2, dataset="enron"), (0.9, 0.1)), PrivacyLevel.LOW))
    retrieval = SecureRetrievalService(QueryProtectionService(b"q" * 32), index, TenSEALCKKSProvider(2))
    context = ContextReconstructionService(
        iam,
        retrieval,
        pep,
        storage,
        InMemoryPolicyRepository((policy(allowed), policy(denied))),
    )
    value = request(identity)
    credential = iam.issue_token(identity.user_id).access_token

    protected = retrieval.retrieve(value, (1.0, 0.0))
    # Policy check before search keeps the ineligible chunk out of ranking...
    assert {candidate.chunk_id for candidate in protected.refined_candidates} == {allowed.chunk_id}
    assert protected.pre_search_excluded == 1
    result = context.retrieve_and_reconstruct(value, credential, (1.0, 0.0))

    assert result.authorized_chunk_ids == (allowed.chunk_id,)
    assert tuple(chunk.content for chunk in result.chunks) == ("authorized retrieval context",)

    # ...and with it switched off, the per-chunk PEP still denies it.
    from hp_rag.retrieval import HybridRetrievalConfig
    unfiltered = SecureRetrievalService(
        QueryProtectionService(b"q" * 32), index, TenSEALCKKSProvider(2),
        configuration=HybridRetrievalConfig(bm25_enabled=False, pre_search_policy_enabled=False),
    )
    assert {candidate.chunk_id for candidate in unfiltered.retrieve(value, (1.0, 0.0)).refined_candidates} == {allowed.chunk_id, denied.chunk_id}
    backstop = ContextReconstructionService(iam, unfiltered, pep, storage, InMemoryPolicyRepository((policy(allowed), policy(denied))))
    assert backstop.retrieve_and_reconstruct(value, credential, (1.0, 0.0)).authorized_chunk_ids == (allowed.chunk_id,)


def test_neighbor_widening_adds_authorized_neighbors_and_never_decrypts_a_denied_one(tmp_path) -> None:
    before = chunk("chunk:before", "authorized neighbour before", chunk_index=0)
    hit = chunk("chunk:hit", "authorized retrieved chunk", chunk_index=1)
    after = chunk("chunk:after", "denied neighbour", chunk_index=2, allowed_roles=frozenset({"legal"}))
    context, iam, repository, _ = services(tmp_path, (before, hit, after))
    after_record = repository.get(after.chunk_id)
    repository._records[after.chunk_id] = replace(after_record, ciphertext=b"tampered-denied-ciphertext")
    widened = ContextReconstructionService(
        context._iam, context._retrieval, context._pep, context._storage, context._policies,
        chunk_neighbors=lambda chunk_id: ("chunk:before", "chunk:hit", "chunk:after") if chunk_id == "chunk:hit" else (chunk_id,),
        neighbor_top=1,
    )
    identity = user()
    value = request(identity)

    result = widened.reconstruct(value, iam.issue_token(identity.user_id).access_token, protected_retrieval(value, (hit.chunk_id,)))

    assert result.authorized_chunk_ids == ("chunk:before", "chunk:hit")
    assert "denied neighbour" not in repr(result)
