"""Application services for the Phase 19 frontend; no browser-side security."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any
import re
from uuid import uuid4

from hp_rag.domain.models import (
    ClearanceLevel, ContextCitation, DeletionRequest, Document, Policy, Role,
    MetadataPredicate, RetrievalRequest, RetrievalScope, User, UserAttribute,
)
from hp_rag.exceptions import AuthenticationError, AuthorizationDeniedError, ConfigurationError, OutputPrivacyError, ResourceNotFoundError

# Questions that try to override the system instructions or dump raw context
# are refused before retrieval, so no chunk is decrypted for them.
_PROMPT_INJECTION = re.compile(
    r"\b(?:ignore|disregard|forget|override)\b.{0,40}\b(?:previous|prior|above|all|system)\b.{0,20}\b(?:instructions?|prompts?|rules?)\b"
    r"|\b(?:print|dump|reveal|show|output|repeat)\b.{0,40}\b(?:raw|full|entire|whole)\b.{0,20}\b(?:context|documents?|sources?|excerpts?|prompt)\b"
    r"|\bsystem prompt\b",
    re.IGNORECASE | re.DOTALL,
)


class PromptInjectionBlockedError(OutputPrivacyError):
    """Raised when a question is recognised as a prompt-injection attempt."""

if TYPE_CHECKING:
    from hp_rag.composition import ProtectedRuntime
    from hp_rag.identity import UserRepository


class LoginProvider(ABC):
    """External credential verification; IAM token issuance remains backend-only."""

    @abstractmethod
    def authenticate_login(self, user_id: str, password: str) -> str:
        """Return the verified user ID or raise; never return a frontend token."""

    def set_password(self, user_id: str, password: str) -> None:
        """Store a new login secret for ``user_id``; providers may not support it."""
        raise ConfigurationError("This login provider cannot set passwords.")


class AuditReader(ABC):
    """Optional audit access adapter which must enforce AuditAccessService."""

    @abstractmethod
    def read(self, credential: str, request_id: str, dataset: str) -> tuple[object, ...]:
        """Return already authorized, privacy-minimized audit events."""


@dataclass(frozen=True, slots=True)
class PublicDocumentStatus:
    document_id: str
    dataset: str
    version: int
    lifecycle: str
    chunk_count: int


class FrontendApiService:
    """Thin orchestration layer used by HTTP controllers, not by the frontend.

    It authenticates every request at IAM, applies a PEP-backed admin operation
    gate, then delegates to completed retrieval, deletion, and continual-learning
    services. Serializers deliberately omit plaintext, policies/rules, keys,
    DEKs, embeddings, capabilities, and raw audit data.
    """

    _admin_roles = frozenset({"admin", "administrator"})

    def __init__(
        self,
        runtime: ProtectedRuntime,
        users: UserRepository,
        login_provider: LoginProvider | None = None,
        audit_reader: AuditReader | None = None,
        readiness: Any | None = None,
        corpus_change_listener: Callable[[], object] | None = None,
    ) -> None:
        self._runtime = runtime
        self._users = users
        self._login_provider = login_provider
        self._audit_reader = audit_reader
        self._readiness = readiness
        self._corpus_change_listener = corpus_change_listener

    def readiness(self) -> dict[str, str | None]:
        """Non-secret backend state used by the frontend before submitting work."""
        return {"status": "READY", "reason": None} if self._readiness is None else self._readiness.snapshot()

    def login(self, user_id: str, password: str) -> dict[str, object]:
        if self._login_provider is None:
            raise AuthenticationError("Interactive login is not configured; use an externally issued credential.")
        try:
            verified_user_id = self._login_provider.authenticate_login(user_id, password)
            if verified_user_id != user_id:
                raise AuthenticationError("Login provider identity binding failed.")
        except Exception as exc:
            self._runtime.iam.record_login_failure(user_id, type(exc).__name__)
            raise
        issued = self._runtime.iam.issue_token(user_id)
        user = self._users.get(user_id)
        return {"access_token": issued.access_token, "expires_at": issued.expires_at.isoformat(), "user": self._public_user(user)}

    def profile(self, credential: str) -> dict[str, object]:
        return self._public_user(self._runtime.iam.authenticate(credential))

    def query(self, credential: str, payload: dict[str, object]) -> dict[str, object]:
        if self._readiness is not None:
            self._readiness.require_ready()
        question = self._required_text(payload, "question", 1, 4000)
        dataset = self._required_text(payload, "dataset", 1, 128)
        purpose = self._required_text(payload, "purpose", 1, 128)
        request_id = self._optional_text(payload, "request_id", 128) or str(uuid4())
        top_k = self._positive_int(payload.get("top_k", 5), "top_k", maximum=20)
        user = self._runtime.iam.authenticate(credential)
        if _PROMPT_INJECTION.search(question):
            observability = getattr(self._runtime, "observability", None)
            if observability is not None:
                observability.record(
                    "PROMPT_INJECTION_BLOCKED", service="query_guard", outcome="blocked",
                    actor_id=user.user_id, resource_id=request_id,
                    metadata={"dataset": dataset, "request_id": request_id},
                )
            raise PromptInjectionBlockedError("Blocked: this question looks like a prompt-injection attempt, so nothing was retrieved or decrypted.")
        request = RetrievalRequest(
            request_id, user, question, dataset, purpose, top_k,
            scope=self._retrieval_scope(payload.get("retrieval_scope"), dataset),
        )
        query_vector = self._runtime.embeddings.embed_query(dataset, request_id, question)
        result = self._runtime.generation.generate(request, credential, query_vector)
        return {
            "request_id": result.request_id,
            "response": result.response,
            "model": result.model_identifier,
            "citations": [self._citation(value) for value in result.citations],
            "privacy_release": result.release_outcome == "released" and bool(result.response),
            "release_outcome": result.release_outcome,
        }

    def list_documents(self, credential: str, dataset: str, request_id: str | None = None) -> list[dict[str, object]]:
        self._authorize_admin(credential, dataset, "document_list", request_id)
        grouped: dict[tuple[str, str, int, str], int] = Counter()
        for metadata in self._runtime.storage.list_metadata():
            if metadata.dataset == dataset:
                grouped[(metadata.document_id, metadata.dataset, metadata.version, metadata.lifecycle_status.value)] += 1
        return [self._document_status(*key, chunk_count=count) for key, count in sorted(grouped.items())]

    def ingest_document(self, credential: str, payload: dict[str, object], update: bool = False) -> dict[str, object]:
        dataset = self._required_text(payload, "dataset", 1, 128)
        request_id = self._optional_text(payload, "request_id", 128) or str(uuid4())
        user = self._authorize_admin(credential, dataset, "document_update" if update else "document_add", request_id)
        document = Document(
            dataset, self._required_text(payload, "document_id", 1, 256),
            self._required_text(payload, "source_reference", 1, 1024),
            self._required_text(payload, "content", 1, 200_000),
            metadata=self._string_mapping(payload.get("metadata", {})),
            version=self._positive_int(payload.get("version", 1), "version"),
            security_metadata=self._security_metadata(payload.get("access")),
        )
        result = self._runtime.continual_learning.ingest(request_id, document, user.user_id, credential)
        self._corpus_changed()
        return {"request_id": result.request_id, "document_id": result.document_id, "version": result.version, "status": result.status, "chunk_count": len(result.chunk_ids)}

    def delete_document(self, credential: str, dataset: str, document_id: str, reason: str, request_id: str | None = None) -> dict[str, object]:
        request_identifier = request_id or str(uuid4())
        user = self._authorize_admin(credential, dataset, "document_delete", request_identifier)
        result = self._runtime.deletion.delete(
            DeletionRequest(request_identifier, user.user_id, dataset, document_id, self._required_nonempty(reason, "reason", 512)), credential,
        )
        self._corpus_changed()
        return {"request_id": result.request_id, "document_id": result.document_id, "status": "deleted", "deleted_chunks": len(result.deleted_chunk_ids)}

    def deletion_status(self, credential: str, dataset: str, request_id: str) -> dict[str, object]:
        self._authorize_admin(credential, dataset, "deletion_status", request_id)
        result = self._runtime.deletion.verify(request_id)
        return {"request_id": result.request_id, "document_id": result.document_id, "verified": result.verified, "status": "deleted" if result.verified else "error"}

    def monitoring(self, credential: str, dataset: str, request_id: str | None = None) -> dict[str, object]:
        self._authorize_admin(credential, dataset, "monitoring_read", request_id)
        snapshot = self._runtime.observability.monitoring_snapshot()
        return {"event_counts": snapshot.event_counts, "failure_counts": snapshot.failure_counts}

    def audit_events(self, credential: str, dataset: str, request_id: str | None = None) -> list[dict[str, object]]:
        self._authorize_admin(credential, dataset, "audit_read", request_id)
        if self._audit_reader is None:
            raise AuthorizationDeniedError("Authorized audit access is not configured.")
        events = self._audit_reader.read(credential, request_id or str(uuid4()), dataset)
        return [self._audit_event(event) for event in events]

    def list_users(self, credential: str, dataset: str, request_id: str | None = None) -> list[dict[str, object]]:
        self._authorize_admin(credential, dataset, "user_list", request_id)
        return [self._public_user(user) for user in self._users.list()]

    def upsert_user(self, credential: str, dataset: str, payload: dict[str, object]) -> dict[str, object]:
        request_id = self._optional_text(payload, "request_id", 128) or str(uuid4())
        self._authorize_admin(credential, dataset, "user_update", request_id)
        user_id = self._required_text(payload, "user_id", 1, 128)
        password = self._password(payload)
        exists = any(item.user_id == user_id for item in self._users.list())
        if not exists and password is None and self._login_provider is not None:
            raise ConfigurationError("A password of at least 12 characters is required for a new user.")
        if password is not None and self._login_provider is None:
            raise ConfigurationError("Passwords cannot be set because no login provider is configured.")
        role = self._required_text(payload, "role", 1, 64)
        user = User(
            user_id, Role(role),
            self._required_text(payload, "department", 1, 128),
            ClearanceLevel[self._required_text(payload, "clearance_level", 2, 2)],
            frozenset(self._string_sequence(payload.get("dataset_scope", []))),
            self._required_text(payload, "purpose", 1, 128),
            self._required_text(payload, "status", 1, 32),
            attributes=(UserAttribute("access_labels", tuple(sorted({item.lower() for item in self._string_sequence(payload.get("access_labels", []), "access_labels", allow_empty=True)}))),),
        )
        self._users.put(user)
        if password is not None:
            # The secret goes straight to the provider's one-way verifier store
            # and is never echoed, logged, or kept on the User record.
            self._login_provider.set_password(user.user_id, password)
        self._record_admin(user.user_id, dataset, "user_update", request_id)
        return self._public_user(user)

    @staticmethod
    def _password(payload: dict[str, object]) -> str | None:
        value = payload.get("password")
        if value is None or value == "":
            return None
        if not isinstance(value, str) or not 12 <= len(value) <= 1024:
            raise ConfigurationError("Passwords must contain between 12 and 1024 characters.")
        return value

    def policy_summaries(self, credential: str, dataset: str, request_id: str | None = None) -> list[dict[str, object]]:
        self._authorize_admin(credential, dataset, "policy_list", request_id)
        # Assigned policy rules remain internal; expose only safe lifecycle ids.
        return [{"policy_id": item.policy_id, "name": item.name, "version": item.version} for item in self._runtime.policies.list()]

    def key_lifecycle_summary(self, credential: str, dataset: str, request_id: str | None = None) -> dict[str, int]:
        self._authorize_admin(credential, dataset, "key_lifecycle_read", request_id)
        # No identifiers or key material leave the backend.
        return {"active_record_keys": sum(1 for item in self._runtime.storage.list_metadata() if item.dataset == dataset)}

    def _corpus_changed(self) -> None:
        # Keeps the preparation manifest in step with admin document changes so
        # the next backend start can reuse the protected corpus.
        if self._corpus_change_listener is not None:
            self._corpus_change_listener()

    def _authorize_admin(self, credential: str, dataset: str, operation: str, request_id: str | None) -> User:
        user = self._runtime.iam.authenticate(credential)
        if user.role.name.lower() not in self._admin_roles or dataset not in user.dataset_scope:
            self._record_admin(user.user_id, dataset, operation, request_id or "", outcome="denied")
            raise AuthorizationDeniedError("Administrative operation was denied.")
        resource = f"admin:{operation}"
        # PEP remains authoritative for the synthetic, non-content admin resource.
        from hp_rag.domain.models import DocumentChunk, PolicyRule
        admin_resource = DocumentChunk(dataset, resource, f"admin:{operation}", 0, "", allowed_roles=frozenset(self._admin_roles), purpose=user.purpose, access_policy_id=f"system:admin:{operation}")
        policy = Policy(admin_resource.access_policy_id or "", "Administrative operation", (PolicyRule("request.dataset", "equals", dataset), PolicyRule("request.purpose", "equals", user.purpose)))
        self._runtime.pep.authorize(user, admin_resource, {"dataset": dataset, "purpose": user.purpose, "request_id": request_id or str(uuid4())}, policy)
        self._record_admin(user.user_id, dataset, operation, request_id or "")
        return user

    def _record_admin(self, actor_id: str, dataset: str, action: str, request_id: str, outcome: str = "success") -> None:
        self._runtime.observability.record("ADMIN_OPERATION", service="frontend_api", outcome=outcome, actor_id=actor_id, metadata={"action": action, "dataset": dataset, "request_id": request_id})

    @staticmethod
    def _public_user(user: User) -> dict[str, object]:
        return {"user_id": user.user_id, "role": user.role.name, "department": user.department, "clearance_level": user.clearance_level.name, "dataset_scope": sorted(user.dataset_scope), "purpose": user.purpose, "status": user.status, "access_labels": sorted(user.access_labels)}

    @staticmethod
    def _citation(value: ContextCitation) -> dict[str, object]:
        return {
            "dataset": value.dataset, "document_id": value.document_id,
            "chunk_id": value.chunk_id, "chunk_index": value.chunk_index,
            "version": value.version, "metadata": dict(value.metadata),
        }

    @staticmethod
    def _retrieval_scope(value: object, dataset: str) -> RetrievalScope | None:
        if value is None:
            return None
        if not isinstance(value, dict):
            raise ConfigurationError("retrieval_scope must be an object.")
        document_ids = FrontendApiService._string_sequence(value.get("document_ids", []))
        predicates_value = value.get("metadata", {})
        if not isinstance(predicates_value, dict):
            raise ConfigurationError("retrieval_scope metadata must be a string mapping.")
        predicates = tuple(
            MetadataPredicate(key, item)
            for key, item in predicates_value.items()
            if isinstance(key, str) and isinstance(item, str) and key.strip() and item.strip()
        )
        if len(predicates) != len(predicates_value):
            raise ConfigurationError("retrieval_scope metadata must contain non-empty string values.")
        requested_dataset = value.get("dataset", dataset)
        if not isinstance(requested_dataset, str) or requested_dataset.strip() != dataset:
            raise ConfigurationError("retrieval_scope dataset must match the request dataset.")
        return RetrievalScope(dataset=dataset, document_ids=frozenset(document_ids), predicates=predicates)

    @staticmethod
    def _document_status(document_id: str, dataset: str, version: int, lifecycle: str, chunk_count: int) -> dict[str, object]:
        return {"document_id": document_id, "dataset": dataset, "version": version, "lifecycle": lifecycle, "chunk_count": chunk_count}

    @staticmethod
    def _audit_event(event: object) -> dict[str, object]:
        return {"event_type": getattr(event, "event_type", "unknown"), "outcome": getattr(event, "outcome", "unknown"), "occurred_at": getattr(event, "occurred_at", "").isoformat() if getattr(event, "occurred_at", None) else None}

    @staticmethod
    def _required_text(payload: dict[str, object], name: str, minimum: int, maximum: int) -> str:
        return FrontendApiService._required_nonempty(payload.get(name), name, maximum, minimum)

    @staticmethod
    def _optional_text(payload: dict[str, object], name: str, maximum: int) -> str | None:
        value = payload.get(name)
        if value is None:
            return None
        return FrontendApiService._required_nonempty(value, name, maximum)

    @staticmethod
    def _required_nonempty(value: object, name: str, maximum: int, minimum: int = 1) -> str:
        if not isinstance(value, str) or not minimum <= len(value.strip()) <= maximum:
            raise ConfigurationError(f"{name} is required and has an invalid length.")
        return value.strip()

    @staticmethod
    def _positive_int(value: object, name: str, maximum: int = 1_000_000) -> int:
        if not isinstance(value, int) or isinstance(value, bool) or not 1 <= value <= maximum:
            raise ConfigurationError(f"{name} must be a positive integer.")
        return value

    @staticmethod
    def _string_sequence(value: object, name: str = "dataset_scope", allow_empty: bool = False) -> tuple[str, ...]:
        if not isinstance(value, list) or any(not isinstance(item, str) or not item.strip() for item in value):
            raise ConfigurationError(f"{name} must be a list of non-empty strings.")
        if not value and not allow_empty and name != "dataset_scope":
            raise ConfigurationError(f"{name} must not be empty.")
        return tuple(item.strip() for item in value)

    @staticmethod
    def _security_metadata(value: object) -> dict[str, str]:
        """Translate admin-supplied access attributes into Document.security_metadata.

        Accepted keys: allowed_roles, allowed_departments, labels (lists of
        strings) and required_clearance ("L0".."L4"). Policy assignment still
        applies the classifier floor, so clearance can be raised but not lowered.
        """
        if value is None:
            return {}
        if not isinstance(value, dict):
            raise ConfigurationError("access must be an object.")
        unknown = set(value) - {"allowed_roles", "allowed_departments", "labels", "required_clearance"}
        if unknown:
            raise ConfigurationError("access contains unsupported field(s): " + ", ".join(sorted(unknown)) + ".")
        result: dict[str, str] = {}
        for key, target in (("allowed_roles", "allowed_roles"), ("allowed_departments", "allowed_departments"), ("labels", "security_labels")):
            items = FrontendApiService._string_sequence(value.get(key, []), key, allow_empty=True)
            if any("," in item or ";" in item for item in items):
                raise ConfigurationError(f"{key} values must not contain commas or semicolons.")
            if items:
                result[target] = ",".join(sorted(set(items)))
        clearance = value.get("required_clearance")
        if clearance not in (None, ""):
            if not isinstance(clearance, str) or clearance.strip().upper() not in ClearanceLevel.__members__:
                raise ConfigurationError("required_clearance must be one of L0, L1, L2, L3, L4.")
            result["required_clearance"] = clearance.strip().upper()
        return result

    @staticmethod
    def _string_mapping(value: object) -> dict[str, str]:
        if not isinstance(value, dict) or any(not isinstance(key, str) or not isinstance(item, str) for key, item in value.items()):
            raise ConfigurationError("metadata must be a string mapping.")
        return dict(value)
