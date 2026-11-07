"""Query minimization and correlation without raw-query persistence."""

from __future__ import annotations

import hashlib
import hmac
from dataclasses import dataclass, field, replace
from typing import Any

from hp_rag.core.models import AuditEvent, CandidateChunk, PrivacyOperation, RetrievalRequest, RetrievalScope
from hp_rag.core.exceptions import ConfigurationError, PrivacyBudgetExhaustedError
from hp_rag.core.protocols import VectorIndexProvider
from hp_rag.privacy.budgets import PrivacyBudgetManager


@dataclass(frozen=True, slots=True)
class ProtectedQuery:
    """Non-content request metadata for audit correlation and later HE handoff."""

    request_id: str
    subject_id: str
    dataset: str
    purpose: str
    top_k: int
    query_reference: str
    privacy_operation_id: str | None
    scope_fingerprint: str = ""
    scope: RetrievalScope | None = None
    # Epsilon of the local DP applied to the query embedding, if any.
    query_vector_epsilon: float | None = None
    # CKKS ciphertext of the (DP-noised) query for encrypted scoring. Excluded
    # from repr/compare; only the key holder can decrypt it.
    encrypted_query: bytes | None = field(default=None, repr=False, compare=False)


class QueryProtectionService:
    """Derive a keyed query reference while leaving plaintext transient only."""

    def __init__(self, reference_key: bytes, budgets: PrivacyBudgetManager | None = None, epsilon: float = 0.0, vector_privacy: Any | None = None) -> None:
        if len(reference_key) < 32:
            raise ConfigurationError("Query reference key must be at least 32 bytes.")
        if epsilon < 0:
            raise ConfigurationError("Query privacy epsilon cannot be negative.")
        self._reference_key, self._budgets, self._epsilon = reference_key, budgets, epsilon
        self._vector_privacy = vector_privacy

    def prepare(self, request: RetrievalRequest, query_vector: tuple[float, ...]) -> tuple[ProtectedQuery, tuple[float, ...]]:
        """Protect the request and return the query vector search may use.

        With query DP configured, the returned vector is the clipped, noised
        release; the exact embedding never reaches FAISS or the CKKS scorer.
        """
        protected = self.protect(request)
        if self._vector_privacy is None:
            return protected, tuple(query_vector)
        noised, operation = self._vector_privacy.privatize(request.request_id, query_vector)
        return replace(
            protected,
            privacy_operation_id=protected.privacy_operation_id or operation.operation_id,
            query_vector_epsilon=operation.epsilon,
        ), noised

    def protect(self, request: RetrievalRequest) -> ProtectedQuery:
        if not request.user.is_active or not request.query.strip() or request.top_k <= 0:
            raise ConfigurationError("An active user, non-empty transient query, and positive top_k are required.")
        reference = hmac.new(self._reference_key, request.query.encode("utf-8"), hashlib.sha256).hexdigest()
        scope_value = request.scope.fingerprint() if request.scope is not None else ""
        scope_fingerprint = hmac.new(self._reference_key, scope_value.encode("utf-8"), hashlib.sha256).hexdigest()
        operation_id = None
        if self._epsilon:
            if self._budgets is None:
                raise PrivacyBudgetExhaustedError("Query privacy budget manager is unavailable.")
            budget_id = f"query:{request.dataset}"
            operation = PrivacyOperation(f"query-reference:{request.request_id}", "query_privacy_reservation", self._epsilon, 0.0)
            self._budgets.consume(budget_id, operation)
            operation_id = operation.operation_id
        return ProtectedQuery(
            request.request_id, request.user.user_id, request.dataset, request.purpose,
            request.top_k, reference, operation_id, scope_fingerprint,
            request.scope,
        )

    def candidates(
        self,
        protected: ProtectedQuery,
        query_vector: tuple[float, ...],
        index: VectorIndexProvider,
        *,
        top_k: int | None = None,
        scope: RetrievalScope | None = None,
        access_filter=None,
    ) -> tuple[CandidateChunk, ...]:
        """Handoff a transient encoded vector to ANN without exposing query text."""
        if not query_vector:
            raise ConfigurationError("A non-empty transient query vector is required.")
        candidate_count = protected.top_k if top_k is None else top_k
        if candidate_count <= 0:
            raise ConfigurationError("A positive protected candidate count is required.")
        if access_filter is None:
            return tuple(index.search(query_vector, candidate_count, scope))
        return tuple(index.search(query_vector, candidate_count, scope, access_filter=access_filter))

    @staticmethod
    def audit_event(protected: ProtectedQuery, outcome: str) -> AuditEvent:
        """Create minimized audit data containing only the opaque query reference."""
        return AuditEvent("query_protection", protected.subject_id, protected.request_id, outcome, metadata={"query_reference": protected.query_reference, "dataset": protected.dataset, "purpose": protected.purpose})
