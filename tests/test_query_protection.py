"""Tests that protected query metadata never retains raw content."""

import pytest

from hp_rag.domain.models import ClearanceLevel, PrivacyBudget, RetrievalRequest, Role, User
from hp_rag.exceptions import ConfigurationError, PrivacyBudgetExhaustedError
from hp_rag.privacy import PrivacyBudgetManager
from hp_rag.query_protection import ProtectedQuery, QueryProtectionService
from hp_rag.vector_index import FaissProtectedVectorIndex
from hp_rag.privacy import ProtectedEmbeddingAttestor


def request(query: str = "salary details") -> RetrievalRequest:
    user = User("user:1", Role("researcher"), "research", ClearanceLevel.L1, frozenset({"enron"}), "research", "active")
    return RetrievalRequest("request:1", user, query, "enron", "research", 3)


def test_query_reference_is_deterministic_keyed_and_non_content() -> None:
    service = QueryProtectionService(b"k" * 32)
    protected = service.protect(request())
    assert protected.query_reference == service.protect(request()).query_reference
    assert "salary" not in repr(protected)
    assert "query" not in {field.name for field in __import__("dataclasses").fields(ProtectedQuery)}


def test_query_budget_is_separate_and_fails_closed() -> None:
    manager = PrivacyBudgetManager((PrivacyBudget("query:enron", "query", 0.5, delta_limit=0.0), PrivacyBudget("embedding:enron", "embedding", 1.0)))
    service = QueryProtectionService(b"k" * 32, manager, epsilon=0.5)
    assert service.protect(request()).privacy_operation_id is not None
    assert manager.available("embedding:enron").epsilon_remaining == 1.0
    with pytest.raises(PrivacyBudgetExhaustedError): service.protect(request("other"))


def test_invalid_query_and_missing_budget_manager_are_denied() -> None:
    with pytest.raises(ConfigurationError): QueryProtectionService(b"k" * 32).protect(request(" "))
    with pytest.raises(PrivacyBudgetExhaustedError): QueryProtectionService(b"k" * 32, epsilon=0.1).protect(request())


def test_candidate_handoff_and_minimized_audit_do_not_leak_query() -> None:
    service = QueryProtectionService(b"k" * 32)
    protected = service.protect(request("private salary details"))
    index = FaissProtectedVectorIndex(2, ProtectedEmbeddingAttestor(b"a" * 32))
    assert service.candidates(protected, (1.0, 0.0), index) == ()
    event = service.audit_event(protected, "accepted")
    assert "private salary" not in repr(event.metadata)
    assert event.metadata["query_reference"] == protected.query_reference
