"""Policy Information Point for validated authorization inputs."""

from __future__ import annotations

from typing import Mapping

from hp_rag.core.models import LifecycleStatus, Policy, PolicyContext, User, DocumentChunk
from hp_rag.core.exceptions import PolicyEvaluationError


class PolicyInformationPoint:
    """Collects policy inputs without making an allow or deny decision."""

    _required_request_attributes = frozenset({"purpose", "dataset"})

    def collect(
        self,
        user: User,
        resource: DocumentChunk,
        request_attributes: Mapping[str, str],
        policy: Policy | None,
    ) -> PolicyContext:
        if not user.is_active:
            raise PolicyEvaluationError("An inactive identity cannot supply policy attributes.")
        if not resource.dataset or not resource.document_id or not resource.chunk_id:
            raise PolicyEvaluationError("Resource identity attributes are incomplete.")
        missing = self._required_request_attributes.difference(request_attributes)
        if missing:
            raise PolicyEvaluationError("Required request attributes are unavailable.")
        if not all(request_attributes[name].strip() for name in self._required_request_attributes):
            raise PolicyEvaluationError("Required request attributes must not be empty.")
        if request_attributes["dataset"] != resource.dataset:
            raise PolicyEvaluationError("Request dataset does not match the target resource.")
        return PolicyContext(
            user=user,
            resource=resource,
            request_attributes=dict(request_attributes),
            policy=policy,
        )
