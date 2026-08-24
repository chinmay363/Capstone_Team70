"""Authorization-bound access to privacy-minimized audit evidence."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING

from hp_rag.audit.integrity import AuditIntegrityService
from hp_rag.audit.service import ObservabilityService
from hp_rag.domain.models import AuditEvent, DocumentChunk, Policy

if TYPE_CHECKING:
    from hp_rag.identity.service import IAMService
    from hp_rag.policy.enforcement import PolicyEnforcementPoint


class AuditAccessService:
    """Protect audit reads with the existing IAM and PEP boundaries.

    Audit events are already privacy-minimized and pseudonymous.  This service
    avoids turning that fact into an unauthenticated correlation-data endpoint.
    """

    def __init__(
        self,
        iam: IAMService,
        pep: PolicyEnforcementPoint,
        integrity: AuditIntegrityService,
        observability: ObservabilityService,
    ) -> None:
        self._iam = iam
        self._pep = pep
        self._integrity = integrity
        self._observability = observability

    def read_events(
        self,
        credential: str,
        audit_resource: DocumentChunk,
        request_attributes: Mapping[str, str],
        policy: Policy | None,
    ) -> tuple[AuditEvent, ...]:
        user = self._iam.authenticate(credential)
        grant = self._pep.authorize(user, audit_resource, request_attributes, policy)
        self._observability.record(
            "AUDIT_ACCESS",
            service="audit",
            outcome="success",
            actor_id=user.user_id,
            resource_id=audit_resource.chunk_id,
            metadata={
                "action": "read",
                "policy_id": grant.policy_id,
                "purpose": request_attributes.get("purpose", ""),
                "request_id": request_attributes.get("request_id", ""),
            },
        )
        return self._integrity.iter_events()
