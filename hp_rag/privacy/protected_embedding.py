"""Attested DP-protected embedding representation for vector indexing."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
from dataclasses import dataclass

from hp_rag.domain.models import Embedding, PrivacyOperation
from hp_rag.exceptions import ConfigurationError


@dataclass(frozen=True, slots=True)
class ProtectedEmbedding:
    """An embedding whose DP provenance is verified by the indexing boundary."""

    embedding: Embedding
    privacy_operation: PrivacyOperation
    attestation: str

    @property
    def metadata(self):
        return self.embedding.metadata

    @property
    def values(self) -> tuple[float, ...]:
        return self.embedding.values


class ProtectedEmbeddingAttestor:
    """Issues HMAC attestations after trusted DP processing and verifies them at FAISS."""

    def __init__(self, signing_key: bytes) -> None:
        if len(signing_key) < 32:
            raise ConfigurationError("DP embedding attestation key must contain at least 32 bytes.")
        self._signing_key = signing_key

    def attest(self, embedding: Embedding, operation: PrivacyOperation) -> ProtectedEmbedding:
        if embedding.metadata.privacy_operation_id != operation.operation_id:
            raise ConfigurationError("DP embedding metadata must reference its privacy operation.")
        return ProtectedEmbedding(embedding, operation, self._sign(embedding, operation))

    def verify(self, protected: ProtectedEmbedding) -> None:
        if protected.embedding.metadata.privacy_operation_id != protected.privacy_operation.operation_id:
            raise ConfigurationError("DP embedding operation reference is inconsistent.")
        if protected.privacy_operation.operation_type != "opendp_vector_laplace":
            raise ConfigurationError("FAISS accepts only verified DP embedding operations.")
        if not hmac.compare_digest(self._sign(protected.embedding, protected.privacy_operation), protected.attestation):
            raise ConfigurationError("DP embedding attestation is invalid.")

    def _sign(self, embedding: Embedding, operation: PrivacyOperation) -> str:
        payload = {
            "vector_id": embedding.metadata.vector_id,
            "chunk_id": embedding.metadata.chunk_id,
            "dataset": embedding.metadata.dataset,
            "dimension": embedding.metadata.dimension,
            "values": list(embedding.values),
            "operation_id": operation.operation_id,
            "operation_type": operation.operation_type,
            "epsilon": operation.epsilon,
            "delta": operation.delta,
        }
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return base64.urlsafe_b64encode(hmac.new(self._signing_key, encoded, hashlib.sha256).digest()).decode("ascii")
