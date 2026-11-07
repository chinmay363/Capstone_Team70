"""TenSEAL CKKS provider isolated from FAISS and retrieval orchestration."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

import tenseal as ts

from hp_rag.core.models import CandidateChunk
from hp_rag.core.exceptions import ConfigurationError, ExternalServiceError
from hp_rag.core.protocols import HomomorphicEncryptionProvider


class TenSEALCKKSProvider(HomomorphicEncryptionProvider):
    """Perform CKKS dot-product refinement inside a trusted key-holding boundary.

    TenSEAL uses Microsoft SEAL. This provider owns secret decryption material;
    FAISS and candidate orchestration receive only IDs and never this context.
    """

    def __init__(self, dimension: int, poly_modulus_degree: int = 8192, coefficient_modulus_bits: tuple[int, ...] = (60, 40, 40, 60)) -> None:
        if dimension <= 0 or dimension > poly_modulus_degree // 2:
            raise ConfigurationError("CKKS dimension must fit the configured slot count.")
        self._dimension = dimension
        self._context = ts.context(ts.SCHEME_TYPE.CKKS, poly_modulus_degree, -1, list(coefficient_modulus_bits))
        self._context.global_scale = 2**40
        self._context.generate_galois_keys()
        self._context.generate_relin_keys()

    @classmethod
    def from_secret_context(cls, dimension: int, serialized: bytes) -> "TenSEALCKKSProvider":
        """Restore a provider from a context saved with ``secret_context_bytes``.

        Galois and relinearization keys are regenerated from the secret key
        instead of being stored, which keeps the saved context small.
        """
        provider = cls.__new__(cls)
        try:
            context = ts.context_from(serialized)
            if not context.has_secret_key():
                raise ValueError("context has no secret key")
            context.global_scale = 2**40
            context.generate_galois_keys()
            context.generate_relin_keys()
        except Exception as exc:
            raise ConfigurationError("Stored CKKS context could not be restored.") from exc
        if dimension <= 0:
            raise ConfigurationError("CKKS dimension must be positive.")
        provider._dimension = dimension
        provider._context = context
        return provider

    def secret_context_bytes(self) -> bytes:
        """Serialize the context with its secret key (caller must protect it)."""
        return self._context.serialize(save_public_key=True, save_secret_key=True, save_galois_keys=False, save_relin_keys=False)

    def encrypt_serialized(self, values: Sequence[float]) -> bytes:
        """Encrypt one vector for storage in the encrypted vector index."""
        return self.encrypt(values).serialize()

    def refine_encrypted(
        self,
        query_vector: Sequence[float],
        encrypted_candidates: Mapping[str, bytes],
        top_k: int,
    ) -> tuple[CandidateChunk, ...]:
        """Score stored candidate ciphertexts against an encrypted query.

        Candidate vectors are never decrypted; only the scalar dot-product
        result is, inside this key-holding provider.
        """
        if top_k <= 0:
            raise ConfigurationError("CKKS top_k must be positive.")
        encrypted_query = self.encrypt(query_vector)
        scores = []
        for candidate_id, serialized in encrypted_candidates.items():
            try:
                candidate = ts.ckks_vector_from(self._context, serialized)
            except Exception as exc:
                raise ExternalServiceError("Stored CKKS vector could not be loaded.") from exc
            score = self.decrypt_score(self.encrypted_dot(encrypted_query, candidate))
            scores.append(CandidateChunk(candidate_id, score, candidate_id))
        return tuple(sorted(scores, key=lambda item: item.score, reverse=True)[:top_k])

    def encrypt(self, values: Sequence[float]):
        self._validate(values)
        return ts.ckks_vector(self._context, list(values))

    def encrypted_dot(self, encrypted_query, encrypted_candidate) -> object:
        try:
            return encrypted_query.dot(encrypted_candidate)
        except Exception as exc:
            raise ExternalServiceError("CKKS encrypted similarity operation failed.") from exc

    def decrypt_score(self, encrypted_score: object) -> float:
        try:
            values = encrypted_score.decrypt()
        except Exception as exc:
            raise ExternalServiceError("CKKS score decryption failed.") from exc
        if len(values) != 1 or not math.isfinite(values[0]):
            raise ExternalServiceError("CKKS returned an invalid score.")
        return float(values[0])

    def rerank(self, query_vector: Sequence[float], candidate_vectors: Mapping[str, Sequence[float]], top_k: int) -> tuple[CandidateChunk, ...]:
        if top_k <= 0:
            raise ConfigurationError("CKKS top_k must be positive.")
        encrypted_query = self.encrypt(query_vector)
        scores = []
        for candidate_id, vector in candidate_vectors.items():
            score = self.decrypt_score(self.encrypted_dot(encrypted_query, self.encrypt(vector)))
            scores.append(CandidateChunk(candidate_id, score, candidate_id))
        return tuple(sorted(scores, key=lambda item: item.score, reverse=True)[:top_k])

    def refine_candidates(
        self,
        query_vector: Sequence[float],
        candidate_vectors: Mapping[str, Sequence[float]],
        top_k: int,
    ) -> tuple[CandidateChunk, ...]:
        """Refine only the supplied ANN candidate vectors with CKKS arithmetic."""
        return self.rerank(query_vector, candidate_vectors, top_k)

    def _validate(self, values: Sequence[float]) -> None:
        if len(values) != self._dimension or any(not isinstance(value, (int, float)) or not math.isfinite(value) for value in values):
            raise ConfigurationError("CKKS vectors must match the configured dimension and be finite.")
