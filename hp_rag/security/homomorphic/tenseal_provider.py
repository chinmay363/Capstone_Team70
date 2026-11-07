"""TenSEAL CKKS with the secret key and the encrypted scoring kept apart.

Two roles never share a TenSEAL context object:

* ``CKKSKeyHolder`` (query/trusted side) owns the only secret key. It
  encrypts query vectors and decrypts the final scalar scores.
* ``CKKSEncryptedScorer`` (search side) is built from a *public* context
  serialization: public, Galois and relinearization keys, no secret key. It
  encrypts stored vectors at ingestion and computes encrypted dot products,
  but it cannot decrypt anything.

The two exchange only serialized ciphertexts (bytes), the same messages they
would exchange across a process or network boundary.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

import tenseal as ts

from hp_rag.core.models import CandidateChunk
from hp_rag.core.exceptions import ConfigurationError, ExternalServiceError
from hp_rag.core.protocols import HomomorphicEncryptionProvider

_SCALE = 2**40


def _validate(values: Sequence[float], dimension: int) -> None:
    if len(values) != dimension or any(not isinstance(value, (int, float)) or not math.isfinite(value) for value in values):
        raise ConfigurationError("CKKS vectors must match the configured dimension and be finite.")


class CKKSKeyHolder:
    """Holds the CKKS secret key: encrypts queries and decrypts scores only."""

    def __init__(self, dimension: int, context) -> None:
        if not context.is_private():
            raise ConfigurationError("The CKKS key holder requires a context with a secret key.")
        self._dimension = dimension
        self._context = context

    @classmethod
    def generate(cls, dimension: int, poly_modulus_degree: int = 8192, coefficient_modulus_bits: tuple[int, ...] = (60, 40, 40, 60)) -> "CKKSKeyHolder":
        if dimension <= 0 or dimension > poly_modulus_degree // 2:
            raise ConfigurationError("CKKS dimension must fit the configured slot count.")
        context = ts.context(ts.SCHEME_TYPE.CKKS, poly_modulus_degree, -1, list(coefficient_modulus_bits))
        context.global_scale = _SCALE
        context.generate_galois_keys()
        context.generate_relin_keys()
        return cls(dimension, context)

    @classmethod
    def from_secret_context(cls, dimension: int, serialized: bytes) -> "CKKSKeyHolder":
        if dimension <= 0:
            raise ConfigurationError("CKKS dimension must be positive.")
        try:
            context = ts.context_from(serialized)
            if not context.has_secret_key():
                raise ValueError("context has no secret key")
            context.global_scale = _SCALE
            # Evaluation keys are regenerated rather than stored, keeping the
            # wrapped secret context small.
            context.generate_galois_keys()
            context.generate_relin_keys()
        except Exception as exc:
            raise ConfigurationError("Stored CKKS context could not be restored.") from exc
        return cls(dimension, context)

    @property
    def dimension(self) -> int:
        return self._dimension

    def secret_context_bytes(self) -> bytes:
        """Serialize with the secret key; the caller must wrap/protect it."""
        return self._context.serialize(save_public_key=True, save_secret_key=True, save_galois_keys=False, save_relin_keys=False)

    def public_context_bytes(self) -> bytes:
        """Everything the scorer needs (public + evaluation keys), no secret key."""
        return self._context.serialize(save_public_key=True, save_secret_key=False, save_galois_keys=True, save_relin_keys=True)

    def encrypt_query(self, values: Sequence[float]) -> bytes:
        _validate(values, self._dimension)
        return ts.ckks_vector(self._context, list(values)).serialize()

    def decrypt_scores(self, encrypted_scores: Mapping[str, bytes]) -> dict[str, float]:
        scores: dict[str, float] = {}
        for candidate_id, serialized in encrypted_scores.items():
            try:
                values = ts.ckks_vector_from(self._context, serialized).decrypt()
            except Exception as exc:
                raise ExternalServiceError("CKKS score decryption failed.") from exc
            if len(values) != 1 or not math.isfinite(values[0]):
                raise ExternalServiceError("CKKS returned an invalid score.")
            scores[candidate_id] = float(values[0])
        return scores


class CKKSEncryptedScorer:
    """Search-side CKKS evaluator. It has no secret key and cannot decrypt."""

    def __init__(self, dimension: int, public_context: bytes) -> None:
        try:
            context = ts.context_from(public_context)
        except Exception as exc:
            raise ConfigurationError("CKKS public context could not be loaded.") from exc
        if context.is_private() or context.has_secret_key():
            raise ConfigurationError("The encrypted scorer must not receive the CKKS secret key.")
        context.global_scale = _SCALE
        self._dimension = dimension
        self._context = context

    @property
    def holds_secret_key(self) -> bool:
        return self._context.has_secret_key()

    def encrypt_serialized(self, values: Sequence[float]) -> bytes:
        """Public-key encryption of one stored vector (used at ingestion)."""
        _validate(values, self._dimension)
        return ts.ckks_vector(self._context, list(values)).serialize()

    def score(self, encrypted_query: bytes, encrypted_candidates: Mapping[str, bytes]) -> dict[str, bytes]:
        """Encrypted dot products; inputs and outputs are ciphertext bytes."""
        try:
            query = ts.ckks_vector_from(self._context, encrypted_query)
        except Exception as exc:
            raise ExternalServiceError("Encrypted CKKS query could not be loaded.") from exc
        scores: dict[str, bytes] = {}
        for candidate_id, serialized in encrypted_candidates.items():
            try:
                candidate = ts.ckks_vector_from(self._context, serialized)
            except Exception as exc:
                raise ExternalServiceError("Stored CKKS vector could not be loaded.") from exc
            try:
                scores[candidate_id] = query.dot(candidate).serialize()
            except Exception as exc:
                raise ExternalServiceError("CKKS encrypted similarity operation failed.") from exc
        return scores

    def score_vectors(self, encrypted_query: bytes, candidate_vectors: Mapping[str, Sequence[float]]) -> dict[str, bytes]:
        """Encrypt candidates with the public key, then score them encrypted."""
        return self.score(encrypted_query, {candidate_id: self.encrypt_serialized(vector) for candidate_id, vector in candidate_vectors.items()})


class TenSEALCKKSProvider(HomomorphicEncryptionProvider):
    """Coordinates the key holder and the scorer, passing only ciphertext bytes.

    ``key_holder`` and ``scorer`` are separate objects with separate TenSEAL
    contexts; only ``key_holder`` can decrypt. Code that stores or scores
    vectors (the encrypted vector index, ingestion) should be handed
    ``scorer`` alone.
    """

    def __init__(self, dimension: int, poly_modulus_degree: int = 8192, coefficient_modulus_bits: tuple[int, ...] = (60, 40, 40, 60), *, key_holder: CKKSKeyHolder | None = None) -> None:
        self.key_holder = key_holder or CKKSKeyHolder.generate(dimension, poly_modulus_degree, coefficient_modulus_bits)
        self.scorer = CKKSEncryptedScorer(dimension, self.key_holder.public_context_bytes())

    @classmethod
    def from_secret_context(cls, dimension: int, serialized: bytes) -> "TenSEALCKKSProvider":
        return cls(dimension, key_holder=CKKSKeyHolder.from_secret_context(dimension, serialized))

    def secret_context_bytes(self) -> bytes:
        return self.key_holder.secret_context_bytes()

    def encrypt_serialized(self, values: Sequence[float]) -> bytes:
        return self.scorer.encrypt_serialized(values)

    def encrypt_query(self, values: Sequence[float]) -> bytes:
        """Encrypt the query once at the query boundary (key holder only)."""
        return self.key_holder.encrypt_query(values)

    def refine_with_encrypted_query(self, encrypted_query: bytes, encrypted_candidates: Mapping[str, bytes], top_k: int) -> tuple[CandidateChunk, ...]:
        """Score stored ciphertexts against an already encrypted query."""
        if top_k <= 0:
            raise ConfigurationError("CKKS top_k must be positive.")
        return self._ranked(self.key_holder.decrypt_scores(self.scorer.score(encrypted_query, encrypted_candidates)), top_k)

    def refine_encrypted(self, query_vector: Sequence[float], encrypted_candidates: Mapping[str, bytes], top_k: int) -> tuple[CandidateChunk, ...]:
        """Score stored ciphertexts: encrypt query -> score blind -> decrypt scalars."""
        if top_k <= 0:
            raise ConfigurationError("CKKS top_k must be positive.")
        encrypted_query = self.key_holder.encrypt_query(query_vector)
        return self._ranked(self.key_holder.decrypt_scores(self.scorer.score(encrypted_query, encrypted_candidates)), top_k)

    def refine_candidates(self, query_vector: Sequence[float], candidate_vectors: Mapping[str, Sequence[float]], top_k: int) -> tuple[CandidateChunk, ...]:
        """Refine supplied ANN candidates (no stored ciphertexts available)."""
        if top_k <= 0:
            raise ConfigurationError("CKKS top_k must be positive.")
        encrypted_query = self.key_holder.encrypt_query(query_vector)
        return self._ranked(self.key_holder.decrypt_scores(self.scorer.score_vectors(encrypted_query, candidate_vectors)), top_k)

    def rerank(self, query_vector: Sequence[float], candidate_vectors: Mapping[str, Sequence[float]], top_k: int) -> tuple[CandidateChunk, ...]:
        return self.refine_candidates(query_vector, candidate_vectors, top_k)

    @staticmethod
    def _ranked(scores: Mapping[str, float], top_k: int) -> tuple[CandidateChunk, ...]:
        ranked = sorted((CandidateChunk(candidate_id, score, candidate_id) for candidate_id, score in scores.items()), key=lambda item: item.score, reverse=True)
        return tuple(ranked[:top_k])
