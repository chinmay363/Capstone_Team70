"""OpenDP vector Laplace for the query embedding and the HE-track vectors."""

from __future__ import annotations

import math
from collections.abc import Sequence

import opendp.prelude as dp

from hp_rag.domain.models import PrivacyOperation
from hp_rag.exceptions import ConfigurationError, ExternalServiceError


class OpenDPQueryVectorPrivacy:
    """Clip the query embedding to an L1 bound and add OpenDP vector Laplace noise.

    This is local DP on the user's side of the search: FAISS and the CKKS
    scorer only ever receive the noised query, so the similarity scores and
    candidate lists they produce are a post-processing of an epsilon-DP
    release of the query embedding. The same clipping bound and sensitivity
    as the stored embeddings keep the two in one geometry.
    """

    mechanism = "opendp_query_vector_laplace"

    def __init__(self, epsilon: float, clipping_bound: float, sensitivity: float) -> None:
        if epsilon <= 0 or clipping_bound <= 0 or sensitivity <= 0:
            raise ConfigurationError("Query DP epsilon, clipping bound, and sensitivity must be greater than zero.")
        self._epsilon = epsilon
        self._clipping_bound = clipping_bound
        self._sensitivity = sensitivity
        dp.enable_features("contrib")

    @property
    def epsilon(self) -> float:
        return self._epsilon

    def privatize(self, request_id: str, values: Sequence[float]) -> tuple[tuple[float, ...], PrivacyOperation]:
        return self.release(f"dp:query:{request_id}", values)

    def release(self, operation_id: str, values: Sequence[float]) -> tuple[tuple[float, ...], PrivacyOperation]:
        clipped = self._clip_l1(tuple(float(value) for value in values))
        try:
            measurement = dp.m.make_laplace(
                dp.vector_domain(dp.atom_domain(T=float, nan=False), size=len(clipped)),
                dp.l1_distance(T=float),
                scale=self._sensitivity / self._epsilon,
            )
            noised = tuple(float(value) for value in measurement(list(clipped)))
            measured = float(measurement.map(self._sensitivity))
        except Exception as exc:
            raise ExternalServiceError("OpenDP failed to protect the query embedding.") from exc
        if not math.isclose(measured, self._epsilon, rel_tol=1e-9, abs_tol=1e-12):
            raise ExternalServiceError("OpenDP query privacy accounting did not match the configured epsilon.")
        return noised, PrivacyOperation(operation_id, self.mechanism, self._epsilon, 0.0)

    def _clip_l1(self, values: tuple[float, ...]) -> tuple[float, ...]:
        if not values or any(not math.isfinite(value) for value in values):
            raise ConfigurationError("Query embeddings must be finite and non-empty for DP protection.")
        norm = sum(abs(value) for value in values)
        if norm <= self._clipping_bound:
            return values
        factor = self._clipping_bound / norm
        return tuple(value * factor for value in values)


class OpenDPHETrackPrivacy(OpenDPQueryVectorPrivacy):
    """Light DP applied to a chunk embedding before CKKS encryption.

    This is the "DP Module -> HE Module" step of the series design: the
    Encrypted Vector Index stores CKKS ciphertexts of an epsilon-DP release,
    so even a leaked CKKS secret key yields only DP-protected vectors. It is a
    separate release from the FAISS one; per chunk, the two compose to
    eps_faiss + eps_he for an attacker who obtains both.
    """

    mechanism = "opendp_he_track_vector_laplace"
