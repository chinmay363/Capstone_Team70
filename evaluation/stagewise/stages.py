"""Immutable, cumulative stage definitions for research evaluation only."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class Stage(str, Enum):
    E0 = "E0"
    E1 = "E1"
    E2 = "E2"
    E3 = "E3"
    E4 = "E4"
    E5 = "E5"


@dataclass(frozen=True, slots=True)
class StageDefinition:
    stage: Stage
    title: str
    components: dict[str, bool]
    experiment_only: bool
    provider_requirements: tuple[str, ...]


_COMPONENTS = (
    "abe", "encrypted_storage", "kma", "iam", "pip_pdp_pep",
    "authorization_before_decryption", "dp", "protected_faiss",
    "query_protection", "ckks", "reranking", "authorized_generation",
    "pprg", "output_privacy", "citations", "audit", "monitoring",
    "revocation", "deletion", "lifecycle",
)


def _components(*enabled: str) -> dict[str, bool]:
    selected = frozenset(enabled)
    return {name: name in selected for name in _COMPONENTS}


_DEFINITIONS = {
    Stage.E0: StageDefinition(Stage.E0, "Plaintext baseline", _components(), False, ("baseline dependencies",)),
    Stage.E1: StageDefinition(Stage.E1, "Secure storage and access control", _components("abe", "encrypted_storage", "kma", "iam", "pip_pdp_pep", "authorization_before_decryption"), True, ("OpenABE", "encrypted storage provider", "KMA", "IAM/PIP/PDP/PEP")),
    Stage.E2: StageDefinition(Stage.E2, "E1 plus differential privacy", _components("abe", "encrypted_storage", "kma", "iam", "pip_pdp_pep", "authorization_before_decryption", "dp", "protected_faiss", "query_protection"), True, ("OpenABE", "encrypted storage provider", "KMA", "IAM/PIP/PDP/PEP", "OpenDP")),
    Stage.E3: StageDefinition(Stage.E3, "E2 plus CKKS retrieval", _components("abe", "encrypted_storage", "kma", "iam", "pip_pdp_pep", "authorization_before_decryption", "dp", "protected_faiss", "query_protection", "ckks", "reranking"), True, ("OpenABE", "encrypted storage provider", "KMA", "IAM/PIP/PDP/PEP", "OpenDP", "TenSEAL")),
    Stage.E4: StageDefinition(Stage.E4, "E3 plus privacy-preserving generation", _components("abe", "encrypted_storage", "kma", "iam", "pip_pdp_pep", "authorization_before_decryption", "dp", "protected_faiss", "query_protection", "ckks", "reranking", "authorized_generation", "pprg", "output_privacy", "citations"), True, ("OpenABE", "encrypted storage provider", "KMA", "IAM/PIP/PDP/PEP", "OpenDP", "TenSEAL", "Ollama")),
    Stage.E5: StageDefinition(Stage.E5, "Full HP-RAG", _components(*_COMPONENTS), False, ("OpenABE", "encrypted storage provider", "KMA", "IAM/PIP/PDP/PEP", "OpenDP", "TenSEAL", "Ollama", "audit store", "lifecycle services")),
}


def definition_for(stage: Stage | str) -> StageDefinition:
    return _DEFINITIONS[Stage(stage)]


def all_definitions() -> tuple[StageDefinition, ...]:
    return tuple(_DEFINITIONS[stage] for stage in Stage)
