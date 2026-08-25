"""Environment-backed configuration with no embedded credentials or keys."""

from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from typing import Mapping

from hp_rag.exceptions import ConfigurationError


def _read_path(value: str, repository_root: Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else repository_root / path


def _read_positive_float(name: str, value: str) -> float:
    try:
        number = float(value)
    except ValueError as exc:
        raise ConfigurationError(f"{name} must be a number.") from exc
    if number <= 0:
        raise ConfigurationError(f"{name} must be greater than zero.")
    return number


def _read_optional_positive_int(name: str, value: str | None) -> int | None:
    if value is None or not value.strip():
        return None
    try:
        number = int(value)
    except ValueError as exc:
        raise ConfigurationError(f"{name} must be an integer.") from exc
    if number <= 0:
        raise ConfigurationError(f"{name} must be greater than zero.")
    return number


def _read_nonnegative_float(name: str, value: str) -> float:
    try:
        number = float(value)
    except ValueError as exc:
        raise ConfigurationError(f"{name} must be a number.") from exc
    if not 0 <= number < 1:
        raise ConfigurationError(f"{name} must be within [0, 1).")
    return number


def _read_bool(name: str, value: str) -> bool:
    normalized = value.strip().lower()
    if normalized in {"1", "true", "yes"}:
        return True
    if normalized in {"0", "false", "no"}:
        return False
    raise ConfigurationError(f"{name} must be a boolean.")


@dataclass(frozen=True, slots=True)
class Settings:
    """Configuration required by the modular backend.

    Secret values are deliberately not represented here. Production secret
    retrieval belongs to a dedicated key-management provider, not ordinary
    application configuration.
    """

    environment: str
    dataset_name: str
    data_root: Path
    storage_root: Path
    audit_log_path: Path
    ollama_base_url: str | None
    ollama_model: str | None
    embedding_model: str | None
    embedding_dimension: int | None
    dp_embedding_epsilon: float
    dp_embedding_delta: float
    dp_embedding_clipping_bound: float
    dp_embedding_sensitivity: float
    dp_embedding_budget_epsilon: float
    dp_query_epsilon: float
    dp_output_epsilon: float
    dp_output_budget_epsilon: float
    output_privacy_max_iterations: int
    output_privacy_max_response_characters: int
    kma_provider: str
    kma_master_key_reference: str | None
    he_provider: str
    protected_mode: bool
    storage_provider: str
    minio_endpoint: str | None
    minio_bucket: str | None
    minio_prefix: str
    minio_secure: bool
    openabe_root: str | None
    openabe_authority_directory: str | None
    openabe_distribution: str
    iam_token_issuer: str
    iam_token_ttl: timedelta
    iam_token_signing_key_reference: str | None
    application_port: int
    ablation_variant: str | None

    @property
    def dataset_root(self) -> Path:
        return self.data_root / self.dataset_name

    @property
    def dataset_raw_path(self) -> Path:
        return self.dataset_root / "raw"

    @property
    def dataset_processed_path(self) -> Path:
        return self.dataset_root / "processed"

    @classmethod
    def from_environment(
        cls, environment: Mapping[str, str] | None = None, repository_root: Path | None = None
    ) -> "Settings":
        source = os.environ if environment is None else environment
        if source.get("HP_RAG_PERFORMANCE_EXPERIMENT"):
            raise ConfigurationError(
                "HP_RAG_PERFORMANCE_EXPERIMENT is experiment-only and cannot configure a normal runtime."
            )
        root = repository_root or Path(__file__).resolve().parents[2]
        try:
            port = int(source.get("HP_RAG_APPLICATION_PORT", "8000"))
        except ValueError as exc:
            raise ConfigurationError("HP_RAG_APPLICATION_PORT must be an integer.") from exc
        if not 1 <= port <= 65535:
            raise ConfigurationError("HP_RAG_APPLICATION_PORT must be between 1 and 65535.")
        try:
            iam_ttl_seconds = int(source.get("HP_RAG_IAM_TOKEN_TTL_SECONDS", "900"))
        except ValueError as exc:
            raise ConfigurationError("HP_RAG_IAM_TOKEN_TTL_SECONDS must be an integer.") from exc
        if iam_ttl_seconds <= 0:
            raise ConfigurationError("HP_RAG_IAM_TOKEN_TTL_SECONDS must be positive.")

        settings = cls(
            environment=source.get("HP_RAG_ENVIRONMENT", "development"),
            dataset_name=source.get("HP_RAG_DATASET", "enron").strip().lower(),
            data_root=_read_path(source.get("HP_RAG_DATA_ROOT", "data"), root),
            storage_root=_read_path(source.get("HP_RAG_STORAGE_ROOT", "var"), root),
            audit_log_path=_read_path(source.get("HP_RAG_AUDIT_LOG", "var/audit/events.jsonl"), root),
            ollama_base_url=source.get("HP_RAG_OLLAMA_BASE_URL"),
            ollama_model=source.get("HP_RAG_OLLAMA_MODEL"),
            embedding_model=source.get("HP_RAG_EMBEDDING_MODEL"),
            embedding_dimension=_read_optional_positive_int(
                "HP_RAG_EMBEDDING_DIMENSION", source.get("HP_RAG_EMBEDDING_DIMENSION")
            ),
            dp_embedding_epsilon=_read_positive_float(
                "HP_RAG_DP_EMBEDDING_EPSILON", source.get("HP_RAG_DP_EMBEDDING_EPSILON", "1.0")
            ),
            dp_embedding_delta=_read_nonnegative_float(
                "HP_RAG_DP_EMBEDDING_DELTA", source.get("HP_RAG_DP_EMBEDDING_DELTA", "0.0")
            ),
            dp_embedding_clipping_bound=_read_positive_float(
                "HP_RAG_DP_EMBEDDING_CLIPPING_BOUND", source.get("HP_RAG_DP_EMBEDDING_CLIPPING_BOUND", "1.0")
            ),
            dp_embedding_sensitivity=_read_positive_float(
                "HP_RAG_DP_EMBEDDING_SENSITIVITY", source.get("HP_RAG_DP_EMBEDDING_SENSITIVITY", "1.0")
            ),
            dp_embedding_budget_epsilon=_read_positive_float(
                "HP_RAG_DP_EMBEDDING_BUDGET_EPSILON", source.get("HP_RAG_DP_EMBEDDING_BUDGET_EPSILON", "10.0")
            ),
            dp_query_epsilon=_read_positive_float(
                "HP_RAG_DP_QUERY_EPSILON", source.get("HP_RAG_DP_QUERY_EPSILON", "1.0")
            ),
            dp_output_epsilon=_read_positive_float(
                "HP_RAG_DP_OUTPUT_EPSILON", source.get("HP_RAG_DP_OUTPUT_EPSILON", "1.0")
            ),
            dp_output_budget_epsilon=_read_positive_float(
                "HP_RAG_DP_OUTPUT_BUDGET_EPSILON", source.get("HP_RAG_DP_OUTPUT_BUDGET_EPSILON", "10.0")
            ),
            output_privacy_max_iterations=_read_optional_positive_int(
                "HP_RAG_OUTPUT_PRIVACY_MAX_ITERATIONS", source.get("HP_RAG_OUTPUT_PRIVACY_MAX_ITERATIONS", "3")
            ) or 3,
            output_privacy_max_response_characters=_read_optional_positive_int(
                "HP_RAG_OUTPUT_PRIVACY_MAX_RESPONSE_CHARACTERS", source.get("HP_RAG_OUTPUT_PRIVACY_MAX_RESPONSE_CHARACTERS", "4000")
            ) or 4000,
            kma_provider=source.get("HP_RAG_KMA_PROVIDER", "unconfigured"),
            kma_master_key_reference=source.get("HP_RAG_KMA_MASTER_KEY_REFERENCE"),
            he_provider=source.get("HP_RAG_HE_PROVIDER", "unconfigured"),
            protected_mode=_read_bool("HP_RAG_PROTECTED_MODE", source.get("HP_RAG_PROTECTED_MODE", "false")),
            storage_provider=source.get("HP_RAG_STORAGE_PROVIDER", "unconfigured").strip().lower(),
            minio_endpoint=source.get("HP_RAG_MINIO_ENDPOINT"),
            minio_bucket=source.get("HP_RAG_MINIO_BUCKET"),
            minio_prefix=source.get("HP_RAG_MINIO_PREFIX", "hp-rag/chunks"),
            minio_secure=_read_bool("HP_RAG_MINIO_SECURE", source.get("HP_RAG_MINIO_SECURE", "true")),
            openabe_root=source.get("HP_RAG_OPENABE_ROOT"),
            openabe_authority_directory=source.get("HP_RAG_OPENABE_AUTHORITY_DIRECTORY"),
            openabe_distribution=source.get("HP_RAG_OPENABE_DISTRIBUTION", "Ubuntu"),
            iam_token_issuer=source.get("HP_RAG_IAM_TOKEN_ISSUER", "hp-rag-local"),
            iam_token_ttl=timedelta(seconds=iam_ttl_seconds),
            iam_token_signing_key_reference=source.get("HP_RAG_IAM_TOKEN_SIGNING_KEY_REFERENCE"),
            application_port=port,
            ablation_variant=source.get("HP_RAG_ABLATION_VARIANT") or None,
        )
        if not settings.dataset_name:
            raise ConfigurationError("HP_RAG_DATASET must not be empty.")
        return settings

    def ensure_runtime_directories(self) -> None:
        """Create local non-secret directories needed by the foundation."""
        for directory in (
            self.dataset_raw_path,
            self.dataset_processed_path,
            self.storage_root,
            self.audit_log_path.parent,
        ):
            directory.mkdir(parents=True, exist_ok=True)
