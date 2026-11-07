"""Environment-backed configuration with no embedded credentials or keys."""

from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from typing import Mapping

from hp_rag.core.exceptions import ConfigurationError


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


def _read_optional_he_epsilon(value: str) -> float | None:
    """HE-track DP epsilon; "off"/"none"/"0" stores exact vectors (ablation)."""
    normalized = value.strip().lower()
    if normalized in {"off", "none", "0", ""}:
        return None
    return _read_positive_float("HP_RAG_DP_HE_EPSILON", value)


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
    openabe_image: str | None
    openabe_authority_directory: str | None
    iam_token_issuer: str
    iam_token_ttl: timedelta
    iam_token_signing_key_reference: str | None
    application_port: int
    ablation_variant: str | None
    retrieval_dense_enabled: bool
    retrieval_bm25_enabled: bool
    retrieval_metadata_filtering_enabled: bool
    retrieval_fusion_strategy: str
    retrieval_dense_k: int
    retrieval_lexical_k: int
    retrieval_fused_k: int
    retrieval_dense_weight: float
    retrieval_lexical_weight: float
    retrieval_rrf_rank_constant: int
    reranking_enabled: bool
    reranking_model: str | None
    reranking_top_k: int
    reranking_allow_fallback: bool
    calculation_enabled: bool
    financebench_source_mode: str
    evaluation_global_retrieval: bool
    evaluation_document_scoped_retrieval: bool
    dp_query_vector_enabled: bool = True
    retrieval_pre_search_policy_enabled: bool = True
    dp_he_epsilon: float | None = None
    he_full_scan_max_chunks: int = 0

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
                "HP_RAG_DP_EMBEDDING_SENSITIVITY",
                # Default: replace-one L1 sensitivity, 2 x the L1 clipping bound.
                source.get("HP_RAG_DP_EMBEDDING_SENSITIVITY", str(2 * float(source.get("HP_RAG_DP_EMBEDDING_CLIPPING_BOUND", "1.0") or "1.0"))),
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
            openabe_image=source.get("HP_RAG_OPENABE_IMAGE"),
            openabe_authority_directory=source.get("HP_RAG_OPENABE_AUTHORITY_DIRECTORY"),
            iam_token_issuer=source.get("HP_RAG_IAM_TOKEN_ISSUER", "hp-rag-local"),
            iam_token_ttl=timedelta(seconds=iam_ttl_seconds),
            iam_token_signing_key_reference=source.get("HP_RAG_IAM_TOKEN_SIGNING_KEY_REFERENCE"),
            application_port=port,
            ablation_variant=source.get("HP_RAG_ABLATION_VARIANT") or None,
            he_full_scan_max_chunks=int(source.get("HP_RAG_HE_FULL_SCAN_MAX_CHUNKS", "0") or "0"),
            dp_he_epsilon=_read_optional_he_epsilon(source.get("HP_RAG_DP_HE_EPSILON", "off")),
            retrieval_pre_search_policy_enabled=_read_bool("HP_RAG_RETRIEVAL_PRE_SEARCH_POLICY_ENABLED", source.get("HP_RAG_RETRIEVAL_PRE_SEARCH_POLICY_ENABLED", "true")),
            dp_query_vector_enabled=_read_bool("HP_RAG_DP_QUERY_VECTOR_ENABLED", source.get("HP_RAG_DP_QUERY_VECTOR_ENABLED", "true")),
            retrieval_dense_enabled=_read_bool("HP_RAG_RETRIEVAL_DENSE_ENABLED", source.get("HP_RAG_RETRIEVAL_DENSE_ENABLED", "true")),
            retrieval_bm25_enabled=_read_bool("HP_RAG_RETRIEVAL_BM25_ENABLED", source.get("HP_RAG_RETRIEVAL_BM25_ENABLED", "true")),
            retrieval_metadata_filtering_enabled=_read_bool("HP_RAG_RETRIEVAL_METADATA_FILTERING_ENABLED", source.get("HP_RAG_RETRIEVAL_METADATA_FILTERING_ENABLED", "true")),
            retrieval_fusion_strategy=source.get("HP_RAG_RETRIEVAL_FUSION_STRATEGY", "reciprocal_rank_fusion").strip(),
            retrieval_dense_k=_read_optional_positive_int("HP_RAG_RETRIEVAL_DENSE_K", source.get("HP_RAG_RETRIEVAL_DENSE_K", "25")) or 25,
            retrieval_lexical_k=_read_optional_positive_int("HP_RAG_RETRIEVAL_LEXICAL_K", source.get("HP_RAG_RETRIEVAL_LEXICAL_K", "20")) or 20,
            retrieval_fused_k=_read_optional_positive_int("HP_RAG_RETRIEVAL_FUSED_K", source.get("HP_RAG_RETRIEVAL_FUSED_K", "20")) or 20,
            retrieval_dense_weight=_read_positive_float("HP_RAG_RETRIEVAL_DENSE_WEIGHT", source.get("HP_RAG_RETRIEVAL_DENSE_WEIGHT", "1.0")),
            retrieval_lexical_weight=_read_positive_float("HP_RAG_RETRIEVAL_LEXICAL_WEIGHT", source.get("HP_RAG_RETRIEVAL_LEXICAL_WEIGHT", "1.0")),
            retrieval_rrf_rank_constant=_read_optional_positive_int("HP_RAG_RETRIEVAL_RRF_RANK_CONSTANT", source.get("HP_RAG_RETRIEVAL_RRF_RANK_CONSTANT", "60")) or 60,
            reranking_enabled=_read_bool("HP_RAG_RERANKING_ENABLED", source.get("HP_RAG_RERANKING_ENABLED", "false")),
            reranking_model=source.get("HP_RAG_RERANKING_MODEL") or None,
            reranking_top_k=_read_optional_positive_int("HP_RAG_RERANKING_TOP_K", source.get("HP_RAG_RERANKING_TOP_K", "5")) or 5,
            reranking_allow_fallback=_read_bool("HP_RAG_RERANKING_ALLOW_FALLBACK", source.get("HP_RAG_RERANKING_ALLOW_FALLBACK", "false")),
            calculation_enabled=_read_bool("HP_RAG_CALCULATION_ENABLED", source.get("HP_RAG_CALCULATION_ENABLED", "false")),
            financebench_source_mode=source.get("HP_RAG_FINANCEBENCH_SOURCE_MODE", "evidence").strip().lower(),
            evaluation_global_retrieval=_read_bool("HP_RAG_EVALUATION_GLOBAL_RETRIEVAL", source.get("HP_RAG_EVALUATION_GLOBAL_RETRIEVAL", "true")),
            evaluation_document_scoped_retrieval=_read_bool("HP_RAG_EVALUATION_DOCUMENT_SCOPED_RETRIEVAL", source.get("HP_RAG_EVALUATION_DOCUMENT_SCOPED_RETRIEVAL", "true")),
        )
        if not settings.dataset_name:
            raise ConfigurationError("HP_RAG_DATASET must not be empty.")
        if settings.dp_embedding_sensitivity < 2 * settings.dp_embedding_clipping_bound:
            # Two L1-clipped vectors can differ by up to 2 x clip, so a smaller
            # sensitivity would understate the real epsilon by that factor.
            raise ConfigurationError(
                "HP_RAG_DP_EMBEDDING_SENSITIVITY must be at least 2 x HP_RAG_DP_EMBEDDING_CLIPPING_BOUND "
                "(replace-one L1 sensitivity); leave it unset to use that default."
            )
        if settings.financebench_source_mode not in {"evidence", "pdf", "auto"}:
            raise ConfigurationError("HP_RAG_FINANCEBENCH_SOURCE_MODE must be evidence, pdf, or auto.")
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
