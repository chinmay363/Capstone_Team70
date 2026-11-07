"""Explicit protected-runtime composition for the HP-RAG security boundary."""

from __future__ import annotations

from dataclasses import dataclass
from hp_rag.config.settings import Settings
from hp_rag.audit import AuditIntegrityService, AuditService, FileAuditRepository, MonitoringService, ObservabilityService
from hp_rag.deletion import DeletionService, FileDeletionOperationRepository
from hp_rag.continual import ContinualLearningService, FileContinualOperationRepository, FileDocumentVersionRepository
from hp_rag.datasets import default_dataset_registry
from hp_rag.domain.models import PrivacyBudget, PrivacyLevel
from hp_rag.embeddings import EmbeddingService, OllamaEmbeddingProvider
from hp_rag.encryption import CPABEPolicyTranslator, EncryptedChunkStorageService, MinioEncryptedChunkRepository, OpenABECommandProvider
from hp_rag.exceptions import ConfigurationError
from hp_rag.generation import GenerationService, OllamaLLMProvider, ResponsePrivacyService
from hp_rag.he import CKKSContextStore, TenSEALCKKSProvider
from hp_rag.identity import HMACTokenCodec, IAMService, UserRepository
from hp_rag.ingestion import DocumentIngestionService
from hp_rag.kma import KeyManagementService, LocalFileMasterKeyProvider, ProtectedKeyRepository
from hp_rag.policy import AuthorizationGrantIssuer, PolicyEnforcementPoint, PolicyInformationPoint, PolicyRepository, RuleBasedPolicyEngine
from hp_rag.privacy import AdaptiveEmbeddingPrivacyConfiguration, EmbeddingPrivacyConfiguration, EmbeddingPrivacyService, OpenDPEmbeddingPrivacyProvider, OpenDPOutputPrivacyProvider, OpenDPHETrackPrivacy, OpenDPQueryVectorPrivacy, OutputPrivacyConfiguration, PrivacyBudgetManager, ProtectedEmbeddingAttestor
from hp_rag.query_protection import QueryProtectionService
from hp_rag.retrieval import BM25LexicalIndex, ContextReconstructionService, HybridRetrievalConfig, SecureRetrievalService
from hp_rag.reranking import AuthorizationSafeReranker, RerankingConfiguration, SentenceTransformersCrossEncoderReranker
from hp_rag.vector_index import CKKSEncryptedVectorIndex, FaissProtectedVectorIndex
from pathlib import Path


@dataclass(frozen=True, slots=True)
class RuntimeSecrets:
    """Secret material injected from a deployment secret provider, never Settings."""

    iam_signing_key: bytes
    authorization_capability_key: bytes
    dp_attestation_key: bytes
    query_reference_key: bytes
    minio_access_key: str | None = None
    minio_secret_key: str | None = None
    audit_pseudonymization_key: bytes | None = None


@dataclass(frozen=True, slots=True)
class ProtectedRuntime:
    """Composed services for protected indexing and retrieval operations."""

    iam: IAMService
    policies: PolicyRepository
    pep: PolicyEnforcementPoint
    storage: EncryptedChunkStorageService
    embeddings: EmbeddingService
    privacy: EmbeddingPrivacyService
    index: FaissProtectedVectorIndex
    lexical_index: BM25LexicalIndex | None
    retrieval: SecureRetrievalService
    context_reconstruction: ContextReconstructionService
    response_privacy: ResponsePrivacyService
    generation: GenerationService
    deletion: DeletionService
    continual_learning: ContinualLearningService
    observability: ObservabilityService
    encrypted_index: CKKSEncryptedVectorIndex | None = None


class ProtectedRuntimeFactory:
    """Builds protected mode only when real provider configuration is complete."""

    @staticmethod
    def create(
        settings: Settings,
        secrets: RuntimeSecrets,
        users: UserRepository,
        protected_keys: ProtectedKeyRepository,
        minio_client: object | None = None,
        policies: PolicyRepository | None = None,
        ingestion: DocumentIngestionService | None = None,
        vector_index: FaissProtectedVectorIndex | None = None,
        encrypted_index_directory: Path | None = None,
    ) -> ProtectedRuntime:
        if settings.ablation_variant:
            raise ConfigurationError(
                "HP_RAG_ABLATION_VARIANT is experiment-only and cannot compose the protected runtime."
            )
        if not settings.protected_mode:
            raise ConfigurationError("Protected runtime composition requires HP_RAG_PROTECTED_MODE=true.")
        if settings.storage_provider != "minio":
            raise ConfigurationError("Protected runtime requires HP_RAG_STORAGE_PROVIDER=minio.")
        if settings.he_provider.strip().lower() != "tenseal":
            raise ConfigurationError("Protected runtime requires HP_RAG_HE_PROVIDER=tenseal.")
        if not all((settings.openabe_image, settings.openabe_authority_directory, settings.minio_bucket, settings.minio_endpoint)):
            raise ConfigurationError("Protected runtime requires OpenABE and MinIO configuration.")
        if not settings.ollama_base_url or not settings.embedding_model or not settings.ollama_model:
            raise ConfigurationError("Protected runtime requires configured Ollama embedding and generation models.")
        if settings.dp_output_epsilon > settings.dp_output_budget_epsilon:
            raise ConfigurationError("Protected runtime output privacy budget must fund one output operation.")
        if not secrets.audit_pseudonymization_key:
            raise ConfigurationError("Protected runtime requires an injected audit pseudonymization key.")
        if policies is None:
            raise ConfigurationError("Protected runtime requires an injected assigned-policy repository.")
        if not isinstance(ingestion, DocumentIngestionService):
            raise ConfigurationError("Protected runtime requires an injected protected ingestion service.")
        dataset_adapter = default_dataset_registry().create(settings.dataset_name, settings.dataset_root)
        audit = AuditService(AuditIntegrityService(FileAuditRepository(settings.audit_log_path)), secrets.audit_pseudonymization_key)
        observability = ObservabilityService(audit, MonitoringService())
        grants = AuthorizationGrantIssuer(secrets.authorization_capability_key)
        pep = PolicyEnforcementPoint(PolicyInformationPoint(), RuleBasedPolicyEngine(), grants, observability)
        master_keys = LocalFileMasterKeyProvider(settings.storage_root / "kma" / "master.key")
        kma = KeyManagementService(
            master_keys,
            protected_keys,
            grants,
            observability,
        )
        abe = OpenABECommandProvider(
            settings.openabe_image,
            settings.openabe_authority_directory,
        )
        storage = EncryptedChunkStorageService(
            kma,
            MinioEncryptedChunkRepository(
                minio_client or ProtectedRuntimeFactory._minio_client(settings, secrets),
                settings.minio_bucket,
                settings.minio_prefix,
            ),
            abe,
            CPABEPolicyTranslator(),
            protected_mode=True,
            observability=observability,
        )
        iam = IAMService(
            users,
            HMACTokenCodec(secrets.iam_signing_key, settings.iam_token_issuer, settings.iam_token_ttl),
            observability,
        )
        embeddings = EmbeddingService(
            OllamaEmbeddingProvider(settings.ollama_base_url, settings.embedding_model, settings.embedding_dimension)
        )
        configuration = EmbeddingPrivacyConfiguration(
            settings.dp_embedding_epsilon,
            settings.dp_embedding_delta,
            settings.dp_embedding_clipping_bound,
            settings.dp_embedding_sensitivity,
        )
        adaptive = AdaptiveEmbeddingPrivacyConfiguration({level: configuration for level in PrivacyLevel})
        attestor = ProtectedEmbeddingAttestor(secrets.dp_attestation_key)
        privacy = EmbeddingPrivacyService(
            OpenDPEmbeddingPrivacyProvider(settings.dp_embedding_clipping_bound, settings.dp_embedding_sensitivity),
            PrivacyBudgetManager((
                PrivacyBudget(
                    f"embedding:{settings.dataset_name}",
                    "embedding",
                    settings.dp_embedding_budget_epsilon,
                    delta_limit=0.0,
                ),
            ), observability),
            adaptive,
            attestor,
        )
        dimension = settings.embedding_dimension
        if dimension is None:
            raise ConfigurationError("Protected runtime requires HP_RAG_EMBEDDING_DIMENSION for FAISS and CKKS.")
        index = vector_index or FaissProtectedVectorIndex(dimension, attestor)
        lexical_index = BM25LexicalIndex() if settings.retrieval_bm25_enabled else None
        # The CKKS context is persisted (secret key wrapped under the KMA master
        # key) whenever the encrypted vector index is persisted, so stored
        # ciphertexts remain decryptable-by-score after a restart.
        if encrypted_index_directory is not None:
            he_provider = CKKSContextStore(encrypted_index_directory / "ckks_context.json", master_keys).load_or_create(dimension)
        else:
            he_provider = TenSEALCKKSProvider(dimension)
        # The encrypted index (and so ingestion) gets only the public-key
        # scorer; the secret key stays with he_provider.key_holder.
        encrypted_index = CKKSEncryptedVectorIndex(he_provider.scorer, encrypted_index_directory)
        retrieval = SecureRetrievalService(
            QueryProtectionService(
                secrets.query_reference_key,
                vector_privacy=OpenDPQueryVectorPrivacy(
                    settings.dp_query_epsilon, settings.dp_embedding_clipping_bound, settings.dp_embedding_sensitivity,
                ) if settings.dp_query_vector_enabled else None,
            ),
            index,
            he_provider,
            observability=observability,
            lexical_index=lexical_index,
            configuration=HybridRetrievalConfig(
                dense_enabled=settings.retrieval_dense_enabled,
                bm25_enabled=settings.retrieval_bm25_enabled,
                metadata_filtering_enabled=settings.retrieval_metadata_filtering_enabled,
                pre_search_policy_enabled=settings.retrieval_pre_search_policy_enabled,
                he_full_scan_max_chunks=settings.he_full_scan_max_chunks,
                dense_k=settings.retrieval_dense_k,
                lexical_k=settings.retrieval_lexical_k,
                fused_k=settings.retrieval_fused_k,
                fusion_strategy=settings.retrieval_fusion_strategy,
                dense_weight=settings.retrieval_dense_weight,
                lexical_weight=settings.retrieval_lexical_weight,
                rrf_rank_constant=settings.retrieval_rrf_rank_constant,
            ),
            encrypted_index=encrypted_index,
        )
        deletion_operations = FileDeletionOperationRepository(settings.storage_root / "deletion" / "operations.json")
        versions = FileDocumentVersionRepository(settings.storage_root / "continual" / "versions.json")
        continual_operations = FileContinualOperationRepository(settings.storage_root / "continual" / "operations.json")
        context_reconstruction = ContextReconstructionService(iam, retrieval, pep, storage, policies, observability, deletion_operations, versions)
        response_privacy = ResponsePrivacyService(
            OpenDPOutputPrivacyProvider(),
            PrivacyBudgetManager((
                PrivacyBudget(
                    f"output:{settings.dataset_name}",
                    "output",
                    settings.dp_output_budget_epsilon,
                    delta_limit=0.0,
                ),
            ), observability),
            OutputPrivacyConfiguration(
                settings.dp_output_epsilon,
                settings.output_privacy_max_iterations,
                settings.output_privacy_max_response_characters,
            ),
            observability=observability,
        )
        reranking = None
        if settings.reranking_enabled:
            reranking = AuthorizationSafeReranker(
                RerankingConfiguration(
                    enabled=True,
                    model=settings.reranking_model,
                    top_k=settings.reranking_top_k,
                    allow_fallback=settings.reranking_allow_fallback,
                ),
                SentenceTransformersCrossEncoderReranker(settings.reranking_model or ""),
            )
        generation = GenerationService(
            context_reconstruction,
            OllamaLLMProvider(settings.ollama_base_url, settings.ollama_model),
            response_privacy,
            observability,
            reranker=reranking,
            citation_metadata_builder=dataset_adapter.build_citation_metadata,
        )
        deletion = DeletionService(
            iam,
            pep,
            policies,
            storage,
            index,
            kma,
            deletion_operations,
            observability,
            lexical_index=lexical_index,
            encrypted_index=encrypted_index,
        )
        continual_learning = ContinualLearningService(
            iam, ingestion, pep, policies, storage, embeddings, privacy, index, kma,
            versions, continual_operations, deletion_operations, observability,
            secrets.audit_pseudonymization_key,
            lexical_index=lexical_index,
            encrypted_index=encrypted_index,
            he_track_privacy=OpenDPHETrackPrivacy(
                settings.dp_he_epsilon, settings.dp_embedding_clipping_bound, settings.dp_embedding_sensitivity,
            ) if settings.dp_he_epsilon is not None else None,
        )
        return ProtectedRuntime(iam, policies, pep, storage, embeddings, privacy, index, lexical_index, retrieval, context_reconstruction, response_privacy, generation, deletion, continual_learning, observability, encrypted_index)

    @staticmethod
    def _minio_client(settings: Settings, secrets: RuntimeSecrets) -> object:
        if not secrets.minio_access_key or not secrets.minio_secret_key:
            raise ConfigurationError("Protected runtime requires injected MinIO credentials.")
        try:
            from minio import Minio
        except ImportError as exc:
            raise ConfigurationError("The configured protected runtime requires the MinIO Python dependency.") from exc
        return Minio(
            settings.minio_endpoint or "",
            access_key=secrets.minio_access_key,
            secret_key=secrets.minio_secret_key,
            secure=settings.minio_secure,
        )
