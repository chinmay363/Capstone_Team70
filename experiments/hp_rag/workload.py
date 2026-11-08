"""Bounded real-provider Phase 21 Enron ablation workload.

This is deliberately an experiment adapter, not a protected runtime factory.
It uses the existing OpenABE, MinIO, Ollama, OpenDP, TenSEAL, KMA, PEP, and
generation implementations and emits only non-content measurements.
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import secrets
import time
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Callable, Sequence
from uuid import uuid4

import faiss
import numpy as np

from hp_rag.classification import ChunkClassificationService, ClassificationPolicy, EntityPIIDetector, PIIDetectionAggregator, RegexPIIDetector, RuleBasedSensitivityClassifier
from hp_rag.domain.models import ClearanceLevel, Document, PrivacyBudget, PrivacyLevel, RetrievalRequest, Role, SensitivityLevel, User
from hp_rag.embeddings import EmbeddingService, OllamaEmbeddingProvider
from hp_rag.encryption import CPABEPolicyTranslator, EncryptedChunkStorageService, MinioEncryptedChunkRepository, OpenABECommandProvider
from hp_rag.exceptions import ConfigurationError
from evaluation.enron import scoring as answer_scoring
from hp_rag.audit import AuditIntegrityService, AuditService, FileAuditRepository, MonitoringService, ObservabilityService
from experiments.hp_rag.ablations import AblationMetric, AblationResult, AblationResultRepository, build_recorded_result
from hp_rag.generation import GenerationService, OllamaLLMProvider, ResponsePrivacyService
from hp_rag.generation.privacy import OutputSanitizer
from hp_rag.he import TenSEALCKKSProvider
from hp_rag.identity import HMACTokenCodec, IAMService, InMemoryUserRepository
from hp_rag.ingestion import ChunkingConfiguration, DocumentIngestionService, TextChunker
from hp_rag.kma import InMemoryProtectedKeyRepository, KeyManagementService, LocalFileMasterKeyProvider
from hp_rag.policy import AuthorizationGrantIssuer, InMemoryPolicyRepository, PolicyAssignmentConfiguration, PolicyAssignmentService, PolicyEnforcementPoint, PolicyInformationPoint, RuleBasedPolicyEngine
from hp_rag.privacy import AdaptiveEmbeddingPrivacyConfiguration, EmbeddingPrivacyConfiguration, EmbeddingPrivacyService, OpenDPEmbeddingPrivacyProvider, OpenDPOutputPrivacyProvider, OutputPrivacyConfiguration, PrivacyBudgetManager, ProtectedEmbeddingAttestor
from hp_rag.query_protection import QueryProtectionService
from hp_rag.privacy.query import OpenDPQueryVectorPrivacy
from hp_rag.retrieval import BM25LexicalIndex, ContextReconstructionService, HybridRetrievalConfig, SecureRetrievalService
from hp_rag.retrieval.vector_index.encrypted_index import EXACT, CKKSEncryptedVectorIndex, unit_vector
from hp_rag.vector_index import FaissProtectedVectorIndex


@dataclass(frozen=True, slots=True)
class WorkloadItem:
    document: Document
    question: str
    answer: str


@dataclass(slots=True)
class WorkloadTelemetry:
    """Numeric timing/size observations for an experiment-only runner.

    The object never receives source text, embeddings, prompts, answers,
    credentials, or keys.  Phase 22 turns these observations into a separate
    append-only performance artifact; Phase 21 results remain unchanged.
    """

    timings: dict[str, list[float]]
    quantities: dict[str, float]
    current_stage: str

    def __init__(self) -> None:
        self.timings = {}
        self.quantities = {}
        self.current_stage = "initialization"

    def record_timing(self, stage: str, seconds: float) -> None:
        self.timings.setdefault(stage, []).append(float(seconds))

    def record_quantity(self, name: str, value: float) -> None:
        self.quantities[name] = float(value)


def unique_workload_documents(workload: Sequence[WorkloadItem]) -> tuple[Document, ...]:
    """Return each protected document once while retaining every query item."""
    documents: dict[tuple[str, str, int], Document] = {}
    for item in workload:
        document = item.document
        identity = (document.dataset, document.document_id, document.version)
        existing = documents.get(identity)
        if existing is None:
            documents[identity] = document
        elif existing != document:
            raise ConfigurationError("Repeated workload document identity has conflicting protected content.")
    return tuple(documents.values())


class _TimedResponsePrivacy:
    """Experiment-only delegate that times the existing PPRG implementation."""

    def __init__(self, delegate: ResponsePrivacyService, telemetry: WorkloadTelemetry) -> None:
        self._delegate = delegate
        self._telemetry = telemetry

    def protect(self, result, authorized_context, dataset):
        started = time.perf_counter()
        try:
            return self._delegate.protect(result, authorized_context, dataset)
        finally:
            self._telemetry.record_timing("pprg_output_privacy", time.perf_counter() - started)


def load_enron_workload(data_dir: Path, sample_size: int, seed: int, max_words: int = 160) -> tuple[WorkloadItem, ...]:
    """Select one QA per source email reproducibly; no source content is written."""
    if sample_size < 1 or max_words < 1:
        raise ConfigurationError("Ablation sample size and maximum words must be positive.")
    documents = {item["doc_id"]: item for item in json.loads((data_dir / "dev_documents.json").read_text(encoding="utf-8"))}
    qa_pairs = list(json.loads((data_dir / "dev_qa.json").read_text(encoding="utf-8")))
    random.Random(seed).shuffle(qa_pairs)
    selected: list[WorkloadItem] = []
    seen: set[str] = set()
    for qa in qa_pairs:
        source_id = qa["gold_doc_id"]
        source = documents.get(source_id)
        if source is None or source_id in seen:
            continue
        words = source["text"].split()[:max_words]
        if not words:
            continue
        opaque_id = hashlib.sha256(source_id.encode("utf-8")).hexdigest()[:24]
        selected.append(WorkloadItem(Document("enron", f"phase21-{opaque_id}", f"enron:{opaque_id}", " ".join(words)), qa["question"], qa["answer"]))
        seen.add(source_id)
        if len(selected) == sample_size:
            break
    if len(selected) != sample_size:
        raise ConfigurationError("The requested bounded Enron workload could not be selected.")
    return tuple(selected)


def workload_question_id(qa: dict[str, object]) -> str:
    """Stable non-content identifier shared with the stagewise evaluator."""
    canonical = "\t".join(str(qa[key]) for key in ("gold_doc_id", "user_id", "question", "answer"))
    return "enron-" + hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:24]


def load_enron_workload_for_question_ids(data_dir: Path, question_ids: Sequence[str], max_words: int = 160) -> tuple[WorkloadItem, ...]:
    """Build the existing bounded protected workload from a stage manifest.

    The manifest contains identifiers only; question and source content remain
    in the existing local data artifacts and are never persisted by the result
    recorder.  This is experiment-only and does not alter runtime ingestion.
    """
    if not question_ids or max_words < 1:
        raise ConfigurationError("A non-empty stagewise manifest and positive max_words are required.")
    documents = {item["doc_id"]: item for item in json.loads((data_dir / "dev_documents.json").read_text(encoding="utf-8"))}
    records = json.loads((data_dir / "dev_qa.json").read_text(encoding="utf-8"))
    by_id = {workload_question_id(item): item for item in records}
    selected: list[WorkloadItem] = []
    for question_id in question_ids:
        qa = by_id.get(question_id)
        if qa is None: raise ConfigurationError("Stagewise manifest references an unavailable Enron question.")
        source = documents.get(qa["gold_doc_id"])
        if source is None: raise ConfigurationError("Stagewise manifest references an unavailable Enron document.")
        words = source["text"].split()[:max_words]
        if not words: raise ConfigurationError("Stagewise manifest references an empty Enron document.")
        opaque_id = hashlib.sha256(str(qa["gold_doc_id"]).encode("utf-8")).hexdigest()[:24]
        selected.append(WorkloadItem(Document("enron", f"phase21-{opaque_id}", f"enron:{opaque_id}", " ".join(words)), str(qa["question"]), str(qa["answer"])))
    return tuple(selected)


def _ingestion() -> DocumentIngestionService:
    classifier = ChunkClassificationService(
        PIIDetectionAggregator((RegexPIIDetector(), EntityPIIDetector()), 0.8),
        RuleBasedSensitivityClassifier(ClassificationPolicy(0.9, frozenset({"identifier"}), frozenset({"confidential"}), frozenset(), {level: PrivacyLevel(level.value) for level in SensitivityLevel})),
    )
    assignment = PolicyAssignmentService(PolicyAssignmentConfiguration(
        {SensitivityLevel.LOW: ClearanceLevel.L1, SensitivityLevel.MEDIUM: ClearanceLevel.L2, SensitivityLevel.HIGH: ClearanceLevel.L3},
        frozenset({"researcher"}), frozenset({"research"}), "research", "phase21",
    ))
    return DocumentIngestionService(TextChunker(ChunkingConfiguration(256)), classifier, assignment)


def _f1(answer: str, gold: str) -> float:
    # Same SQuAD-style scoring as the E0 baseline (lowercase, strip punctuation
    # and articles, multiset overlap), so E0 and E4/E5 F1 are comparable.
    return answer_scoring.f1_score(answer, gold)


def _exact(answer: str, gold: str) -> float:
    return float(answer_scoring.exact_match(answer, gold))


def _correct(answer: str, gold: str) -> float:
    return float(answer_scoring.is_correct(answer, gold))


_GOLD_SANITIZER = OutputSanitizer(100_000)


def _key_fact_correct(answer: str, gold: str, question: str) -> float:
    return float(answer_scoring.is_correct_key_fact(answer, gold, question))


def _baseline_generation_options() -> dict[str, float | int]:
    """The E0 baseline's generation settings, so E4/E5 differ only by privacy."""
    from baselines.enron import config as baseline
    return {"temperature": baseline.LLM_TEMPERATURE, "num_predict": baseline.GEN_NUM_PREDICT, "num_ctx": baseline.GEN_NUM_CTX}


def _neighbor_lookup(chunks) -> Callable[[str], tuple[str, ...]]:
    """chunk_id -> (previous, itself, next) chunk ids of the same document, in order."""
    by_document: dict[str, list] = {}
    for chunk in chunks:
        by_document.setdefault(chunk.document_id, []).append(chunk)
    windows: dict[str, tuple[str, ...]] = {}
    for items in by_document.values():
        ordered = [chunk.chunk_id for chunk in sorted(items, key=lambda item: item.chunk_index)]
        for position, chunk_id in enumerate(ordered):
            windows[chunk_id] = tuple(ordered[max(0, position - 1):position + 2])
    return lambda chunk_id: windows.get(chunk_id, (chunk_id,))


def _redacted_gold(gold: str) -> str:
    """The gold answer after the same output sanitizer the pipeline applies, so
    a correctly redacted answer ("[REDACTED:phone]") is not scored as wrong."""
    review = _GOLD_SANITIZER.review(gold)
    return review.sanitized_response or gold


def _ranking(gold: str | frozenset[str], candidates: Sequence[str], top_k: int) -> tuple[float, float, float, float]:
    # Any chunk of the gold document counts as a hit (a long email can span chunks).
    targets = frozenset({gold}) if isinstance(gold, str) else gold
    rank = next((position for position, value in enumerate(candidates, 1) if value in targets), None)
    if rank is None or rank > top_k:
        return 0.0, 0.0, 0.0, 0.0
    return 1.0, 1.0 / top_k, 1.0 / rank, 1.0 / np.log2(rank + 1)


def run_real_variant(variant_id: str, workload: Sequence[WorkloadItem], *, ollama_base_url: str, embedding_model: str, generation_model: str | None, minio_endpoint: str, minio_bucket: str, minio_access_key: str, minio_secret_key: str, minio_secure: bool, openabe_image: str, authority_directory: str, top_k: int = 2, telemetry: WorkloadTelemetry | None = None, storage_prefix: str = "phase21", dataset: str = "enron", dataset_version: str = "enron_qa_0922") -> AblationResult:
    """Execute one real-provider condition on a bounded dataset workload."""
    if variant_id not in {"baseline_abe", "baseline_abe_dp", "baseline_abe_dp_he", "baseline_abe_dp_he_pprg", "full_hp_rag"}:
        raise ConfigurationError("The real workload supports protected Phase 21 variants only.")
    if variant_id in {"baseline_abe_dp_he_pprg", "full_hp_rag"} and not generation_model:
        raise ConfigurationError("PPRG/full protected variants require an explicitly configured Ollama generation model.")
    from minio import Minio
    if not storage_prefix or "/" in storage_prefix.strip("/"):
        raise ConfigurationError("Experiment storage prefix must be one non-empty path segment.")
    prefix = f"{storage_prefix.strip('/')}/{variant_id}/{uuid4().hex}"
    client = Minio(minio_endpoint, access_key=minio_access_key, secret_key=minio_secret_key, secure=minio_secure)
    if not client.bucket_exists(minio_bucket):
        client.make_bucket(minio_bucket)
    user = User("phase21-researcher", Role("researcher"), "research", ClearanceLevel.L4, frozenset({dataset}), "research", "active")
    grants = AuthorizationGrantIssuer(secrets.token_bytes(32))
    # E5 = E4 plus the tamper-evident audit store: every authorization, retrieval,
    # reconstruction and generation event is written to a hash-chained audit log,
    # as in the production composition, so its overhead shows up in E5 latency.
    audit_root = TemporaryDirectory(prefix="hp-rag-phase21-audit-") if variant_id == "full_hp_rag" else None
    observability = ObservabilityService(
        AuditService(AuditIntegrityService(FileAuditRepository(Path(audit_root.name) / "audit.jsonl")), secrets.token_bytes(32)),
        MonitoringService(),
    ) if audit_root is not None else None
    pep = PolicyEnforcementPoint(PolicyInformationPoint(), RuleBasedPolicyEngine(), grants, observability)
    policies = InMemoryPolicyRepository()
    if telemetry is not None:
        telemetry.current_stage = "ingestion_chunk_processing"
    ingestion_started = time.perf_counter()
    prepared = [_ingestion().prepare_document(document) for document in unique_workload_documents(workload)]
    if telemetry is not None:
        telemetry.record_timing("ingestion_chunk_processing", time.perf_counter() - ingestion_started)
    chunks = tuple(chunk for item in prepared for chunk in item.chunks)
    if telemetry is not None:
        telemetry.record_quantity("source_chunk_bytes", sum(len(chunk.content.encode("utf-8")) for chunk in chunks))
        telemetry.record_quantity("chunk_count", len(chunks))
    for item in prepared:
        for policy in item.policies:
            policies.create(policy)
    provider = OpenABECommandProvider(openabe_image, authority_directory)
    repository = MinioEncryptedChunkRepository(client, minio_bucket, prefix)
    encrypted_bytes = 0
    records = []
    with TemporaryDirectory(prefix="hp-rag-phase21-") as root:
        kma = KeyManagementService(LocalFileMasterKeyProvider(Path(root) / "kma" / "master.key"), InMemoryProtectedKeyRepository(), grants)
        storage = EncryptedChunkStorageService(kma, repository, provider, CPABEPolicyTranslator(), protected_mode=True)
        for chunk in chunks:
            policy = policies.get(chunk.access_policy_id or "")
            grant = pep.authorize(user, chunk, {"dataset": dataset, "purpose": "research"}, policy)
            if telemetry is not None:
                telemetry.current_stage = "encryption_and_minio_store"
            encryption_started = time.perf_counter()
            record = storage.encrypt_and_store(chunk, grant)
            if telemetry is not None:
                telemetry.record_timing("encryption_and_minio_store", time.perf_counter() - encryption_started)
            records.append(record)
            encrypted_bytes += int(client.stat_object(minio_bucket, repository._object_name(chunk.chunk_id)).size)
        if telemetry is not None:
            telemetry.record_quantity("encrypted_storage_bytes", encrypted_bytes)
        if telemetry is not None:
            telemetry.current_stage = "embedding_generation"
        embedding_service = EmbeddingService(OllamaEmbeddingProvider(ollama_base_url, embedding_model))
        started_embedding = time.perf_counter(); embedded = embedding_service.embed_chunks(chunks); embedding_s = time.perf_counter() - started_embedding
        if telemetry is not None:
            telemetry.record_timing("embedding_generation", embedding_s)
        use_dp = variant_id in {"baseline_abe_dp", "baseline_abe_dp_he", "baseline_abe_dp_he_pprg", "full_hp_rag"}
        use_he = variant_id in {"baseline_abe_dp_he", "baseline_abe_dp_he_pprg", "full_hp_rag"}
        privacy_budget = None
        protected_index = None
        raw_index = None
        raw_ids: list[str] = []
        if use_dp:
            # Epsilon (and the matching clipping bound / L1-sensitivity, kept equal to
            # each other) is a configuration value, not a hardcoded constant -- per
            # project rule (never hard-code epsilon; DP parameters must be
            # research-configurable and recorded per experiment). It defaults to the
            # originally chosen 1.0 for backward compatibility, but is overridable so
            # an epsilon sweep can be run without editing code.
            #
            # Why epsilon=1.0 collapses retrieval quality (measured, not assumed): the
            # provider L1-clips each embedding to `clipping_bound`, then adds i.i.d.
            # Laplace(scale = sensitivity / epsilon) noise to every one of the 768
            # dimensions. Measured on this project's actual bge-base-en-v1.5 output
            # (index/stagewise_enron_e0/enron_embeddings.npy): L2 norm is exactly 1.0
            # (model-normalized) but L1 norm is ~21.5 -- so with clipping_bound=1.0
            # every embedding is shrunk to ~1/21.5 of its original magnitude before any
            # noise is added, while the mean per-dimension absolute noise (scale=1.0 at
            # epsilon=1.0) is ~700x the mean per-dimension clipped signal magnitude.
            # Because sensitivity is kept equal to clipping_bound, that ratio is
            # governed by epsilon alone (raising clipping_bound scales the clipped
            # signal and the noise scale by the same factor and cancels out) -- so
            # epsilon is the only lever that restores retrieval signal under this
            # mechanism. HP_RAG_EMBEDDING_DP_EPSILON lets that be swept experimentally
            # (e.g. 1, 5, 20, 50, 100) to produce a real privacy/utility curve instead
            # of a single collapsed data point.
            embedding_epsilon = float(os.environ.get("HP_RAG_EMBEDDING_DP_EPSILON", "1.0"))
            configuration = EmbeddingPrivacyConfiguration(embedding_epsilon, 0.0, 1.0, 2.0)  # replace-one L1 sensitivity = 2 x clip
            # The embedding privacy budget must cover every chunk this run protects, not a
            # fixed constant: one protect() call consumes configuration.epsilon per
            # chunk, so a run with more chunks than the old hardcoded 10.0 total exhausted
            # the budget mid-run and failed the whole variant (observed at n=30, 30 chunks).
            # Sizing the total to len(chunks) * epsilon keeps the same per-chunk research
            # parameter while making the budget scale with the actual workload size.
            embedding_budget_total = len(chunks) * configuration.epsilon
            privacy_budget = PrivacyBudgetManager((PrivacyBudget(f"embedding:{dataset}", "embedding", embedding_budget_total, delta_limit=0.0),))
            privacy = EmbeddingPrivacyService(OpenDPEmbeddingPrivacyProvider(1.0, 2.0), privacy_budget, AdaptiveEmbeddingPrivacyConfiguration({level: configuration for level in PrivacyLevel}), ProtectedEmbeddingAttestor(secrets.token_bytes(32)))
            protected_index = FaissProtectedVectorIndex(embedded.embeddings[0].metadata.dimension, privacy._attestor)  # trusted attestor belongs to the same privacy boundary
            for chunk, embedding in zip(embedded.chunks, embedded.embeddings, strict=True):
                if telemetry is not None:
                    telemetry.current_stage = "dp_processing"
                dp_started = time.perf_counter()
                protected_embedding = privacy.protect(embedding, chunk.classification.privacy_level)
                if telemetry is not None:
                    telemetry.record_timing("dp_processing", time.perf_counter() - dp_started)
                if telemetry is not None:
                    telemetry.current_stage = "faiss_index_insert"
                index_started = time.perf_counter()
                protected_index.insert(chunk, protected_embedding)
                if telemetry is not None:
                    telemetry.record_timing("faiss_index_insert", time.perf_counter() - index_started)
            if telemetry is not None:
                telemetry.record_quantity("faiss_index_bytes", len(faiss.serialize_index(protected_index._index)))
        else:
            if telemetry is not None:
                telemetry.current_stage = "faiss_index_build"
            index_started = time.perf_counter()
            values = np.asarray([embedding.values for embedding in embedded.embeddings], dtype="float32")
            faiss.normalize_L2(values); raw_index = faiss.IndexFlatIP(values.shape[1]); raw_index.add(values); raw_ids = [chunk.chunk_id for chunk in embedded.chunks]
            if telemetry is not None:
                telemetry.record_timing("faiss_index_build", time.perf_counter() - index_started)
                telemetry.record_quantity("faiss_index_bytes", len(faiss.serialize_index(raw_index)))
        if telemetry is not None:
            telemetry.current_stage = "ckks_context_setup"
        he_started = time.perf_counter()
        he = TenSEALCKKSProvider(embedded.embeddings[0].metadata.dimension) if use_he else None
        if telemetry is not None and he is not None:
            telemetry.record_timing("ckks_context_setup", time.perf_counter() - he_started)
        # The IAM service is created once per experiment run, but its issued
        # tokens are short-lived (5 minutes) by design -- that TTL is sized for
        # a single authorized query cycle, not for surviving an entire N-item
        # workload with real Ollama generation latency. A token issued once
        # before this loop can expire partway through a long run, so each
        # protected-path iteration below re-issues a fresh token immediately
        # before it is used, mirroring how a real client refreshes an
        # expiring credential rather than reusing one stale token throughout.
        iam = IAMService(InMemoryUserRepository((user,)), HMACTokenCodec(secrets.token_bytes(32), "phase21", timedelta(minutes=5)))
        # Query DP mirrors production (HP_RAG_DP_QUERY_EPSILON, clip 1, replace-one
        # sensitivity 2): FAISS only ever sees the noised query.
        query_epsilon = float(os.environ.get("HP_RAG_DP_QUERY_EPSILON", "1.0"))
        query_privacy = OpenDPQueryVectorPrivacy(query_epsilon, 1.0, 2.0) if use_dp else None
        secure_retrieval = None
        if use_he and protected_index and he:
            # Same two-track retrieval as hp_rag.orchestration.composition:
            # FAISS(DP) + BM25 candidates, policy check before search, then CKKS
            # scoring of exact unit vectors against the encrypted exact query.
            if telemetry is not None:
                telemetry.current_stage = "encrypted_index_build"
            encrypted_started = time.perf_counter()
            encrypted_index = CKKSEncryptedVectorIndex(he.scorer)
            for chunk, embedding in zip(embedded.chunks, embedded.embeddings, strict=True):
                encrypted_index.insert(chunk.chunk_id, protected_index.metadata_for(chunk.chunk_id).vector_id, unit_vector(embedding.values), source=EXACT)
            lexical_index = BM25LexicalIndex()
            for chunk in chunks:
                lexical_index.insert(chunk)
            if telemetry is not None:
                telemetry.record_timing("encrypted_index_build", time.perf_counter() - encrypted_started)
            secure_retrieval = SecureRetrievalService(
                QueryProtectionService(secrets.token_bytes(32), vector_privacy=query_privacy), protected_index, he,
                lexical_index=lexical_index,
                configuration=HybridRetrievalConfig(
                    dense_k=int(os.environ.get("HP_RAG_RETRIEVAL_DENSE_K", "25")),
                    he_full_scan_max_chunks=int(os.environ.get("HP_RAG_HE_FULL_SCAN_MAX_CHUNKS", "0") or "0"),
                ),
                encrypted_index=encrypted_index,
                observability=observability,
            )
        # Context widening for generation (HP_RAG_EVAL_NEIGHBOR_TOP, default 0 = off):
        # for the top N retrieved chunks, also give the model the chunk before and
        # after it in the same email. Retrieval metrics are unaffected.
        neighbor_top = int(os.environ.get("HP_RAG_EVAL_NEIGHBOR_TOP", "0") or "0")
        context = ContextReconstructionService(
            iam, secure_retrieval, pep, storage, policies, observability,
            chunk_neighbors=_neighbor_lookup(chunks) if neighbor_top > 0 else None, neighbor_top=neighbor_top,
        ) if secure_retrieval else None
        # Same sizing rationale as the embedding budget above: one output-DP release
        # consumes configuration.epsilon per generated answer, so the total must cover
        # every workload item, not a fixed constant sized for an earlier small smoke
        # test. Also configuration-driven rather than hardcoded, per project rule; see
        # HP_RAG_EMBEDDING_DP_EPSILON above for the equivalent embedding-side rationale.
        output_epsilon = float(os.environ.get("HP_RAG_OUTPUT_DP_EPSILON", "1.0"))
        output_privacy_configuration = OutputPrivacyConfiguration(output_epsilon, 3, 4000)
        output_budget_total = len(workload) * output_privacy_configuration.epsilon
        output_budget = PrivacyBudgetManager((PrivacyBudget(f"output:{dataset}", "output", output_budget_total, delta_limit=0.0),))
        response_privacy = ResponsePrivacyService(OpenDPOutputPrivacyProvider(), output_budget, output_privacy_configuration)
        timed_response_privacy = _TimedResponsePrivacy(response_privacy, telemetry) if telemetry is not None else response_privacy
        generation = GenerationService(context, OllamaLLMProvider(ollama_base_url, generation_model or "", concise=os.environ.get("HP_RAG_EVAL_CONCISE_ANSWERS", "1") != "0", options=_baseline_generation_options()), timed_response_privacy, observability) if context and generation_model else None
        released_count = 0
        released_f1: list[float] = []
        released_correct_ra: list[float] = []
        for position, item in enumerate(workload):
            if telemetry is not None:
                telemetry.current_stage = "query_embedding"
            query_started = time.perf_counter(); query_embedding_started = time.perf_counter(); vector = embedding_service.embed_query(dataset, f"phase21-{position}", item.question)
            if telemetry is not None:
                telemetry.record_timing("query_embedding", time.perf_counter() - query_embedding_started)
            retrieval_started = time.perf_counter(); he_s: float | None = 0.0
            if variant_id in {"baseline_abe_dp_he_pprg", "full_hp_rag"}:
                if telemetry is not None:
                    telemetry.current_stage = "protected_faiss_retrieval"
                request = RetrievalRequest(f"phase21-{position}", user, item.question, dataset, "research", top_k)
                # Fresh token per item: see the comment above the IAMService
                # construction for why a single pre-loop token is unsafe here.
                credential = iam.issue_token(user.user_id).access_token
                protected = secure_retrieval.retrieve(request, vector)
                retrieval_s = time.perf_counter() - retrieval_started
                if telemetry is not None:
                    telemetry.record_timing("protected_faiss_retrieval", retrieval_s)
                candidate_ids = [candidate.chunk_id for candidate in protected.refined_candidates]
                if telemetry is not None:
                    telemetry.current_stage = "authorization_context_reconstruction"
                reconstruction_started = time.perf_counter(); reconstructed = context.reconstruct(request, credential, protected); reconstruction_s = time.perf_counter() - reconstruction_started
                if telemetry is not None:
                    telemetry.record_timing("authorization_context_reconstruction", reconstruction_s)
                if telemetry is not None:
                    telemetry.current_stage = "ollama_generation_pprg_path"
                generation_started = time.perf_counter(); generated = generation.generate(request, credential, vector); generation_s = time.perf_counter() - generation_started
                if telemetry is not None:
                    telemetry.record_timing("ollama_generation_pprg_path", generation_s)
                answer_f1 = _f1(generated.response, item.answer); exact = _exact(generated.response, item.answer); correct = _correct(generated.response, item.answer)
                redacted_gold = _redacted_gold(item.answer)
                correct_kf = _key_fact_correct(generated.response, item.answer, item.question); correct_ra = _key_fact_correct(generated.response, redacted_gold, item.question); f1_ra = _f1(generated.response, redacted_gold)
                # Withheld-by-output-DP answers count as wrong above; also report how often the gate released.
                released_count += int(generated.release_outcome == "released")
                if generated.release_outcome == "released":
                    released_f1.append(answer_f1)
                    released_correct_ra.append(correct_ra)
                # SecureRetrievalService intentionally does not expose its internal
                # CKKS timing.  Do not turn that absence into a misleading zero.
                he_s = None
            elif use_he and secure_retrieval is not None:
                # E3: the full two-track retrieval (query DP + CKKS exact scoring), no generation.
                if telemetry is not None:
                    telemetry.current_stage = "ckks_refinement"
                request = RetrievalRequest(f"phase21-{position}", user, item.question, dataset, "research", top_k)
                he_started = time.perf_counter(); protected = secure_retrieval.retrieve(request, vector); he_s = time.perf_counter() - he_started
                if telemetry is not None:
                    telemetry.record_timing("ckks_refinement", he_s)
                candidate_ids = [candidate.chunk_id for candidate in protected.refined_candidates]; reconstruction_s = generation_s = 0.0; answer_f1 = exact = correct = correct_kf = correct_ra = f1_ra = 0.0
            elif use_dp:
                # E2: FAISS over DP-noised vectors with a DP-noised query (no HE re-rank).
                if telemetry is not None:
                    telemetry.current_stage = "faiss_retrieval"
                search_vector = query_privacy.privatize(f"phase21-{position}", tuple(vector))[0] if query_privacy else vector
                candidates = protected_index.search(search_vector, top_k)
                candidate_ids = [candidate.chunk_id for candidate in candidates]; reconstruction_s = generation_s = 0.0; answer_f1 = exact = correct = correct_kf = correct_ra = f1_ra = 0.0
            else:
                if telemetry is not None:
                    telemetry.current_stage = "faiss_retrieval"
                query = np.asarray([vector], dtype="float32"); faiss.normalize_L2(query); _, rows = raw_index.search(query, top_k)
                candidate_ids = [raw_ids[row] for row in rows[0] if row >= 0]; reconstruction_s = generation_s = 0.0; answer_f1 = exact = correct = correct_kf = correct_ra = f1_ra = 0.0
            if variant_id not in {"baseline_abe_dp_he_pprg", "full_hp_rag"}:
                retrieval_s = time.perf_counter() - retrieval_started
                if telemetry is not None:
                    telemetry.record_timing("faiss_retrieval", retrieval_s)
            gold = frozenset(chunk.chunk_id for chunk in chunks if chunk.document_id == item.document.document_id)
            recall, precision, mrr, ndcg = _ranking(gold, candidate_ids, top_k)
            records.append({"retrieval_recall_at_k": recall, "retrieval_precision_at_k": precision, "retrieval_mrr": mrr, "retrieval_ndcg_at_k": ndcg, "answer_exact_match": exact, "answer_token_f1": answer_f1, "answer_threshold_accuracy": correct, "answer_fact_accuracy": correct_kf, "answer_fact_accuracy_redaction_aware": correct_ra, "answer_token_f1_redaction_aware": f1_ra, "latency_retrieval_s": retrieval_s, "latency_generation_s": generation_s, "latency_end_to_end_s": time.perf_counter() - query_started, "latency_he_s": he_s, "latency_reconstruction_s": reconstruction_s})
            if telemetry is not None:
                telemetry.record_timing("end_to_end_query", records[-1]["latency_end_to_end_s"])
        if telemetry is not None:
            telemetry.current_stage = "cleanup"
        for record in records[:len(chunks)]:
            repository.delete(record.metadata.chunk_id); kma.revoke_key(record.metadata.encryption_key_id, "phase21_cleanup"); kma.destroy_key(record.metadata.encryption_key_id, "phase21_cleanup")
    audit_events = 0
    if audit_root is not None:
        audit_file = Path(audit_root.name) / "audit.jsonl"
        audit_events = sum(1 for _ in audit_file.open(encoding="utf-8")) if audit_file.is_file() else 0
        audit_root.cleanup()
    measured = records[len(chunks):]
    avg = lambda name: sum(float(item[name]) for item in measured) / len(measured)
    metrics = [AblationMetric("retrieval_recall_at_k", avg("retrieval_recall_at_k"), "ratio"), AblationMetric("retrieval_precision_at_k", avg("retrieval_precision_at_k"), "ratio"), AblationMetric("retrieval_mrr", avg("retrieval_mrr"), "ratio"), AblationMetric("retrieval_ndcg_at_k", avg("retrieval_ndcg_at_k"), "ratio"), AblationMetric("retrieval_latency", avg("latency_retrieval_s"), "seconds"), AblationMetric("embedding_latency", embedding_s, "seconds"), AblationMetric("embedding_dimension", embedded.embeddings[0].metadata.dimension, "dimensions"), AblationMetric("storage_bytes", encrypted_bytes, "bytes")]
    if use_dp and privacy_budget and variant_id not in {"baseline_abe_dp_he_pprg", "full_hp_rag"}: metrics.append(AblationMetric("privacy_budget_consumption", privacy_budget.available(f"embedding:{dataset}").epsilon_consumed, "epsilon"))
    if use_he and variant_id not in {"baseline_abe_dp_he_pprg", "full_hp_rag"}: metrics.append(AblationMetric("he_latency", avg("latency_he_s"), "seconds"))
    if variant_id in {"baseline_abe_dp_he_pprg", "full_hp_rag"}: metrics += [AblationMetric("answer_exact_match", avg("answer_exact_match"), "ratio"), AblationMetric("answer_token_f1", avg("answer_token_f1"), "ratio"), AblationMetric("answer_threshold_accuracy", avg("answer_threshold_accuracy"), "ratio", notes="Same is_correct rule as the E0 baseline (normalized exact, short-gold recall, or F1 >= threshold)."), AblationMetric("answer_fact_accuracy", avg("answer_fact_accuracy"), "ratio", notes="Same key-fact rule as the E0 baseline."), AblationMetric("answer_fact_accuracy_redaction_aware", avg("answer_fact_accuracy_redaction_aware"), "ratio", notes="Key-fact accuracy against the gold answer passed through the same output sanitizer."), AblationMetric("answer_token_f1_redaction_aware", avg("answer_token_f1_redaction_aware"), "ratio", notes="Token F1 against the sanitized gold answer."), AblationMetric("generation_latency", avg("latency_generation_s"), "seconds"), AblationMetric("context_reconstruction_latency", avg("latency_reconstruction_s"), "seconds"), AblationMetric("end_to_end_latency", avg("latency_end_to_end_s"), "seconds"), AblationMetric("privacy_budget_consumption", privacy_budget.available(f"embedding:{dataset}").epsilon_consumed + output_budget.available(f"output:{dataset}").epsilon_consumed, "epsilon"), AblationMetric("legitimate_answer_retention_rate", released_count / max(1, len(workload)), "ratio", notes="Share of answers the output-DP release gate released.")]
    if audit_root is not None: metrics.append(AblationMetric("audit_events_recorded", audit_events, "events", notes="Hash-chained audit records written during the E5 run."))
    if variant_id in {"baseline_abe_dp_he_pprg", "full_hp_rag"} and released_f1:
        metrics.append(AblationMetric("answer_token_f1_released", sum(released_f1) / len(released_f1), "ratio", notes="Token F1 over answers the output-DP gate released (withheld answers excluded)."))
        metrics.append(AblationMetric("answer_fact_accuracy_released_redaction_aware", sum(released_correct_ra) / len(released_correct_ra), "ratio", notes="Redaction-aware key-fact accuracy over released answers only."))
    return build_recorded_result(variant_id, f"phase21_{variant_id}_{uuid4().hex[:10]}", dataset, dataset_version, len(workload), metrics, tuple(records[len(chunks):]), notes="Bounded real-provider workload; plaintext and secrets were not persisted in the result artifact.")


def main() -> int:
    import argparse
    parser = argparse.ArgumentParser(description="Run bounded real-provider Phase 21 Enron ablations.")
    parser.add_argument("--variant", required=True, choices=("baseline_abe", "baseline_abe_dp", "baseline_abe_dp_he", "full_hp_rag"))
    parser.add_argument("--sample-size", type=int, default=2); parser.add_argument("--seed", type=int, default=21); parser.add_argument("--data-dir", type=Path, default=Path("enron_rag/data")); parser.add_argument("--output-dir", type=Path, default=Path("var/experiments/phase21/results")); parser.add_argument("--authority-directory", required=True)
    args = parser.parse_args()
    required = ("HP_RAG_OLLAMA_BASE_URL", "HP_RAG_EMBEDDING_MODEL", "HP_RAG_MINIO_ENDPOINT", "HP_RAG_MINIO_BUCKET", "HP_RAG_MINIO_ACCESS_KEY", "HP_RAG_MINIO_SECRET_KEY", "HP_RAG_OPENABE_IMAGE")
    missing = [name for name in required if not os.environ.get(name)]
    if missing: raise ConfigurationError("Missing experiment provider configuration: " + ", ".join(missing))
    try:
        result = run_real_variant(args.variant, load_enron_workload(args.data_dir, args.sample_size, args.seed), ollama_base_url=os.environ["HP_RAG_OLLAMA_BASE_URL"], embedding_model=os.environ["HP_RAG_EMBEDDING_MODEL"], generation_model=os.environ.get("HP_RAG_OLLAMA_MODEL"), minio_endpoint=os.environ["HP_RAG_MINIO_ENDPOINT"], minio_bucket=os.environ["HP_RAG_MINIO_BUCKET"], minio_access_key=os.environ["HP_RAG_MINIO_ACCESS_KEY"], minio_secret_key=os.environ["HP_RAG_MINIO_SECRET_KEY"], minio_secure=os.environ.get("HP_RAG_MINIO_SECURE", "false").lower() in {"1", "true", "yes"}, openabe_image=os.environ["HP_RAG_OPENABE_IMAGE"], authority_directory=args.authority_directory)
    except Exception as exc:
        # A failure artifact is intentionally limited to a class name.  This
        # makes a failed provider run auditable without turning a traceback,
        # model response, prompt, or credential into an experiment artifact.
        args.output_dir.mkdir(parents=True, exist_ok=True)
        failure_path = args.output_dir / f"phase21_{args.variant}_failure-{uuid4().hex[:12]}.json"
        failure_path.write_text(json.dumps({
            "schema_version": 1,
            "experiment": {"variant_id": args.variant, "sample_size": args.sample_size},
            "failure_event": {"error_type": type(exc).__name__},
        }, sort_keys=True, indent=2) + "\n", encoding="utf-8")
        print(f"PHASE21_PROVIDER_FAILURE={type(exc).__name__}")
        raise
    print(AblationResultRepository(args.output_dir).write(result)); return 0

if __name__ == "__main__": raise SystemExit(main())
