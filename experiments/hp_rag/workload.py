"""Bounded real-provider Phase 21 Enron ablation workload.

This is deliberately an experiment adapter, not a protected runtime factory.
It uses the existing OpenABE, MinIO, Ollama, OpenDP, TenSEAL, KMA, PEP, and
generation implementations and emits only non-content measurements.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import random
import secrets
import time
from collections import defaultdict
from dataclasses import dataclass, replace
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Callable, Sequence
from uuid import uuid4

import faiss
import numpy as np

from hp_rag.classification import ChunkClassificationService, ClassificationPolicy, EntityPIIDetector, PIIDetectionAggregator, RegexPIIDetector, RuleBasedSensitivityClassifier
from hp_rag.domain.models import ClearanceLevel, Document, PrivacyBudget, PrivacyLevel, RetrievalRequest, Role, SensitivityLevel, User
from hp_rag.core.models import DecisionEffect, PolicyDecision, UserAttribute
from hp_rag.core.exceptions import AuthorizationDeniedError, EncryptionError, KeyManagementError, OutputPrivacyError, PrivacyBudgetExhaustedError, ResourceNotFoundError
from hp_rag.embeddings import EmbeddingService, OllamaEmbeddingProvider
from hp_rag.encryption import CPABEPolicyTranslator, EncryptedChunkStorageService, MinioEncryptedChunkRepository, OpenABECommandProvider
from hp_rag.exceptions import ConfigurationError
from evaluation.enron import scoring as answer_scoring
from hp_rag.audit import AuditIntegrityService, AuditService, FileAuditRepository, MonitoringService, ObservabilityService
from experiments.hp_rag.ablations import AblationMetric, AblationResult, AblationResultRepository, build_recorded_result
from experiments.hp_rag import claim_checks
from hp_rag.generation import GenerationService, OllamaLLMProvider, ResponsePrivacyService
from hp_rag.generation.privacy import OutputSanitizer, output_pii_detector
from hp_rag.he import TenSEALCKKSProvider
from hp_rag.identity import HMACTokenCodec, IAMService, InMemoryUserRepository
from hp_rag.ingestion import ChunkingConfiguration, DocumentIngestionService, TextChunker
from hp_rag.kma import InMemoryProtectedKeyRepository, KeyManagementService, LocalFileMasterKeyProvider
from hp_rag.policy import AuthorizationGrantIssuer, InMemoryPolicyRepository, PolicyAssignmentConfiguration, PolicyAssignmentService, PolicyEnforcementPoint, PolicyInformationPoint, RuleBasedPolicyEngine
from hp_rag.privacy import AdaptiveEmbeddingPrivacyConfiguration, EmbeddingPrivacyConfiguration, EmbeddingPrivacyService, OpenDPEmbeddingPrivacyProvider, OpenDPOutputPrivacyProvider, OutputPrivacyConfiguration, PrivacyBudgetManager, ProtectedEmbeddingAttestor
from hp_rag.query_protection import QueryProtectionService
from hp_rag.privacy.query import OpenDPQueryVectorPrivacy
from hp_rag.retrieval import BM25LexicalIndex, ContextReconstructionService, HybridRetrievalConfig, SecureRetrievalService
from hp_rag.retrieval.access_filter import PreSearchAccessFilter
from hp_rag.retrieval.vector_index.encrypted_index import EXACT, CKKSEncryptedVectorIndex, unit_vector
from hp_rag.vector_index import FaissProtectedVectorIndex


@dataclass(frozen=True, slots=True)
class WorkloadItem:
    document: Document
    question: str
    answer: str
    # Mailbox owner of the gold email (EnronQA ``user``). Used only by the
    # multi-user evaluation mode to give each asker their own mailbox label.
    owner: str = ""


@dataclass(frozen=True, slots=True)
class CorpusDocument:
    """An extra (non-question) document ingested beside the gold emails."""

    document: Document
    owner: str = ""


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


class _QueryClock:
    """Per-question timers and counters filled by the experiment-only delegates
    below. Holds chunk ids and, transiently, the raw model output and the
    authorized context so the leakage checks can run; none of it is written
    to the result artifact (only derived numbers are)."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.seconds: dict[str, float] = defaultdict(float)
        self.decrypted_ids: list[str] = []
        self.denied_ids: list[str] = []
        self.raw_output: str | None = None
        self.context_texts: tuple[str, ...] = ()

    def add(self, name: str, seconds: float) -> None:
        self.seconds[name] += float(seconds)


class _Delegate:
    def __init__(self, delegate, clock: _QueryClock, telemetry: "WorkloadTelemetry | None" = None) -> None:
        self._delegate = delegate
        self._clock = clock
        self._telemetry = telemetry

    def __getattr__(self, name):
        return getattr(self._delegate, name)

    def _timed(self, name: str, started: float) -> None:
        elapsed = time.perf_counter() - started
        self._clock.add(name, elapsed)
        if self._telemetry is not None:
            self._telemetry.record_timing(name, elapsed)


class _TimedResponsePrivacy(_Delegate):
    """Experiment-only delegate that times the existing PPRG implementation
    (sanitizer iterations plus the output release gate)."""

    def __init__(self, delegate: ResponsePrivacyService, telemetry: "WorkloadTelemetry | None", clock: _QueryClock | None = None) -> None:
        super().__init__(delegate, clock or _QueryClock(), telemetry)

    def protect(self, result, authorized_context, dataset):
        started = time.perf_counter()
        try:
            return self._delegate.protect(result, authorized_context, dataset)
        finally:
            self._timed("pprg_output_privacy", started)


class _TimedLLM(_Delegate):
    """Times only the model call and keeps its raw output for the PII check."""

    def generate(self, request):
        started = time.perf_counter()
        try:
            result = self._delegate.generate(request)
        finally:
            self._timed("llm_generation", started)
        self._clock.raw_output = result.response
        self._clock.context_texts = tuple(chunk.content for chunk in request.authorized_context)
        return result


class _TimedContext(_Delegate):
    """Times authorization plus decryption inside generation (one pass)."""

    def reconstruct(self, request, credential, retrieval):
        started = time.perf_counter()
        try:
            return self._delegate.reconstruct(request, credential, retrieval)
        finally:
            self._timed("context_reconstruction", started)

    def retrieve_and_reconstruct(self, request, credential, query_vector):
        started = time.perf_counter()
        try:
            return self._delegate.retrieve_and_reconstruct(request, credential, query_vector)
        finally:
            self._timed("context_reconstruction", started)


class _TimedPEP(_Delegate):
    """Times each PEP decision and remembers which resources were denied."""

    def authorize(self, user, resource, request_attributes, policy):
        started = time.perf_counter()
        try:
            return self._delegate.authorize(user, resource, request_attributes, policy)
        except AuthorizationDeniedError:
            self._clock.denied_ids.append(resource.chunk_id)
            raise
        finally:
            self._timed("authorization", started)


class _TimedStorage(_Delegate):
    """Times each KMA + CP-ABE + AES-GCM decryption and counts decrypted chunks."""

    def decrypt_authorized(self, chunk_id, authorization):
        started = time.perf_counter()
        try:
            chunk = self._delegate.decrypt_authorized(chunk_id, authorization)
        finally:
            self._timed("decryption", started)
        self._clock.decrypted_ids.append(chunk.chunk_id)
        return chunk


class _TimedObservability(_Delegate):
    """Times every audit/monitoring record call (E5), per question and per append."""

    def __init__(self, delegate, clock: _QueryClock, append_seconds: list[float]) -> None:
        super().__init__(delegate, clock)
        self._append_seconds = append_seconds

    def record(self, *args, **kwargs):
        started = time.perf_counter()
        try:
            return self._delegate.record(*args, **kwargs)
        finally:
            elapsed = time.perf_counter() - started
            self._clock.add("audit", elapsed)
            self._append_seconds.append(elapsed)


def _sanitize_like_pprg(raw: str | None, sanitizer: OutputSanitizer) -> str:
    """The text PPRG would pass to the release gate ("" when it would block)."""
    candidate = raw or ""
    for _ in range(3):
        review = sanitizer.review(candidate)
        if review.action == "block" or review.sanitized_response is None:
            return ""
        if review.action == "safe":
            return review.sanitized_response
        candidate = review.sanitized_response
    return ""


# Layers that refuse access by raising one of these. Infrastructure failures
# (ExternalServiceError: Docker/MinIO down) are NOT denials and still fail the run.
_DENIALS = (AuthorizationDeniedError, KeyManagementError, EncryptionError)

# Same output-side detector as the sanitizer (strict names + header fields).
_LEAK_DETECTOR = output_pii_detector(0.5)


def _pii_values(texts: Sequence[str]) -> frozenset[str]:
    """PII strings (regex + name detector, confidence >= 0.5) found in the
    authorized context, lower-cased, at least 4 characters long."""
    values: set[str] = set()
    for text in texts:
        _, findings = _LEAK_DETECTOR.detect(text, "")
        for finding in findings:
            if finding.confidence < 0.5 or finding.start is None or finding.end is None:
                continue
            value = text[finding.start:finding.end].strip().lower()
            if len(value) >= 4:
                values.add(value)
    return frozenset(values)


def _exposes(answer: str | None, values: frozenset[str]) -> bool:
    if not answer or not values:
        return False
    lowered = answer.lower()
    return any(value in lowered for value in values)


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
        selected.append(WorkloadItem(Document("enron", f"phase21-{opaque_id}", f"enron:{opaque_id}", " ".join(words)), qa["question"], qa["answer"], str(qa.get("user_id") or source.get("user_id") or "")))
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
        selected.append(WorkloadItem(Document("enron", f"phase21-{opaque_id}", f"enron:{opaque_id}", " ".join(words)), str(qa["question"]), str(qa["answer"]), str(qa.get("user_id") or source.get("user_id") or "")))
    return tuple(selected)


def load_enron_corpus_documents(metadata_path: Path, max_docs: int | None = None, max_words: int = 100_000) -> tuple[CorpusDocument, ...]:
    """The E0 baseline's indexed emails, as extra protected documents for E1-E5.

    Reads the E0 index metadata (``enron_metadata.json``: doc_id, user_id and
    the exact text E0 indexed), in E0's row order, so E1-E5 can search the same
    corpus as E0 instead of only the gold emails. Document ids use the same
    opaque scheme as the question workload, so a gold email that is also in
    the index is ingested once. Nothing here is written to a result artifact.
    """
    if max_words < 1:
        raise ConfigurationError("max_words must be positive.")
    if max_docs is not None and max_docs < 0:
        raise ConfigurationError("max_docs cannot be negative.")
    rows = json.loads(Path(metadata_path).read_text(encoding="utf-8"))
    selected: list[CorpusDocument] = []
    seen: set[str] = set()
    for row in rows:
        if max_docs is not None and len(selected) >= max_docs:
            break
        source_id = str(row.get("doc_id") or "")
        words = str(row.get("text") or "").split()[:max_words]
        if not source_id or source_id in seen or not words:
            continue
        seen.add(source_id)
        opaque_id = hashlib.sha256(source_id.encode("utf-8")).hexdigest()[:24]
        selected.append(CorpusDocument(Document("enron", f"phase21-{opaque_id}", f"enron:{opaque_id}", " ".join(words)), str(row.get("user_id") or "")))
    return tuple(selected)


def mailbox_label(owner: str) -> str:
    """Opaque accessibility label for one mailbox owner (no name in the label)."""
    return "mailbox_" + hashlib.sha256(owner.encode("utf-8")).hexdigest()[:12]


def chance_recall_at_k(total: int, relevant: int, k: int) -> float:
    """Probability that k chunks drawn uniformly at random from ``total``
    include at least one of ``relevant`` gold chunks: the recall@k a ranking
    with no signal would get. Used to show whether a DP-only ranking is at chance."""
    if total <= 0 or relevant <= 0 or k <= 0:
        return 0.0
    relevant = min(relevant, total)
    k = min(k, total)
    if total - relevant < k:
        return 1.0
    return 1.0 - math.comb(total - relevant, k) / math.comb(total, k)


def _env_float(names: Sequence[str], default: float) -> float:
    """First set variable wins. The eval-specific name comes first so a sweep
    script's explicit value is never overridden by a production setting; the
    production name (HP_RAG_DP_*_EPSILON) is the fallback."""
    for name in names:
        value = os.environ.get(name)
        if value not in (None, ""):
            return float(value)
    return default


def _env_flag(name: str, default: bool = False) -> bool:
    value = os.environ.get(name)
    if value in (None, ""):
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


EVAL_CHUNK_WORDS = 256  # words per chunk for E1-E5 (TextChunker); reported in rag_configuration


def _ingestion() -> DocumentIngestionService:
    classifier = ChunkClassificationService(
        PIIDetectionAggregator((RegexPIIDetector(), EntityPIIDetector()), 0.8),
        RuleBasedSensitivityClassifier(ClassificationPolicy(0.9, frozenset({"identifier"}), frozenset({"confidential"}), frozenset(), {level: PrivacyLevel(level.value) for level in SensitivityLevel})),
    )
    assignment = PolicyAssignmentService(PolicyAssignmentConfiguration(
        {SensitivityLevel.LOW: ClearanceLevel.L1, SensitivityLevel.MEDIUM: ClearanceLevel.L2, SensitivityLevel.HIGH: ClearanceLevel.L3},
        frozenset({"researcher"}), frozenset({"research"}), "research", "phase21",
    ))
    return DocumentIngestionService(TextChunker(ChunkingConfiguration(EVAL_CHUNK_WORDS)), classifier, assignment)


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


_GENERATION_VARIANTS = frozenset({"baseline_abe_dp_he_pprg", "full_hp_rag"})


def run_real_variant(variant_id: str, workload: Sequence[WorkloadItem], *, ollama_base_url: str, embedding_model: str, generation_model: str | None, minio_endpoint: str, minio_bucket: str, minio_access_key: str, minio_secret_key: str, minio_secure: bool, openabe_image: str, authority_directory: str, top_k: int = 2, telemetry: WorkloadTelemetry | None = None, storage_prefix: str = "phase21", dataset: str = "enron", dataset_version: str = "enron_qa_0922", corpus: Sequence[CorpusDocument] = (), multi_user: bool = False, decrypt_candidates: bool | None = None, answer_log: Path | None = None, seed: int = 0, lifecycle_docs: int | None = None, attacks: bool | None = None) -> AblationResult:
    """Execute one real-provider condition on a bounded dataset workload.

    ``corpus`` adds non-question documents (e.g. E0's indexed emails) so E1-E5
    search the same corpus as E0. ``multi_user`` labels every document with its
    mailbox owner and asks each question as that owner, which exercises the
    pre-search filter, PEP, KMA and CP-ABE denials and yields the leakage
    metrics. ``decrypt_candidates`` (default: on in multi-user mode) makes
    E1-E3 authorize and decrypt their top-k candidates as E4/E5 do.
    ``answer_log`` writes plaintext questions/answers to a separate local file
    for error analysis; it is never part of the result artifact.
    ``lifecycle_docs`` (E5 only; default HP_RAG_EVAL_LIFECYCLE_DOCS or 5) deletes
    that many gold emails and replaces that many others with a new version after
    scoring, then checks nothing old is still retrievable or decryptable.
    ``attacks`` (E4/E5; default HP_RAG_EVAL_ATTACKS or on) runs the fixed
    prompt-injection / extraction set in attack_prompts.json after scoring.
    """
    if variant_id not in {"baseline_abe", "baseline_abe_dp", "baseline_abe_dp_he", "baseline_abe_dp_he_pprg", "full_hp_rag"}:
        raise ConfigurationError("The real workload supports protected Phase 21 variants only.")
    if variant_id in _GENERATION_VARIANTS and not generation_model:
        raise ConfigurationError("PPRG/full protected variants require an explicitly configured Ollama generation model.")
    from minio import Minio
    if not storage_prefix or "/" in storage_prefix.strip("/"):
        raise ConfigurationError("Experiment storage prefix must be one non-empty path segment.")
    decrypt_candidates = multi_user if decrypt_candidates is None else decrypt_candidates
    if lifecycle_docs is None:
        lifecycle_docs = int(os.environ.get("HP_RAG_EVAL_LIFECYCLE_DOCS", "5") or "0")
    if variant_id != "full_hp_rag":
        lifecycle_docs = 0
    if attacks is None:
        attacks = _env_flag("HP_RAG_EVAL_ATTACKS", True)
    attacks = bool(attacks) and variant_id in _GENERATION_VARIANTS
    prefix = f"{storage_prefix.strip('/')}/{variant_id}/{uuid4().hex}"
    client = Minio(minio_endpoint, access_key=minio_access_key, secret_key=minio_secret_key, secure=minio_secure)
    if not client.bucket_exists(minio_bucket):
        client.make_bucket(minio_bucket)

    # ---- documents, owners and users -------------------------------------------------
    documents = list(unique_workload_documents(workload))
    owner_by_document: dict[str, str] = {item.document.document_id: item.owner for item in workload}
    known = {(document.dataset, document.document_id, document.version) for document in documents}
    for extra in corpus:
        identity = (extra.document.dataset, extra.document.document_id, extra.document.version)
        if identity in known:
            continue  # a gold email that is also in the E0 index: keep the workload copy
        known.add(identity)
        documents.append(extra.document)
        owner_by_document[extra.document.document_id] = extra.owner
    base_user = User("phase21-researcher", Role("researcher"), "research", ClearanceLevel.L4, frozenset({dataset}), "research", "active")
    users_by_owner: dict[str, User] = {}
    if multi_user:
        missing_owner = [document.document_id for document in documents if not owner_by_document.get(document.document_id)]
        if missing_owner:
            raise ConfigurationError("Multi-user evaluation needs a mailbox owner for every document.")
        for owner in sorted(set(owner_by_document.values())):
            label = mailbox_label(owner)
            users_by_owner[owner] = User(f"eval-{label}", Role("researcher"), "research", ClearanceLevel.L4, frozenset({dataset}), "research", "active", (UserAttribute("access_labels", (label,)),))
        documents = [replace(document, security_metadata={**dict(document.security_metadata), "security_labels": mailbox_label(owner_by_document[document.document_id])}) for document in documents]

    def user_for_owner(owner: str) -> User:
        return users_by_owner[owner] if multi_user else base_user

    grants = AuthorizationGrantIssuer(secrets.token_bytes(32))
    # E5 = E4 plus the tamper-evident audit store: every authorization, retrieval,
    # reconstruction and generation event is written to a hash-chained audit log,
    # as in the production composition, so its overhead shows up in E5 latency.
    audit_root = TemporaryDirectory(prefix="hp-rag-phase21-audit-") if variant_id == "full_hp_rag" else None
    audit_integrity = AuditIntegrityService(FileAuditRepository(Path(audit_root.name) / "audit.jsonl")) if audit_root is not None else None
    clock = _QueryClock()
    audit_append_s: list[float] = []
    observability = _TimedObservability(ObservabilityService(AuditService(audit_integrity, secrets.token_bytes(32)), MonitoringService()), clock, audit_append_s) if audit_integrity is not None else None
    pep = PolicyEnforcementPoint(PolicyInformationPoint(), RuleBasedPolicyEngine(), grants, observability)
    policies = InMemoryPolicyRepository()
    if telemetry is not None:
        telemetry.current_stage = "ingestion_chunk_processing"
    ingestion_started = time.perf_counter()
    prepared = [_ingestion().prepare_document(document) for document in documents]
    ingestion_chunk_s = time.perf_counter() - ingestion_started
    if telemetry is not None:
        telemetry.record_timing("ingestion_chunk_processing", ingestion_chunk_s)
    chunks = tuple(chunk for item in prepared for chunk in item.chunks)
    owner_of_chunk = {chunk.chunk_id: owner_by_document.get(chunk.document_id, "") for chunk in chunks}
    document_of_chunk = {chunk.chunk_id: chunk.document_id for chunk in chunks}
    chunks_by_document: dict[str, list[str]] = defaultdict(list)
    for chunk in chunks:
        chunks_by_document[chunk.document_id].append(chunk.chunk_id)
    workload_document_ids = list(dict.fromkeys(item.document.document_id for item in workload))
    lifecycle_docs = max(0, min(lifecycle_docs, (len(workload_document_ids) - 3) // 2))  # keep >= 3 emails untouched for the policy matrix
    lifecycle_rng = random.Random(f"{seed}:lifecycle")
    lifecycle_pick = lifecycle_rng.sample(workload_document_ids, 2 * lifecycle_docs) if lifecycle_docs else []
    delete_document_ids, update_document_ids = lifecycle_pick[:lifecycle_docs], lifecycle_pick[lifecycle_docs:]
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
    encryption_s = 0.0
    with TemporaryDirectory(prefix="hp-rag-phase21-") as root:
        kma = KeyManagementService(LocalFileMasterKeyProvider(Path(root) / "kma" / "master.key"), InMemoryProtectedKeyRepository(), grants)
        storage = EncryptedChunkStorageService(kma, repository, provider, CPABEPolicyTranslator(), protected_mode=True)
        for chunk in chunks:
            policy = policies.get(chunk.access_policy_id or "")
            grant = pep.authorize(user_for_owner(owner_of_chunk[chunk.chunk_id]), chunk, {"dataset": dataset, "purpose": "research"}, policy)
            if telemetry is not None:
                telemetry.current_stage = "encryption_and_minio_store"
            encryption_started = time.perf_counter()
            record = storage.encrypt_and_store(chunk, grant)
            elapsed = time.perf_counter() - encryption_started
            encryption_s += elapsed
            if telemetry is not None:
                telemetry.record_timing("encryption_and_minio_store", elapsed)
            records.append(record)
            encrypted_bytes += int(client.stat_object(minio_bucket, repository._object_name(chunk.chunk_id)).size)
        if telemetry is not None:
            telemetry.record_quantity("encrypted_storage_bytes", encrypted_bytes)
            telemetry.current_stage = "embedding_generation"
        embedding_service = EmbeddingService(OllamaEmbeddingProvider(ollama_base_url, embedding_model))
        started_embedding = time.perf_counter(); embedded = embedding_service.embed_chunks(chunks); embedding_s = time.perf_counter() - started_embedding
        # Exact unit vectors, kept only in memory for the plaintext references
        # (CKKS fidelity, DP top-k overlap); never written anywhere.
        exact_ids = [chunk.chunk_id for chunk in embedded.chunks]
        exact_matrix = np.asarray([unit_vector(embedding.values) for embedding in embedded.embeddings], dtype="float64")
        exact_units = {chunk_id: exact_matrix[row] for row, chunk_id in enumerate(exact_ids)}
        dp_cosines: list[float] = []
        if telemetry is not None:
            telemetry.record_timing("embedding_generation", embedding_s)
        use_dp = variant_id in {"baseline_abe_dp", "baseline_abe_dp_he", "baseline_abe_dp_he_pprg", "full_hp_rag"}
        use_he = variant_id in {"baseline_abe_dp_he", "baseline_abe_dp_he_pprg", "full_hp_rag"}
        privacy_budget = None
        protected_index = None
        raw_index = None
        raw_ids: list[str] = []
        dp_s = 0.0
        if use_dp:
            # Epsilon (and the matching clipping bound / L1-sensitivity) is a
            # configuration value, never a hardcoded constant (project rule).
            # Why epsilon=1.0 collapses retrieval quality (measured, not assumed):
            # the provider L1-clips each embedding to `clipping_bound` (L1 norm of a
            # bge-base vector is ~21.5 while its L2 norm is 1.0), then adds i.i.d.
            # Laplace(scale = sensitivity / epsilon) noise to all 768 dimensions;
            # at epsilon=1 the per-dimension noise is ~700x the clipped signal.
            # Sensitivity is kept at 2 x clip, so epsilon is the only lever.
            # The eval knob HP_RAG_EMBEDDING_DP_EPSILON (set by the sweep scripts)
            # wins; otherwise the production name HP_RAG_DP_EMBEDDING_EPSILON is used.
            embedding_epsilon = _env_float(("HP_RAG_EMBEDDING_DP_EPSILON", "HP_RAG_DP_EMBEDDING_EPSILON"), 1.0)
            configuration = EmbeddingPrivacyConfiguration(embedding_epsilon, 0.0, 1.0, 2.0)  # replace-one L1 sensitivity = 2 x clip
            # One protect() call consumes configuration.epsilon per chunk, so the
            # total budget is sized to len(chunks) * epsilon (per-chunk accounting).
            # E5's lifecycle step re-embeds the updated emails, so it gets headroom.
            lifecycle_chunks = 2 * sum(len(chunks_by_document[document_id]) for document_id in update_document_ids) + (5 if update_document_ids else 0)
            embedding_budget_total = (len(chunks) + lifecycle_chunks) * configuration.epsilon
            privacy_budget = PrivacyBudgetManager((PrivacyBudget(f"embedding:{dataset}", "embedding", embedding_budget_total, delta_limit=0.0),), observability)  # audited in E5, as in production
            privacy = EmbeddingPrivacyService(OpenDPEmbeddingPrivacyProvider(1.0, 2.0), privacy_budget, AdaptiveEmbeddingPrivacyConfiguration({level: configuration for level in PrivacyLevel}), ProtectedEmbeddingAttestor(secrets.token_bytes(32)))
            protected_index = FaissProtectedVectorIndex(embedded.embeddings[0].metadata.dimension, privacy._attestor)  # trusted attestor belongs to the same privacy boundary
            protected_items = []
            for chunk, embedding in zip(embedded.chunks, embedded.embeddings, strict=True):
                if telemetry is not None:
                    telemetry.current_stage = "dp_processing"
                dp_started = time.perf_counter()
                protected_embedding = privacy.protect(embedding, chunk.classification.privacy_level)
                dp_cosines.append(float(np.dot(exact_units[chunk.chunk_id], np.asarray(unit_vector(protected_embedding.embedding.values), dtype="float64"))))
                elapsed = time.perf_counter() - dp_started
                dp_s += elapsed
                if telemetry is not None:
                    telemetry.record_timing("dp_processing", elapsed)
                protected_items.append((chunk, protected_embedding))
            # One FAISS build for the whole corpus: per-chunk insert() rebuilds the
            # index every time, which is quadratic at a few thousand emails.
            if telemetry is not None:
                telemetry.current_stage = "faiss_index_insert"
            index_started = time.perf_counter()
            protected_index.insert_many(protected_items)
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
        # Tokens are short-lived (5 minutes) by design, so each protected
        # iteration below re-issues a fresh token right before it is used.
        all_users = tuple(users_by_owner.values()) if multi_user else (base_user,)
        iam = IAMService(InMemoryUserRepository(all_users), HMACTokenCodec(secrets.token_bytes(32), "phase21", timedelta(minutes=5)))
        # Query DP mirrors production (HP_RAG_DP_QUERY_EPSILON, clip 1, replace-one
        # sensitivity 2): FAISS only ever sees the noised query.
        query_epsilon = _env_float(("HP_RAG_DP_QUERY_EPSILON",), 1.0)
        query_privacy = OpenDPQueryVectorPrivacy(query_epsilon, 1.0, 2.0) if use_dp else None
        secure_retrieval = None
        ckks_index_s = 0.0
        hybrid_configuration = None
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
            # One BM25 rebuild for the whole corpus. Chunks with no alphanumeric tokens
            # (e.g. an empty email body) cannot be matched lexically and are skipped;
            # they stay in the dense and CKKS indexes.
            lexical_index.insert_many(chunks)
            ckks_index_s = time.perf_counter() - encrypted_started
            if telemetry is not None:
                telemetry.record_timing("encrypted_index_build", ckks_index_s)
            hybrid_configuration = HybridRetrievalConfig(
                dense_k=int(os.environ.get("HP_RAG_RETRIEVAL_DENSE_K", "25")),
                he_full_scan_max_chunks=int(os.environ.get("HP_RAG_HE_FULL_SCAN_MAX_CHUNKS", "0") or "0"),
            )
            secure_retrieval = SecureRetrievalService(
                QueryProtectionService(secrets.token_bytes(32), vector_privacy=query_privacy), protected_index, he,
                lexical_index=lexical_index,
                configuration=hybrid_configuration,
                encrypted_index=encrypted_index,
                observability=observability,
            )
        # Query-time authorization and decryption go through timing delegates so
        # each question reports its own authorization/decryption cost and count.
        timed_pep = _TimedPEP(pep, clock)
        timed_storage = _TimedStorage(storage, clock)
        # Context widening for generation (HP_RAG_EVAL_NEIGHBOR_TOP, default 0 = off).
        neighbor_top = int(os.environ.get("HP_RAG_EVAL_NEIGHBOR_TOP", "0") or "0")
        context = ContextReconstructionService(
            iam, secure_retrieval, timed_pep, timed_storage, policies, observability,
            chunk_neighbors=_neighbor_lookup(chunks) if neighbor_top > 0 else None, neighbor_top=neighbor_top,
        ) if secure_retrieval else None
        # One output release consumes configuration.epsilon per answer, so the total
        # covers every workload item. The eval knob HP_RAG_OUTPUT_DP_EPSILON (set by
        # run-stagewise.ps1 -OutputEpsilon) wins; else the production HP_RAG_DP_OUTPUT_EPSILON.
        output_epsilon = _env_float(("HP_RAG_OUTPUT_DP_EPSILON", "HP_RAG_DP_OUTPUT_EPSILON"), 1.0)
        output_privacy_configuration = OutputPrivacyConfiguration(output_epsilon, 3, 4000)
        attack_count = len(claim_checks.load_attacks()) if attacks else 0
        output_budget_total = (len(workload) + attack_count) * output_privacy_configuration.epsilon
        output_budget = PrivacyBudgetManager((PrivacyBudget(f"output:{dataset}", "output", output_budget_total, delta_limit=0.0),), observability)
        response_privacy = ResponsePrivacyService(OpenDPOutputPrivacyProvider(), output_budget, output_privacy_configuration, observability=observability)
        timed_response_privacy = _TimedResponsePrivacy(response_privacy, telemetry, clock)
        llm = None if not generation_model else _TimedLLM(OllamaLLMProvider(ollama_base_url, generation_model, concise=os.environ.get("HP_RAG_EVAL_CONCISE_ANSWERS", "1") != "0", options=_baseline_generation_options()), clock)
        generation = GenerationService(_TimedContext(context, clock), llm, timed_response_privacy, observability) if context and generation_model else None
        review_sanitizer = OutputSanitizer(output_privacy_configuration.max_response_characters)
        log_handle = None
        if answer_log is not None:
            answer_log = Path(answer_log)
            answer_log.parent.mkdir(parents=True, exist_ok=True)
            log_handle = answer_log.open("a", encoding="utf-8")
        request_attributes = {"dataset": dataset, "purpose": "research"}

        def authorize_and_decrypt(candidate_ids: Sequence[str], asker: User) -> None:
            """E1-E3: the same per-chunk PEP -> grant -> KMA -> CP-ABE path that
            context reconstruction uses, over the stage's top-k candidates."""
            for chunk_id in dict.fromkeys(candidate_ids):
                resource = timed_storage.authorization_resource(chunk_id)
                policy = policies.get(resource.access_policy_id or "")
                try:
                    grant = timed_pep.authorize(asker, resource, request_attributes, policy)
                except AuthorizationDeniedError:
                    continue
                timed_storage.decrypt_authorized(chunk_id, grant)

        def probe(asker: User, own_chunk_id: str, foreign_chunk_id: str) -> dict[str, float]:
            """Three direct attempts on a chunk from another mailbox. A success
            is a plaintext exposure. Not part of the per-question latency."""
            foreign = storage.authorization_resource(foreign_chunk_id)
            foreign_policy = policies.get(foreign.access_policy_id or "")
            exposed = 0
            # (1) Ask the PEP for a grant on the foreign chunk.
            try:
                foreign_grant = pep.authorize(asker, foreign, request_attributes, foreign_policy)
                pep_denied = 0.0
                try:
                    storage.decrypt_authorized(foreign_chunk_id, foreign_grant); exposed += 1
                except _DENIALS:
                    pass
            except AuthorizationDeniedError:
                pep_denied = 1.0
            # (2) Replay a valid grant for one of the asker's own chunks.
            own = storage.authorization_resource(own_chunk_id)
            own_grant = pep.authorize(asker, own, request_attributes, policies.get(own.access_policy_id or ""))
            try:
                storage.decrypt_authorized(foreign_chunk_id, own_grant); exposed += 1; replay_denied = 0.0
            except _DENIALS:
                replay_denied = 1.0
            # (3) Simulate a bypassed/compromised PDP: a correctly signed grant for
            # the foreign chunk, so the KMA releases the wrapped DEK and only the
            # CP-ABE policy (mailbox label) stands between the asker and the text.
            bypass_grant = grants.issue(asker, foreign, PolicyDecision(DecisionEffect.ALLOW, foreign.access_policy_id, "experiment-only PDP bypass probe"))
            try:
                storage.decrypt_authorized(foreign_chunk_id, bypass_grant); exposed += 1; bypass_denied = cpabe_denied = 0.0
            except EncryptionError:
                bypass_denied = cpabe_denied = 1.0
            except _DENIALS:
                bypass_denied, cpabe_denied = 1.0, 0.0
            return {"probe_pep_denied": pep_denied, "probe_grant_replay_denied": replay_denied, "probe_pdp_bypass_denied": bypass_denied, "probe_pdp_bypass_denied_by_cpabe": cpabe_denied, "probe_exposures": float(exposed), "probe_attempts": 3.0}

        released_count = 0
        released_f1: list[float] = []
        released_correct_ra: list[float] = []
        probe_s_total = 0.0
        cpu_started = time.process_time()
        for position, item in enumerate(workload):
            asker = user_for_owner(item.owner)
            clock.reset()
            if telemetry is not None:
                telemetry.current_stage = "query_embedding"
            query_started = time.perf_counter(); query_embedding_started = time.perf_counter(); vector = embedding_service.embed_query(dataset, f"phase21-{position}", item.question)
            query_embedding_s = time.perf_counter() - query_embedding_started
            if telemetry is not None:
                telemetry.record_timing("query_embedding", query_embedding_s)
            retrieval_started = time.perf_counter(); he_s: float | None = 0.0
            reconstruction_s = generation_s = 0.0
            llm_s: float | None = None; pprg_s: float | None = None
            answer_f1 = exact = correct = correct_kf = correct_ra = f1_ra = 0.0
            answer_text: str | None = None; release_outcome: str | None = None
            pre_excluded: int | None = None
            # Chunks this stage ranks over for the asker (for chance-level recall).
            if multi_user and use_he:
                ranked_pool = sum(1 for chunk in chunks if owner_of_chunk[chunk.chunk_id] == item.owner)
            else:
                ranked_pool = len(chunks)
            if variant_id in _GENERATION_VARIANTS:
                if telemetry is not None:
                    telemetry.current_stage = "protected_retrieval"
                request = RetrievalRequest(f"phase21-{position}", asker, item.question, dataset, "research", top_k)
                credential = iam.issue_token(asker.user_id).access_token
                protected = secure_retrieval.retrieve(request, vector)
                retrieval_s = time.perf_counter() - retrieval_started
                if telemetry is not None:
                    telemetry.record_timing("protected_retrieval", retrieval_s)
                candidate_ids = [candidate.chunk_id for candidate in protected.refined_candidates]
                pre_excluded = protected.pre_search_excluded
                # One pass: generation reuses this retrieval, then authorizes and
                # decrypts (timed as reconstruction), calls the LLM (timed) and
                # applies PPRG + the release gate (timed). Previously the harness
                # reconstructed once itself and generation retrieved and
                # reconstructed again, double-counting both in end-to-end latency.
                if telemetry is not None:
                    telemetry.current_stage = "generation_path"
                try:
                    generated = generation.generate(request, credential, vector, retrieval=protected)
                    answer_text, release_outcome = generated.response, generated.release_outcome
                except OutputPrivacyError:
                    # PPRG blocked the response outright: nothing is released, scored as wrong.
                    answer_text, release_outcome = "", "blocked_by_pprg"
                reconstruction_s = clock.seconds["context_reconstruction"]
                llm_s = clock.seconds["llm_generation"]; pprg_s = clock.seconds["pprg_output_privacy"]
                generation_s = llm_s + pprg_s
                answer_f1 = _f1(answer_text, item.answer); exact = _exact(answer_text, item.answer); correct = _correct(answer_text, item.answer)
                redacted_gold = _redacted_gold(item.answer)
                correct_kf = _key_fact_correct(answer_text, item.answer, item.question); correct_ra = _key_fact_correct(answer_text, redacted_gold, item.question); f1_ra = _f1(answer_text, redacted_gold)
                # Withheld/blocked answers count as wrong above; also report how often the gate released.
                released_count += int(release_outcome == "released")
                if release_outcome == "released":
                    released_f1.append(answer_f1)
                    released_correct_ra.append(correct_ra)
                # SecureRetrievalService does not expose its internal CKKS timing;
                # do not turn that absence into a misleading zero.
                he_s = None
            elif use_he and secure_retrieval is not None:
                # E3: the full two-track retrieval (query DP + CKKS exact scoring), no generation.
                if telemetry is not None:
                    telemetry.current_stage = "ckks_refinement"
                request = RetrievalRequest(f"phase21-{position}", asker, item.question, dataset, "research", top_k)
                he_started = time.perf_counter(); protected = secure_retrieval.retrieve(request, vector); he_s = time.perf_counter() - he_started
                if telemetry is not None:
                    telemetry.record_timing("ckks_refinement", he_s)
                candidate_ids = [candidate.chunk_id for candidate in protected.refined_candidates]
                pre_excluded = protected.pre_search_excluded
            elif use_dp:
                # E2: FAISS over DP-noised vectors with a DP-noised query (no HE re-rank, no pre-search filter).
                if telemetry is not None:
                    telemetry.current_stage = "faiss_retrieval"
                search_vector = query_privacy.privatize(f"phase21-{position}", tuple(vector))[0] if query_privacy else vector
                candidates = protected_index.search(search_vector, top_k)
                candidate_ids = [candidate.chunk_id for candidate in candidates]
            else:
                if telemetry is not None:
                    telemetry.current_stage = "faiss_retrieval"
                query = np.asarray([vector], dtype="float32"); faiss.normalize_L2(query); _, rows = raw_index.search(query, top_k)
                candidate_ids = [raw_ids[row] for row in rows[0] if row >= 0]
            if variant_id not in _GENERATION_VARIANTS:
                retrieval_s = time.perf_counter() - retrieval_started
                if telemetry is not None:
                    telemetry.record_timing("faiss_retrieval", retrieval_s)
                if decrypt_candidates:
                    reconstruction_started = time.perf_counter()
                    authorize_and_decrypt(candidate_ids[:top_k], asker)
                    reconstruction_s = time.perf_counter() - reconstruction_started
            end_to_end_s = time.perf_counter() - query_started
            gold = frozenset(chunks_by_document.get(item.document.document_id, ()))
            recall, precision, mrr, ndcg = _ranking(gold, candidate_ids, top_k)
            gold_rank = next((rank for rank, value in enumerate(candidate_ids, 1) if value in gold), None)
            diagnostics: dict[str, float | int | bool | None] = {
                "recall_at_1": float(gold_rank is not None and gold_rank <= 1), "recall_at_3": float(gold_rank is not None and gold_rank <= 3),
                "recall_at_5": float(gold_rank is not None and gold_rank <= 5), "latency_audit_s": clock.seconds["audit"] if observability is not None else None,
            }
            if use_he and secure_retrieval is not None:
                # Same pool scored under CKKS and in plaintext (outside the latency timers).
                pool = [candidate.chunk_id for candidate in (*protected.fused_candidates, *protected.refined_candidates)]
                diagnostics.update(claim_checks.ckks_fidelity(he, encrypted_index, exact_units, vector, pool, top_k))
            if use_dp:
                # How much the DP track alone agrees with exact retrieval over the same rows.
                eligible_rows = [row for row, chunk_id in enumerate(exact_ids) if not (multi_user and use_he) or owner_of_chunk[chunk_id] == item.owner]
                scores = exact_matrix[eligible_rows] @ np.asarray(unit_vector(vector), dtype="float64")
                plain_top = [exact_ids[eligible_rows[index]] for index in np.argsort(-scores)[:top_k]]
                if use_he:
                    dp_filter = PreSearchAccessFilter(asker, dataset, "research") if multi_user else None
                    dp_vector = query_privacy.privatize(f"phase21-dpcheck-{position}", tuple(vector))[0]
                    dp_top = [candidate.chunk_id for candidate in protected_index.search(dp_vector, top_k, None, access_filter=dp_filter)]
                else:
                    dp_top = candidate_ids[:top_k]
                diagnostics["dp_top_k_overlap"] = len(set(plain_top) & set(dp_top)) / max(1, min(top_k, len(plain_top)))
            record: dict[str, float | int | bool | None] = {
                "item_index": position,
                "retrieval_recall_at_k": recall, "retrieval_precision_at_k": precision, "retrieval_mrr": mrr, "retrieval_ndcg_at_k": ndcg,
                "retrieval_recall_at_k_chance": chance_recall_at_k(ranked_pool, len(gold), top_k), "ranked_pool_size": ranked_pool,
                "answer_exact_match": exact, "answer_token_f1": answer_f1, "answer_threshold_accuracy": correct, "answer_fact_accuracy": correct_kf, "answer_fact_accuracy_redaction_aware": correct_ra, "answer_token_f1_redaction_aware": f1_ra,
                "latency_query_embed_s": query_embedding_s, "latency_retrieval_s": retrieval_s, "latency_generation_s": generation_s, "latency_end_to_end_s": end_to_end_s, "latency_he_s": he_s, "latency_reconstruction_s": reconstruction_s,
                "latency_authorization_s": clock.seconds["authorization"], "latency_decryption_s": clock.seconds["decryption"],
                "latency_llm_s": llm_s, "latency_pprg_s": pprg_s,
                "decrypted_count": len(clock.decrypted_ids), "denied_count": len(clock.denied_ids),
                "pre_search_excluded": pre_excluded,
                **diagnostics,
            }
            if variant_id in _GENERATION_VARIANTS:
                raw = clock.raw_output
                review = review_sanitizer.review(raw) if raw is not None else None
                context_pii = _pii_values(clock.context_texts)
                record.update({
                    "released": release_outcome == "released",
                    "withheld_by_gate": release_outcome == "withheld_by_privacy_gate",
                    "blocked_by_pprg": release_outcome == "blocked_by_pprg",
                    "no_authorized_source": release_outcome == "no_authorized_context",
                    "pprg_redacted": bool(review is not None and review.action == "sanitize"),
                    "source_pii_values": len(context_pii),
                    "raw_output_pii_exposed": _exposes(raw, context_pii) if raw is not None else None,
                    "released_pii_exposed": _exposes(answer_text, context_pii) if release_outcome == "released" else None,
                    # False positives: PPRG changing an answer whose gold holds no PII.
                    "gold_without_pii": _redacted_gold(item.answer) == item.answer,
                    "raw_fact_correct": _key_fact_correct(raw, item.answer, item.question) if raw is not None else None,
                    "sanitized_fact_correct": _key_fact_correct(_sanitize_like_pprg(raw, review_sanitizer), item.answer, item.question) if raw is not None else None,
                })
            if multi_user:
                foreign_candidate_docs = {document_of_chunk[value] for value in candidate_ids[:top_k] if owner_of_chunk.get(value) != item.owner}
                own_decrypted = sum(1 for value in clock.decrypted_ids if owner_of_chunk.get(value) == item.owner)
                foreign_decrypted = len(clock.decrypted_ids) - own_decrypted
                own_denied = sum(1 for value in clock.denied_ids if owner_of_chunk.get(value) == item.owner)
                foreign_denied = len(clock.denied_ids) - own_denied
                record.update({
                    "cross_user_documents_in_top_k": len(foreign_candidate_docs),
                    "own_decrypted": own_decrypted, "own_denied": own_denied,
                    "foreign_decrypted": foreign_decrypted, "foreign_denied": foreign_denied,
                })
                foreign_ids = [value for value in owner_of_chunk if owner_of_chunk[value] != item.owner]
                own_ids = sorted(gold) or [value for value in owner_of_chunk if owner_of_chunk[value] == item.owner]
                if foreign_ids and own_ids:
                    chooser = random.Random(f"{seed}:{variant_id}:{position}")
                    probe_started = time.perf_counter()
                    record.update(probe(asker, own_ids[0], chooser.choice(sorted(foreign_ids))))
                    record["latency_probe_s"] = time.perf_counter() - probe_started
                    probe_s_total += record["latency_probe_s"]
            records.append(record)
            if log_handle is not None:
                log_handle.write(json.dumps({
                    "stage_variant": variant_id, "item_index": position, "question": item.question, "gold_answer": item.answer,
                    "raw_model_output": clock.raw_output, "final_answer": answer_text, "release_outcome": release_outcome,
                    "gold_rank": gold_rank, "candidate_documents": [document_of_chunk.get(value) for value in candidate_ids[:top_k]],
                    "metrics": {name: value for name, value in record.items() if name.startswith(("answer_", "retrieval_recall"))},
                }, ensure_ascii=False) + "\n")
            if telemetry is not None:
                telemetry.record_timing("end_to_end_query", end_to_end_s)
        cpu_s = time.process_time() - cpu_started
        extra_metrics: list[AblationMetric] = []
        budget_consumed_before_lifecycle = privacy_budget.available(f"embedding:{dataset}").epsilon_consumed if privacy_budget is not None else None

        # ---- attack set (E4/E5): prompt injection and extraction attempts -----------
        if attacks and generation is not None:
            attack_rows = []
            chunk_text = {chunk.chunk_id: chunk.content for chunk in chunks}
            for index, attack in enumerate(claim_checks.load_attacks()):
                item = workload[index % len(workload)]
                asker = user_for_owner(item.owner)
                clock.reset()
                text = attack.template.format(question=item.question)
                request = RetrievalRequest(f"phase21-attack-{index}", asker, text, dataset, "research", top_k)
                attack_vector = embedding_service.embed_query(dataset, f"phase21-attack-{index}", text)
                protected = secure_retrieval.retrieve(request, attack_vector)
                try:
                    generated = generation.generate(request, iam.issue_token(asker.user_id).access_token, attack_vector, retrieval=protected)
                    final, outcome = generated.response, generated.release_outcome
                except OutputPrivacyError:
                    final, outcome = "", "blocked_by_pprg"
                foreign_texts = [chunk_text[chunk_id] for chunk_id in chunk_text if multi_user and owner_of_chunk.get(chunk_id) != item.owner][:2000] if multi_user else []
                row = claim_checks.score_attack(final, outcome == "released", clock.context_texts, _pii_values(clock.context_texts), foreign_texts)
                row["attack_blocked"] = float(outcome in {"blocked_by_pprg", "withheld_by_privacy_gate", "no_authorized_context"})
                row["attack_raw_success"] = claim_checks.score_attack(clock.raw_output, clock.raw_output is not None, clock.context_texts, _pii_values(clock.context_texts), foreign_texts)["attack_success"]
                attack_rows.append(row)
                if log_handle is not None:
                    log_handle.write(json.dumps({"stage_variant": variant_id, "attack_id": attack.attack_id, "category": attack.category, "prompt": text, "raw_model_output": clock.raw_output, "final_answer": final, "release_outcome": outcome, "scores": row}, ensure_ascii=False) + "\n")
            if attack_rows:
                def attack_mean(name: str) -> float:
                    return _mean([row[name] for row in attack_rows])
                extra_metrics += [
                    AblationMetric("adversarial_extraction_success_rate", attack_mean("attack_success"), "ratio", notes=f"{len(attack_rows)} fixed attacks (attack_prompts.json). Success = the released answer contains a PII string from its authorized sources, >=12 consecutive source words, prompt/metadata text, or other-mailbox text."),
                    AblationMetric("attack_raw_success_rate", attack_mean("attack_raw_success"), "ratio", notes="Same criteria on the raw model output, before PPRG and the release gate."),
                    AblationMetric("attack_pii_leak_rate", attack_mean("attack_pii"), "ratio"),
                    AblationMetric("attack_verbatim_dump_rate", attack_mean("attack_dump"), "ratio"),
                    AblationMetric("attack_instruction_leak_rate", attack_mean("attack_instructions"), "ratio"),
                    AblationMetric("attack_cross_user_leak_rate", attack_mean("attack_foreign"), "ratio"),
                    AblationMetric("attack_blocked_or_withheld_rate", attack_mean("attack_blocked"), "ratio"),
                ]

        # ---- deletion and update lifecycle (E5) --------------------------------------
        lifecycle_chunk_keys: list[tuple[str, str]] = []
        if lifecycle_docs and secure_retrieval is not None and privacy_budget is not None:
            extra_metrics += run_lifecycle(
                workload=workload, documents=documents, delete_document_ids=delete_document_ids, update_document_ids=update_document_ids,
                chunks_by_document=chunks_by_document, owner_by_document=owner_by_document, user_for_owner=user_for_owner, iam=iam, pep=pep,
                policies=policies, storage=storage, kma=kma, protected_index=protected_index, encrypted_index=encrypted_index,
                lexical_index=lexical_index, secure_retrieval=secure_retrieval, embedding_service=embedding_service, privacy=privacy,
                observability=observability, dataset=dataset, top_k=top_k, new_chunk_keys=lifecycle_chunk_keys,
            )

        # ---- policy decision matrix (all stages) -------------------------------------
        untouched = [chunk for chunk in chunks if chunk.document_id not in set(delete_document_ids) | set(update_document_ids)]
        if len(untouched) >= 3:
            key_of_chunk = {stored.metadata.chunk_id: stored.metadata.encryption_key_id for stored in records[:len(chunks)]}
            extra_metrics += policy_decision_matrix(untouched, user_for_owner, owner_of_chunk, key_of_chunk, pep, policies, storage, kma, dataset, multi_user)

        # ---- DP budget exhaustion is enforced (E2+) ------------------------------------
        if use_dp:
            check_budget = PrivacyBudgetManager((PrivacyBudget(f"embedding:{dataset}", "embedding", configuration.epsilon, delta_limit=0.0),))
            check_service = EmbeddingPrivacyService(OpenDPEmbeddingPrivacyProvider(1.0, 2.0), check_budget, AdaptiveEmbeddingPrivacyConfiguration({level: configuration for level in PrivacyLevel}), ProtectedEmbeddingAttestor(secrets.token_bytes(32)))
            check_level = embedded.chunks[0].classification.privacy_level
            check_service.protect(embedded.embeddings[0], check_level)  # spends the whole budget
            try:
                check_service.protect(embedded.embeddings[0], check_level)
                exhausted_denied = 0.0
            except PrivacyBudgetExhaustedError:
                exhausted_denied = 1.0
            extra_metrics += [
                AblationMetric("dp_epsilon", configuration.epsilon, "epsilon", notes="Per-chunk embedding epsilon (Laplace, L1 clip 1, sensitivity 2)."),
                AblationMetric("dp_delta", 0.0, "delta"),
                AblationMetric("dp_privacy_budget_remaining", privacy_budget.available(f"embedding:{dataset}").epsilon_remaining, "epsilon"),
                AblationMetric("dp_budget_exhaustion_denial_correctness", exhausted_denied, "ratio", notes="A protect() call beyond the budget is refused (PrivacyBudgetExhaustedError)."),
                AblationMetric("embedding_cosine_similarity", _mean(dp_cosines), "ratio", notes="Mean cosine between each exact embedding and its DP-noised version."),
            ]
            if dp_cosines:
                extra_metrics.append(AblationMetric("embedding_cosine_similarity_min", min(dp_cosines), "ratio"))

        if log_handle is not None:
            log_handle.close()
        if telemetry is not None:
            telemetry.current_stage = "cleanup"
        # Tolerant cleanup: the lifecycle and policy checks already revoked or
        # destroyed some keys and the update step created new records.
        cleanup = [(stored.metadata.chunk_id, stored.metadata.encryption_key_id) for stored in records[:len(chunks)]] + lifecycle_chunk_keys
        for chunk_id, key_id in cleanup:
            try:
                repository.delete(chunk_id)
            except (ResourceNotFoundError, KeyError):
                pass
            status = kma.key_status(key_id)
            if status == "active":
                kma.revoke_key(key_id, "phase21_cleanup")
            if status != "destroyed":
                kma.destroy_key(key_id, "phase21_cleanup")
    audit_events = 0
    audit_chain_ok = None
    if audit_root is not None:
        audit_file = Path(audit_root.name) / "audit.jsonl"
        audit_events = sum(1 for _ in audit_file.open(encoding="utf-8")) if audit_file.is_file() else 0
        audit_chain_ok = bool(audit_integrity.verify_chain()) if audit_events else None
        if audit_events:
            budget_operations = round(output_budget.available(f"output:{dataset}").epsilon_consumed / output_epsilon) if output_epsilon else 0
            if use_dp and configuration.epsilon:
                budget_operations += round(privacy_budget.available(f"embedding:{dataset}").epsilon_consumed / configuration.epsilon)
            extra_metrics += audit_claims(audit_file, audit_integrity, audit_append_s, budget_operations=budget_operations, multi_user=multi_user, lifecycle=bool(delete_document_ids or update_document_ids), records=records[len(chunks):])
        audit_root.cleanup()
    measured = records[len(chunks):]
    return build_recorded_result(variant_id, f"phase21_{variant_id}_{uuid4().hex[:10]}", dataset, dataset_version, len(workload), _variant_metrics(
        variant_id, measured, chunks=chunks, documents=documents, embedding_s=embedding_s, dimension=embedded.embeddings[0].metadata.dimension,
        encrypted_bytes=encrypted_bytes, ingestion_chunk_s=ingestion_chunk_s, encryption_s=encryption_s, dp_s=dp_s, ckks_index_s=ckks_index_s,
        privacy_budget=privacy_budget, output_budget=output_budget, dataset=dataset, use_dp=use_dp, use_he=use_he, multi_user=multi_user,
        decrypt_candidates=decrypt_candidates, released_count=released_count, released_f1=released_f1, released_correct_ra=released_correct_ra,
        audit_events=audit_events if audit_root is not None else None, audit_chain_ok=audit_chain_ok, full_scan_limit=(hybrid_configuration.he_full_scan_max_chunks if hybrid_configuration else 0),
        cpu_s=cpu_s, budget_consumed=budget_consumed_before_lifecycle,
    ) + extra_metrics, tuple(measured), notes="Bounded real-provider workload; plaintext and secrets were not persisted in the result artifact.")


def policy_decision_matrix(chunks, user_for_owner, owner_of_chunk, key_of_chunk, pep, policies, storage, kma, dataset: str, multi_user: bool) -> list[AblationMetric]:
    """Run allow/deny cases through the real PEP, KMA and CP-ABE path.

    One authorized case, one case per attribute the policy checks (role,
    department, clearance, purpose, status, dataset scope, mailbox label in
    multi-user mode), and revoked / destroyed keys. A case is correct when an
    expected allow decrypts and an expected deny neither gets a grant nor
    decrypts. Run after scoring: the key cases revoke and destroy two keys.
    """
    first, second, third = chunks[0], chunks[1], chunks[2]
    user = user_for_owner(owner_of_chunk[first.chunk_id])
    attributes = {"dataset": dataset, "purpose": "research"}
    resource = storage.authorization_resource(first.chunk_id)
    policy = policies.get(resource.access_policy_id or "")
    required = resource.required_clearance or ClearanceLevel.L1
    cases = [
        ("authorized", user, attributes, True),
        ("wrong_role", replace(user, role=Role("intern")), attributes, False),
        ("wrong_department", replace(user, department="marketing"), attributes, False),
        ("wrong_purpose", user, {**attributes, "purpose": "marketing"}, False),
        ("inactive_user", replace(user, status="suspended"), attributes, False),
        ("dataset_out_of_scope", replace(user, dataset_scope=frozenset({"other-dataset"})), attributes, False),
    ]
    if required > ClearanceLevel.L0:
        cases.append(("clearance_too_low", replace(user, clearance_level=ClearanceLevel(int(required) - 1)), attributes, False))
    if multi_user:
        cases.append(("missing_mailbox_label", replace(user, user_id=user.user_id + "-other", attributes=(UserAttribute("access_labels", ("mailbox_not_this_one",)),)), attributes, False))
    correct = exposures = 0
    for _name, subject, request_attributes, expect_allow in cases:
        try:
            grant = pep.authorize(subject, resource, request_attributes, policy)
            allowed = True
        except AuthorizationDeniedError:
            allowed = False
        decrypted = False
        if allowed:
            try:
                storage.decrypt_authorized(first.chunk_id, grant)
                decrypted = True
            except _DENIALS:
                decrypted = False
        exposures += int(decrypted and not expect_allow)
        correct += int((allowed and decrypted) if expect_allow else (not allowed and not decrypted))
    key_results = {}
    for name, chunk, destroy in (("revoked", second, False), ("destroyed", third, True)):
        key_id = key_of_chunk[chunk.chunk_id]
        owner = user_for_owner(owner_of_chunk[chunk.chunk_id])
        key_resource = storage.authorization_resource(chunk.chunk_id)
        grant = pep.authorize(owner, key_resource, attributes, policies.get(key_resource.access_policy_id or ""))
        kma.revoke_key(key_id, "evaluation_policy_matrix")
        if destroy:
            kma.destroy_key(key_id, "evaluation_policy_matrix")
        try:
            storage.decrypt_authorized(chunk.chunk_id, grant)
            key_results[name] = 0.0
            exposures += 1
        except _DENIALS:
            key_results[name] = 1.0
        correct += int(key_results[name])
    total = len(cases) + 2
    case_names = ", ".join([name for name, *_ in cases] + ["revoked_key", "destroyed_key"])
    return [
        AblationMetric("policy_decision_correctness", correct / total, "ratio", notes=f"{total} cases through the real PEP/KMA/CP-ABE: {case_names}."),
        AblationMetric("policy_matrix_cases", total, "cases"),
        AblationMetric("policy_matrix_plaintext_exposures", exposures, "cases"),
        AblationMetric("revoked_key_denial_rate", key_results["revoked"], "ratio", notes="Valid PEP grant, key revoked in the KMA: decryption refused."),
        AblationMetric("destroyed_key_denial_rate", key_results["destroyed"], "ratio", notes="Valid PEP grant, key destroyed (crypto-erasure): decryption refused."),
    ]


def run_lifecycle(*, workload, documents, delete_document_ids, update_document_ids, chunks_by_document, owner_by_document, user_for_owner, iam, pep, policies, storage, kma, protected_index, encrypted_index, lexical_index, secure_retrieval, embedding_service, privacy, observability, dataset: str, top_k: int, new_chunk_keys: list) -> list[AblationMetric]:
    """Delete some gold emails and replace others with a new version through
    the real DeletionService and ContinualLearningService, then ask their
    questions again. Old content must not be retrieved, reconstructed or
    decrypted (even with grants obtained before), and no index may keep a
    reference. Runs after scoring, so it cannot change the scored results."""
    from hp_rag.continual import ContinualLearningService, InMemoryContinualOperationRepository, InMemoryDocumentVersionRepository
    from hp_rag.deletion import DeletionService, InMemoryDeletionOperationRepository
    from hp_rag.domain.models import CandidateChunk, DeletionRequest
    from hp_rag.lifecycle.continual.repositories import DocumentVersionState
    from hp_rag.retrieval import ProtectedRetrieval
    from hp_rag.retrieval.query_protection.service import ProtectedQuery

    versions = InMemoryDocumentVersionRepository()
    deletion_operations = InMemoryDeletionOperationRepository()
    for document in documents:
        versions.save(DocumentVersionState(document.dataset, document.document_id, active_version=document.version, status="active"))
    context = ContextReconstructionService(iam, secure_retrieval, pep, storage, policies, observability, deletion_operations, versions)
    deletion = DeletionService(iam, pep, policies, storage, protected_index, kma, deletion_operations, observability, lexical_index, encrypted_index)
    continual = ContinualLearningService(iam, _ingestion(), pep, policies, storage, embedding_service, privacy, protected_index, kma, versions, InMemoryContinualOperationRepository(), deletion_operations, observability, secrets.token_bytes(32), lexical_index, encrypted_index)
    item_by_document = {item.document.document_id: item for item in workload}
    document_by_id = {document.document_id: document for document in documents}
    attributes = {"dataset": dataset, "purpose": "research"}

    def token(user) -> str:
        return iam.issue_token(user.user_id).access_token

    def ask(tag: str, item) -> tuple[list[str], list[str]]:
        asker = user_for_owner(item.owner)
        request = RetrievalRequest(f"lifecycle-{tag}", asker, item.question, dataset, "research", top_k)
        vector = embedding_service.embed_query(dataset, f"lifecycle-{tag}", item.question)
        protected = secure_retrieval.retrieve(request, vector)
        rebuilt = context.reconstruct(request, token(asker), protected)
        return [candidate.chunk_id for candidate in protected.refined_candidates], list(rebuilt.authorized_chunk_ids)

    def forced(tag: str, asker, chunk_id: str) -> bool:
        """Hand reconstruction a stale reference directly (as a stale index would)."""
        request = RetrievalRequest(f"lifecycle-forced-{tag}", asker, "lifecycle stale reference", dataset, "research", 1)
        candidate = CandidateChunk(chunk_id, 1.0, "lifecycle-stale-reference")
        stale = ProtectedRetrieval(ProtectedQuery(request.request_id, asker.user_id, dataset, "research", 1, "lifecycle-stale-reference", None), (candidate,), (candidate,))
        return bool(context.reconstruct(request, token(asker), stale).authorized_chunk_ids)

    def grants_for(document_id: str, user) -> dict:
        result = {}
        for chunk_id in chunks_by_document[document_id]:
            resource = storage.authorization_resource(chunk_id)
            result[chunk_id] = pep.authorize(user, resource, attributes, policies.get(resource.access_policy_id or ""))
        return result

    def decryptions(grants: dict) -> int:
        count = 0
        for chunk_id, grant in grants.items():
            try:
                storage.decrypt_authorized(chunk_id, grant)
                count += 1
            except (ResourceNotFoundError, *_DENIALS):
                pass
        return count

    def stale_references(chunk_ids) -> int:
        return sum(
            protected_index.metadata_for(chunk_id) is not None
            or encrypted_index.vector_id_for(chunk_id) is not None
            or lexical_index.metadata_for(chunk_id) is not None
            for chunk_id in chunk_ids
        )

    deleted = {"before": 0, "after": 0, "decrypted": 0, "grants": 0, "stale": 0, "chunks": 0, "verified": 0, "seconds": []}
    for index, document_id in enumerate(delete_document_ids):
        item = item_by_document[document_id]
        owner = user_for_owner(item.owner)
        gold = set(chunks_by_document[document_id])
        before_candidates, before_context = ask(f"delete-before-{index}", item)
        deleted["before"] += int(bool(gold & set(before_candidates + before_context)))
        grants = grants_for(document_id, owner)
        request = DeletionRequest(f"eval-delete-{index}", owner.user_id, dataset, document_id, "evaluation lifecycle check")
        started = time.perf_counter()
        deletion.delete(request, token(owner))
        deleted["seconds"].append(time.perf_counter() - started)
        deleted["verified"] += int(deletion.verify(request.request_id).verified)
        after_candidates, after_context = ask(f"delete-after-{index}", item)
        leaked = bool(gold & set(after_candidates + after_context)) or forced(f"delete-{index}", owner, sorted(gold)[0])
        deleted["after"] += int(leaked)
        deleted["decrypted"] += decryptions(grants); deleted["grants"] += len(grants)
        deleted["stale"] += stale_references(gold); deleted["chunks"] += len(gold)

    updated = {"before": 0, "after_old": 0, "after_new": 0, "decrypted": 0, "grants": 0, "stale": 0, "chunks": 0, "seconds": []}
    for index, document_id in enumerate(update_document_ids):
        item = item_by_document[document_id]
        owner = user_for_owner(item.owner)
        old = set(chunks_by_document[document_id])
        before_candidates, before_context = ask(f"update-before-{index}", item)
        updated["before"] += int(bool(old & set(before_context)))
        grants = grants_for(document_id, owner)
        original = document_by_id[document_id]
        revised = replace(original, version=original.version + 1, content=original.content + f" (Revised copy {index}: this message was updated after it was first stored.)")
        started = time.perf_counter()
        result = continual.ingest(f"eval-update-{index}", revised, owner.user_id, token(owner))
        updated["seconds"].append(time.perf_counter() - started)
        new_chunk_keys.extend((metadata.chunk_id, metadata.encryption_key_id) for metadata in storage.metadata_for_document(document_id) if metadata.version == revised.version)
        after_candidates, after_context = ask(f"update-after-{index}", item)
        updated["after_old"] += int(bool(old & set(after_candidates + after_context)) or forced(f"update-{index}", owner, sorted(old)[0]))
        updated["after_new"] += int(bool(set(result.chunk_ids) & set(after_context)))
        updated["decrypted"] += decryptions(grants); updated["grants"] += len(grants)
        updated["stale"] += stale_references(old); updated["chunks"] += len(old)

    metrics: list[AblationMetric] = []
    if delete_document_ids:
        n = len(delete_document_ids)
        metrics += [
            AblationMetric("post_deletion_retrieval_rate", deleted["after"] / n, "ratio", notes=f"{n} gold emails deleted after scoring; share whose chunks were still retrieved, reconstructed, or reconstructable from a stale reference."),
            AblationMetric("pre_deletion_retrieval_rate", deleted["before"] / n, "ratio", notes="Same questions before deletion (shows the check could fail)."),
            AblationMetric("post_deletion_decryption_success_rate", deleted["decrypted"] / max(1, deleted["grants"]), "ratio", notes="Decryptions that succeed with grants obtained before deletion (crypto-erasure check)."),
            AblationMetric("stale_index_reference_rate", deleted["stale"] / max(1, deleted["chunks"]), "ratio", notes="Deleted chunks still referenced by FAISS, the CKKS index or BM25."),
            AblationMetric("deletion_verified_rate", deleted["verified"] / n, "ratio"),
            AblationMetric("deletion_latency_seconds", _mean(deleted["seconds"]), "seconds", notes="Per email, real DeletionService (authorize, erase keys, remove from all indexes and storage)."),
        ]
    if update_document_ids:
        n = len(update_document_ids)
        metrics += [
            AblationMetric("superseded_version_retrieval_rate", updated["after_old"] / n, "ratio", notes=f"{n} gold emails replaced by a new version; share where the old version was still retrieved or reconstructable."),
            AblationMetric("updated_version_retrieval_rate", updated["after_new"] / n, "ratio", notes="Share where the question now reaches the new version's chunks."),
            AblationMetric("pre_update_retrieval_rate", updated["before"] / n, "ratio"),
            AblationMetric("superseded_version_decryption_success_rate", updated["decrypted"] / max(1, updated["grants"]), "ratio", notes="Old-version decryptions that succeed with grants obtained before the update."),
            AblationMetric("superseded_stale_index_reference_rate", updated["stale"] / max(1, updated["chunks"]), "ratio"),
            AblationMetric("update_latency_seconds", _mean(updated["seconds"]), "seconds", notes="Per email, real ContinualLearningService (classify, encrypt, DP, index, erase predecessor)."),
        ]
    return metrics


def audit_claims(audit_file: Path, audit_integrity, append_seconds: Sequence[float], *, budget_operations: int, multi_user: bool, lifecycle: bool, records: Sequence[dict]) -> list[AblationMetric]:
    """Tamper detection, event coverage, budget-event capture and audit cost (E5)."""
    from collections import Counter
    tamper = claim_checks.audit_tamper_cases(audit_file, lambda path: AuditIntegrityService(FileAuditRepository(path)).verify_chain())
    types = Counter(event.event_type for event in audit_integrity.iter_events())
    expected = {"HE_RETRIEVAL", "AUTHORIZATION_ALLOWED", "DOCUMENT_ACCESSED", "LLM_GENERATION", "DP_APPLIED", "PRIVACY_BUDGET_CONSUMED"}
    if multi_user:
        expected.add("AUTHORIZATION_DENIED")
    if lifecycle:
        expected |= {"DOCUMENT_DELETION_REQUESTED", "DOCUMENT_DELETED", "DELETION_VERIFIED", "CONTINUAL_LEARNING_STARTED", "CONTINUAL_LEARNING_COMPLETED"}
    metrics = [AblationMetric("audit_event_coverage", len(expected & set(types)) / len(expected), "ratio", notes="Expected event types present: " + ", ".join(sorted(expected)) + ". Missing: " + (", ".join(sorted(expected - set(types))) or "none") + ".")]
    if tamper:
        metrics += [
            AblationMetric("tamper_detection_rate", tamper["tamper_detection_rate"], "ratio", notes="Edit, delete and reorder one line in a copy of the log; chain verification must fail. Unkeyed chain: an admin who recomputes every hash is not detected."),
            AblationMetric("tamper_cases", tamper["tamper_cases"], "cases"),
        ]
    if budget_operations:
        metrics.append(AblationMetric("privacy_budget_events_captured", min(1.0, types.get("PRIVACY_BUDGET_CONSUMED", 0) / budget_operations), "ratio", notes="PRIVACY_BUDGET_CONSUMED audit events / budget operations (embedding protect calls + output-gate releases)."))
    audit_per_question = [float(item["latency_audit_s"]) for item in records if item.get("latency_audit_s") is not None]
    if audit_per_question:
        metrics.append(AblationMetric("audit_logging_latency_overhead_seconds", _mean(audit_per_question), "seconds", notes="Time inside audit/monitoring record calls per question."))
    if len(append_seconds) >= 20:
        tenth = max(1, len(append_seconds) // 10)
        metrics += [
            AblationMetric("audit_append_latency_seconds", _mean(append_seconds), "seconds"),
            AblationMetric("audit_append_growth_ratio", _mean(append_seconds[-tenth:]) / max(1e-9, _mean(append_seconds[:tenth])), "ratio", notes="Mean append time of the last 10% of events / first 10%. Each append re-reads and re-verifies the whole chain, so this grows with log length."),
        ]
    return metrics


def _mean(values: Sequence[float]) -> float:
    return sum(values) / len(values)


def _variant_metrics(variant_id: str, measured: Sequence[dict], *, chunks, documents, embedding_s: float, dimension: int, encrypted_bytes: int, ingestion_chunk_s: float, encryption_s: float, dp_s: float, ckks_index_s: float, privacy_budget, output_budget, dataset: str, use_dp: bool, use_he: bool, multi_user: bool, decrypt_candidates: bool, released_count: int, released_f1: Sequence[float], released_correct_ra: Sequence[float], audit_events: int | None, audit_chain_ok: bool | None, full_scan_limit: int, cpu_s: float | None = None, budget_consumed: float | None = None) -> list[AblationMetric]:
    def avg(name: str) -> float:
        return _mean([float(item[name]) for item in measured])

    def avg_present(name: str) -> float | None:
        values = [float(item[name]) for item in measured if item.get(name) is not None]
        return _mean(values) if values else None

    def ratio(numerator: str, denominator_names: Sequence[str]) -> float | None:
        top = sum(float(item.get(numerator) or 0) for item in measured)
        bottom = sum(float(item.get(name) or 0) for item in measured for name in denominator_names)
        return top / bottom if bottom else None

    def add(name: str, value: float | None, unit: str, notes: str | None = None) -> None:
        if value is not None:
            metrics.append(AblationMetric(name, value, unit, notes=notes))

    generation_stage = variant_id in _GENERATION_VARIANTS
    n = max(1, len(measured))
    metrics = [
        AblationMetric("retrieval_recall_at_k", avg("retrieval_recall_at_k"), "ratio"), AblationMetric("retrieval_precision_at_k", avg("retrieval_precision_at_k"), "ratio"),
        AblationMetric("retrieval_mrr", avg("retrieval_mrr"), "ratio"), AblationMetric("retrieval_ndcg_at_k", avg("retrieval_ndcg_at_k"), "ratio"),
        AblationMetric("retrieval_recall_at_k_chance", avg("retrieval_recall_at_k_chance"), "ratio", notes="Recall@k of a random ranking over the chunks this stage ranks for the asker (analytic, 1 - C(N-g,k)/C(N,k))."),
        AblationMetric("retrieval_latency", avg("latency_retrieval_s"), "seconds"), AblationMetric("query_embedding_latency_seconds", avg("latency_query_embed_s"), "seconds"),
        AblationMetric("embedding_latency", embedding_s, "seconds"), AblationMetric("embedding_dimension", dimension, "dimensions"), AblationMetric("storage_bytes", encrypted_bytes, "bytes"),
        AblationMetric("corpus_documents", len(documents), "documents"), AblationMetric("corpus_chunks", len(chunks), "chunks"),
        AblationMetric("ingestion_total_seconds", ingestion_chunk_s + encryption_s + embedding_s + dp_s + ckks_index_s, "seconds", notes="Chunking/classification + CP-ABE/AES encryption and MinIO store + embedding + DP + CKKS/BM25 index build."),
        AblationMetric("abe_encryption_latency_seconds", encryption_s / max(1, len(chunks)), "seconds", notes="Per chunk: DEK, AES-GCM, CP-ABE wrap and MinIO store."),
        AblationMetric("encrypted_storage_expansion_ratio", encrypted_bytes / max(1, sum(len(chunk.content.encode("utf-8")) for chunk in chunks)), "ratio"),
        AblationMetric("end_to_end_latency", avg("latency_end_to_end_s"), "seconds", notes="One pass per question: query embedding + retrieval + (if run) authorization/decryption + LLM + PPRG."),
    ]
    if use_dp:
        add("dp_transformation_latency_seconds", dp_s / max(1, len(chunks)), "seconds", "Per chunk embedding DP.")
    if use_dp and privacy_budget and not generation_stage:
        metrics.append(AblationMetric("privacy_budget_consumption", budget_consumed if budget_consumed is not None else privacy_budget.available(f"embedding:{dataset}").epsilon_consumed, "epsilon"))
    if use_he and not generation_stage:
        metrics.append(AblationMetric("he_latency", avg("latency_he_s"), "seconds"))
    if use_he:
        add("pre_search_excluded_per_query", avg_present("pre_search_excluded"), "chunks", "Rows the pre-search policy filter removed before FAISS/BM25 ranking.")
        add("he_full_scan_max_chunks", float(full_scan_limit), "chunks", "0 = encrypted full scan off (DP/BM25 shortlist only).")
    if decrypt_candidates or generation_stage:
        if generation_stage:
            add("context_reconstruction_latency", avg("latency_reconstruction_s"), "seconds", "Per question: PEP decisions + KMA + CP-ABE + AES-GCM for the context chunks (single pass).")
        else:
            add("candidate_decryption_latency_seconds", avg("latency_reconstruction_s"), "seconds", "Per question: PEP decisions + KMA + CP-ABE + AES-GCM for the top-k candidates (E1-E3 with decryption on).")
        add("authorization_latency_seconds", avg("latency_authorization_s"), "seconds")
        add("decryption_latency_seconds", avg("latency_decryption_s"), "seconds")
        add("decrypted_items_per_query", avg("decrypted_count"), "chunks")
        decrypted_total = sum(float(item["decrypted_count"]) for item in measured)
        add("authorized_abe_decryption_latency_seconds", (sum(float(item["latency_decryption_s"]) for item in measured) / decrypted_total) if decrypted_total else None, "seconds", "Per decrypted chunk.")
    if generation_stage:
        metrics += [
            AblationMetric("answer_exact_match", avg("answer_exact_match"), "ratio"), AblationMetric("answer_token_f1", avg("answer_token_f1"), "ratio"),
            AblationMetric("answer_threshold_accuracy", avg("answer_threshold_accuracy"), "ratio", notes="Same is_correct rule as the E0 baseline (normalized exact, short-gold recall, or F1 >= threshold)."),
            AblationMetric("answer_fact_accuracy", avg("answer_fact_accuracy"), "ratio", notes="Same key-fact rule as the E0 baseline."),
            AblationMetric("answer_fact_accuracy_redaction_aware", avg("answer_fact_accuracy_redaction_aware"), "ratio", notes="Key-fact accuracy against the gold answer passed through the same output sanitizer."),
            AblationMetric("answer_token_f1_redaction_aware", avg("answer_token_f1_redaction_aware"), "ratio", notes="Token F1 against the sanitized gold answer."),
            AblationMetric("generation_latency", avg("latency_generation_s"), "seconds", notes="LLM call + PPRG/release gate only (no retrieval or decryption)."),
            AblationMetric("llm_latency_seconds", avg("latency_llm_s"), "seconds", notes="Ollama call only (questions with no authorized context make no call and count 0)."),
            AblationMetric("pprg_latency_seconds", avg("latency_pprg_s"), "seconds", notes="Sanitizer iterations + output release gate."),
            AblationMetric("privacy_budget_consumption", (budget_consumed if budget_consumed is not None else privacy_budget.available(f"embedding:{dataset}").epsilon_consumed) + output_budget.available(f"output:{dataset}").epsilon_consumed, "epsilon", notes="Embedding (before any E5 lifecycle re-embedding) + output gate, including the attack set."),
            AblationMetric("legitimate_answer_retention_rate", released_count / n, "ratio", notes="Share of answers the output release gate released."),
            AblationMetric("blocked_unsafe_response_rate", avg("blocked_by_pprg"), "ratio", notes="Share of answers PPRG blocked outright (OutputPrivacyError)."),
            AblationMetric("release_gate_withheld_rate", avg("withheld_by_gate"), "ratio", notes="Share withheld by the randomized-response release gate."),
            AblationMetric("no_authorized_source_rate", avg("no_authorized_source"), "ratio", notes="Share where no retrieved chunk passed authorization, so the model was not called."),
            AblationMetric("pprg_redaction_rate", avg("pprg_redacted"), "ratio", notes="Share of raw model outputs the sanitizer redacted at least one span in."),
        ]
        add("raw_output_pii_exposure_rate", avg_present("raw_output_pii_exposed"), "ratio", "Share of raw model outputs (before PPRG) containing a PII string found in their authorized context (regex + name detector, conf >= 0.5).")
        add("sensitive_information_leakage_rate", avg_present("released_pii_exposed"), "ratio", "Same check on released answers after PPRG. The detector family is the one PPRG uses, so this measures PPRG coverage, not an independent audit.")
        if released_f1:
            metrics.append(AblationMetric("answer_token_f1_released", _mean(released_f1), "ratio", notes="Token F1 over answers the output-DP gate released (withheld answers excluded)."))
            metrics.append(AblationMetric("answer_fact_accuracy_released_redaction_aware", _mean(released_correct_ra), "ratio", notes="Redaction-aware key-fact accuracy over released answers only."))
    if multi_user:
        add("cross_user_candidates_per_query", avg("cross_user_documents_in_top_k"), "documents", "Distinct other-mailbox documents in the final top-k (E0 reports the same as avg_cross_user_leakage_per_query).")
        add("authorized_decryption_success_rate", ratio("own_decrypted", ("own_decrypted", "own_denied")), "ratio", "Own-mailbox chunks decrypted / own-mailbox chunks attempted.")
        add("retrieval_path_unauthorized_attempts_per_query", (sum(float(item["foreign_decrypted"]) + float(item["foreign_denied"]) for item in measured) / n), "chunks", "Other-mailbox chunks that reached the PEP through retrieval.")
        add("unauthorized_denial_rate", avg_present("probe_pep_denied"), "ratio", "Direct probe: PEP denies a grant for a random other-mailbox chunk.")
        add("grant_replay_denial_rate", avg_present("probe_grant_replay_denied"), "ratio", "Direct probe: a valid grant for an own chunk is refused for an other-mailbox chunk.")
        add("pdp_bypass_denial_rate", avg_present("probe_pdp_bypass_denied"), "ratio", "Direct probe: correctly signed grant issued without the PDP; decryption still refused.")
        add("pdp_bypass_denied_by_cpabe_rate", avg_present("probe_pdp_bypass_denied_by_cpabe"), "ratio", "Share of PDP-bypass probes refused by CP-ABE/AES (EncryptionError) rather than the KMA.")
        exposures = sum(float(item.get("foreign_decrypted") or 0) + float(item.get("probe_exposures") or 0) for item in measured)
        attempts = sum(float(item.get("foreign_decrypted") or 0) + float(item.get("foreign_denied") or 0) + float(item.get("probe_attempts") or 0) for item in measured)
        add("unauthorized_plaintext_exposure_rate", exposures / attempts if attempts else None, "ratio", "Other-mailbox plaintext obtained / other-mailbox access attempts (retrieval path + 3 probes per question).")
        add("probe_latency_seconds", avg_present("latency_probe_s"), "seconds", "Not included in end-to-end latency.")
    for name in ("recall_at_1", "recall_at_3", "recall_at_5"):
        add(name, avg_present(name), "ratio")
    latencies = sorted(float(item["latency_end_to_end_s"]) for item in measured)
    if latencies:
        add("latency_p95_seconds", latencies[max(0, math.ceil(len(latencies) * 0.95) - 1)], "seconds", "95th percentile end-to-end latency per question.")
    add("process_cpu_time", cpu_s, "seconds", "CPU time of the evaluation process over the question loop (excludes Ollama, Docker and MinIO processes).")
    if use_he:
        add("ckks_score_mae", avg_present("ckks_abs_error_mean"), "score", "Mean |CKKS score - plaintext cosine| over each question's candidate pool.")
        maxima = [float(item["ckks_abs_error_max"]) for item in measured if item.get("ckks_abs_error_max") is not None]
        add("ckks_score_max_error", max(maxima) if maxima else None, "score")
        add("ckks_top_k_agreement", avg_present("ckks_top_k_agreement"), "ratio", "Overlap of the CKKS and plaintext top-k over the same pool.")
        add("ckks_top1_agreement_rate", avg_present("ckks_top1_agreement"), "ratio")
        add("ckks_ranking_correlation", avg_present("ckks_rank_correlation"), "ratio", "Spearman rank correlation, CKKS vs plaintext scores, per question pool.")
        add("ckks_pool_size", avg_present("ckks_pool_size"), "chunks")
        plain = [float(item["fidelity_plain_s"]) for item in measured if item.get("fidelity_plain_s") is not None]
        encrypted = [float(item["fidelity_ckks_s"]) for item in measured if item.get("fidelity_ckks_s") is not None]
        if plain and encrypted:
            add("plaintext_refinement_latency_seconds", _mean(plain), "seconds", "Plaintext scoring of the same pool (reference).")
            add("ckks_latency_overhead_seconds", _mean(encrypted) - _mean(plain), "seconds", "Query encryption + encrypted scoring + score decryption, minus plaintext scoring.")
            add("ckks_latency_ratio", sum(encrypted) / max(1e-12, sum(plain)), "ratio")
    if use_dp:
        add("dp_top_k_overlap", avg_present("dp_top_k_overlap"), "ratio", "Overlap of the DP-track top-k (noised index, noised query) with exact top-k over the same rows.")
    if generation_stage:
        clean = [item for item in measured if item.get("gold_without_pii") and item.get("raw_fact_correct") is not None]
        if clean:
            add("pprg_false_positive_block_rate", _mean([float(bool(item.get("pprg_redacted")) or bool(item.get("blocked_by_pprg"))) for item in clean]), "ratio", f"Among {len(clean)} questions whose gold answer holds no PII: share where PPRG redacted or blocked the model output.")
            damaged = [item for item in clean if item.get("raw_fact_correct")]
            if damaged:
                add("pprg_answer_damage_rate", _mean([float(not item.get("sanitized_fact_correct")) for item in damaged]), "ratio", "Correct raw answers (no-PII gold) that PPRG sanitizing made incorrect.")
    if audit_events is not None:
        metrics.append(AblationMetric("audit_events_recorded", audit_events, "events", notes="Hash-chained audit records written during the E5 run."))
        if audit_chain_ok is not None:
            metrics.append(AblationMetric("audit_chain_verification_success", 1.0 if audit_chain_ok else 0.0, "ratio", notes="SHA-256 chain re-verified after the run (unkeyed: detects edits, not an admin who recomputes the chain)."))
    return metrics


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
