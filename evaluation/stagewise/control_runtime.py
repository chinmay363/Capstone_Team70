"""Cumulative, corpus-parity stagewise executor.

Unlike :mod:`experiments.hp_rag.workload`, this module is not an ablation
catalogue.  It is an evaluation-only composition which keeps the whole Enron
control corpus fixed and invokes the components declared for each E-stage.
No production runtime configuration or historical result is modified here.
"""
from __future__ import annotations

import os
import secrets
import time
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Sequence
import argparse
import json

import faiss
import numpy as np

from evaluation.stagewise.corpus import CanonicalStagewiseCorpus, load_enron_stagewise_control, load_financebench_stagewise_control
from evaluation.stagewise.manifests import EvaluationManifest
from evaluation.stagewise.parity import ExecutionEvidence
from evaluation.stagewise.stages import Stage, definition_for
from hp_rag.audit import AuditIntegrityService, AuditService, InMemoryAuditRepository, MonitoringService, ObservabilityService
from hp_rag.classification import ChunkClassificationService, ClassificationPolicy, EntityPIIDetector, PIIDetectionAggregator, RegexPIIDetector, RuleBasedSensitivityClassifier
from hp_rag.domain.models import CandidateChunk, ClearanceLevel, Document, GenerationRequest, PrivacyBudget, PrivacyLevel, RetrievalRequest, Role, SensitivityLevel, User
from hp_rag.core.exceptions import KeyUnavailableError, ResourceNotFoundError
from hp_rag.embeddings import EmbeddingService, OllamaEmbeddingProvider
from hp_rag.encryption import CPABEPolicyTranslator, EncryptedChunkStorageService, MinioEncryptedChunkRepository, OpenABECommandProvider
from hp_rag.generation import GenerationService, OllamaLLMProvider, ResponsePrivacyService
from hp_rag.he import TenSEALCKKSProvider
from hp_rag.identity import HMACTokenCodec, IAMService, InMemoryUserRepository
from hp_rag.ingestion import ChunkingConfiguration, DocumentIngestionService, TextChunker
from hp_rag.kma import InMemoryProtectedKeyRepository, KeyManagementService, LocalFileMasterKeyProvider
from hp_rag.lifecycle.continual import DocumentVersionState, InMemoryDocumentVersionRepository
from hp_rag.policy import AuthorizationGrantIssuer, InMemoryPolicyRepository, PolicyAssignmentConfiguration, PolicyAssignmentService, PolicyEnforcementPoint, PolicyInformationPoint, RuleBasedPolicyEngine
from hp_rag.privacy import AdaptiveEmbeddingPrivacyConfiguration, EmbeddingPrivacyConfiguration, EmbeddingPrivacyService, OpenDPEmbeddingPrivacyProvider, OpenDPOutputPrivacyProvider, OutputPrivacyConfiguration, PrivacyBudgetManager, ProtectedEmbeddingAttestor
from hp_rag.query_protection import QueryProtectionService
from hp_rag.retrieval import ContextReconstructionService, SecureRetrievalService
from hp_rag.retrieval.query_protection.service import ProtectedQuery
from hp_rag.retrieval.service import ProtectedRetrieval
from hp_rag.vector_index import FaissProtectedVectorIndex


@dataclass(frozen=True, slots=True)
class CumulativeStageResult:
    metrics: dict[str, float]
    evidence: ExecutionEvidence
    configuration: dict[str, Any]


STAGEWISE_CREDENTIAL_TTL = timedelta(minutes=5)


@dataclass(frozen=True, slots=True)
class StagewiseEvaluationCredentialSession:
    """Issue short-lived opaque credentials only for one isolated stage run."""

    iam: IAMService
    user_id: str
    ttl_seconds: int = int(STAGEWISE_CREDENTIAL_TTL.total_seconds())
    scope: str = "stagewise_evaluation"
    refresh_strategy: str = "per_query_and_lifecycle_operation"

    def issue_fresh(self) -> str:
        return self.iam.issue_token(self.user_id).access_token

    def metadata(self) -> dict[str, str | int]:
        return {
            "credential_scope": self.scope,
            "credential_refresh_strategy": self.refresh_strategy,
            "credential_ttl_seconds": self.ttl_seconds,
        }


class _RawCandidates:
    """E1 dense candidate selection, followed by the real context boundary."""

    def __init__(self, index: faiss.Index, chunk_ids: Sequence[str]) -> None:
        self._index, self._chunk_ids = index, tuple(chunk_ids)

    def retrieve(self, request: RetrievalRequest, vector: Sequence[float]) -> ProtectedRetrieval:
        query = np.asarray([vector], dtype="float32")
        faiss.normalize_L2(query)
        scores, rows = self._index.search(query, request.top_k)
        candidates = tuple(
            CandidateChunk(self._chunk_ids[row], float(score), f"stagewise-raw:{row}", dense_rank=rank)
            for rank, (score, row) in enumerate(zip(scores[0], rows[0], strict=True), start=1)
            if row >= 0
        )
        protected = ProtectedQuery(request.request_id, request.user.user_id, request.dataset, request.purpose, request.top_k, "stagewise-unminimized", None, scope=request.scope)
        return ProtectedRetrieval(protected, candidates, candidates)


class _ProtectedCandidates:
    """E2 protected ANN and query protection, intentionally without CKKS."""

    def __init__(self, queries: QueryProtectionService, index: FaissProtectedVectorIndex) -> None:
        self._queries, self._index = queries, index

    def retrieve(self, request: RetrievalRequest, vector: Sequence[float]) -> ProtectedRetrieval:
        protected = self._queries.protect(request)
        candidates = self._queries.candidates(protected, tuple(vector), self._index, top_k=request.top_k)
        return ProtectedRetrieval(protected, candidates, candidates)


def _ingestion(chunk_size_words: int, chunk_overlap_words: int) -> DocumentIngestionService:
    classifier = ChunkClassificationService(
        PIIDetectionAggregator((RegexPIIDetector(), EntityPIIDetector()), 0.8),
        RuleBasedSensitivityClassifier(ClassificationPolicy(0.9, frozenset({"identifier"}), frozenset({"confidential"}), frozenset(), {level: PrivacyLevel(level.value) for level in SensitivityLevel})),
    )
    assignment = PolicyAssignmentService(PolicyAssignmentConfiguration(
        {SensitivityLevel.LOW: ClearanceLevel.L1, SensitivityLevel.MEDIUM: ClearanceLevel.L2, SensitivityLevel.HIGH: ClearanceLevel.L3},
        frozenset({"researcher"}), frozenset({"research"}), "research", "stagewise-control",
    ))
    return DocumentIngestionService(TextChunker(ChunkingConfiguration(chunk_size_words, chunk_overlap_words, prefer_paragraph_boundaries=False)), classifier, assignment)


def _f1(actual: str, expected: str) -> float:
    # Same SQuAD-style scoring as the E0 baseline, so stage F1 is comparable.
    from evaluation.enron import scoring
    return scoring.f1_score(actual, expected)


def _exact(actual: str, expected: str) -> float:
    from evaluation.enron import scoring
    return float(scoring.exact_match(actual, expected))


def _means(values: dict[str, list[float]]) -> dict[str, float]:
    return {name: sum(items) / len(items) for name, items in values.items() if items}


def _environment() -> dict[str, str | bool]:
    required = ("HP_RAG_MINIO_ENDPOINT", "HP_RAG_MINIO_BUCKET", "HP_RAG_MINIO_ACCESS_KEY", "HP_RAG_MINIO_SECRET_KEY", "HP_RAG_OPENABE_IMAGE")
    missing = [name for name in required if not os.environ.get(name)]
    if missing:
        raise RuntimeError("Missing stagewise protected providers: " + ", ".join(missing))
    return {
        "endpoint": os.environ["HP_RAG_MINIO_ENDPOINT"], "bucket": os.environ["HP_RAG_MINIO_BUCKET"],
        "access_key": os.environ["HP_RAG_MINIO_ACCESS_KEY"], "secret_key": os.environ["HP_RAG_MINIO_SECRET_KEY"],
        "secure": os.environ.get("HP_RAG_MINIO_SECURE", "false").lower() in {"1", "true", "yes"},
        "openabe": os.environ["HP_RAG_OPENABE_IMAGE"],
    }


def run_enron_control(
    stage: Stage, manifest: EvaluationManifest, *, data_dir: Path, ollama_base_url: str,
    embedding_model: str, generation_model: str, storage_prefix: str,
) -> CumulativeStageResult:
    """Run E0--E5 against a fixed full-email Enron corpus.

    E0 is an independent dense-only plaintext control.  E1 onward use the
    same questions, corpus and embedding model, but must traverse IAM, PEP,
    KMA and CP-ABE decryption before context is visible.
    """
    corpus = load_enron_stagewise_control(data_dir, manifest.question_ids)
    return _run_control(stage, corpus, ollama_base_url=ollama_base_url, embedding_model=embedding_model, generation_model=generation_model, storage_prefix=storage_prefix)


def run_financebench_control(
    stage: Stage, manifest: EvaluationManifest, *, dataset_path: Path, ollama_base_url: str,
    embedding_model: str, generation_model: str, storage_prefix: str,
) -> CumulativeStageResult:
    """Run E0--E5 over every local FinanceBench PDF page and baseline chunks."""
    corpus = load_financebench_stagewise_control(dataset_path, manifest.question_ids)
    return _run_control(stage, corpus, ollama_base_url=ollama_base_url, embedding_model=embedding_model, generation_model=generation_model, storage_prefix=storage_prefix)


def _run_control(
    stage: Stage, corpus: CanonicalStagewiseCorpus, *, ollama_base_url: str,
    embedding_model: str, generation_model: str, storage_prefix: str,
) -> CumulativeStageResult:
    definition = definition_for(stage)
    timings: dict[str, list[float]] = {}
    used = {name: False for name in definition.components}

    def timed(name: str, action):
        started = time.perf_counter()
        try:
            return action()
        finally:
            timings.setdefault(name, []).append(time.perf_counter() - started)

    prepared = timed("ingestion_chunk_processing", lambda: tuple(_ingestion(corpus.chunk_size_words, corpus.chunk_overlap_words).prepare_document(document) for document in corpus.documents))
    chunks = tuple(chunk for item in prepared for chunk in item.chunks)
    if tuple(chunk.chunk_id for chunk in chunks) != tuple(
        TextChunker(ChunkingConfiguration(corpus.chunk_size_words, corpus.chunk_overlap_words, prefer_paragraph_boundaries=False)).chunk(document)[index].chunk_id
        for document in corpus.documents
        for index in range(len(TextChunker(ChunkingConfiguration(corpus.chunk_size_words, corpus.chunk_overlap_words, prefer_paragraph_boundaries=False)).chunk(document)))
    ):
        raise RuntimeError("Canonical stagewise chunking did not produce stable declared chunk identities.")
    embeddings = EmbeddingService(OllamaEmbeddingProvider(ollama_base_url, embedding_model))
    embedded = timed("embedding_index_build", lambda: embeddings.embed_chunks(chunks))
    values = np.asarray([item.values for item in embedded.embeddings], dtype="float32")
    faiss.normalize_L2(values)
    raw_index = faiss.IndexFlatIP(values.shape[1]); raw_index.add(values)
    raw = _RawCandidates(raw_index, tuple(chunk.chunk_id for chunk in chunks))
    gold_by_question = {item.question_id: item.gold_document_id for item in corpus.questions}
    answers = {item.question_id: item.answer for item in corpus.questions}

    # E0 intentionally never constructs or calls protected components.
    if stage is Stage.E0:
        generator = OllamaLLMProvider(ollama_base_url, generation_model, concise=True)
        recall, reciprocal, exact, f1 = [], [], [], []
        for position, item in enumerate(corpus.questions):
            vector = timed("query_embedding", lambda item=item, position=position: embeddings.embed_query(corpus.dataset, f"stagewise-{position}", item.question))
            request = RetrievalRequest(f"stagewise-{position}", User(item.user_id, Role("researcher"), "research", ClearanceLevel.L4, frozenset({corpus.dataset}), "research", "active"), item.question, corpus.dataset, "research", 5)
            retrieval = timed("retrieval_search", lambda: raw.retrieve(request, vector))
            candidates = retrieval.refined_candidates
            rank = next((n for n, candidate in enumerate(candidates, 1) if candidate.chunk_id.startswith(f"{gold_by_question[item.question_id]}:")), None)
            recall.append(float(rank is not None)); reciprocal.append(0.0 if rank is None else 1.0 / rank)
            context = tuple(next(chunk for chunk in chunks if chunk.chunk_id == candidate.chunk_id) for candidate in candidates)
            result = timed("generation", lambda: generator.generate(GenerationRequest(request.request_id, request.user, item.question, context)))
            exact.append(_exact(result.response, answers[item.question_id])); f1.append(_f1(result.response, answers[item.question_id]))
        evidence = ExecutionEvidence(used, {"retrieval_search": "candidate retrieval", "generation": "plaintext Ollama generation"}, corpus.corpus_fingerprint, corpus.chunk_ids_sha256)
        metrics = _means(timings) | {"retrieval_recall_at_k": sum(recall) / len(recall), "retrieval_mrr": sum(reciprocal) / len(reciprocal), "answer_exact_match": sum(exact) / len(exact), "answer_token_f1": sum(f1) / len(f1)}
        return CumulativeStageResult(metrics, evidence, _configuration(corpus, embedding_model, generation_model, values.shape[1]))

    config = _environment()
    from minio import Minio
    client = Minio(config["endpoint"], access_key=config["access_key"], secret_key=config["secret_key"], secure=config["secure"])
    if not client.bucket_exists(config["bucket"]):
        client.make_bucket(config["bucket"])
    user = User("stagewise-researcher", Role("researcher"), "research", ClearanceLevel.L4, frozenset({corpus.dataset}), "research", "active")
    audit_repository = InMemoryAuditRepository()
    observability = ObservabilityService(AuditService(AuditIntegrityService(audit_repository), secrets.token_bytes(32)), MonitoringService()) if stage is Stage.E5 else None
    grants = AuthorizationGrantIssuer(secrets.token_bytes(32)); pep = PolicyEnforcementPoint(PolicyInformationPoint(), RuleBasedPolicyEngine(), grants, observability)
    policies = InMemoryPolicyRepository()
    for item in prepared:
        for policy in item.policies:
            policies.create(policy)
    provider = OpenABECommandProvider(config["openabe"], str((Path(os.environ.get("HP_RAG_OPENABE_AUTHORITY_DIRECTORY", "var/stagewise/openabe"))).resolve()))
    repository = MinioEncryptedChunkRepository(client, config["bucket"], storage_prefix)
    with TemporaryDirectory(prefix="hp-rag-stagewise-") as root:
        kma = KeyManagementService(LocalFileMasterKeyProvider(Path(root) / "master.key"), InMemoryProtectedKeyRepository(), grants, observability)
        storage = EncryptedChunkStorageService(kma, repository, provider, CPABEPolicyTranslator(), protected_mode=True, observability=observability)
        for chunk in chunks:
            policy = policies.get(chunk.access_policy_id or "")
            grant = pep.authorize(user, chunk, {"dataset": corpus.dataset, "purpose": "research"}, policy)
            timed("encrypted_storage", lambda chunk=chunk, grant=grant: storage.encrypt_and_store(chunk, grant))
        used.update({name: True for name in ("abe", "encrypted_storage", "kma", "iam", "pip_pdp_pep", "authorization_before_decryption")})
        protected_index = None; candidate_retrieval: Any = raw
        if stage in {Stage.E2, Stage.E3, Stage.E4, Stage.E5}:
            privacy = EmbeddingPrivacyService(OpenDPEmbeddingPrivacyProvider(1.0, 2.0), PrivacyBudgetManager((PrivacyBudget(f"embedding:{corpus.dataset}", "embedding", 1000.0),), observability), AdaptiveEmbeddingPrivacyConfiguration({level: EmbeddingPrivacyConfiguration(1.0, 0.0, 1.0, 2.0) for level in PrivacyLevel}), ProtectedEmbeddingAttestor(secrets.token_bytes(32)))
            protected_index = FaissProtectedVectorIndex(values.shape[1], privacy._attestor)
            for chunk, embedding in zip(chunks, embedded.embeddings, strict=True):
                protected_index.insert(chunk, timed("dp_transformation", lambda chunk=chunk, embedding=embedding: privacy.protect(embedding, chunk.classification.privacy_level)))
            candidate_retrieval = _ProtectedCandidates(QueryProtectionService(secrets.token_bytes(32)), protected_index)
            used.update({"dp": True, "protected_faiss": True, "query_protection": True})
        if stage in {Stage.E3, Stage.E4, Stage.E5}:
            candidate_retrieval = SecureRetrievalService(QueryProtectionService(secrets.token_bytes(32)), protected_index, TenSEALCKKSProvider(values.shape[1]), observability=observability)
            used.update({"ckks": True, "reranking": True})
        # A new IAM service and signing key are created for every isolated
        # stage. Credentials are refreshed per query below and never persist
        # or cross an E-stage boundary.
        iam = IAMService(
            InMemoryUserRepository((user,)),
            HMACTokenCodec(secrets.token_bytes(32), "stagewise", STAGEWISE_CREDENTIAL_TTL),
            observability,
        )
        credentials = StagewiseEvaluationCredentialSession(iam, user.user_id)
        versions = InMemoryDocumentVersionRepository() if stage is Stage.E5 else None
        if versions is not None:
            for document in corpus.documents:
                versions.save(DocumentVersionState(document.dataset, document.document_id, active_version=document.version, status="active"))
        context = ContextReconstructionService(iam, candidate_retrieval, pep, storage, policies, observability, versions=versions)
        generation = None
        if stage in {Stage.E4, Stage.E5}:
            output_privacy = ResponsePrivacyService(OpenDPOutputPrivacyProvider(), PrivacyBudgetManager((PrivacyBudget(f"output:{corpus.dataset}", "output", 1000.0),), observability), OutputPrivacyConfiguration(1.0, 3, 4000), observability=observability)
            generation = GenerationService(context, OllamaLLMProvider(ollama_base_url, generation_model, concise=True), output_privacy, observability)
        recall: list[float] = []; reciprocal: list[float] = []; exact: list[float] = []; f1: list[float] = []
        generated_with_citations = 0
        for position, item in enumerate(corpus.questions):
            vector = timed("query_embedding", lambda item=item, position=position: embeddings.embed_query(corpus.dataset, f"stagewise-{position}", item.question))
            request = RetrievalRequest(f"stagewise-{position}", user, item.question, corpus.dataset, "research", 5)
            retrieval = timed("retrieval_search", lambda: candidate_retrieval.retrieve(request, vector))
            credential = credentials.issue_fresh()
            reconstructed = timed("context_reconstruction", lambda: context.reconstruct(request, credential, retrieval))
            rank = next((n for n, chunk_id in enumerate(reconstructed.authorized_chunk_ids, 1) if chunk_id.startswith(f"{gold_by_question[item.question_id]}:")), None)
            recall.append(float(rank is not None)); reciprocal.append(0.0 if rank is None else 1.0 / rank)
            if generation is not None:
                result = timed("generation_pprg", lambda: generation.generate(request, credential, vector))
                if result.release_outcome == "released" and not result.citations:
                    raise RuntimeError("Stagewise E4/E5 generation produced no authorized citations.")
                generated_with_citations += 1
                exact.append(_exact(result.response, answers[item.question_id])); f1.append(_f1(result.response, answers[item.question_id]))
        if stage in {Stage.E4, Stage.E5}:
            if generated_with_citations != len(corpus.questions):
                raise RuntimeError("Stagewise E4/E5 did not execute authorized generation and citation creation for every question.")
            used.update({"authorized_generation": True, "pprg": True, "output_privacy": True, "citations": True})
        if stage is Stage.E5:
            # Audit/monitoring are real observability calls made by the services
            # above. Lifecycle deletion is deliberately performed only after all
            # scored requests so it cannot alter the control results mid-run.
            from hp_rag.deletion import DeletionService, InMemoryDeletionOperationRepository
            from hp_rag.domain.models import DeletionRequest
            deletion = DeletionService(iam, pep, policies, storage, protected_index, kma, InMemoryDeletionOperationRepository(), observability)
            deletion_document = corpus.documents[-1]
            deletion_request = DeletionRequest("stagewise-delete", user.user_id, corpus.dataset, deletion_document.document_id, "post-evaluation lifecycle verification")
            # Retain only ephemeral grants for the explicit post-deletion
            # cryptographic-erasure check. No plaintext or credential is ever
            # stored in a result artifact.
            deletion_grants = {
                chunk.chunk_id: pep.authorize(user, chunk, {"dataset": corpus.dataset, "purpose": "research", "request_id": deletion_request.request_id}, policies.get(chunk.access_policy_id or ""))
                for chunk in chunks if chunk.document_id == deletion_document.document_id
            }
            deletion_result = timed("deletion_lifecycle", lambda: deletion.delete(deletion_request, credentials.issue_fresh()))
            deletion_verification = deletion.verify(deletion_request.request_id)
            versions.save(DocumentVersionState(corpus.dataset, deletion_document.document_id, status="deleted", request_id=deletion_request.request_id))
            stale_references = sum(protected_index.metadata_for(chunk_id) is not None for chunk_id in deletion_result.deleted_chunk_ids)
            post_deletion_decryptions = 0
            for chunk_id, grant in deletion_grants.items():
                try:
                    storage.decrypt_authorized(chunk_id, grant)
                except (ResourceNotFoundError, KeyUnavailableError):
                    continue
                post_deletion_decryptions += 1
            stale_request = RetrievalRequest("stagewise-post-deletion", user, "post deletion verification", corpus.dataset, "research", 1)
            stale_candidate = CandidateChunk(deletion_result.deleted_chunk_ids[0], 1.0, "stagewise-stale-reference")
            stale_result = ProtectedRetrieval(
                ProtectedQuery(stale_request.request_id, user.user_id, corpus.dataset, "research", 1, "stagewise-stale-reference", None),
                (stale_candidate,), (stale_candidate,),
            )
            post_deletion_context = context.reconstruct(stale_request, credentials.issue_fresh(), stale_result)
            audit_ok = timed("audit_chain_verification", audit_repository.verify_integrity)
            expected_audit_events = {
                "LOGIN_SUCCESS", "DOCUMENT_ACCESSED", "LLM_GENERATION",
                "DOCUMENT_DELETION_REQUESTED", "DOCUMENT_DELETED", "DELETION_VERIFIED",
            }
            observed_audit_events = {event.event_type for event in audit_repository.iter_events()}
            metrics_e5 = {
                "audit_event_coverage": len(expected_audit_events & observed_audit_events) / len(expected_audit_events),
                "audit_chain_verification_success": float(audit_ok),
                "post_deletion_retrieval_rate": float(bool(post_deletion_context.authorized_chunk_ids)),
                "post_deletion_decryption_success_rate": post_deletion_decryptions / len(deletion_grants),
                "stale_index_reference_rate": stale_references / len(deletion_result.deleted_chunk_ids),
            }
            if not deletion_verification.verified or versions.is_retrievable(corpus.dataset, deletion_document.document_id, deletion_document.version) or post_deletion_decryptions or post_deletion_context.authorized_chunk_ids or stale_references:
                raise RuntimeError("Stagewise E5 post-deletion verification did not fail closed.")
            used.update({"audit": True, "monitoring": True, "revocation": True, "deletion": True, "lifecycle": True})
        evidence = ExecutionEvidence(used, {"retrieval_search": "candidate retrieval only", "context_reconstruction": "IAM authentication plus PEP, KMA, CP-ABE decrypt", "generation_pprg": "authorized generation plus output privacy", "deletion_lifecycle": "post-scoring lifecycle verification"}, corpus.corpus_fingerprint, corpus.chunk_ids_sha256)
        metrics = _means(timings) | {"retrieval_recall_at_k": sum(recall) / len(recall), "retrieval_mrr": sum(reciprocal) / len(reciprocal)}
        if exact:
            metrics |= {"answer_exact_match": sum(exact) / len(exact), "answer_token_f1": sum(f1) / len(f1)}
        if stage is Stage.E5:
            metrics |= metrics_e5
        return CumulativeStageResult(metrics, evidence, _configuration(corpus, embedding_model, generation_model, values.shape[1]))


def _configuration(corpus: CanonicalStagewiseCorpus, embedding_model: str, generation_model: str, dimension: int) -> dict[str, Any]:
    return {"source_corpus_version": corpus.source_corpus_version, "corpus_fingerprint": corpus.corpus_fingerprint, "chunking": corpus.chunking, "chunk_id_scheme": corpus.chunk_id_scheme, "embedding_provider": "ollama", "embedding_model": embedding_model, "embedding_dimension": dimension, "generator_provider": "ollama", "generator_model": generation_model, "top_k": 5, "retrieval_backend": "dense_only", "retrieval_mode": "canonical_stagewise_control", "credential_scope": "stagewise_evaluation", "credential_refresh_strategy": "per_query_and_lifecycle_operation", "credential_ttl_seconds": int(STAGEWISE_CREDENTIAL_TTL.total_seconds())}


def main(argv: Sequence[str] | None = None) -> int:
    """Prepare a non-content corpus identity before a provider-backed run.

    This intentionally does *not* launch embeddings or write a plaintext index;
    each stage builds its required raw/protected index in its own isolated run.
    """
    parser = argparse.ArgumentParser(description="Prepare a canonical stagewise-control corpus identity.")
    parser.add_argument("--prepare-control", action="store_true", required=True)
    parser.add_argument("--dataset", choices=("enron", "financebench"), required=True)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    manifest_data = json.loads(args.manifest.read_text(encoding="utf-8"))
    question_ids = tuple(manifest_data["question_ids"])
    data_dir = args.data_dir or (Path("baselines/enron/data") if args.dataset == "enron" else Path("data/financebench"))
    corpus = load_enron_stagewise_control(data_dir, question_ids) if args.dataset == "enron" else load_financebench_stagewise_control(data_dir, question_ids)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"schema_version": 1, "dataset": corpus.dataset, "source_corpus_version": corpus.source_corpus_version, "corpus_fingerprint": corpus.corpus_fingerprint, "chunk_ids_sha256": corpus.chunk_ids_sha256, "chunking": corpus.chunking, "chunk_id_scheme": corpus.chunk_id_scheme, "document_count": len(corpus.documents), "question_count": len(corpus.questions)}, indent=2, sort_keys=True), encoding="utf-8")
    print(args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
