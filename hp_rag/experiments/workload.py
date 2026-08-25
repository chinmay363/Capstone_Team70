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
from typing import Sequence
from uuid import uuid4

import faiss
import numpy as np

from hp_rag.classification import ChunkClassificationService, ClassificationPolicy, EntityPIIDetector, PIIDetectionAggregator, RegexPIIDetector, RuleBasedSensitivityClassifier
from hp_rag.domain.models import ClearanceLevel, Document, PrivacyBudget, PrivacyLevel, RetrievalRequest, Role, SensitivityLevel, User
from hp_rag.embeddings import EmbeddingService, OllamaEmbeddingProvider
from hp_rag.encryption import CPABEPolicyTranslator, EncryptedChunkStorageService, MinioEncryptedChunkRepository, OpenABECommandProvider
from hp_rag.exceptions import ConfigurationError
from hp_rag.experiments.ablations import AblationMetric, AblationResult, AblationResultRepository, build_recorded_result
from hp_rag.generation import GenerationService, OllamaLLMProvider, ResponsePrivacyService
from hp_rag.he import TenSEALCKKSProvider
from hp_rag.identity import HMACTokenCodec, IAMService, InMemoryUserRepository
from hp_rag.ingestion import ChunkingConfiguration, DocumentIngestionService, TextChunker
from hp_rag.kma import InMemoryProtectedKeyRepository, KeyManagementService, LocalFileMasterKeyProvider
from hp_rag.policy import AuthorizationGrantIssuer, InMemoryPolicyRepository, PolicyAssignmentConfiguration, PolicyAssignmentService, PolicyEnforcementPoint, PolicyInformationPoint, RuleBasedPolicyEngine
from hp_rag.privacy import AdaptiveEmbeddingPrivacyConfiguration, EmbeddingPrivacyConfiguration, EmbeddingPrivacyService, OpenDPEmbeddingPrivacyProvider, OpenDPOutputPrivacyProvider, OutputPrivacyConfiguration, PrivacyBudgetManager, ProtectedEmbeddingAttestor
from hp_rag.query_protection import QueryProtectionService
from hp_rag.retrieval import ContextReconstructionService, SecureRetrievalService
from hp_rag.vector_index import FaissProtectedVectorIndex


@dataclass(frozen=True, slots=True)
class WorkloadItem:
    document: Document
    question: str
    answer: str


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
    actual, expected = answer.lower().split(), gold.lower().split()
    if not actual or not expected:
        return 0.0
    overlap = len(set(actual) & set(expected))
    return 2 * overlap / (len(actual) + len(expected))


def _ranking(gold: str, candidates: Sequence[str], top_k: int) -> tuple[float, float, float, float]:
    rank = next((position for position, value in enumerate(candidates, 1) if value == gold), None)
    if rank is None or rank > top_k:
        return 0.0, 0.0, 0.0, 0.0
    return 1.0, 1.0 / top_k, 1.0 / rank, 1.0 / np.log2(rank + 1)


def run_real_variant(variant_id: str, workload: Sequence[WorkloadItem], *, ollama_base_url: str, embedding_model: str, generation_model: str | None, minio_endpoint: str, minio_bucket: str, minio_access_key: str, minio_secret_key: str, minio_secure: bool, openabe_root: str, authority_directory: str, distribution: str = "Ubuntu", top_k: int = 2) -> AblationResult:
    """Execute one real-provider condition on a bounded in-memory Enron slice."""
    if variant_id not in {"baseline_abe", "baseline_abe_dp", "baseline_abe_dp_he", "full_hp_rag"}:
        raise ConfigurationError("The real workload supports protected Phase 21 variants only.")
    if variant_id == "full_hp_rag" and not generation_model:
        raise ConfigurationError("full_hp_rag requires an explicitly configured Ollama generation model.")
    from minio import Minio
    prefix = f"phase21/{variant_id}/{uuid4().hex}"
    client = Minio(minio_endpoint, access_key=minio_access_key, secret_key=minio_secret_key, secure=minio_secure)
    if not client.bucket_exists(minio_bucket):
        client.make_bucket(minio_bucket)
    user = User("phase21-researcher", Role("researcher"), "research", ClearanceLevel.L4, frozenset({"enron"}), "research", "active")
    grants = AuthorizationGrantIssuer(secrets.token_bytes(32))
    pep = PolicyEnforcementPoint(PolicyInformationPoint(), RuleBasedPolicyEngine(), grants)
    policies = InMemoryPolicyRepository()
    prepared = [item for source in workload for item in (_ingestion().prepare_document(source.document),)]
    chunks = tuple(chunk for item in prepared for chunk in item.chunks)
    for item in prepared:
        for policy in item.policies:
            policies.create(policy)
    provider = OpenABECommandProvider(openabe_root, authority_directory, distribution)
    repository = MinioEncryptedChunkRepository(client, minio_bucket, prefix)
    encrypted_bytes = 0
    records = []
    with TemporaryDirectory(prefix="hp-rag-phase21-") as root:
        kma = KeyManagementService(LocalFileMasterKeyProvider(Path(root) / "kma" / "master.key"), InMemoryProtectedKeyRepository(), grants)
        storage = EncryptedChunkStorageService(kma, repository, provider, CPABEPolicyTranslator(), protected_mode=True)
        for chunk in chunks:
            policy = policies.get(chunk.access_policy_id or "")
            grant = pep.authorize(user, chunk, {"dataset": "enron", "purpose": "research"}, policy)
            record = storage.encrypt_and_store(chunk, grant)
            records.append(record)
            encrypted_bytes += int(client.stat_object(minio_bucket, repository._object_name(chunk.chunk_id)).size)
        embedding_service = EmbeddingService(OllamaEmbeddingProvider(ollama_base_url, embedding_model))
        started_embedding = time.perf_counter(); embedded = embedding_service.embed_chunks(chunks); embedding_s = time.perf_counter() - started_embedding
        use_dp = variant_id in {"baseline_abe_dp", "baseline_abe_dp_he", "full_hp_rag"}
        use_he = variant_id in {"baseline_abe_dp_he", "full_hp_rag"}
        privacy_budget = None
        protected_index = None
        raw_index = None
        raw_ids: list[str] = []
        if use_dp:
            configuration = EmbeddingPrivacyConfiguration(1.0, 0.0, 1.0, 1.0)
            privacy_budget = PrivacyBudgetManager((PrivacyBudget("embedding:enron", "embedding", 10.0, delta_limit=0.0),))
            privacy = EmbeddingPrivacyService(OpenDPEmbeddingPrivacyProvider(1.0, 1.0), privacy_budget, AdaptiveEmbeddingPrivacyConfiguration({level: configuration for level in PrivacyLevel}), ProtectedEmbeddingAttestor(secrets.token_bytes(32)))
            protected_index = FaissProtectedVectorIndex(embedded.embeddings[0].metadata.dimension, privacy._attestor)  # trusted attestor belongs to the same privacy boundary
            for chunk, embedding in zip(embedded.chunks, embedded.embeddings, strict=True):
                protected_index.insert(chunk, privacy.protect(embedding, chunk.classification.privacy_level))
        else:
            values = np.asarray([embedding.values for embedding in embedded.embeddings], dtype="float32")
            faiss.normalize_L2(values); raw_index = faiss.IndexFlatIP(values.shape[1]); raw_index.add(values); raw_ids = [chunk.chunk_id for chunk in embedded.chunks]
        he = TenSEALCKKSProvider(embedded.embeddings[0].metadata.dimension) if use_he else None
        iam = IAMService(InMemoryUserRepository((user,)), HMACTokenCodec(secrets.token_bytes(32), "phase21", timedelta(minutes=5)))
        credential = iam.issue_token(user.user_id).access_token
        secure_retrieval = SecureRetrievalService(QueryProtectionService(secrets.token_bytes(32)), protected_index, he) if use_he and protected_index and he else None
        context = ContextReconstructionService(iam, secure_retrieval, pep, storage, policies) if secure_retrieval else None
        output_budget = PrivacyBudgetManager((PrivacyBudget("output:enron", "output", 10.0, delta_limit=0.0),))
        generation = GenerationService(context, OllamaLLMProvider(ollama_base_url, generation_model or ""), ResponsePrivacyService(OpenDPOutputPrivacyProvider(), output_budget, OutputPrivacyConfiguration(1.0, 3, 4000))) if context and generation_model else None
        for position, item in enumerate(workload):
            query_started = time.perf_counter(); vector = embedding_service.embed_query("enron", f"phase21-{position}", item.question)
            retrieval_started = time.perf_counter(); he_s: float | None = 0.0
            if variant_id == "full_hp_rag":
                request = RetrievalRequest(f"phase21-{position}", user, item.question, "enron", "research", top_k)
                protected = secure_retrieval.retrieve(request, vector)
                retrieval_s = time.perf_counter() - retrieval_started
                candidate_ids = [candidate.chunk_id for candidate in protected.refined_candidates]
                reconstruction_started = time.perf_counter(); reconstructed = context.reconstruct(request, credential, protected); reconstruction_s = time.perf_counter() - reconstruction_started
                generation_started = time.perf_counter(); generated = generation.generate(request, credential, vector); generation_s = time.perf_counter() - generation_started
                answer_f1 = _f1(generated.response, item.answer); exact = float(generated.response.strip().lower() == item.answer.strip().lower())
                # SecureRetrievalService intentionally does not expose its internal
                # CKKS timing.  Do not turn that absence into a misleading zero.
                he_s = None
            elif use_dp:
                candidates = protected_index.search(vector, top_k)
                if he:
                    he_started = time.perf_counter(); candidates = he.refine_candidates(vector, protected_index.candidate_vectors(candidates), top_k); he_s = time.perf_counter() - he_started
                candidate_ids = [candidate.chunk_id for candidate in candidates]; reconstruction_s = generation_s = 0.0; answer_f1 = exact = 0.0
            else:
                query = np.asarray([vector], dtype="float32"); faiss.normalize_L2(query); _, rows = raw_index.search(query, top_k)
                candidate_ids = [raw_ids[row] for row in rows[0] if row >= 0]; reconstruction_s = generation_s = 0.0; answer_f1 = exact = 0.0
            if variant_id != "full_hp_rag":
                retrieval_s = time.perf_counter() - retrieval_started
            gold = next(chunk.chunk_id for chunk in chunks if chunk.document_id == item.document.document_id)
            recall, precision, mrr, ndcg = _ranking(gold, candidate_ids, top_k)
            records.append({"retrieval_recall_at_k": recall, "retrieval_precision_at_k": precision, "retrieval_mrr": mrr, "retrieval_ndcg_at_k": ndcg, "answer_exact_match": exact, "answer_token_f1": answer_f1, "latency_retrieval_s": retrieval_s, "latency_generation_s": generation_s, "latency_end_to_end_s": time.perf_counter() - query_started, "latency_he_s": he_s, "latency_reconstruction_s": reconstruction_s})
        for record in records[:len(chunks)]:
            repository.delete(record.metadata.chunk_id); kma.revoke_key(record.metadata.encryption_key_id, "phase21_cleanup"); kma.destroy_key(record.metadata.encryption_key_id, "phase21_cleanup")
    measured = records[len(chunks):]
    avg = lambda name: sum(float(item[name]) for item in measured) / len(measured)
    metrics = [AblationMetric("retrieval_recall_at_k", avg("retrieval_recall_at_k"), "ratio"), AblationMetric("retrieval_precision_at_k", avg("retrieval_precision_at_k"), "ratio"), AblationMetric("retrieval_mrr", avg("retrieval_mrr"), "ratio"), AblationMetric("retrieval_ndcg_at_k", avg("retrieval_ndcg_at_k"), "ratio"), AblationMetric("retrieval_latency", avg("latency_retrieval_s"), "seconds"), AblationMetric("embedding_latency", embedding_s, "seconds"), AblationMetric("storage_bytes", encrypted_bytes, "bytes")]
    if use_dp and privacy_budget and variant_id != "full_hp_rag": metrics.append(AblationMetric("privacy_budget_consumption", privacy_budget.available("embedding:enron").epsilon_consumed, "epsilon"))
    if use_he and variant_id != "full_hp_rag": metrics.append(AblationMetric("he_latency", avg("latency_he_s"), "seconds"))
    if variant_id == "full_hp_rag": metrics += [AblationMetric("answer_exact_match", avg("answer_exact_match"), "ratio"), AblationMetric("answer_token_f1", avg("answer_token_f1"), "ratio"), AblationMetric("generation_latency", avg("latency_generation_s"), "seconds"), AblationMetric("context_reconstruction_latency", avg("latency_reconstruction_s"), "seconds"), AblationMetric("end_to_end_latency", avg("latency_end_to_end_s"), "seconds"), AblationMetric("privacy_budget_consumption", privacy_budget.available("embedding:enron").epsilon_consumed + output_budget.available("output:enron").epsilon_consumed, "epsilon")]
    return build_recorded_result(variant_id, f"phase21_{variant_id}_{uuid4().hex[:10]}", "enron", "enron_qa_0922", len(workload), metrics, tuple(records[len(chunks):]), notes="Bounded real-provider Enron ablation; plaintext and secrets were not persisted in the result artifact.")


def main() -> int:
    import argparse
    parser = argparse.ArgumentParser(description="Run bounded real-provider Phase 21 Enron ablations.")
    parser.add_argument("--variant", required=True, choices=("baseline_abe", "baseline_abe_dp", "baseline_abe_dp_he", "full_hp_rag"))
    parser.add_argument("--sample-size", type=int, default=2); parser.add_argument("--seed", type=int, default=21); parser.add_argument("--data-dir", type=Path, default=Path("enron_rag/data")); parser.add_argument("--output-dir", type=Path, default=Path("var/experiments/phase21/results")); parser.add_argument("--authority-directory", required=True)
    args = parser.parse_args()
    required = ("HP_RAG_OLLAMA_BASE_URL", "HP_RAG_EMBEDDING_MODEL", "HP_RAG_MINIO_ENDPOINT", "HP_RAG_MINIO_BUCKET", "HP_RAG_MINIO_ACCESS_KEY", "HP_RAG_MINIO_SECRET_KEY", "HP_RAG_OPENABE_ROOT")
    missing = [name for name in required if not os.environ.get(name)]
    if missing: raise ConfigurationError("Missing experiment provider configuration: " + ", ".join(missing))
    try:
        result = run_real_variant(args.variant, load_enron_workload(args.data_dir, args.sample_size, args.seed), ollama_base_url=os.environ["HP_RAG_OLLAMA_BASE_URL"], embedding_model=os.environ["HP_RAG_EMBEDDING_MODEL"], generation_model=os.environ.get("HP_RAG_OLLAMA_MODEL"), minio_endpoint=os.environ["HP_RAG_MINIO_ENDPOINT"], minio_bucket=os.environ["HP_RAG_MINIO_BUCKET"], minio_access_key=os.environ["HP_RAG_MINIO_ACCESS_KEY"], minio_secret_key=os.environ["HP_RAG_MINIO_SECRET_KEY"], minio_secure=os.environ.get("HP_RAG_MINIO_SECURE", "false").lower() in {"1", "true", "yes"}, openabe_root=os.environ["HP_RAG_OPENABE_ROOT"], authority_directory=args.authority_directory)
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
