"""Default isolated adapter for provider-backed stagewise module benchmarks.

It never changes the production runtime.  Provider modules reuse the existing
experiment composition; audit and deletion use fresh in-memory HP-RAG service
graphs so that no production audit or lifecycle records are touched.
"""
from __future__ import annotations

import os
import tempfile
import time
from datetime import timedelta
from pathlib import Path
from typing import Any

from evaluation.stagewise.benchmarks import audit_benchmark, deletion_benchmark
from evaluation.stagewise.live import LiveModuleRequest


class DefaultLiveModuleAdapter:
    def run_live_module(self, request: LiveModuleRequest) -> dict[str, Any]:
        if request.module == "audit":
            return self._audit()
        if request.module == "deletion":
            return self._deletion(request.dataset)
        return self._provider_workload(request)

    @staticmethod
    def _provider_workload(request: LiveModuleRequest) -> dict[str, Any]:
        if request.embedding_provider != "ollama" or not request.embedding_model:
            raise RuntimeError("Default live provider modules require an explicit Ollama embedding model.")
        required = ("HP_RAG_MINIO_ENDPOINT", "HP_RAG_MINIO_BUCKET", "HP_RAG_MINIO_ACCESS_KEY", "HP_RAG_MINIO_SECRET_KEY", "HP_RAG_OPENABE_IMAGE")
        missing = [name for name in required if not os.environ.get(name)]
        if missing:
            raise RuntimeError("Missing live provider configuration: " + ", ".join(missing))
        from experiments.hp_rag.workload import load_enron_workload_for_question_ids, run_real_variant
        variants = {"access_control": "baseline_abe", "dp": "baseline_abe_dp", "ckks": "baseline_abe_dp_he", "pprg": "baseline_abe_dp_he_pprg"}
        variant = variants[request.module]
        if request.dataset == "enron":
            workload, version = load_enron_workload_for_question_ids(Path("baselines/enron/data"), request.manifest.question_ids), "enron_qa_0922"
        else:
            from experiments.hp_rag.financebench_workload import load_financebench_workload_for_question_ids
            workload, version = load_financebench_workload_for_question_ids(Path("data/financebench"), request.manifest.question_ids), "financebench_evidence"
        result = run_real_variant(
            variant, workload, ollama_base_url=request.ollama_base_url or os.environ.get("HP_RAG_OLLAMA_BASE_URL", "http://127.0.0.1:11434"),
            embedding_model=request.embedding_model, generation_model=request.generation_model if request.module == "pprg" else None,
            minio_endpoint=os.environ["HP_RAG_MINIO_ENDPOINT"], minio_bucket=os.environ["HP_RAG_MINIO_BUCKET"],
            minio_access_key=os.environ["HP_RAG_MINIO_ACCESS_KEY"], minio_secret_key=os.environ["HP_RAG_MINIO_SECRET_KEY"],
            minio_secure=os.environ.get("HP_RAG_MINIO_SECURE", "false").lower() in {"1", "true", "yes"},
            openabe_image=os.environ["HP_RAG_OPENABE_IMAGE"], authority_directory=os.environ.get("HP_RAG_OPENABE_AUTHORITY_DIRECTORY", "var/stagewise/openabe"),
            top_k=5, storage_prefix="stagewise-module", dataset=request.dataset, dataset_version=version,
        )
        payload = result.as_dict()
        return {"records": payload["metric_records"], "metrics": {item["metric_name"]: item["metric_value"] for item in payload["metrics"] if item["status"] == "AVAILABLE"}}

    @staticmethod
    def _audit() -> dict[str, Any]:
        from hp_rag.audit import AuditIntegrityService, InMemoryAuditRepository
        from hp_rag.domain.models import AuditEvent
        repository = InMemoryAuditRepository(); service = AuditIntegrityService(repository)
        service.append_event(AuditEvent("STAGEWISE_LIVE_REQUEST", "stagewise", None, "success"))
        service.append_event(AuditEvent("STAGEWISE_LIVE_RESPONSE", "stagewise", None, "success"))
        return audit_benchmark(tuple(repository.iter_events()), ("STAGEWISE_LIVE_REQUEST", "STAGEWISE_LIVE_RESPONSE"))

    @staticmethod
    def _deletion(dataset: str) -> dict[str, Any]:
        """Exercise the real lifecycle service against a fresh in-memory record."""
        from hp_rag.deletion import DeletionService, InMemoryDeletionOperationRepository
        from hp_rag.domain.models import ClearanceLevel, DeletionRequest, DocumentChunk, Embedding, PrivacyBudget, PrivacyOperation, Policy, Role, User, VectorMetadata
        from hp_rag.encryption import EncryptedChunkStorageService, InMemoryEncryptedChunkRepository
        from hp_rag.identity import HMACTokenCodec, IAMService, InMemoryUserRepository
        from hp_rag.kma import InMemoryProtectedKeyRepository, KeyManagementService, LocalFileMasterKeyProvider
        from hp_rag.policy import AuthorizationGrantIssuer, InMemoryPolicyRepository, PolicyEnforcementPoint, PolicyInformationPoint, RuleBasedPolicyEngine
        from hp_rag.privacy import ProtectedEmbeddingAttestor
        from hp_rag.vector_index import FaissProtectedVectorIndex
        user = User("stagewise-delete", Role("researcher"), "research", ClearanceLevel.L2, frozenset({dataset}), "research", "active")
        chunk = DocumentChunk(dataset, "stagewise-delete-document", "stagewise-delete-chunk", 0, "isolated evaluation record", required_clearance=ClearanceLevel.L2, allowed_roles=frozenset({"researcher"}), allowed_departments=frozenset({"research"}), purpose="research", access_policy_id="stagewise-delete-policy")
        grants = AuthorizationGrantIssuer(b"s" * 32)
        with tempfile.TemporaryDirectory(prefix="stagewise-delete-") as root:
            iam = IAMService(InMemoryUserRepository((user,)), HMACTokenCodec(b"i" * 32, "stagewise", timedelta(minutes=5)))
            pep = PolicyEnforcementPoint(PolicyInformationPoint(), RuleBasedPolicyEngine(), grants)
            kma = KeyManagementService(LocalFileMasterKeyProvider(Path(root) / "master.key"), InMemoryProtectedKeyRepository(), grants)
            storage = EncryptedChunkStorageService(kma, InMemoryEncryptedChunkRepository())
            policy = Policy(chunk.access_policy_id or "", "stagewise deletion", ())
            policies = InMemoryPolicyRepository((policy,)); grant = pep.authorize(user, chunk, {"dataset": dataset, "purpose": "research"}, policy)
            record = storage.encrypt_and_store(chunk, grant)
            attestor = ProtectedEmbeddingAttestor(b"a" * 32); index = FaissProtectedVectorIndex(2, attestor)
            operation = PrivacyOperation("stagewise-delete-dp", "opendp_vector_laplace", 1.0, 0.0)
            embedding = Embedding(VectorMetadata("stagewise-delete-vector", chunk.chunk_id, "stagewise", 2, dataset=dataset, privacy_operation_id=operation.operation_id), (1.0, 0.0))
            index.insert(chunk, attestor.attest(embedding, operation))
            deletion = DeletionService(iam, pep, policies, storage, index, kma, InMemoryDeletionOperationRepository())
            before_retrievable, before_decryptable = bool(index.search((1.0, 0.0), 1)), True
            credential = iam.issue_token(user.user_id).access_token; started = time.perf_counter(); deletion.delete(DeletionRequest("stagewise-delete-request", user.user_id, dataset, chunk.document_id, "isolated evaluation"), credential); elapsed = time.perf_counter() - started
            return deletion_benchmark(before_retrievable, before_decryptable, bool(index.search((1.0, 0.0), 1)), kma.key_status(record.metadata.encryption_key_id) == "active", index.metadata_for(chunk.chunk_id) is not None, elapsed)


def factory() -> DefaultLiveModuleAdapter:
    return DefaultLiveModuleAdapter()
