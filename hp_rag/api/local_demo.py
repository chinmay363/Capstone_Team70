"""Explicit local-development composition for the real protected HP-RAG path.

This module is deliberately separate from ``python -m hp_rag``.  It exists
only for an operator who explicitly enables ``HP_RAG_LOCAL_DEMO=true`` and
supplies the real OpenABE, MinIO, Ollama, OpenDP, TenSEAL, and FAISS settings.
It never supplies an insecure provider or a caller-created authorization
decision.
"""

from __future__ import annotations

import base64
import getpass
import hashlib
import hmac
import json
import os
import secrets
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Mapping
from urllib import error, request

from hp_rag.api.service import AuditReader, LoginProvider
from hp_rag.api.preparation import BackendReadiness, ProtectedCorpusBootstrapper
from hp_rag.audit import AuditAccessService, AuditIntegrityService, FileAuditRepository
from hp_rag.classification import (
    ChunkClassificationService,
    ClassificationPolicy,
    EntityPIIDetector,
    PIIDetectionAggregator,
    RegexPIIDetector,
    RuleBasedSensitivityClassifier,
)
from hp_rag.orchestration.composition import ProtectedRuntimeFactory, RuntimeSecrets
from hp_rag.config import Settings
from hp_rag.domain.models import ClearanceLevel, DocumentChunk, Policy, PolicyRule, PrivacyLevel, Role, SensitivityLevel, User, UserAttribute
from hp_rag.encryption import OpenABECommandProvider
from hp_rag.exceptions import AuthenticationError, ConfigurationError, ExternalServiceError
from hp_rag.identity import FileUserRepository, UserRepository
from hp_rag.ingestion import ChunkingConfiguration, DocumentIngestionService, TextChunker
from hp_rag.kma import FileProtectedKeyRepository
from hp_rag.policy import FilePolicyRepository, PolicyAssignmentConfiguration, PolicyAssignmentService, PolicyRepository
from hp_rag.privacy import ProtectedEmbeddingAttestor
from hp_rag.vector_index import FaissProtectedVectorIndex


_LOCAL_DEMO_FLAG = "HP_RAG_LOCAL_DEMO"
# Accessibility labels the local demo understands. A document label outside
# this set is rejected at ingestion; demo-admin holds all of them so it can
# manage and re-index every chunk.
DEMO_ACCESS_LABELS = frozenset({"finance", "legal", "hr", "executive", "pii"})
_DEMO_USER_LABELS = {
    "demo-admin": DEMO_ACCESS_LABELS,
    "demo-researcher": frozenset({"finance", "pii"}),
    "demo-restricted": frozenset(),
}
_PASSWORD_ITERATIONS = 600_000
_SECRET_NAMES = (
    "iam_signing_key",
    "authorization_capability_key",
    "dp_attestation_key",
    "query_reference_key",
    "audit_pseudonymization_key",
)


def require_local_demo(environment: Mapping[str, str] | None = None) -> None:
    """Reject accidental local bootstrapping outside explicit development mode."""
    source = os.environ if environment is None else environment
    if source.get(_LOCAL_DEMO_FLAG, "").strip().lower() not in {"1", "true", "yes"}:
        raise ConfigurationError(f"{_LOCAL_DEMO_FLAG}=true is required for the local demo launcher.")
    if source.get("HP_RAG_ENVIRONMENT", "development").strip().lower() not in {"development", "local-demo"}:
        raise ConfigurationError("The local demo launcher is limited to HP_RAG_ENVIRONMENT=development or local-demo.")


@dataclass(frozen=True, slots=True)
class LocalDemoPaths:
    """Ignored local state paths; credential verifiers are separate from IAM facts."""

    root: Path

    @property
    def secrets(self) -> Path: return self.root / "runtime_secrets.json"

    @property
    def users(self) -> Path: return self.root / "users.json"

    @property
    def credentials(self) -> Path: return self.root / "credentials.json"

    @property
    def policies(self) -> Path: return self.root / "policies.json"

    @property
    def protected_keys(self) -> Path: return self.root / "protected_keys.json"

    @property
    def preparation_manifest(self) -> Path: return self.root / "preparation" / "protected_corpus_manifest.json"

    @classmethod
    def for_settings(cls, settings: Settings) -> "LocalDemoPaths":
        return cls(settings.storage_root / "local_demo")


class LocalRuntimeSecretStore:
    """Creates or loads random, local-only runtime secrets without printing them."""

    def __init__(self, path: Path) -> None:
        self._path = path

    def initialize(self, *, reset: bool = False) -> RuntimeSecrets:
        if self._path.exists() and not reset:
            return self.load()
        values = {name: secrets.token_bytes(32) for name in _SECRET_NAMES}
        payload = {"version": 1, "keys": {name: base64.b64encode(value).decode("ascii") for name, value in values.items()}}
        self._atomic_write(payload)
        return self._runtime_secrets(values)

    def load(self) -> RuntimeSecrets:
        if not self._path.exists():
            raise ConfigurationError("Local demo runtime secrets are missing; run 'python -m hp_rag.api bootstrap'.")
        try:
            value = json.loads(self._path.read_text(encoding="utf-8"))
            keys = value["keys"]
            if not isinstance(keys, dict):
                raise ValueError("keys are malformed")
            decoded = {name: base64.b64decode(str(keys[name]), validate=True) for name in _SECRET_NAMES}
            if any(len(item) < 32 for item in decoded.values()):
                raise ValueError("key is too short")
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise ConfigurationError("Local demo runtime secrets could not be read safely.") from exc
        return self._runtime_secrets(decoded)

    @staticmethod
    def _runtime_secrets(values: Mapping[str, bytes]) -> RuntimeSecrets:
        return RuntimeSecrets(
            iam_signing_key=values["iam_signing_key"],
            authorization_capability_key=values["authorization_capability_key"],
            dp_attestation_key=values["dp_attestation_key"],
            query_reference_key=values["query_reference_key"],
            audit_pseudonymization_key=values["audit_pseudonymization_key"],
        )

    def _atomic_write(self, payload: Mapping[str, object]) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self._path.with_suffix(".tmp")
        temporary.write_text(json.dumps(payload, sort_keys=True), encoding="utf-8")
        os.replace(temporary, self._path)
        try:
            os.chmod(self._path, 0o600)
        except OSError:
            pass  # Windows ACL configuration remains an operator responsibility.


class LocalPasswordLoginProvider(LoginProvider):
    """PBKDF2-HMAC credential verifier for the explicit local-development demo."""

    def __init__(self, users: UserRepository, credentials_path: Path) -> None:
        self._users = users
        self._path = credentials_path

    def authenticate_login(self, user_id: str, password: str) -> str:
        try:
            record = self._read()[user_id]
            salt = base64.b64decode(record["salt"], validate=True)
            expected = base64.b64decode(record["verifier"], validate=True)
            iterations = int(record["iterations"])
            if len(salt) < 16 or len(expected) != 32 or iterations < _PASSWORD_ITERATIONS:
                raise ValueError("credential record is invalid")
            supplied = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, iterations, dklen=32)
            if not hmac.compare_digest(supplied, expected):
                raise AuthenticationError("Invalid local development credentials.")
            user = self._users.get(user_id)
            if not user.is_active:
                raise AuthenticationError("Local development identity is inactive.")
            return user.user_id
        except AuthenticationError:
            raise
        except Exception as exc:
            raise AuthenticationError("Invalid local development credentials.") from exc

    def set_password(self, user_id: str, password: str) -> None:
        if len(password) < 12:
            raise ConfigurationError("Local demo passwords must contain at least 12 characters.")
        records = self._read() if self._path.exists() else {}
        records[user_id] = _password_record(password)
        _write_credentials(self._path, records)

    def _read(self) -> dict[str, dict[str, object]]:
        if not self._path.exists():
            raise AuthenticationError("Local development credential bootstrap has not been run.")
        try:
            value = json.loads(self._path.read_text(encoding="utf-8"))
            if not isinstance(value, dict):
                raise ValueError("credential store is malformed")
            return {str(key): item for key, item in value.items() if isinstance(item, dict)}
        except (OSError, ValueError, TypeError) as exc:
            raise AuthenticationError("Local development credentials are unavailable.") from exc


class LocalAuditReader(AuditReader):
    """Audit adapter that applies the existing IAM/PEP audit access boundary."""

    def __init__(self, access: AuditAccessService) -> None:
        self._access = access

    def read(self, credential: str, request_id: str, dataset: str) -> tuple[object, ...]:
        resource = DocumentChunk(
            dataset, "system", "audit:local-demo", 0, "",
            allowed_roles=frozenset({"admin"}), allowed_departments=frozenset({"research"}),
            purpose="research", access_policy_id="system:audit:read",
        )
        policy = Policy(
            "system:audit:read", "Local demo audit access",
            (PolicyRule("request.dataset", "equals", dataset), PolicyRule("request.purpose", "equals", "research")),
        )
        return self._access.read_events(credential, resource, {"dataset": dataset, "purpose": "research", "request_id": request_id}, policy)


def bootstrap_local_secrets(settings: Settings, *, reset: bool = False) -> None:
    """Create persistent random local demo secrets; values are never returned or logged."""
    require_local_demo()
    LocalRuntimeSecretStore(LocalDemoPaths.for_settings(settings).secrets).initialize(reset=reset)


def bootstrap_local_users(settings: Settings, *, reset: bool = False, passwords: Mapping[str, str] | None = None) -> None:
    """Provision development users and PBKDF2 verifiers from interactive/operator input."""
    require_local_demo()
    paths = LocalDemoPaths.for_settings(settings)
    if (paths.users.exists() or paths.credentials.exists()) and not reset:
        raise ConfigurationError("Local demo users already exist; use bootstrap-users --reset to replace them.")
    supplied = dict(passwords or {})
    definitions = _demo_users(settings.dataset_name)
    records: dict[str, dict[str, object]] = {}
    users = FileUserRepository(paths.users)
    for user in definitions:
        password = supplied.get(user.user_id) or _prompt_password(user.user_id)
        if len(password) < 12:
            raise ConfigurationError("Local demo passwords must contain at least 12 characters.")
        users.put(user)
        records[user.user_id] = _password_record(password)
    _write_credentials(paths.credentials, records)


def _password_record(password: str) -> dict[str, object]:
    salt = secrets.token_bytes(16)
    verifier = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, _PASSWORD_ITERATIONS, dklen=32)
    return {
        "iterations": _PASSWORD_ITERATIONS,
        "salt": base64.b64encode(salt).decode("ascii"),
        "verifier": base64.b64encode(verifier).decode("ascii"),
    }


def _write_credentials(path: Path, records: Mapping[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(dict(records), sort_keys=True), encoding="utf-8")
    os.replace(temporary, path)
    try:
        os.chmod(path, 0o600)
    except OSError:
        pass


def build_local_demo_application(settings: Settings, *, rebuild: bool = False):
    """Compose the real protected runtime plus local development API adapters."""
    require_local_demo()
    paths = LocalDemoPaths.for_settings(settings)
    secrets_value = LocalRuntimeSecretStore(paths.secrets).load()
    users = FileUserRepository(paths.users)
    if not users.list() or not paths.credentials.exists():
        raise ConfigurationError("Local demo users are missing; run 'python -m hp_rag.api bootstrap-users'.")
    _ensure_demo_user_labels(users)
    _validate_required_runtime_settings(settings)
    minio_client = _real_minio_client(settings)
    _ensure_minio_bucket(minio_client, settings.minio_bucket or "")
    _verify_ollama_models(settings)
    _verify_openabe(settings)
    policies = FilePolicyRepository(paths.policies)
    ingestion = _local_demo_ingestion()
    runtime = ProtectedRuntimeFactory.create(
        settings, secrets_value, users, FileProtectedKeyRepository(paths.protected_keys),
        minio_client=minio_client, policies=policies, ingestion=ingestion,
        vector_index=FaissProtectedVectorIndex(
            settings.embedding_dimension or 0,
            ProtectedEmbeddingAttestor(secrets_value.dp_attestation_key),
            paths.root / "faiss" / "protected_dp_vectors.json",
        ),
        encrypted_index_directory=paths.root / "he_vectors",
    )
    readiness = BackendReadiness()
    try:
        bootstrapper = ProtectedCorpusBootstrapper(paths.preparation_manifest, chunk_size_words=120, chunk_overlap_words=20)
        credential = runtime.iam.issue_token("demo-admin").access_token
        bootstrapper.prepare(
            _configured_dataset_adapter(settings), runtime, "demo-admin", credential,
            embedding_model=settings.embedding_model or "", embedding_dimension=settings.embedding_dimension or 0,
            dp_configuration_id=_dp_configuration_id(settings), rebuild=rebuild,
        )
    except Exception as exc:
        readiness.failed(type(exc).__name__)
        raise
    readiness.ready()
    from hp_rag.api.http import FrontendHttpApplication
    from hp_rag.api.service import FrontendApiService
    audit_access = AuditAccessService(
        runtime.iam, runtime.pep, AuditIntegrityService(FileAuditRepository(settings.audit_log_path)), runtime.observability,
    )
    return FrontendHttpApplication(FrontendApiService(runtime, users, LocalPasswordLoginProvider(users, paths.credentials), LocalAuditReader(audit_access), readiness,
        corpus_change_listener=lambda: bootstrapper.record_corpus_change(runtime)))


def _configured_dataset_adapter(settings: Settings):
    if settings.dataset_name == "financebench":
        from hp_rag.datasets.financebench import FinanceBenchDatasetAdapter
        return FinanceBenchDatasetAdapter(settings.dataset_root, settings.financebench_source_mode)
    from hp_rag.datasets import default_dataset_registry
    return default_dataset_registry().create(settings.dataset_name, settings.dataset_root)


def _dp_configuration_id(settings: Settings) -> str:
    """Stable public identifier; it contains no keys, vectors, or plaintext."""
    value = json.dumps({"epsilon": settings.dp_embedding_epsilon, "delta": settings.dp_embedding_delta, "clipping_bound": settings.dp_embedding_clipping_bound, "sensitivity": settings.dp_embedding_sensitivity, "budget": settings.dp_embedding_budget_epsilon, **({"he_epsilon": settings.dp_he_epsilon} if settings.dp_he_epsilon is not None else {})}, sort_keys=True, separators=(",", ":"))
    return "opendp-vector-laplace-" + hashlib.sha256(value.encode("utf-8")).hexdigest()[:16]


def _validate_required_runtime_settings(settings: Settings) -> None:
    if not settings.protected_mode:
        raise ConfigurationError("Local demo backend requires HP_RAG_PROTECTED_MODE=true.")
    missing = [
        name for name, value in {
            "HP_RAG_MINIO_ACCESS_KEY": os.environ.get("HP_RAG_MINIO_ACCESS_KEY"),
            "HP_RAG_MINIO_SECRET_KEY": os.environ.get("HP_RAG_MINIO_SECRET_KEY"),
        }.items() if not value
    ]
    if missing:
        raise ConfigurationError(f"Local demo backend is missing required secret environment variable(s): {', '.join(missing)}.")


def _real_minio_client(settings: Settings):
    try:
        from minio import Minio
    except ImportError as exc:
        raise ConfigurationError("The local demo backend requires the MinIO Python dependency.") from exc
    return Minio(
        settings.minio_endpoint or "", access_key=os.environ["HP_RAG_MINIO_ACCESS_KEY"],
        secret_key=os.environ["HP_RAG_MINIO_SECRET_KEY"], secure=settings.minio_secure,
    )


def _ensure_minio_bucket(client: object, bucket: str) -> None:
    try:
        if not bucket or not client.bucket_exists(bucket):
            client.make_bucket(bucket)
    except Exception as exc:
        raise ExternalServiceError("MinIO is unavailable or the configured local demo bucket cannot be created.") from exc


def _verify_ollama_models(settings: Settings) -> None:
    try:
        with request.urlopen(f"{(settings.ollama_base_url or '').rstrip('/')}/api/tags", timeout=5) as response:
            value = json.loads(response.read().decode("utf-8"))
        models = {item.get("name") for item in value.get("models", []) if isinstance(item, dict)}
    except (error.URLError, error.HTTPError, TimeoutError, OSError, UnicodeDecodeError, json.JSONDecodeError, AttributeError) as exc:
        raise ExternalServiceError("Ollama is unavailable at HP_RAG_OLLAMA_BASE_URL.") from exc
    required = {settings.embedding_model, settings.ollama_model}
    if not required.issubset(models):
        raise ConfigurationError("Configured Ollama embedding/generation model is not installed on the local service.")


def _verify_openabe(settings: Settings) -> None:
    provider = OpenABECommandProvider(
        settings.openabe_image or "", settings.openabe_authority_directory or "",
    )
    provider.setup()


def _local_demo_ingestion() -> DocumentIngestionService:
    privacy_by_sensitivity = {level: PrivacyLevel(level.value) for level in SensitivityLevel}
    classifier = ChunkClassificationService(
        PIIDetectionAggregator((RegexPIIDetector(), EntityPIIDetector()), detected_threshold=0.90),
        RuleBasedSensitivityClassifier(ClassificationPolicy(
            high_confidence_threshold=0.90,
            high_risk_pii_categories=frozenset({"financial", "identifier"}),
            high_sensitivity_terms=frozenset({"confidential", "restricted"}),
            medium_sensitivity_terms=frozenset({"internal", "project"}),
            privacy_by_sensitivity=privacy_by_sensitivity,
        )),
    )
    assigner = PolicyAssignmentService(PolicyAssignmentConfiguration(
        clearance_by_sensitivity={SensitivityLevel.LOW: ClearanceLevel.L1, SensitivityLevel.MEDIUM: ClearanceLevel.L2, SensitivityLevel.HIGH: ClearanceLevel.L3},
        allowed_roles=frozenset({"admin", "researcher"}), allowed_departments=frozenset({"research"}),
        purpose="research", retention_policy="local-demo",
        known_labels=DEMO_ACCESS_LABELS, pii_label="pii",
    ))
    return DocumentIngestionService(TextChunker(ChunkingConfiguration(120, 20)), classifier, assigner)


def _demo_users(dataset: str) -> tuple[User, ...]:
    return (
        User("demo-admin", Role("admin", "Local development administrator"), "research", ClearanceLevel.L4, frozenset({dataset}), "research", "active", _label_attributes("demo-admin")),
        User("demo-researcher", Role("researcher", "Authorized local researcher"), "research", ClearanceLevel.L3, frozenset({dataset}), "research", "active", _label_attributes("demo-researcher")),
        User("demo-restricted", Role("restricted", "Deliberately restricted local identity"), "external", ClearanceLevel.L0, frozenset({dataset}), "research", "active", _label_attributes("demo-restricted")),
    )


def _label_attributes(user_id: str) -> tuple[UserAttribute, ...]:
    return (UserAttribute("access_labels", tuple(sorted(_DEMO_USER_LABELS[user_id]))),)


def _ensure_demo_user_labels(users: UserRepository) -> None:
    """Give demo users created before labels existed their default labels.

    Users that already carry an ``access_labels`` attribute are left alone,
    so labels an admin changed are kept.
    """
    for user in users.list():
        if user.user_id in _DEMO_USER_LABELS and not any(item.name == "access_labels" for item in user.attributes):
            users.put(replace(user, attributes=user.attributes + _label_attributes(user.user_id)))


def _prompt_password(user_id: str) -> str:
    first = getpass.getpass(f"Password for {user_id} (minimum 12 characters): ")
    second = getpass.getpass(f"Confirm password for {user_id}: ")
    if not hmac.compare_digest(first, second):
        raise ConfigurationError("Password confirmation did not match.")
    return first
