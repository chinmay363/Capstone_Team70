"""Abstract contracts for replaceable external and security providers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterable, Mapping, Sequence

from hp_rag.domain.models import (
    AuditEvent,
    CandidateChunk,
    DeletionResult,
    Document,
    DocumentChunk,
    Embedding,
    EncryptionKey,
    GenerationRequest,
    GenerationResult,
    PolicyContext,
    PolicyDecision,
    PrivacyBudget,
    PrivacyOperation,
    RetrievalRequest,
    RetrievalResult,
    RetrievalScope,
    User,
)


class AuthenticationProvider(ABC):
    @abstractmethod
    def authenticate(self, credential: str) -> User:
        """Return the active user represented by a verified credential."""


class PolicyEngine(ABC):
    @abstractmethod
    def evaluate(self, context: PolicyContext) -> PolicyDecision:
        """Return an explicit access decision or raise a policy failure."""


class KeyManagementProvider(ABC):
    @abstractmethod
    def create_chunk_key(self, chunk: DocumentChunk, policy_id: str) -> EncryptionKey:
        """Create protected key material for one independently encrypted chunk."""

    @abstractmethod
    def release_key(self, key_id: str, decision: object) -> bytes:
        """Release transient key material only for an already-approved policy decision."""

    @abstractmethod
    def authorize_key_access(self, key_id: str, decision: object) -> None:
        """Verify lifecycle and policy authorization without releasing symmetric material."""

    @abstractmethod
    def revoke_key(self, key_id: str, reason: str) -> None:
        """Make a key unavailable for future decryption."""

    @abstractmethod
    def rotate_key(self, key_id: str, decision: object) -> EncryptionKey:
        """Create a new protected version of a key after authorization."""

    @abstractmethod
    def destroy_key(self, key_id: str, reason: str) -> None:
        """Destroy protected key material while retaining non-secret lifecycle metadata."""


class EncryptionProvider(ABC):
    @abstractmethod
    def encrypt_chunk(self, chunk: DocumentChunk, key: EncryptionKey, decision: PolicyDecision) -> bytes:
        """Encrypt one document chunk using independently managed key material."""

    @abstractmethod
    def decrypt_chunk(self, ciphertext: bytes, key: EncryptionKey, decision: PolicyDecision) -> str:
        """Authenticated decryption for already-authorized context reconstruction."""


class AttributeBasedEncryptionProvider(ABC):
    """Protects small envelope keys under ciphertext-policy ABE policies."""

    @abstractmethod
    def setup(self) -> None:
        """Create authority material when it does not already exist."""

    @abstractmethod
    def protect_dek(self, dek: bytes, access_policy: str) -> bytes:
        """Encrypt one symmetric DEK under a CP-ABE access policy."""

    @abstractmethod
    def issue_user_key(self, principal_id: str, attributes: Sequence[str]) -> str:
        """Return a protected provider-local reference to an attribute key."""

    @abstractmethod
    def recover_dek(self, protected_dek: bytes, user_key_reference: str) -> bytes:
        """Recover a DEK only when the referenced attributes satisfy its policy."""


class EmbeddingProvider(ABC):
    @abstractmethod
    def embed(self, chunks: Sequence[DocumentChunk]) -> Sequence[Embedding]:
        """Create embeddings from transient plaintext in the trusted indexing path."""


class LLMProvider(ABC):
    @abstractmethod
    def generate(self, request: GenerationRequest) -> GenerationResult:
        """Generate only from authorization-filtered context."""


class DifferentialPrivacyProvider(ABC):
    @abstractmethod
    def protect_embedding(
        self, embedding: Embedding, budget: PrivacyBudget, parameters: object | None = None
    ) -> tuple[Embedding, PrivacyOperation]:
        """Apply configured differential privacy and account for the operation."""

    @abstractmethod
    def protect_query(self, request: RetrievalRequest, budget: PrivacyBudget) -> tuple[RetrievalRequest, PrivacyOperation]:
        """Protect a retrieval query without silently bypassing an exhausted budget."""

    @abstractmethod
    def protect_output(self, result: GenerationResult, budget: PrivacyBudget) -> tuple[GenerationResult, PrivacyOperation]:
        """Apply output privacy protection before returning an LLM response."""


class HomomorphicEncryptionProvider(ABC):
    @abstractmethod
    def refine_candidates(
        self,
        query_vector: Sequence[float],
        candidate_vectors: Mapping[str, Sequence[float]],
        top_k: int,
    ) -> Sequence[CandidateChunk]:
        """Perform encrypted candidate refinement after ANN selection."""


class VectorIndexProvider(ABC):
    @abstractmethod
    def search(
        self,
        query_vector: Sequence[float],
        top_k: int,
        scope: RetrievalScope | None = None,
    ) -> Sequence[CandidateChunk]:
        """Return non-content ANN candidates for later authorization and refinement."""


class AuditRepository(ABC):
    @abstractmethod
    def append(self, event: AuditEvent) -> AuditEvent:
        """Persist a minimized audit event and return its canonical record."""

    @abstractmethod
    def iter_events(self) -> Iterable[AuditEvent]:
        """Yield audit events without exposing protected document content."""

    @abstractmethod
    def verify_integrity(self) -> bool:
        """Verify the repository's tamper-evident chain."""


class DatasetAdapter(ABC):
    """Dataset-specific parsing and descriptive-metadata boundary.

    Security policy, classification, encryption, privacy, and retrieval stay
    outside this adapter.  Adapters only normalize source material into the
    common domain shape and provide non-security metadata capabilities.
    """

    @property
    @abstractmethod
    def dataset_name(self) -> str:
        """Return the dataset identifier used in domain metadata and policy."""

    @abstractmethod
    def iter_documents(self) -> Iterable[Document]:
        """Read source records and convert them into the common Document model."""

    @abstractmethod
    def parse_document(self, record: Mapping[str, object], source_reference: str) -> Document:
        """Parse one source record into a common document without security processing."""

    @abstractmethod
    def extract_metadata(self, record: Mapping[str, object], source_reference: str) -> Mapping[str, str]:
        """Return only descriptive source metadata that is actually present."""

    @abstractmethod
    def normalize_document(self, document: Document) -> Document:
        """Apply dataset-specific normalization before generic chunking."""

    def normalize(self, document: Document) -> Document:
        """Compatibility alias for established ingestion callers."""
        return self.normalize_document(document)

    @abstractmethod
    def normalize_query_metadata(self, metadata: Mapping[str, str]) -> Mapping[str, str]:
        """Validate high-confidence metadata before it becomes an optional scope."""

    @abstractmethod
    def build_citation_metadata(self, chunk: DocumentChunk) -> Mapping[str, str]:
        """Select citation fields derivable from one authorized chunk."""

    @abstractmethod
    def deletion_result_for(self, document_id: str) -> DeletionResult | None:
        """Provide dataset-specific source deletion evidence when available."""
