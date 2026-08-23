"""
This file is the seam between "baseline RAG" and "HP-RAG".

Each method below corresponds to one layer in your architecture slide:

  filter_access(candidates, user_id)   -> Layer 1: CP-ABE access control
  noise_embeddings(embeddings)         -> Layer 2: Differential Privacy
  encrypted_similarity(query, index)   -> Layer 3: Homomorphic Encryption
  sanitize_output(answer)              -> Layer 4: output-level DP / redaction
  is_deleted(doc_id)                   -> cryptographic unlearning check

The baseline pipeline calls every one of these hooks already, but the
NoOpPrivacyLayer below makes each hook a pass-through. This means:

  1) Today's baseline numbers are "what RAG does with zero privacy cost."
  2) Tomorrow, you implement ABEPrivacyLayer(PrivacyLayer), swap it in via
     config, rerun evaluate.py with a new run_name, and diff against
     today's results.json -- no changes needed in rag_pipeline.py itself.
"""

from abc import ABC, abstractmethod


class PrivacyLayer(ABC):
    @abstractmethod
    def filter_access(self, candidates: list[dict], user_id: str | None) -> list[dict]:
        """Given retrieved candidate docs, return only the ones this
        requester is authorized to see. `candidates` items have a
        'user_id' field identifying the owning inbox."""
        raise NotImplementedError

    @abstractmethod
    def is_deleted(self, doc_id: str) -> bool:
        """Return True if this document's key has been destroyed
        (cryptographic unlearning) and it should be treated as absent."""
        raise NotImplementedError

    @abstractmethod
    def sanitize_output(self, answer: str, context_docs: list[dict]) -> str:
        """Post-process the generated answer (e.g. DP output perturbation,
        PII redaction) before it's returned to the caller."""
        raise NotImplementedError


class NoOpPrivacyLayer(PrivacyLayer):
    """Baseline: every hook is a pass-through. This is what makes today's
    run the true 'no privacy cost' reference point for later comparisons."""

    def filter_access(self, candidates, user_id):
        return candidates

    def is_deleted(self, doc_id):
        return False

    def sanitize_output(self, answer, context_docs):
        return answer
