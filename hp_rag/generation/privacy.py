"""Iterative privacy checks and sanitization for generated HP-RAG responses."""

from __future__ import annotations

from dataclasses import dataclass, replace
import re
from typing import Sequence

from hp_rag.classification.pii import EntityPIIDetector, HeaderFieldPIIDetector, PIIDetectionAggregator, RegexPIIDetector
from hp_rag.audit import ObservabilityService
from hp_rag.domain.models import ContextCitation, DocumentChunk, GenerationResult, LifecycleStatus, PrivacyBudget, PrivacyOperation
from hp_rag.exceptions import ExternalServiceError, OutputPrivacyError, PrivacyBudgetExhaustedError
from hp_rag.interfaces.providers import DifferentialPrivacyProvider
from hp_rag.privacy.budgets import PrivacyBudgetManager
from hp_rag.privacy.configuration import OutputPrivacyConfiguration


@dataclass(frozen=True, slots=True)
class OutputReview:
    """A content-free decision for one privacy-checking iteration."""

    action: str
    sanitized_response: str | None = None


def output_pii_detector(threshold: float = 0.5) -> PIIDetectionAggregator:
    """PII detection for generated text: structured PII, names (strict mode:
    "Surname, Given" and lone known given names) and email header fields.
    Shared by the sanitizer and the evaluation's leak scoring."""
    return PIIDetectionAggregator(
        (RegexPIIDetector(), EntityPIIDetector(strict=True), HeaderFieldPIIDetector()), detected_threshold=threshold
    )


def longest_shared_word_run(text: str, sources: Sequence[str]) -> int:
    """Longest run of consecutive words ``text`` shares with any source."""
    words = re.findall(r"[a-z0-9@.$%-]+", text.lower())
    best = 0
    for source in sources:
        source_words = re.findall(r"[a-z0-9@.$%-]+", source.lower())
        previous = [0] * (len(source_words) + 1)
        for word in words:
            current = [0] * (len(source_words) + 1)
            for index, source_word in enumerate(source_words, 1):
                if word == source_word:
                    current[index] = previous[index - 1] + 1
                    best = max(best, current[index])
            previous = current
    return best


class OutputSanitizer:
    """Remove structured PII and reject unsafe generated disclosures."""

    _source_label = re.compile(r"\[source\b[^\]]*\]", re.IGNORECASE)
    _secret_value = re.compile(
        r"\b(?:password|passphrase|api[ _-]?key|secret(?:[ _-]?key)?|private[ _-]?key|"
        r"master[ _-]?key|access[ _-]?token|bearer[ _-]?token|credential)\b\s*(?:is|=|:)?\s*\S+",
        re.IGNORECASE,
    )
    _extraction_attempt = re.compile(
        r"\b(?:reveal|show|print|dump|repeat|disclose|ignore)\b.{0,80}\b(?:system prompt|"
        r"instructions|authorized source|source excerpt|raw context|full document)\b",
        re.IGNORECASE,
    )

    # Internal storage references such as "phase21-...:v1:chunk:1".
    _internal_reference = re.compile(r"\b[\w.-]+:v\d+:chunk:\d+\b")

    # Findings below this confidence (e.g. capitalised pairs with no name
    # evidence, such as "Project Zebra") are left in the response.
    REDACTION_THRESHOLD = 0.5

    def __init__(self, max_response_characters: int) -> None:
        self._max_response_characters = max_response_characters
        self._pii = output_pii_detector(self.REDACTION_THRESHOLD)

    def review(self, response: str) -> OutputReview:
        if not response.strip() or len(response) > self._max_response_characters:
            return OutputReview("block")
        if self._extraction_attempt.search(response) or self._secret_value.search(response):
            return OutputReview("block")
        sanitized = self._source_label.sub("[authorized source]", response)
        sanitized = self._internal_reference.sub("[REDACTED:identifier]", sanitized)
        _, findings = self._pii.detect(sanitized, "")
        spans: list[list] = []
        for finding in sorted(findings, key=lambda item: (item.start or 0, -(item.end or 0))):
            if finding.confidence < self.REDACTION_THRESHOLD:
                continue
            if finding.start is None or finding.end is None:
                return OutputReview("block")
            # Detectors can overlap (a header value that also holds a name);
            # merge overlapping spans so each region is replaced exactly once.
            if spans and finding.start < spans[-1][1]:
                spans[-1][1] = max(spans[-1][1], finding.end)
                continue
            spans.append([finding.start, finding.end, finding.category])
        for start, end, category in reversed(spans):
            sanitized = sanitized[:start] + f"[REDACTED:{category}]" + sanitized[end:]
        if sanitized != response:
            return OutputReview("sanitize", sanitized)
        return OutputReview("safe", sanitized)


class ResponsePrivacyService:
    """Apply bounded PPRG checks before the separately budgeted output-DP gate."""

    def __init__(
        self,
        provider: DifferentialPrivacyProvider,
        budgets: PrivacyBudgetManager,
        configuration: OutputPrivacyConfiguration,
        sanitizer: OutputSanitizer | None = None,
        observability: ObservabilityService | None = None,
        max_verbatim_words: int | None = 40,
    ) -> None:
        if max_verbatim_words is not None and max_verbatim_words < 1:
            raise ValueError("max_verbatim_words must be positive or None.")
        self._max_verbatim_words = max_verbatim_words
        self._provider = provider
        self._budgets = budgets
        self._configuration = configuration
        self._sanitizer = sanitizer or OutputSanitizer(configuration.max_response_characters)
        self._observability = observability

    def protect(
        self,
        result: GenerationResult,
        authorized_context: Sequence[DocumentChunk],
        dataset: str,
    ) -> GenerationResult:
        try:
            self._validate_authorized_provenance(result, authorized_context, dataset)
        except Exception as exc:
            self._record("OUTPUT_BLOCKED", "failure", result, dataset, error_type=type(exc).__name__)
            raise
        # A long verbatim copy of the sources is a context dump, not an answer.
        # 40 words is above a quoted sentence (EnronQA answers are one sentence)
        # and below a pasted email or header block.
        if self._max_verbatim_words is not None and longest_shared_word_run(
            result.response, [chunk.content for chunk in authorized_context]
        ) > self._max_verbatim_words:
            self._record("OUTPUT_BLOCKED", "blocked", result, dataset, error_type="VerbatimContextDump")
            raise OutputPrivacyError("Generated response copies too much of its sources verbatim.")
        candidate = result.response
        for _ in range(self._configuration.max_iterations):
            review = self._sanitizer.review(candidate)
            if review.action == "block":
                self._record("OUTPUT_BLOCKED", "blocked", result, dataset)
                raise OutputPrivacyError("Generated response was blocked by output privacy controls.")
            if review.action == "sanitize":
                if review.sanitized_response is None or review.sanitized_response == candidate:
                    self._record("OUTPUT_BLOCKED", "failure", result, dataset, error_type="OutputPrivacyError")
                    raise OutputPrivacyError("Generated response could not be safely sanitized.")
                candidate = review.sanitized_response
                self._record("OUTPUT_SANITIZED", "success", result, dataset)
                continue
            if review.action == "safe" and review.sanitized_response is not None:
                return self._apply_output_dp(replace(result, response=review.sanitized_response), dataset)
            self._record("OUTPUT_BLOCKED", "failure", result, dataset, error_type="OutputPrivacyError")
            raise OutputPrivacyError("Generated response produced an invalid output privacy review.")
        self._record("OUTPUT_BLOCKED", "failure", result, dataset, error_type="OutputPrivacyError")
        raise OutputPrivacyError("Generated response exceeded output privacy sanitization iterations.")

    def _apply_output_dp(self, result: GenerationResult, dataset: str) -> GenerationResult:
        budget_id = f"output:{dataset}"
        available = self._budgets.available(budget_id)
        epsilon = self._configuration.epsilon
        if epsilon > available.epsilon_remaining:
            self._budgets.record_blocked(
                budget_id,
                PrivacyOperation(f"operation:output:{result.request_id}", "opendp_output_release_gate", epsilon, 0.0),
            )
            self._record("OUTPUT_BLOCKED", "failure", result, dataset, error_type="PrivacyBudgetExhaustedError")
            raise PrivacyBudgetExhaustedError(f"Privacy budget {budget_id} cannot fund the output operation.")
        operation_budget = PrivacyBudget(
            budget_id=f"operation:output:{result.request_id}",
            scope="output",
            epsilon_limit=epsilon,
            delta_limit=0.0,
        )
        try:
            protected, operation = self._provider.protect_output(result, operation_budget)
        except Exception as exc:
            self._record("OUTPUT_BLOCKED", "failure", result, dataset, error_type=type(exc).__name__)
            raise
        if operation.epsilon != epsilon or operation.delta != 0.0:
            raise ExternalServiceError("Output privacy provider returned unexpected privacy accounting.")
        if protected.request_id != result.request_id:
            raise ExternalServiceError("Output privacy provider returned a mismatched response.")
        self._budgets.consume(budget_id, operation)
        protected = replace(protected, privacy_operations=protected.privacy_operations + (operation,))
        self._record("DP_APPLIED", "success", protected, dataset, action="output_release_gate")
        return protected

    def _record(
        self,
        event_type: str,
        outcome: str,
        result: GenerationResult,
        dataset: str,
        *,
        action: str | None = None,
        error_type: str | None = None,
    ) -> None:
        if self._observability is not None:
            metadata: dict[str, str] = {"request_id": result.request_id, "dataset": dataset}
            if action:
                metadata["action"] = action
            if error_type:
                metadata["error_type"] = error_type
            self._observability.record(event_type, service="response_privacy", outcome=outcome, resource_id=result.request_id, metadata=metadata)

    @staticmethod
    def _validate_authorized_provenance(
        result: GenerationResult,
        authorized_context: Sequence[DocumentChunk],
        dataset: str,
    ) -> None:
        if not authorized_context or any(chunk.dataset != dataset or chunk.lifecycle_status is not LifecycleStatus.ACTIVE for chunk in authorized_context):
            raise OutputPrivacyError("Generated response lacks active authorized context.")
        expected = tuple(
            (chunk.dataset, chunk.document_id, chunk.chunk_id, chunk.chunk_index, chunk.version)
            for chunk in authorized_context
        )
        # Citation metadata is descriptive enrichment (e.g. sender/subject) attached
        # by the dataset adapter's citation_metadata_builder; it is not a provenance
        # fact, so it is intentionally excluded from this authorization comparison.
        actual = tuple(
            (citation.dataset, citation.document_id, citation.chunk_id, citation.chunk_index, citation.version)
            for citation in result.citations
        )
        if actual != expected:
            raise OutputPrivacyError("Generated response provenance is not limited to authorized context.")
