"""Configurable sensitivity and privacy classification from chunk evidence."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

from hp_rag.ingestion.classification.pii import PIIDetectionAggregator
from hp_rag.core.models import (
    DataClassificationResult,
    DocumentChunk,
    PIIStatus,
    PrivacyLevel,
    SensitivityClassification,
    SensitivityLevel,
)


@dataclass(frozen=True, slots=True)
class ClassificationPolicy:
    """Research-configurable thresholds and content indicators."""

    high_confidence_threshold: float
    high_risk_pii_categories: frozenset[str]
    high_sensitivity_terms: frozenset[str]
    medium_sensitivity_terms: frozenset[str]
    privacy_by_sensitivity: Mapping[SensitivityLevel, PrivacyLevel]

    def __post_init__(self) -> None:
        if not 0.0 < self.high_confidence_threshold <= 1.0:
            raise ValueError("High confidence threshold must be within (0, 1].")
        if set(self.privacy_by_sensitivity) != set(SensitivityLevel):
            raise ValueError("A privacy mapping is required for every sensitivity level.")


class RuleBasedSensitivityClassifier:
    """Classifies evidence separately from the PII-detection mechanism."""

    def __init__(self, policy: ClassificationPolicy):
        self._policy = policy

    def classify(self, text: str, pii_status: PIIStatus, findings: tuple) -> SensitivityClassification:
        normalized_text = text.casefold()
        categories = {finding.category for finding in findings}
        high_confidence = any(
            finding.confidence >= self._policy.high_confidence_threshold for finding in findings
        )
        if (
            categories.intersection(self._policy.high_risk_pii_categories)
            or any(term.casefold() in normalized_text for term in self._policy.high_sensitivity_terms)
        ):
            return SensitivityClassification(SensitivityLevel.HIGH, "High-risk evidence was detected.", self.__class__.__name__)
        if pii_status is PIIStatus.DETECTED and high_confidence:
            return SensitivityClassification(SensitivityLevel.MEDIUM, "Structured PII evidence was detected.", self.__class__.__name__)
        if pii_status is PIIStatus.POSSIBLE or any(
            term.casefold() in normalized_text for term in self._policy.medium_sensitivity_terms
        ):
            return SensitivityClassification(SensitivityLevel.MEDIUM, "Potential sensitivity evidence was detected.", self.__class__.__name__)
        return SensitivityClassification(SensitivityLevel.LOW, "No configured sensitivity evidence was detected.", self.__class__.__name__)

    def privacy_level_for(self, sensitivity: SensitivityLevel) -> PrivacyLevel:
        return self._policy.privacy_by_sensitivity[sensitivity]


class ChunkClassificationService:
    """Runs chunk-level PII and sensitivity processing in the required order."""

    def __init__(self, pii_detector: PIIDetectionAggregator, sensitivity_classifier: RuleBasedSensitivityClassifier):
        self._pii_detector = pii_detector
        self._sensitivity_classifier = sensitivity_classifier

    def classify(self, chunk: DocumentChunk) -> DataClassificationResult:
        pii_status, findings = self._pii_detector.detect(chunk.content, chunk.dataset)
        sensitivity = self._sensitivity_classifier.classify(chunk.content, pii_status, findings)
        return DataClassificationResult(
            pii_status=pii_status,
            pii_findings=findings,
            sensitivity=sensitivity,
            privacy_level=self._sensitivity_classifier.privacy_level_for(sensitivity.level),
        )
