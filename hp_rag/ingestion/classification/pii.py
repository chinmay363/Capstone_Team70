"""Deterministic local PII detectors for plaintext handled during indexing."""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from collections.abc import Iterable, Mapping, Sequence

from hp_rag.domain.models import PIIFinding, PIIStatus


class PIIDetector(ABC):
    """Detects PII indicators without retaining the matched plaintext value."""

    @abstractmethod
    def detect(self, text: str, dataset: str | None = None) -> tuple[PIIFinding, ...]:
        """Return categorized, confidence-scored findings for one chunk."""


class RegexPIIDetector(PIIDetector):
    """Local deterministic detection for common structured PII categories."""

    _patterns: tuple[tuple[str, re.Pattern[str], float], ...] = (
        ("email", re.compile(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", re.IGNORECASE), 0.99),
        ("phone", re.compile(r"(?<!\w)(?:\+?\d{1,3}[ .-]?)?(?:\(?\d{3}\)?[ .-]?)\d{3}[ .-]\d{4}(?!\w)"), 0.90),
        ("ip_address", re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b"), 0.95),
        ("identifier", re.compile(r"\b\d{3}-\d{2}-\d{4}\b"), 0.98),
        ("financial", re.compile(r"\b(?:\d[ -]*?){13,19}\b"), 0.92),
    )

    def detect(self, text: str, dataset: str | None = None) -> tuple[PIIFinding, ...]:
        findings: list[PIIFinding] = []
        for category, pattern, confidence in self._patterns:
            for match in pattern.finditer(text):
                if category == "ip_address" and not self._valid_ip(match.group()):
                    continue
                if category == "financial" and not self._passes_luhn(match.group()):
                    continue
                findings.append(
                    PIIFinding(
                        category=category,
                        confidence=confidence,
                        detector=self.__class__.__name__,
                        start=match.start(),
                        end=match.end(),
                    )
                )
        return tuple(findings)

    @staticmethod
    def _valid_ip(value: str) -> bool:
        return all(0 <= int(part) <= 255 for part in value.split("."))

    @staticmethod
    def _passes_luhn(value: str) -> bool:
        digits = [int(character) for character in value if character.isdigit()]
        if not 13 <= len(digits) <= 19:
            return False
        total = 0
        for position, digit in enumerate(reversed(digits)):
            if position % 2:
                digit *= 2
                if digit > 9:
                    digit -= 9
            total += digit
        return total % 10 == 0


class EntityPIIDetector(PIIDetector):
    """Conservative local heuristic for person-name indicators.

    Person-like names are marked as possible indicators because this heuristic
    lacks an entity model and cannot establish identity with high confidence.
    """

    _name_pattern = re.compile(r"\b([A-Z][a-z]{1,30}\s+[A-Z][a-z]{1,30})\b")

    def __init__(self, excluded_phrases: Iterable[str] = ("Quarterly Report", "New York")):
        self._excluded_phrases = frozenset(excluded_phrases)

    def detect(self, text: str, dataset: str | None = None) -> tuple[PIIFinding, ...]:
        findings = []
        for match in self._name_pattern.finditer(text):
            if match.group() in self._excluded_phrases:
                continue
            findings.append(
                PIIFinding(
                    category="person",
                    confidence=0.55,
                    detector=self.__class__.__name__,
                    start=match.start(),
                    end=match.end(),
                )
            )
        return tuple(findings)


class DatasetSpecificPIIDetector(PIIDetector):
    """Applies explicitly configured dataset-local patterns when present."""

    def __init__(self, patterns: Mapping[str, Sequence[tuple[str, str, float]]] | None = None):
        self._patterns = {
            dataset: tuple((category, re.compile(expression), confidence) for category, expression, confidence in rules)
            for dataset, rules in (patterns or {}).items()
        }

    def detect(self, text: str, dataset: str | None = None) -> tuple[PIIFinding, ...]:
        if dataset is None:
            return ()
        findings: list[PIIFinding] = []
        for category, pattern, confidence in self._patterns.get(dataset, ()):
            for match in pattern.finditer(text):
                findings.append(
                    PIIFinding(
                        category=category,
                        confidence=confidence,
                        detector=self.__class__.__name__,
                        start=match.start(),
                        end=match.end(),
                    )
                )
        return tuple(findings)


class PIIDetectionAggregator:
    """Aggregates detector evidence into a conservative chunk-level status."""

    def __init__(self, detectors: Sequence[PIIDetector], detected_threshold: float):
        if not 0.0 < detected_threshold <= 1.0:
            raise ValueError("Detected PII threshold must be within (0, 1].")
        self._detectors = tuple(detectors)
        self._detected_threshold = detected_threshold

    def detect(self, text: str, dataset: str) -> tuple[PIIStatus, tuple[PIIFinding, ...]]:
        findings = [
            finding
            for detector in self._detectors
            for finding in detector.detect(text, dataset)
        ]
        deduplicated = self._deduplicate(findings)
        if not deduplicated:
            return PIIStatus.NONE_DETECTED, ()
        if any(finding.confidence >= self._detected_threshold for finding in deduplicated):
            return PIIStatus.DETECTED, deduplicated
        return PIIStatus.POSSIBLE, deduplicated

    @staticmethod
    def _deduplicate(findings: Sequence[PIIFinding]) -> tuple[PIIFinding, ...]:
        unique: dict[tuple[str, int | None, int | None], PIIFinding] = {}
        for finding in findings:
            key = (finding.category, finding.start, finding.end)
            previous = unique.get(key)
            if previous is None or finding.confidence > previous.confidence:
                unique[key] = finding
        return tuple(sorted(unique.values(), key=lambda item: (item.start or -1, item.end or -1, item.category)))
