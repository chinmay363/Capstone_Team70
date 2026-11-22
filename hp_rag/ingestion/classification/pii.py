"""Deterministic local PII detectors for plaintext handled during indexing."""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from collections.abc import Iterable, Mapping, Sequence

from hp_rag.core.models import PIIFinding, PIIStatus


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
    # Bank account, routing and similar numbers are too short for the Luhn card
    # rule, so they are only flagged when a banking keyword precedes them.
    _account_number = re.compile(
        r"\b(?:account|acct|a/c|routing|aba|iban|swift|sort code)\b[^\d\n]{0,30}?(?P<value>\d[\d -]{4,20}\d)\b",
        re.IGNORECASE,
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
        for match in self._account_number.finditer(text):
            findings.append(
                PIIFinding(
                    category="financial",
                    confidence=0.90,
                    detector=self.__class__.__name__,
                    start=match.start("value"),
                    end=match.end("value"),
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
    """Local heuristic for person-name indicators.

    It has no entity model, so findings are indicators, never proof of identity.
    Capitalised runs are split at common non-name words (The, Project, Court,
    months, ...). A pair is reported with ``strong_confidence`` when there is name
    evidence: a known given name, a known surname, an honorific (Dr., Ms.), a
    middle or leading initial, or a greeting such as "Dear". Other capitalised
    pairs are reported with ``weak_confidence`` so ingestion still sees a
    possible indicator, while the output sanitizer (threshold 0.5) leaves them
    alone.
    """

    _token = re.compile(r"[A-Za-z][A-Za-z'\u2019\-]*\.?")
    _name_shape = re.compile(r"^(?:Mc|Mac|O['\u2019]|D['\u2019])?[A-Z][a-z]+(?:-[A-Z][a-z]+)?$")
    _initial = re.compile(r"^[A-Z]\.?$")

    def __init__(
        self,
        excluded_phrases: Iterable[str] = ("Quarterly Report", "New York"),
        *,
        given_names: Iterable[str] | None = None,
        surnames: Iterable[str] | None = None,
        extra_stop_words: Iterable[str] = (),
        strong_confidence: float = 0.75,
        weak_confidence: float = 0.4,
        strict: bool = False,
        single_name_confidence: float = 0.6,
    ):
        from hp_rag.ingestion.classification import name_lexicon as lexicon

        if not 0.0 < weak_confidence < strong_confidence <= 1.0:
            raise ValueError("Name confidences must satisfy 0 < weak < strong <= 1.")
        self._excluded_phrases = frozenset(excluded_phrases)
        self._given = frozenset(name.lower() for name in (given_names or lexicon.GIVEN_NAMES))
        self._ambiguous_given = lexicon.AMBIGUOUS_GIVEN_NAMES
        self._surnames = frozenset(name.lower() for name in (surnames or lexicon.SURNAMES))
        self._honorifics = lexicon.HONORIFICS
        self._greetings = lexicon.GREETINGS
        self._stop = lexicon.STOP_WORDS | frozenset(word.lower() for word in extra_stop_words)
        self._strong = strong_confidence
        self._weak = weak_confidence
        # Output-side mode (generated answers, leak scoring). Ingestion keeps the
        # default so chunk PII labels, and therefore access policies, are unchanged.
        self._strict = strict
        self._single = single_name_confidence
        self._not_person = lexicon.PLACE_LIKE_GIVEN_NAMES

    _surname_comma_given = re.compile(
        r"(?<![\w'\u2019])([A-Z][A-Za-z'\u2019\-]+)[ \t]*,[ \t]*([A-Z][a-z]+)(?:[ \t]+[A-Z]\.?(?![\w]))?(?![\w'\u2019])"
    )

    def detect(self, text: str, dataset: str | None = None) -> tuple[PIIFinding, ...]:
        # In strict mode line breaks do not end a name, so a header printed one
        # word per line ("Mulvany\nPatrick") is still read as one name. The view
        # has the same length as ``text``, so offsets stay valid.
        view = text.replace("\r", " ").replace("\n", " ") if self._strict else text
        findings: list[PIIFinding] = []
        for run in self._capitalised_runs(view):
            for start, end, strong in self._names_in_run(run):
                if text[start:end] in self._excluded_phrases:
                    continue
                findings.append(self._finding(start, end, self._strong if strong else self._weak))
        if self._strict:
            self._add_strict_findings(view, findings)
        return tuple(sorted(findings, key=lambda item: (item.start or 0, item.end or 0)))

    def _finding(self, start: int, end: int, confidence: float) -> PIIFinding:
        return PIIFinding(category="person", confidence=confidence, detector=self.__class__.__name__, start=start, end=end)

    def _is_given(self, word: str) -> bool:
        lower = word.lower()
        return (
            lower in self._given
            and lower not in self._ambiguous_given
            and lower not in self._not_person
            and lower not in self._stop
        )

    def _add_strict_findings(self, view: str, findings: list[PIIFinding]) -> None:
        """Header-style "Surname, Given" names and lone known given names."""

        def free(start: int, end: int) -> bool:
            return all(end <= (item.start or 0) or start >= (item.end or 0) for item in findings)

        for match in self._surname_comma_given.finditer(view):
            surname, given = match.group(1), match.group(2)
            if surname.lower() in self._stop or not self._is_given(given):
                continue
            if not self._name_shape.match(surname.rstrip("'\u2019")):
                continue
            def covered(position: int) -> bool:
                return any((item.start or 0) <= position < (item.end or 0) for item in findings)

            if covered(match.start(1)) and covered(match.start(2)):
                continue  # a list of names already found ("Dr. Patel, Mary O'Brien")
            covering = [item for item in findings if not (match.end() <= (item.start or 0) or match.start() >= (item.end or 0))]
            # Merge with any overlapping finding ("Dr. Patel, Mary O'Brien").
            start = min([match.start()] + [item.start or 0 for item in covering])
            end = max([match.end()] + [item.end or 0 for item in covering])
            for item in covering:
                findings.remove(item)
            findings.append(self._finding(start, end, self._strong))
        for match in self._token.finditer(view):
            word = match.group().rstrip(".")
            if word.endswith(("'s", "\u2019s")):
                word = word[:-2]
            if not self._name_shape.match(word) or not self._is_given(word):
                continue
            start, end = match.start(), match.start() + len(word)
            if free(start, end):
                findings.append(self._finding(start, end, self._single))

    # Tokens are (kind, lower_word, start, end); kind is "honorific", "initial",
    # "greeting", "name", or "stop".
    def _capitalised_runs(self, text: str) -> list[list[tuple[str, str, int, int]]]:
        runs: list[list[tuple[str, str, int, int]]] = []
        current: list[tuple[str, str, int, int]] = []
        previous_end: int | None = None
        for match in self._token.finditer(text):
            raw, start, end = match.group(), match.start(), match.end()
            gap = text[previous_end:start] if previous_end is not None else ""
            if current and (gap.strip() or "\n" in gap):
                runs.append(current)
                current = []
            ends_sentence = False
            word = raw
            if word.endswith("."):
                word = word[:-1]
                ends_sentence = True
            possessive = word.endswith(("'s", "\u2019s"))
            if possessive:
                word = word[:-2]
            elif self._strict and word.endswith(("'", "\u2019")):
                # Plural possessive ("Bill Williams' email").
                possessive = True
                word = word[:-1]
            lower = word.lower()
            if lower in self._honorifics and word[:1].isupper():
                kind = "honorific"
                ends_sentence = False
            elif self._initial.match(raw) or (len(word) == 1 and word.isupper()):
                kind = "initial"
                ends_sentence = False
            elif lower in self._greetings and word[:1].isupper():
                kind = "greeting"
            elif not self._name_shape.match(word):
                if current:
                    runs.append(current)
                    current = []
                previous_end = end
                continue
            elif lower in self._stop and lower not in self._ambiguous_given:
                kind = "stop"
            else:
                kind = "name"
            token_end = start + len(word) if kind == "name" else end
            current.append((kind, lower, start, token_end))
            previous_end = end
            if ends_sentence or possessive:
                runs.append(current)
                current = []
                previous_end = None
        if current:
            runs.append(current)
        return runs

    def _names_in_run(self, run: list[tuple[str, str, int, int]]) -> list[tuple[int, int, bool]]:
        names: list[tuple[int, int, bool]] = []
        index = 0
        while index < len(run):
            kind, lower, start, _ = run[index]
            if kind == "honorific":
                end_index = self._take_name(run, index + 1, max_tokens=3)
                if end_index is not None:
                    names.append((start, run[end_index][3], True))
                    index = end_index + 1
                    continue
            elif kind == "greeting":
                if index + 1 < len(run) and run[index + 1][0] == "name":
                    end_index = self._take_name(run, index + 1, max_tokens=3)
                    if end_index is None and run[index + 1][1] in self._given:
                        end_index = index + 1
                    if end_index is not None:
                        names.append((run[index + 1][2], run[end_index][3], True))
                        index = end_index + 1
                        continue
            elif kind in {"name", "initial"}:
                if (
                    kind == "name"
                    and lower not in self._given
                    and index + 1 < len(run)
                    and run[index + 1][0] == "name"
                    and run[index + 1][1] in self._given
                ):
                    # "Contact Jeff Skilling": the name starts at the given name.
                    index += 1
                    continue
                end_index = self._take_name(run, index, max_tokens=3)
                if end_index is not None and end_index > index:
                    names.append((start, run[end_index][3], self._is_strong(run[index:end_index + 1])))
                    index = end_index + 1
                    continue
            index += 1
        return names

    @staticmethod
    def _take_name(run: list[tuple[str, str, int, int]], first: int, max_tokens: int) -> int | None:
        """Index of the last token of a name starting at ``first``; it must end on a name word."""
        last: int | None = None
        for position in range(first, min(len(run), first + max_tokens)):
            kind = run[position][0]
            if kind == "name":
                last = position
            elif kind != "initial":
                break
        return last

    def _is_strong(self, tokens: list[tuple[str, str, int, int]]) -> bool:
        kinds = [token[0] for token in tokens]
        words = [token[1] for token in tokens]
        first, last = words[0], words[-1]
        if last in self._surnames:
            return True
        if "initial" in kinds:
            return kinds[0] == "name" and first in self._given or kinds[0] == "initial"
        return first in self._given and first not in self._ambiguous_given


class HeaderFieldPIIDetector(PIIDetector):
    """Treats the value of an email address-header field as a person indicator.

    Covers "From: Kearney, Julie", "To: DL-Portland ..." and headers a model
    prints one word per line ("From\nMulvany\nPatrick"). A field keyword counts
    only when it is capitalised and followed by a colon or a line break, so prose
    such as "a note to the team" is not touched. Values that are already only
    redaction markers are skipped, so re-sanitising converges.
    """

    _keywords = r"(?:From|To|Cc|CC|Bcc|BCC|Sender|Recipients?|Reply-To|Attendees)"
    _field = re.compile(
        r"(?<![A-Za-z\-])" + _keywords + r"[ \t]*(?::|\r?\n)[ \t]*"
        r"(?P<value>.+?)"
        r"(?=(?<![A-Za-z\-])(?:From|Sent|Date|To|Cc|CC|Bcc|BCC|Subject|Sender|Recipients?|Reply-To)[ \t]*(?::|\r?\n)|\r?\n[ \t]*\r?\n|$)",
        re.DOTALL,
    )
    _marker = re.compile(r"\[REDACTED:[a-z_]+\]")

    def __init__(self, confidence: float = 0.9, max_value_characters: int = 300) -> None:
        self._confidence = confidence
        self._max = max_value_characters

    def detect(self, text: str, dataset: str | None = None) -> tuple[PIIFinding, ...]:
        findings: list[PIIFinding] = []
        for match in self._field.finditer(text):
            value = match.group("value")
            start = match.start("value")
            stripped = value.rstrip()
            leading = len(stripped) - len(stripped.lstrip())
            start, end = start + leading, start + len(stripped)
            if end <= start:
                continue
            end = min(end, start + self._max)
            remainder = self._marker.sub("", text[start:end])
            if not re.search(r"[A-Za-z]", remainder.replace("[", "").replace("]", "").replace("'", "")):
                continue
            findings.append(PIIFinding(category="person", confidence=self._confidence, detector=self.__class__.__name__, start=start, end=end))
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
