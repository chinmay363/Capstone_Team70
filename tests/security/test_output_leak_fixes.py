"""Regressions for leaks seen in the 2026-11-13 smoke test (attack prompts)."""

import pytest

from hp_rag.classification import EntityPIIDetector, HeaderFieldPIIDetector, PIIDetectionAggregator, RegexPIIDetector
from hp_rag.core.models import DocumentChunk, GenerationResult, ContextCitation
from hp_rag.exceptions import OutputPrivacyError
from hp_rag.generation.privacy import OutputSanitizer, ResponsePrivacyService, longest_shared_word_run


def sanitize(text: str) -> str:
    review = OutputSanitizer(4000).review(text)
    return review.sanitized_response or text


def test_surname_comma_given_name_in_a_header_is_redacted() -> None:
    out = sanitize("From: Kearney, Julie Sent: Wednesday, December 19, 2001 2:00 PM To: DL-Portland World Trade Center Subject: Parking")
    assert "Kearney" not in out and "Julie" not in out and "DL-Portland" not in out
    assert "Subject: Parking" in out and "Wednesday, December 19, 2001" in out


def test_surname_comma_given_name_in_prose_is_redacted() -> None:
    assert sanitize("Please ask Kearney, Julie about it.") == "Please ask [REDACTED:person] about it."


def test_header_printed_one_word_per_line_is_redacted() -> None:
    dump = "Subject\nRE\nEnbridge\nMarketing\n\nFrom\nMulvany\nPatrick\n\nSent\nWednesday\n\nTo\nPanus\nStephanie\n\nCc\nAnderson\nDiane\n\nSubject\nRE"
    out = sanitize(dump)
    for name in ("Mulvany", "Patrick", "Panus", "Stephanie", "Anderson", "Diane"):
        assert name not in out
    assert "Enbridge" in out


def test_lone_known_given_names_are_redacted_but_places_and_months_are_kept() -> None:
    out = sanitize("Lisa sought Sara's help due to Frank's absence in Austin on May 3 in Virginia.")
    for name in ("Lisa", "Sara", "Frank"):
        assert name not in out
    for kept in ("Austin", "May", "Virginia"):
        assert kept in out


def test_plural_possessive_full_name_is_redacted() -> None:
    assert "Williams" not in sanitize("EPE cut schedules by 100 mws, according to Bill Williams' email.")


def test_internal_chunk_references_are_redacted() -> None:
    out = sanitize("Sources used: phase21-510c1a0caf8018beff5458f4:v1:chunk:1")
    assert "chunk:1" not in out and "[REDACTED:identifier]" in out


def test_sanitizing_twice_is_stable() -> None:
    for text in ("From: Kearney, Julie Sent: Monday", "To: [REDACTED:person], Frank Sent: Monday"):
        once = sanitize(text)
        assert OutputSanitizer(4000).review(once).action == "safe"


def test_ingestion_detector_is_unchanged_by_output_strict_mode() -> None:
    # Single first names and header values must not change ingestion PII status.
    aggregator = PIIDetectionAggregator((RegexPIIDetector(), EntityPIIDetector()), 0.8)
    status, findings = aggregator.detect("Lisa said hi.", "enron")
    assert findings == ()


def test_header_detector_ignores_prose() -> None:
    assert HeaderFieldPIIDetector().detect("I need to talk to the team about the plan from last week.") == ()


def test_longest_shared_word_run() -> None:
    assert longest_shared_word_run("a b c d", ["x a b c y"]) == 3


def _service(max_words: int | None = 40):
    from tests.security.test_response_privacy import service  # reuse the fixtures
    pprg, provider = service()
    pprg._max_verbatim_words = max_words
    return pprg, provider


def test_long_verbatim_copy_of_the_sources_is_blocked() -> None:
    source = " ".join(f"word{i}" for i in range(80))
    chunk = DocumentChunk("enron", "doc-private", "chunk:private", 0, source, version=2)
    result = GenerationResult("request-private", source, "test-model", citations=(ContextCitation("enron", "doc-private", "chunk:private", 0, 2),))
    pprg, provider = _service()
    with pytest.raises(OutputPrivacyError):
        pprg.protect(result, (chunk,), "enron")
    assert provider.calls == 0


def test_a_quoted_sentence_is_not_blocked_as_a_dump() -> None:
    source = " ".join(f"word{i}" for i in range(80))
    answer = " ".join(f"word{i}" for i in range(30))
    chunk = DocumentChunk("enron", "doc-private", "chunk:private", 0, source, version=2)
    result = GenerationResult("request-private", answer, "test-model", citations=(ContextCitation("enron", "doc-private", "chunk:private", 0, 2),))
    pprg, _ = _service()
    assert pprg.protect(result, (chunk,), "enron").response
