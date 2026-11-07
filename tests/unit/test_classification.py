from hp_rag.classification import (
    ChunkClassificationService,
    ClassificationPolicy,
    DatasetSpecificPIIDetector,
    EntityPIIDetector,
    PIIDetectionAggregator,
    RegexPIIDetector,
    RuleBasedSensitivityClassifier,
)
from hp_rag.domain.models import DocumentChunk, PIIStatus, PrivacyLevel, SensitivityLevel


def make_service() -> ChunkClassificationService:
    detectors = PIIDetectionAggregator(
        (RegexPIIDetector(), EntityPIIDetector(), DatasetSpecificPIIDetector()),
        detected_threshold=0.8,
    )
    policy = ClassificationPolicy(
        high_confidence_threshold=0.9,
        high_risk_pii_categories=frozenset({"financial", "identifier"}),
        high_sensitivity_terms=frozenset({"confidential", "privileged"}),
        medium_sensitivity_terms=frozenset({"internal only"}),
        privacy_by_sensitivity={
            SensitivityLevel.LOW: PrivacyLevel.LOW,
            SensitivityLevel.MEDIUM: PrivacyLevel.MEDIUM,
            SensitivityLevel.HIGH: PrivacyLevel.HIGH,
        },
    )
    return ChunkClassificationService(detectors, RuleBasedSensitivityClassifier(policy))


def classify(text: str):
    return make_service().classify(DocumentChunk("enron", "doc-1", "doc-1:0", 0, text))


def test_email_detection_keeps_only_category_confidence_and_location() -> None:
    result = classify("Contact alice@example.com for internal coordination.")

    email = next(finding for finding in result.pii_findings if finding.category == "email")
    assert result.pii_status is PIIStatus.DETECTED
    assert email.value_reference is None
    assert email.start is not None and email.end is not None
    assert result.sensitivity.level is SensitivityLevel.MEDIUM


def test_phone_and_identifier_detection_raise_sensitivity() -> None:
    result = classify("Employee reference 123-45-6789. Call 415-555-0199.")

    assert {finding.category for finding in result.pii_findings} >= {"identifier", "phone"}
    assert result.sensitivity.level is SensitivityLevel.HIGH
    assert result.privacy_level is PrivacyLevel.HIGH


def test_person_heuristic_is_possible_not_proof_of_pii() -> None:
    result = classify("Alice Johnson reviewed the draft.")

    assert result.pii_status is PIIStatus.POSSIBLE
    assert {finding.category for finding in result.pii_findings} == {"person"}


def test_known_non_entity_phrase_is_not_reported() -> None:
    result = classify("Quarterly Report is ready for review.")

    assert result.pii_status is PIIStatus.NONE_DETECTED
    assert result.sensitivity.level is SensitivityLevel.LOW


def test_chunks_can_receive_different_classification() -> None:
    low = classify("The meeting agenda is attached.")
    high = classify("This is confidential compensation planning.")

    assert low.sensitivity.level is SensitivityLevel.LOW
    assert high.sensitivity.level is SensitivityLevel.HIGH


def test_name_heuristic_skips_capitalised_non_name_phrases() -> None:
    detector = EntityPIIDetector()
    for phrase in ("Project Zebra is due.", "The Court Case closed.", "The Merger Agreement", "Board Meeting on Monday"):
        assert detector.detect(phrase) == ()


def test_name_heuristic_scores_name_evidence() -> None:
    detector = EntityPIIDetector()

    def spans(text):
        return {text[f.start:f.end]: f.confidence for f in detector.detect(text)}

    strong = spans("Dr. Patel met Mary O'Brien, John A. Smith and Kenneth Lay's team.")
    assert strong == {"Dr. Patel": 0.75, "Mary O'Brien": 0.75, "John A. Smith": 0.75, "Kenneth Lay": 0.75}
    assert spans("Contact Jeff Skilling today") == {"Jeff Skilling": 0.75}
    assert spans("Dear Vince, thanks") == {"Vince": 0.75}
    # Capitalised pair with no name evidence: possible, below the output redaction threshold.
    assert spans("Acme Widgets shipped.") == {"Acme Widgets": 0.4}


def test_unknown_capitalised_pair_is_still_a_possible_indicator() -> None:
    result = classify("Acme Widgets shipped the order.")
    assert result.pii_status is PIIStatus.POSSIBLE
