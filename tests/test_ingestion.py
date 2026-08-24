from hp_rag.classification import (
    ChunkClassificationService,
    ClassificationPolicy,
    EntityPIIDetector,
    PIIDetectionAggregator,
    RegexPIIDetector,
    RuleBasedSensitivityClassifier,
)
from hp_rag.domain.models import ClearanceLevel, Document, PrivacyLevel, SensitivityLevel
from hp_rag.ingestion import ChunkingConfiguration, DocumentIngestionService, TextChunker
from hp_rag.policy import PolicyAssignmentConfiguration, PolicyAssignmentService


def make_ingestion_service() -> DocumentIngestionService:
    classifier = ChunkClassificationService(
        PIIDetectionAggregator((RegexPIIDetector(), EntityPIIDetector()), 0.8),
        RuleBasedSensitivityClassifier(
            ClassificationPolicy(
                high_confidence_threshold=0.9,
                high_risk_pii_categories=frozenset({"identifier"}),
                high_sensitivity_terms=frozenset({"confidential"}),
                medium_sensitivity_terms=frozenset(),
                privacy_by_sensitivity={
                    SensitivityLevel.LOW: PrivacyLevel.LOW,
                    SensitivityLevel.MEDIUM: PrivacyLevel.MEDIUM,
                    SensitivityLevel.HIGH: PrivacyLevel.HIGH,
                },
            )
        ),
    )
    assigner = PolicyAssignmentService(
        PolicyAssignmentConfiguration(
            clearance_by_sensitivity={
                SensitivityLevel.LOW: ClearanceLevel.L1,
                SensitivityLevel.MEDIUM: ClearanceLevel.L2,
                SensitivityLevel.HIGH: ClearanceLevel.L3,
            },
            allowed_roles=frozenset({"researcher"}),
            allowed_departments=frozenset({"research"}),
            purpose="research",
            retention_policy="research-retention",
        )
    )
    return DocumentIngestionService(TextChunker(ChunkingConfiguration(4)), classifier, assigner)


def test_chunker_creates_source_linked_unclassified_chunks() -> None:
    document = Document("enron", "doc-1", "maildir/a/1", "one two three four five")

    chunks = TextChunker(ChunkingConfiguration(3, 1)).chunk(document)

    assert [chunk.content for chunk in chunks] == ["one two three", "three four five", "five"]
    assert all(chunk.classification is None for chunk in chunks)
    assert all(chunk.document_id == "doc-1" and chunk.dataset == "enron" for chunk in chunks)


def test_ingestion_classifies_and_assigns_each_chunk_after_chunking() -> None:
    document = Document(
        "enron",
        "doc-1",
        "maildir/a/1",
        "Agenda items are attached confidential compensation planning",
    )

    prepared = make_ingestion_service().prepare_document(document)

    assert len(prepared.chunks) == len(prepared.policies) == 2
    assert prepared.chunks[0].classification is not None
    assert prepared.chunks[0].classification.sensitivity.level is SensitivityLevel.LOW
    assert prepared.chunks[0].required_clearance is ClearanceLevel.L1
    assert prepared.chunks[1].classification.sensitivity.level is SensitivityLevel.HIGH
    assert prepared.chunks[1].required_clearance is ClearanceLevel.L3
    assert all(chunk.access_policy_id for chunk in prepared.chunks)
    assert {policy.policy_id for policy in prepared.policies} == {chunk.access_policy_id for chunk in prepared.chunks}
