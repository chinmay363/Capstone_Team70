"""Protected corpus/index continual-learning lifecycle."""

from hp_rag.lifecycle.continual.repositories import (
    ContinualOperation, ContinualOperationRepository, ContinualTarget,
    DocumentVersionRepository, DocumentVersionState, FileContinualOperationRepository,
    FileDocumentVersionRepository, InMemoryContinualOperationRepository,
    InMemoryDocumentVersionRepository,
)
from hp_rag.lifecycle.continual.service import ContinualLearningService, ContinualLearningResult

__all__ = [
    "ContinualLearningService", "ContinualLearningResult", "ContinualOperation",
    "ContinualOperationRepository", "ContinualTarget", "DocumentVersionRepository",
    "DocumentVersionState", "FileContinualOperationRepository", "FileDocumentVersionRepository",
    "InMemoryContinualOperationRepository", "InMemoryDocumentVersionRepository",
]
