"""Policy check before search: ineligible chunks are never ranked."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from hp_rag.api.preparation import ProtectedCorpusBootstrapper
from hp_rag.domain.models import (
    ClearanceLevel, DocumentChunk, Embedding, PrivacyOperation, Role, User, UserAttribute, VectorMetadata,
)
from hp_rag.privacy import ProtectedEmbeddingAttestor
from hp_rag.retrieval.access_filter import AccessAttributes, PreSearchAccessFilter
from hp_rag.retrieval.lexical import BM25LexicalIndex
from hp_rag.vector_index import FaissProtectedVectorIndex


def researcher(labels=("finance", "pii")) -> User:
    return User("r", Role("researcher"), "Research", ClearanceLevel.L3, frozenset({"enron"}), "research", "active",
                attributes=(UserAttribute("access_labels", tuple(labels)),))


def chunk(name: str, **access) -> DocumentChunk:
    return DocumentChunk("enron", name, f"{name}:c0", 0, f"court case hearing {name}", **access)


CHUNKS = {
    "open": {},
    "legal": {"access_labels": frozenset({"legal"})},
    "admin-only": {"allowed_roles": frozenset({"admin"})},
    "l4": {"required_clearance": ClearanceLevel.L4},
    "research-dept": {"allowed_departments": frozenset({"research"}), "allowed_roles": frozenset({"Researcher"})},
    "finance-label": {"access_labels": frozenset({"finance"})},
}


def test_filter_mirrors_role_department_clearance_labels_and_purpose() -> None:
    check = PreSearchAccessFilter(researcher(), "enron", "research")
    eligible = {name for name, access in CHUNKS.items() if check("enron", AccessAttributes.from_resource(chunk(name, **access)))}
    assert eligible == {"open", "research-dept", "finance-label"}
    assert check.excluded == 3
    assert not check("other-dataset", AccessAttributes())
    assert not PreSearchAccessFilter(researcher(), "enron", "operations")("enron", AccessAttributes())
    assert PreSearchAccessFilter(researcher(("finance", "pii", "legal")), "enron", "research")("enron", AccessAttributes.from_resource(chunk("legal", **CHUNKS["legal"])))
    unknown = PreSearchAccessFilter(researcher(), "enron", "research")
    assert unknown("enron", None) and unknown.unknown == 1  # legacy entry: kept, PEP decides


def _faiss(tmp_path: Path) -> FaissProtectedVectorIndex:
    attestor = ProtectedEmbeddingAttestor(b"d" * 32)
    index = FaissProtectedVectorIndex(2, attestor, tmp_path / "faiss.json")
    for name, access in CHUNKS.items():
        item = chunk(name, **access)
        operation = PrivacyOperation(f"op:{name}", "opendp_vector_laplace", 1.0, 0.0)
        embedding = Embedding(VectorMetadata(f"v:{name}", item.chunk_id, "m", 2, dataset="enron", privacy_operation_id=operation.operation_id), (1.0, 0.0))
        index.insert(item, attestor.attest(embedding, operation))
    return index, attestor


def test_faiss_and_bm25_only_rank_eligible_chunks(tmp_path: Path) -> None:
    index, attestor = _faiss(tmp_path)
    lexical = BM25LexicalIndex()
    for name, access in CHUNKS.items():
        lexical.insert(chunk(name, **access))
    expected = {"open:c0", "research-dept:c0", "finance-label:c0"}

    dense = index.search((1.0, 0.0), 10, access_filter=PreSearchAccessFilter(researcher(), "enron", "research"))
    words = lexical.search("court case hearing", 10, access_filter=PreSearchAccessFilter(researcher(), "enron", "research"))

    assert {item.chunk_id for item in dense} == expected
    assert {item.chunk_id for item in words} == expected
    assert len(index.search((1.0, 0.0), 10)) == len(CHUNKS)  # unfiltered path unchanged
    assert index.search((1.0, 0.0), 10, access_filter=lambda dataset, access: False) == ()

    reopened = FaissProtectedVectorIndex(2, attestor, tmp_path / "faiss.json")
    assert reopened.metadata_for("legal:c0").access.access_labels == frozenset({"legal"})


def test_startup_backfills_access_for_entries_written_before_the_filter(tmp_path: Path) -> None:
    import json

    index, attestor = _faiss(tmp_path)
    snapshot = json.loads((tmp_path / "faiss.json").read_text())
    for item in snapshot.values():
        item.pop("access")
    (tmp_path / "faiss.json").write_text(json.dumps(snapshot))
    legacy = FaissProtectedVectorIndex(2, attestor, tmp_path / "faiss.json")
    assert len(legacy.missing_access_chunk_ids()) == len(CHUNKS)

    storage = SimpleNamespace(list_metadata=lambda: tuple(chunk(name, **access) for name, access in CHUNKS.items()))
    assert ProtectedCorpusBootstrapper._backfill_access_attributes(SimpleNamespace(index=legacy, storage=storage)) == len(CHUNKS)
    assert legacy.missing_access_chunk_ids() == ()
    assert FaissProtectedVectorIndex(2, attestor, tmp_path / "faiss.json").missing_access_chunk_ids() == ()
