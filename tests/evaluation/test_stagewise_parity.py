from __future__ import annotations

import json
from pathlib import Path

import pytest

from evaluation.stagewise.corpus import load_enron_stagewise_control
from evaluation.stagewise.manifests import enron_question_id
from evaluation.stagewise.parity import ExecutionEvidence, attach_metric_comparability, fairness_rows, validate_execution
from evaluation.stagewise.reporting import write_fairness_report
from evaluation.stagewise.stages import Stage, definition_for


def _source(tmp_path: Path) -> tuple[Path, str]:
    questions = [
        {"gold_doc_id": "d2", "user_id": "u1", "question": "What happened?", "answer": "A meeting happened."},
    ]
    (tmp_path / "train_documents.json").write_text(json.dumps([
        {"doc_id": "d1", "text": "Email one is unrelated.", "user_id": "u1"},
        {"doc_id": "d2", "text": "A full email with the answer and more context.", "user_id": "u1"},
        {"doc_id": "d3", "text": "Another unrelated full email.", "user_id": "u2"},
    ]), encoding="utf-8")
    (tmp_path / "dev_qa.json").write_text(json.dumps(questions), encoding="utf-8")
    return tmp_path, enron_question_id(questions[0])


def test_canonical_control_loads_all_emails_not_only_gold_source(tmp_path: Path) -> None:
    data_dir, question_id = _source(tmp_path)
    corpus = load_enron_stagewise_control(data_dir, (question_id,))

    assert [document.document_id for document in corpus.documents] == ["d1", "d2", "d3"]
    assert corpus.questions[0].gold_document_id == "d2"
    assert corpus.chunking == "full_email_one_chunk"
    assert len(corpus.corpus_fingerprint) == 64
    assert len(corpus.chunk_ids_sha256) == 64


def test_execution_evidence_rejects_component_claim_not_observed() -> None:
    expected = definition_for(Stage.E1).components
    evidence = ExecutionEvidence({**expected, "iam": False}, {"context_reconstruction": "real boundary"}, "a" * 64, "b" * 64)
    with pytest.raises(ValueError, match="iam"):
        validate_execution(Stage.E1, evidence)


def test_metric_comparability_requires_generation_for_answer_scores() -> None:
    metrics = attach_metric_comparability(Stage.E2, {"answer_token_f1": {"value": None, "status": "NOT_MEASURED"}, "retrieval_recall_at_k": {"value": 0.2, "status": "AVAILABLE"}}, parity_ok=True, generation_active=False)
    assert metrics["answer_token_f1"]["comparability"] == "NOT_APPLICABLE"
    assert metrics["retrieval_recall_at_k"]["comparability"] == "DIRECTLY_COMPARABLE"


def test_fairness_requires_corpus_identity_and_model_parity() -> None:
    control = {"dataset": "enron", "stage": "E0", "manifest": {"manifest_sha256": "m", "question_ids": ["q"]}, "rag_configuration": {"source_corpus_version": "v", "corpus_fingerprint": "c", "chunking": "one", "chunk_id_scheme": "id", "embedding_provider": "ollama", "embedding_model": "e", "embedding_dimension": 2, "top_k": 5, "retrieval_backend": "dense_only"}}
    candidate = {**control, "stage": "E1", "rag_configuration": {**control["rag_configuration"], "embedding_model": "other"}}
    rows = fairness_rows(control, candidate)
    assert next(row for row in rows if row["setting"] == "embedding_model")["classification"] == "UNRESOLVED_MISMATCH"


def test_historical_artifact_is_not_claimed_comparable(tmp_path: Path) -> None:
    artifact = {"dataset": "enron", "stage": "E0", "baseline_type": "independent_historical_baseline", "rag_configuration": {}, "manifest": {}, "metrics": {}, "sample_size": 1, "run_status": "COMPLETED"}
    output = tmp_path / "fairness.json"
    write_fairness_report((artifact,), output)
    row = json.loads(output.read_text(encoding="utf-8"))["rows"][0]
    assert row["classification"] == "NOT_APPLICABLE"
