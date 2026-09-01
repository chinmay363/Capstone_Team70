from __future__ import annotations

import json
from pathlib import Path

import pytest

from evaluation.stagewise.corpus import load_enron_stagewise_control, load_financebench_stagewise_control
from evaluation.stagewise.manifests import enron_question_id
from evaluation.stagewise.parity import ExecutionEvidence, attach_metric_comparability, fairness_rows, validate_execution
from evaluation.stagewise.reporting import write_fairness_report, write_reports
from evaluation.stagewise.runner import _base_artifact, _block_fairness_mismatch, _blocked, _reserved_metrics
from evaluation.stagewise.metric_schema import primary_metric_names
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


def test_financebench_control_uses_pdf_pages_and_reuses_shared_report(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from types import SimpleNamespace
    import baselines.financebench.adapter as adapter_module

    class FakeAdapter:
        def __init__(self, _path, source_mode): self.source_mode = source_mode
        def iter_questions(self):
            return iter((
                SimpleNamespace(question_id="q1", question="one", answer="a", source_document_id="report-a"),
                SimpleNamespace(question_id="q2", question="two", answer="b", source_document_id="report-a"),
                SimpleNamespace(question_id="q3", question="three", answer="c", source_document_id="report-b"),
            ))
        def iter_documents(self):
            assert self.source_mode == "pdf"
            return iter((
                SimpleNamespace(document_id="report-a:page:1", content="A page one", metadata={"source_document_id": "report-a"}),
                SimpleNamespace(document_id="report-a:page:2", content="A page two", metadata={"source_document_id": "report-a"}),
                SimpleNamespace(document_id="report-b:page:1", content="B page", metadata={"source_document_id": "report-b"}),
            ))

    monkeypatch.setattr(adapter_module, "FinanceBenchAdapter", FakeAdapter)
    corpus = load_financebench_stagewise_control(tmp_path, ("q1", "q2", "q3"))
    subset = load_financebench_stagewise_control(tmp_path, ("q1",))
    assert [item.document_id for item in corpus.documents] == ["report-a:page:1", "report-a:page:2", "report-b:page:1"]
    assert [item.gold_document_id for item in corpus.questions] == ["report-a", "report-a", "report-b"]
    assert corpus.chunking == "pdf_page_word_window_240_40"
    assert corpus.corpus_fingerprint == subset.corpus_fingerprint
    assert corpus.chunk_ids_sha256 == subset.chunk_ids_sha256


def test_stage_metric_statuses_follow_applicability() -> None:
    e1 = _reserved_metrics(Stage.E1, status="NOT_MEASURED", reason="missing instrumentation")
    assert e1["dp_epsilon"]["status"] == "NOT_APPLICABLE"
    assert e1["authorized_abe_decryption_latency_seconds"]["status"] == "NOT_MEASURED"
    blocked = _blocked("financebench", Stage.E2, type("Manifest", (), {"question_ids": ("q",), "manifest_sha256": "m", "source_strategy": "x", "source_sha256": "s", "seed": None, "split": None})(), "OpenDP unavailable")
    assert blocked["metrics"]["dp_epsilon"]["status"] == "BLOCKED"
    assert blocked["metrics"]["ckks_score_mae"]["status"] == "NOT_APPLICABLE"


def test_primary_report_hides_unrelated_metrics_unless_verbose(tmp_path: Path) -> None:
    manifest = type("Manifest", (), {"question_ids": ("q",), "manifest_sha256": "m", "source_strategy": "x", "source_sha256": "s", "seed": None, "split": None})()
    metrics = _reserved_metrics(Stage.E1, status="NOT_MEASURED", reason="not instrumented")
    artifact = _base_artifact("financebench", Stage.E1, manifest, metrics, run_status="COMPLETED", reason=None, rag_configuration={}, source_artifacts=[], failures={})
    path = tmp_path / "financebench" / "E1.json"; path.parent.mkdir(); path.write_text(json.dumps(artifact), encoding="utf-8")
    write_reports((path,), tmp_path)
    rows = json.loads((tmp_path / "stage_primary_metrics.json").read_text(encoding="utf-8"))["stages"][0]["primary_metrics"]
    names = {row["metric"] for row in rows}
    assert "authorized_decryption_success_rate" in names
    assert "dp_epsilon" not in names
    write_reports((path,), tmp_path, show_all_metrics=True)
    all_rows = json.loads((tmp_path / "stage_primary_metrics.json").read_text(encoding="utf-8"))["stages"][0]["primary_metrics"]
    assert "dp_epsilon" in {row["metric"] for row in all_rows}


@pytest.mark.parametrize(("stage", "included", "excluded"), [
    (Stage.E2, "dp_epsilon", "ckks_score_mae"),
    (Stage.E3, "ckks_score_mae", "pprg_false_positive_block_rate"),
    (Stage.E4, "pprg_false_positive_block_rate", "audit_event_coverage"),
    (Stage.E5, "audit_event_coverage", None),
])
def test_stage_primary_groups_are_cumulative_and_concise(stage: Stage, included: str, excluded: str | None) -> None:
    names = primary_metric_names(stage, _reserved_metrics(stage, status="NOT_MEASURED", reason="fixture"))
    assert included in names
    if excluded is not None:
        assert excluded not in names


def test_completed_uninstrumented_stage_has_no_blocked_metric_noise() -> None:
    metrics = _reserved_metrics(Stage.E2, status="NOT_MEASURED", reason="not instrumented")
    artifact = _base_artifact("financebench", Stage.E2, type("Manifest", (), {"question_ids": ("q",), "manifest_sha256": "m", "source_strategy": "x", "source_sha256": "s", "seed": None, "split": None})(), metrics, run_status="COMPLETED", reason=None, rag_configuration={}, source_artifacts=[], failures={})
    assert all(metric["status"] != "BLOCKED" for metric in artifact["metrics"].values())


def test_matching_execution_evidence_is_accepted_for_cumulative_stage() -> None:
    expected = definition_for(Stage.E3).components
    validate_execution(Stage.E3, ExecutionEvidence(expected, {"context_reconstruction": "real boundary"}, "a" * 64, "b" * 64))


def test_fairness_mismatch_blocks_directly_comparable_metrics(tmp_path: Path) -> None:
    manifest = type("Manifest", (), {"question_ids": ("q",), "manifest_sha256": "m", "source_strategy": "x", "source_sha256": "s", "seed": None, "split": None})()
    config = {"source_corpus_version": "v", "corpus_fingerprint": "one", "chunking": "x", "chunk_id_scheme": "id", "embedding_provider": "ollama", "embedding_model": "m", "embedding_dimension": 2, "top_k": 5, "retrieval_backend": "dense_only"}
    e0 = _base_artifact("financebench", Stage.E0, manifest, _reserved_metrics(Stage.E0, status="NOT_MEASURED", reason="fixture"), run_status="COMPLETED", reason=None, rag_configuration=config, source_artifacts=[], failures={}, baseline_type="stagewise_dense_only_control")
    path = tmp_path / "financebench" / "E0.json"; path.parent.mkdir(); path.write_text(json.dumps(e0), encoding="utf-8")
    metrics = attach_metric_comparability(Stage.E1, _reserved_metrics(Stage.E1, status="NOT_MEASURED", reason="fixture"), parity_ok=True, generation_active=False)
    candidate = _base_artifact("financebench", Stage.E1, manifest, metrics, run_status="COMPLETED", reason=None, rag_configuration={**config, "corpus_fingerprint": "two"}, source_artifacts=[], failures={}, baseline_type="stagewise_dense_only_control")
    blocked = _block_fairness_mismatch(candidate, tmp_path)
    assert blocked["run_status"] == "BLOCKED"
    assert blocked["metrics"]["retrieval_recall_at_k"]["status"] == "BLOCKED"
