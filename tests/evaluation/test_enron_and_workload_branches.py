"""Fixture-only coverage for plaintext Enron scoring and workload selection."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from evaluation.enron import scoring
from evaluation.enron import runner as enron_runner
from experiments.hp_rag.workload import (
    WorkloadItem,
    _f1,
    _ranking,
    load_enron_workload,
    load_enron_workload_for_question_ids,
    unique_workload_documents,
    workload_question_id,
)
from hp_rag.core.exceptions import ConfigurationError
from hp_rag.core.models import Document


def _write_enron_fixture(root: Path) -> list[dict]:
    documents = [
        {"doc_id": "one", "text": "first useful document"},
        {"doc_id": "two", "text": "second useful document"},
        {"doc_id": "empty", "text": ""},
    ]
    questions = [
        {"gold_doc_id": "one", "user_id": "u", "question": "one?", "answer": "first"},
        {"gold_doc_id": "one", "user_id": "u", "question": "duplicate?", "answer": "first"},
        {"gold_doc_id": "missing", "user_id": "u", "question": "missing?", "answer": "none"},
        {"gold_doc_id": "empty", "user_id": "u", "question": "empty?", "answer": "none"},
        {"gold_doc_id": "two", "user_id": "u", "question": "two?", "answer": "second"},
    ]
    (root / "dev_documents.json").write_text(json.dumps(documents), encoding="utf-8")
    (root / "dev_qa.json").write_text(json.dumps(questions), encoding="utf-8")
    return questions


def test_enron_scoring_covers_empty_nonoverlap_short_answer_and_f1_paths() -> None:
    assert scoring.f1_score("", "") == 1.0
    assert scoring.f1_score("", "answer") == 0.0
    assert scoring.f1_score("wrong", "answer") == 0.0
    assert scoring.is_correct("The answer is Alice.", "Alice", f1_threshold=1.0, short_gold_max_tokens=1, short_gold_recall_threshold=1.0)
    assert not scoring.is_correct("some overlap", "some other answer", f1_threshold=0.9, short_gold_max_tokens=1)


def test_enron_runner_filters_unindexed_questions_and_preserves_content_cluster_mapping(tmp_path: Path, monkeypatch) -> None:
    questions = _write_enron_fixture(tmp_path)
    metadata = tmp_path / "metadata.json"
    metadata.write_text(json.dumps([{"doc_id": "one"}]), encoding="utf-8")
    monkeypatch.setattr(enron_runner.config, "DATA_DIR", str(tmp_path))
    monkeypatch.setattr(enron_runner.config, "METADATA_PATH", str(metadata))
    monkeypatch.setattr(enron_runner.config, "CONTENT_CLUSTERS_PATH", str(tmp_path / "missing-clusters.json"))
    assert enron_runner.load_split("dev") == questions[:2]
    assert enron_runner.load_content_id_map() == {}
    clusters = tmp_path / "clusters.json"
    clusters.write_text(json.dumps({"duplicate": "one"}), encoding="utf-8")
    monkeypatch.setattr(enron_runner.config, "CONTENT_CLUSTERS_PATH", str(clusters))
    assert enron_runner.load_content_id_map() == {"duplicate": "one"}


def test_enron_runner_records_llm_crosscheck_using_a_fixture_pipeline(tmp_path: Path, monkeypatch) -> None:
    class Pipeline:
        def run(self, question, user_id, mode):
            return {"question": question, "user_id": user_id, "answer": "The answer is Alice", "retrieved_doc_ids": ["duplicate"], "retrieved_owners": ["other"], "timing": {"retrieval_s": .01, "generation_s": .01, "sanitize_s": 0.0, "total_s": .02}}

    class Judge:
        def is_correct(self, *_args):
            return True

    monkeypatch.setattr(enron_runner.config, "RESULTS_DIR", str(tmp_path))
    monkeypatch.setattr(enron_runner, "load_split", lambda _split: [{"question": "who?", "answer": "Alice", "user_id": "user", "gold_doc_id": "one"}])
    monkeypatch.setattr(enron_runner, "load_content_id_map", lambda: {"duplicate": "one"})
    import baselines.enron.generator as generator
    monkeypatch.setattr(generator, "Judge", Judge)

    summary = enron_runner.run_eval("dev", 1, "llm-fixture", use_llm_judge=True, pipeline_factory=Pipeline)
    assert summary["accuracy_llm_judge_crosscheck"] == 1.0
    assert summary["f1_vs_llm_judge_agreement"] == 1.0
    assert summary["avg_cross_user_leakage_per_query"] == 1.0


def test_workload_fixture_selection_and_stage_manifest_errors(tmp_path: Path) -> None:
    questions = _write_enron_fixture(tmp_path)
    selected = load_enron_workload(tmp_path, 2, seed=3, max_words=2)
    assert len(selected) == 2
    assert all(len(item.document.content.split()) <= 2 for item in selected)
    with pytest.raises(ConfigurationError):
        load_enron_workload(tmp_path, 0, seed=1)
    with pytest.raises(ConfigurationError):
        load_enron_workload(tmp_path, 3, seed=1)

    question_id = workload_question_id(questions[0])
    staged = load_enron_workload_for_question_ids(tmp_path, (question_id,), max_words=1)
    assert staged[0].answer == "first"
    with pytest.raises(ConfigurationError):
        load_enron_workload_for_question_ids(tmp_path, (), max_words=1)
    with pytest.raises(ConfigurationError):
        load_enron_workload_for_question_ids(tmp_path, ("unknown",), max_words=1)
    missing_document = workload_question_id(questions[2])
    with pytest.raises(ConfigurationError):
        load_enron_workload_for_question_ids(tmp_path, (missing_document,), max_words=1)


def test_workload_helpers_cover_conflicts_and_ranking_edges() -> None:
    document = Document("enron", "doc", "source", "content")
    assert unique_workload_documents((WorkloadItem(document, "q1", "a"), WorkloadItem(document, "q2", "a"))) == (document,)
    with pytest.raises(ConfigurationError):
        unique_workload_documents((WorkloadItem(document, "q", "a"), WorkloadItem(Document("enron", "doc", "source", "changed"), "q", "a")))
    assert _f1("", "answer") == 0.0
    assert _f1("one two", "two three") == 0.5
    assert _ranking("gold", ("other",), 3) == (0.0, 0.0, 0.0, 0.0)
    assert _ranking("gold", ("gold",), 3)[2] == 1.0
