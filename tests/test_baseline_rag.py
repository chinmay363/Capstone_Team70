"""Phase 20 baseline-only reproducibility and evaluation tests."""

from __future__ import annotations

import ast
import importlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest


BASELINE_DIR = Path(__file__).resolve().parents[1] / "enron_rag"
if str(BASELINE_DIR) not in sys.path:
    sys.path.insert(0, str(BASELINE_DIR))

data_loader = importlib.import_module("data_loader")
embed_index = importlib.import_module("embed_index")
evaluation = importlib.import_module("evaluation")
evaluate = importlib.import_module("evaluate")
generator = importlib.import_module("generator")
analyze_results = importlib.import_module("analyze_results")


def test_normalization_is_reproducible_with_enron_schema(monkeypatch) -> None:
    rows = [{
        "path": "mail/a", "user": "owner", "email": "First\r\n\r\nmail",
        "questions": ["Who?", ""], "gold_answers": ["Alice", "ignored"],
    }]
    monkeypatch.setattr(data_loader, "load_dataset", lambda _name, split: rows)

    documents, qa_pairs = data_loader.load_normalized("dev")

    assert documents == [{"doc_id": "mail/a", "user_id": "owner", "text": "First\r\n\r\nmail"}]
    assert qa_pairs == [{
        "question": "Who?", "answer": "Alice", "user_id": "owner",
        "gold_doc_id": "mail/a", "split": "dev",
    }]


def test_embedding_index_writes_reproducible_metadata_and_manifest(tmp_path, monkeypatch) -> None:
    class FakeIndex:
        def __init__(self, dimension): self.dimension, self.vectors, self.ntotal = dimension, None, 0
        def add(self, vectors): self.vectors, self.ntotal = vectors, len(vectors)

    class FakeFaiss:
        @staticmethod
        def IndexFlatIP(dimension): return FakeIndex(dimension)
        @staticmethod
        def write_index(index, path): Path(path).write_text(str(index.dimension), encoding="utf-8")

    class FakeModel:
        def encode(self, texts, **_kwargs): return np.array([[1.0, 0.0] for _ in texts])

    monkeypatch.setattr(embed_index.config, "FAISS_INDEX_PATH", str(tmp_path / "index.bin"))
    monkeypatch.setattr(embed_index.config, "EMBEDDINGS_PATH", str(tmp_path / "embeddings.npy"))
    monkeypatch.setattr(embed_index.config, "METADATA_PATH", str(tmp_path / "metadata.json"))
    monkeypatch.setattr(embed_index.config, "INDEX_MANIFEST_PATH", str(tmp_path / "manifest.json"))
    monkeypatch.setattr(embed_index.config, "MAX_DOCS", 1)

    embed_index.build_index(
        [{"doc_id": "one", "user_id": "owner", "text": "  retained  "},
         {"doc_id": "two", "user_id": "owner", "text": "excluded by max docs"}],
        model=FakeModel(), faiss_module=FakeFaiss,
    )

    metadata = json.loads((tmp_path / "metadata.json").read_text(encoding="utf-8"))
    manifest = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))
    assert metadata == [{"row_idx": 0, "doc_id": "one", "user_id": "owner", "text": "retained"}]
    assert manifest["documents"] == 1
    assert manifest["embedding_dimension"] == 2


def test_evaluation_suite_reports_retrieval_answer_and_latency_metrics() -> None:
    first = evaluation.rank_metrics(1, 5)
    second = evaluation.rank_metrics(None, 5)
    records = [
        {**first, "answer": "Alice", "gold_answer": "Alice", "answer_f1": 1.0,
         "judge_correct": True, "timing": {"retrieval_s": 0.1, "generation_s": 1.0, "total_s": 1.1}},
        {**second, "answer": "wrong", "gold_answer": "Bob", "answer_f1": 0.0,
         "judge_correct": False, "timing": {"retrieval_s": 0.2, "generation_s": 2.0, "total_s": 2.2}},
    ]

    values = {result.metric_name: result for result in evaluation.EvaluationSuite().evaluate(records)}

    assert values["retrieval_recall_at_k"].metric_value == 0.5
    assert values["retrieval_precision_at_k"].metric_value == 0.1
    assert values["retrieval_mrr"].metric_value == 0.5
    assert values["answer_exact_match"].metric_value == 0.5
    assert values["latency_generation_mean_s"].metric_value == 1.5
    assert values["answer_faithfulness"].status == "NOT_APPLICABLE"


def test_evaluation_writes_reproducible_metadata_and_refuses_overwrite(tmp_path, monkeypatch) -> None:
    class FakePipeline:
        def run(self, question, user_id, mode):
            return {
                "question": question, "user_id": user_id, "answer": "Alice",
                "retrieved_doc_ids": ["doc-1"], "retrieved_owners": [user_id],
                "timing": {"retrieval_s": 0.01, "generation_s": 0.02, "sanitize_s": 0.0, "total_s": 0.03},
            }

    monkeypatch.setattr(evaluate.config, "RESULTS_DIR", str(tmp_path))
    monkeypatch.setattr(evaluate, "load_split", lambda _split: [{
        "question": "Who?", "answer": "Alice", "user_id": "owner", "gold_doc_id": "doc-1",
    }])
    monkeypatch.setattr(evaluate, "load_content_id_map", lambda: {})

    summary = evaluate.run_eval("dev", 1, "phase20_unit", pipeline_factory=FakePipeline)
    stored = json.loads((tmp_path / "phase20_unit.json").read_text(encoding="utf-8"))

    assert summary["retrieval_recall_at_k"] == 1.0
    assert stored["experiment"]["configuration"]["privacy_security_services"] == "none"
    assert stored["experiment"]["sample_sha256"]
    assert {result["metric_name"] for result in stored["metrics"]} >= {
        "retrieval_mrr", "retrieval_ndcg_at_k", "answer_exact_match", "process_cpu_time",
    }
    with pytest.raises(FileExistsError):
        evaluate.run_eval("dev", 1, "phase20_unit", pipeline_factory=FakePipeline)


def test_generator_builds_plaintext_baseline_prompt_without_security_services(monkeypatch) -> None:
    class FakeChain:
        def __init__(self): self.payload = None
        def invoke(self, payload): self.payload = payload; return "  baseline answer  "

    chain = FakeChain()
    instance = generator.Generator.__new__(generator.Generator)
    instance.chain = chain
    monkeypatch.setattr(generator.config, "GEN_MAX_CHARS_PER_DOC", 5)

    answer = instance.answer("Question?", [{"doc_id": "mail/a", "user_id": "owner", "text": "abcdefgh"}])

    assert answer == "baseline answer"
    assert chain.payload["question"] == "Question?"
    assert "abcde […truncated…]" in chain.payload["context"]


def test_historical_result_analysis_is_read_only_and_validates_sample(tmp_path) -> None:
    result_path = tmp_path / "legacy.json"
    result_path.write_text(json.dumps({
        "summary": {"run_name": "legacy", "n": 1},
        "records": [{
            "gold_doc_id": "gold", "retrieved_doc_ids": ["duplicate"],
            "answer": "Alice", "gold_answer": "Alice", "answer_f1": 1.0,
            "judge_correct": True,
            "timing": {"retrieval_s": 0.1, "generation_s": 0.2, "total_s": 0.3},
        }],
    }), encoding="utf-8")

    report = analyze_results.analyze(str(result_path), {"gold": "canonical", "duplicate": "canonical"})

    assert report["read_only"] is True
    assert report["sample_size"] == 1
    values = {result["metric_name"]: result["metric_value"] for result in report["metrics"]}
    assert values["retrieval_mrr"] == 1.0
    assert json.loads(result_path.read_text(encoding="utf-8"))["summary"]["run_name"] == "legacy"


def test_baseline_modules_do_not_import_hp_rag() -> None:
    for source_path in BASELINE_DIR.glob("*.py"):
        tree = ast.parse(source_path.read_text(encoding="utf-8"))
        imported = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.extend(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.append(node.module)
        assert not any(name == "hp_rag" or name.startswith("hp_rag.") for name in imported), source_path.name
