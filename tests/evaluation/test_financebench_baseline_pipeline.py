"""End-to-end plaintext FinanceBench baseline tests with local fake providers."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from baselines.common.calculation import SafeCalculator
from baselines.common.reranking import PlaintextCrossEncoderReranker
from baselines.financebench.adapter import FinanceBenchAdapter
from baselines.financebench.config import FinanceBenchBaselineConfig
from baselines.financebench.generator import FinanceBenchGenerator, build_context
from baselines.financebench.pipeline import FinanceBenchBaselinePipeline
from baselines.financebench.retriever import FinanceBenchRetriever
from baselines.financebench.runner import prediction_artifact, run_questions
from evaluation.financebench import FinanceBenchRetrievalMode, score_predictions


def write_fixture(root: Path) -> None:
    (root / "data").mkdir()
    records = [
        {"financebench_id": "q-revenue", "company": "Alpha", "doc_name": "Alpha_2023_10K", "question": "What was revenue?", "answer": "100", "evidence": [{"evidence_page_num": 1, "evidence_text_full_page": "Revenue was 100 dollars."}]},
        {"financebench_id": "q-cash", "company": "Beta", "doc_name": "Beta_2023_10K", "question": "What was cash?", "answer": "25", "evidence": [{"evidence_page_num": 3, "evidence_text_full_page": "Cash was 25 dollars."}]},
    ]
    (root / "data" / "financebench_open_source.jsonl").write_text("\n".join(json.dumps(item) for item in records), encoding="utf-8")
    (root / "data" / "financebench_document_information.jsonl").write_text(
        json.dumps({"doc_name": "Alpha_2023_10K", "fiscal_year": "2023", "report_type": "10-K"}) + "\n" + json.dumps({"doc_name": "Beta_2023_10K", "fiscal_year": "2023", "report_type": "10-K"}), encoding="utf-8"
    )


class FakeModel:
    def encode(self, texts, **_options):
        vectors = []
        for text in texts:
            lowered = text.lower()
            vectors.append([1.0, 0.0] if "revenue" in lowered else [0.0, 1.0])
        return np.asarray(vectors, dtype="float32")


class FakeIndex:
    def __init__(self, dimension):
        self.dimension, self.d, self.vectors, self.ntotal = dimension, dimension, np.empty((0, dimension), dtype="float32"), 0

    def add(self, vectors):
        self.vectors, self.ntotal = np.asarray(vectors), len(vectors)

    def search(self, vectors, count):
        scores = np.asarray(vectors) @ self.vectors.T
        order = np.argsort(scores, axis=1)[:, ::-1][:, :count]
        return np.take_along_axis(scores, order, axis=1), order


class FakeFaiss:
    saved = None

    @staticmethod
    def IndexFlatIP(dimension): return FakeIndex(dimension)

    @classmethod
    def write_index(cls, index, path):
        cls.saved = index
        Path(path).write_text("fake", encoding="utf-8")

    @classmethod
    def read_index(cls, _path): return cls.saved


def configuration(root: Path, **overrides) -> FinanceBenchBaselineConfig:
    return FinanceBenchBaselineConfig(dataset_path=root, index_dir=root / "index", chunk_size_words=20, chunk_overlap_words=0, dense_k=2, lexical_k=2, fused_k=2, top_k=1, **overrides)


def test_adapter_preserves_metadata_and_creates_deterministic_chunks(tmp_path: Path) -> None:
    write_fixture(tmp_path)
    adapter = FinanceBenchAdapter(tmp_path)
    chunks = list(adapter.iter_chunks(3, 1))

    assert chunks[0].chunk_id == "Alpha_2023_10K:page:1:chunk:0"
    assert chunks[0].metadata == {"company": "Alpha", "year": "2023", "report_type": "10-K", "source_document_id": "Alpha_2023_10K", "page": "1"}
    assert len(chunks) == 4


def test_retriever_build_loads_dense_bm25_hybrid_and_applies_document_scope(tmp_path: Path) -> None:
    write_fixture(tmp_path)
    adapter, config = FinanceBenchAdapter(tmp_path), configuration(tmp_path)
    retriever = FinanceBenchRetriever(config, embedding_model=FakeModel(), faiss_module=FakeFaiss)
    retriever.build(adapter.iter_chunks(config.chunk_size_words, config.chunk_overlap_words))

    global_hits = retriever.retrieve("What was revenue?")
    question = next(adapter.iter_questions())
    scoped_hits = retriever.retrieve("What was revenue?", scope=adapter.document_scope_for(question))

    assert global_hits[0]["metadata"]["source_document_id"] == "Alpha_2023_10K"
    assert scoped_hits[0]["metadata"]["source_document_id"] == "Alpha_2023_10K"
    assert config.faiss_index_path.is_file() and config.bm25_index_path.is_file() and config.manifest_path.is_file()
    loaded = FinanceBenchRetriever(config, embedding_model=FakeModel(), faiss_module=FakeFaiss)
    loaded.load()
    assert loaded.retrieve("What was cash?")[0]["metadata"]["source_document_id"] == "Beta_2023_10K"
    manifest = json.loads(config.manifest_path.read_text(encoding="utf-8")); manifest["embedding_dimension"] = 3
    config.manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    try:
        FinanceBenchRetriever(config, embedding_model=FakeModel(), faiss_module=FakeFaiss).load()
        assert False, "index dimension mismatch must fail before query embedding"
    except ValueError as exc:
        assert "dimension" in str(exc)


def test_plaintext_reranker_generator_calculator_and_pipeline_artifact(tmp_path: Path) -> None:
    write_fixture(tmp_path)
    adapter, config = FinanceBenchAdapter(tmp_path), configuration(tmp_path, reranker_enabled=True, calculator_enabled=True)
    reranker = PlaintextCrossEncoderReranker("fake", scorer=lambda _query, values: [float(index) for index, _ in enumerate(values)])
    retriever = FinanceBenchRetriever(config, embedding_model=FakeModel(), faiss_module=FakeFaiss, reranker=reranker)
    retriever.build(adapter.iter_chunks(config.chunk_size_words, config.chunk_overlap_words))

    class Chain:
        def __init__(self): self.payload = None
        def invoke(self, payload): self.payload = payload; return "100"

    chain = Chain()
    generator = FinanceBenchGenerator(config, chain=chain)
    pipeline = FinanceBenchBaselinePipeline(config, adapter=adapter, retriever=retriever, generator=generator, calculator=SafeCalculator())
    question = next(adapter.iter_questions())
    result = pipeline.run(question, document_scoped=True)
    predictions = run_questions(adapter, pipeline, document_scoped=True, limit=1)
    artifact = prediction_artifact(config, predictions)
    scored = score_predictions(adapter, artifact, FinanceBenchRetrievalMode.DOCUMENT_SCOPED_RETRIEVAL, max_questions=1)

    assert "source=Alpha_2023_10K; page=1" in chain.payload["context"]
    assert result["citations"][0]["metadata"]["page"] == "1"
    assert pipeline.calculate("100 / 100", retriever.retrieve(question.question, scope=adapter.document_scope_for(question))) == "1"
    assert scored.metrics["numeric_answer_accuracy"] == 1.0
    assert scored.metrics["retrieval_latency_seconds"] >= 0.0
    assert build_context(retriever.retrieve(question.question), 5).endswith("[…truncated…]")
