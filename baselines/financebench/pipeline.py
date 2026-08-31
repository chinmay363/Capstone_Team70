"""Concrete end-to-end composition for the plaintext FinanceBench baseline."""

from __future__ import annotations

from baselines.common.calculation import SafeCalculator
from baselines.common.models import BaselineChunk, BaselineCitation, BaselinePrediction, BaselineQuestion
from baselines.common.pipeline import BaselineRAGPipeline
from baselines.financebench.adapter import FinanceBenchAdapter
from baselines.financebench.config import FinanceBenchBaselineConfig
from baselines.financebench.generator import FinanceBenchGenerator
from baselines.financebench.retriever import FinanceBenchRetriever


class FinanceBenchBaselinePipeline(BaselineRAGPipeline):
    """Build/load plaintext indexes once, then retrieve and generate per question.

    Adapter, retriever, generator, and calculator injection remains available for
    unit tests; ordinary use needs only a configuration (or its defaults).
    """

    def __init__(
        self,
        configuration: FinanceBenchBaselineConfig | None = None,
        *,
        adapter: FinanceBenchAdapter | None = None,
        retriever=None,
        generator=None,
        calculator: SafeCalculator | None = None,
    ) -> None:
        self.configuration = configuration or FinanceBenchBaselineConfig()
        self.adapter = adapter or FinanceBenchAdapter(self.configuration.dataset_path, self.configuration.source_mode)
        self.calculator = calculator or (SafeCalculator() if self.configuration.calculator_enabled else None)
        concrete_retriever = retriever or FinanceBenchRetriever(self.configuration)
        concrete_generator = generator or FinanceBenchGenerator(self.configuration)
        super().__init__(concrete_retriever, concrete_generator)

    def prepare(self, *, rebuild: bool = False) -> None:
        if isinstance(self.retriever, FinanceBenchRetriever):
            self.retriever.build_or_load(
                self.adapter.iter_chunks(self.configuration.chunk_size_words, self.configuration.chunk_overlap_words),
                rebuild=rebuild,
            )

    def run(self, question: BaselineQuestion | str, *, document_scoped: bool | None = None, k: int | None = None, **options: object) -> dict[str, object]:
        if isinstance(self.retriever, FinanceBenchRetriever) and not self.retriever.ready:
            self.prepare()
        question_text = question.question if isinstance(question, BaselineQuestion) else question
        scoped = self.configuration.retrieval_mode == "document_scoped_retrieval" if document_scoped is None else document_scoped
        if scoped and isinstance(question, BaselineQuestion):
            options["scope"] = self.adapter.document_scope_for(question)
        documents, answer, timing = self.execute(question_text, k=k or self.configuration.top_k, **options)
        citations = tuple(
            BaselineCitation(str(item["doc_id"]), str(item.get("document_id", item["doc_id"])), dict(item.get("metadata", {})))
            for item in documents
        )
        if isinstance(question, BaselineQuestion):
            artifact_timings = {
                "retrieval_seconds": timing["retrieval_s"],
                "generation_seconds": timing["generation_s"],
                "total_seconds": timing["total_s"],
            }
            prediction = BaselinePrediction(
                question.question_id, question.question, answer, question.source_document_id,
                tuple(str(item["doc_id"]) for item in documents), citations,
                "document_scoped_retrieval" if scoped else "global_retrieval",
                self.configuration.generator_model, artifact_timings, self.configuration.summary(),
            )
            return prediction.as_dict()
        return {
            "question": question_text,
            "answer": answer,
            "retrieved_doc_ids": [str(item["doc_id"]) for item in documents],
            "citations": [item.__dict__ if hasattr(item, "__dict__") else {"chunk_id": item.chunk_id, "document_id": item.document_id, "metadata": dict(item.metadata)} for item in citations],
            "timing": timing,
        }

    def calculate(self, expression: str, documents: list[dict]) -> str:
        """Expose evidence-bound arithmetic when calculator support is enabled."""
        if self.calculator is None:
            raise RuntimeError("FinanceBench calculator is disabled in baseline configuration.")
        chunks = tuple(BaselineChunk(str(item["doc_id"]), str(item.get("document_id", item["doc_id"])), str(item["text"]), dict(item.get("metadata", {}))) for item in documents)
        return str(self.calculator.calculate(expression, chunks).value)
