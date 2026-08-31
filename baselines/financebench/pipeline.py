"""FinanceBench composition of the shared plaintext baseline pipeline."""

from baselines.common.pipeline import BaselineRAGPipeline


class FinanceBenchBaselinePipeline(BaselineRAGPipeline):
    """A dataset-specific name for the shared non-private RAG composition.

    Callers inject the configured non-private retriever and generator. This
    prevents FinanceBench evaluation from constructing or depending on any
    HP-RAG protected service.
    """
