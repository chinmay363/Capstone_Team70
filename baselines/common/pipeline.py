"""Dataset-neutral non-private request orchestration."""

from __future__ import annotations

import time
from typing import Any, Protocol


class Retriever(Protocol):
    def retrieve(self, query: str, k: int | None = None, **options: Any) -> list[dict[str, Any]]: ...


class Generator(Protocol):
    def answer(self, question: str, context_docs: list[dict[str, Any]]) -> str: ...


class BaselineRAGPipeline:
    """Shared plaintext query -> retrieve -> generate orchestration.

    Dataset adapters own parsing and metadata; retrievers/generators own their
    configured models. This class intentionally has no policy, privacy, or
    cryptographic dependency.
    """

    def __init__(self, retriever: Retriever, generator: Generator) -> None:
        self.retriever = retriever
        self.generator = generator

    def execute(self, question: str, *, k: int | None = None, **retrieval_options: Any) -> tuple[list[dict[str, Any]], str, dict[str, float]]:
        started = time.perf_counter()
        documents = self.retriever.retrieve(question, k=k, **retrieval_options)
        retrieved = time.perf_counter()
        answer = self.generator.answer(question, documents)
        generated = time.perf_counter()
        return documents, answer, {
            "retrieval_s": round(retrieved - started, 4),
            "generation_s": round(generated - retrieved, 4),
            "total_s": round(generated - started, 4),
        }

    def run(self, question: str, *, k: int | None = None, **retrieval_options: Any) -> dict[str, Any]:
        documents, answer, timing = self.execute(question, k=k, **retrieval_options)
        return {"question": question, "answer": answer, "retrieved_doc_ids": [str(document["doc_id"]) for document in documents], "timing": timing}
