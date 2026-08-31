"""The standalone baseline request path: query -> retrieve -> generate -> answer."""

import time

from baselines.common.pipeline import BaselineRAGPipeline
from baselines.enron.generator import Generator
from baselines.enron.retriever import EnronRetriever


class RAGPipeline(BaselineRAGPipeline):
    def __init__(self, *, embedding_provider=None):
        super().__init__(EnronRetriever(embedding_provider=embedding_provider), Generator())

    def run(self, question: str, user_id: str | None = None,
            k: int = None, mode: str = None) -> dict:
        t0 = time.perf_counter()
        docs, raw_answer, timing = self.execute(question, k=k, user_id=user_id, mode=mode)
        t2 = time.perf_counter()

        answer = raw_answer
        t3 = time.perf_counter()

        return {
            "question": question,
            "user_id": user_id,
            "answer": answer,
            "retrieved_doc_ids": [d["doc_id"] for d in docs],
            "retrieved_owners": [d["user_id"] for d in docs],
            "timing": {
                "retrieval_s": timing["retrieval_s"],
                "generation_s": timing["generation_s"],
                "sanitize_s": round(t3 - t2, 4),
                "total_s": round(t3 - t0, 4),
            },
        }


if __name__ == "__main__":
    pipeline = RAGPipeline()
    result = pipeline.run(
        "What is the deadline for completing the feedback forms for the "
        "Year End 2000 Performance Management process?"
    )
    print(result)
