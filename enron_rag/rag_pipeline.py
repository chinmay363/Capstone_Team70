"""
The full request path: query -> retrieve -> generate -> sanitize -> answer.

This is the ONE function that later needs to accept a real PrivacyLayer
instead of NoOpPrivacyLayer. Everything else (retriever internals, generator
internals) stays the same -- that's the point of the hook design.
"""

import time

from generator import Generator
from privacy_hooks import NoOpPrivacyLayer
from retriever import EnronRetriever


class RAGPipeline:
    def __init__(self, privacy_layer=None):
        self.privacy_layer = privacy_layer or NoOpPrivacyLayer()
        self.retriever = EnronRetriever(privacy_layer=self.privacy_layer)
        self.generator = Generator()

    def run(self, question: str, user_id: str | None = None,
            k: int = None, mode: str = None) -> dict:
        t0 = time.perf_counter()
        docs = self.retriever.retrieve(question, k=k, user_id=user_id, mode=mode)
        t1 = time.perf_counter()

        raw_answer = self.generator.answer(question, docs)
        t2 = time.perf_counter()

        answer = self.privacy_layer.sanitize_output(raw_answer, docs)
        t3 = time.perf_counter()

        return {
            "question": question,
            "user_id": user_id,
            "answer": answer,
            "retrieved_doc_ids": [d["doc_id"] for d in docs],
            "retrieved_owners": [d["user_id"] for d in docs],
            "timing": {
                "retrieval_s": round(t1 - t0, 4),
                "generation_s": round(t2 - t1, 4),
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
