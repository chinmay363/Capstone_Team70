"""Optional plaintext cross-encoder reranking for baseline candidates."""

from __future__ import annotations

from typing import Callable, Sequence


class PlaintextCrossEncoderReranker:
    """Lazy local cross-encoder adapter with an injectable scorer for tests."""

    def __init__(self, model_name: str, scorer: Callable[[str, Sequence[dict]], Sequence[float]] | None = None) -> None:
        self.model_name = model_name
        self._scorer = scorer
        self._model = None

    def rerank(self, query: str, candidates: list[dict], top_k: int) -> list[dict]:
        if not candidates:
            return []
        scores = tuple(self._scores(query, candidates))
        if len(scores) != len(candidates):
            raise ValueError("Plaintext reranker returned an invalid score count.")
        return [candidate for _, candidate in sorted(zip(scores, candidates), key=lambda item: -item[0])][:top_k]

    def _scores(self, query: str, candidates: Sequence[dict]) -> Sequence[float]:
        if self._scorer is not None:
            return self._scorer(query, candidates)
        if self._model is None:
            from sentence_transformers import CrossEncoder
            self._model = CrossEncoder(self.model_name, local_files_only=True)
        return self._model.predict([(query, str(item["text"])) for item in candidates], show_progress_bar=False)
