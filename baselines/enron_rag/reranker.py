"""
Optional cross-encoder reranking stage, inserted in retriever.py between
RRF fusion and the final top_k truncation.

Why this exists: config.py's own tuning notes found the same failure mode
twice already -- widening FETCH_K_PER_BACKEND (20->40) hurt recall
(0.83->0.80), and weighting BM25 higher hurt end-to-end accuracy
(0.67->0.58) despite barely moving recall. Both times the mechanism was
the same: more candidates means more noise -- other emails sharing the
same named entities as the gold email -- and that noise measurably
confuses the generator even when the correct email is still in the
context. A cross-encoder scores (query, doc) jointly in a single forward
pass, unlike the bi-encoder (dense) and BM25 scores used for the initial
ranking, which score query and document independently. Joint scoring is
specifically better at telling "mentions the same entities" apart from
"actually answers this question."

This is deliberately gated behind config.USE_RERANKER (default False) so
it doesn't silently change what your existing "baseline" run tag means --
turn it on and tag a new run (e.g. "hybrid_rerank") to A/B it with
compare_runs.py.
"""

from sentence_transformers import CrossEncoder

from baselines.enron_rag import config

_model = None  # lazy singleton -- loading a CrossEncoder isn't free, and
                # retriever.py may construct many EnronRetriever instances
                # across a single evaluate.py run


def _get_model() -> CrossEncoder:
    global _model
    if _model is None:
        _model = CrossEncoder(config.RERANK_MODEL)
    return _model


def rerank(query: str, candidates: list[dict], top_k: int) -> list[dict]:
    """Re-scores `candidates` against `query` with a cross-encoder and
    returns the best `top_k`, re-sorted by cross-encoder score (descending).

    Pass in the WIDER candidate pool (config.RERANK_CANDIDATE_POOL), not
    just the final top_k -- otherwise this only re-orders the same
    candidates the fused ranking would have returned anyway, instead of
    giving the reranker anything new to select from.

    Each candidate dict must have a 'text' field (same shape as the items
    in retriever.py's self.metadata).
    """
    if not candidates:
        return candidates

    model = _get_model()
    pairs = [(query, c["text"]) for c in candidates]
    scores = model.predict(pairs)

    ranked = [
        c for _, c in sorted(zip(scores, candidates), key=lambda pair: -pair[0])
    ]
    return ranked[:top_k]
