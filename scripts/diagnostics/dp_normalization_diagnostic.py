"""TEST-ONLY diagnostic for the E2+ DP-retrieval recall collapse.

Purpose
-------
Investigates whether the Enron E2 recall collapse (and its non-monotonic
behaviour across the epsilon sweep) is explained by:

  (a) the epsilon/L1-clip-vs-noise-scale tradeoff alone (already documented
      in experiments/hp_rag/workload.py next to HP_RAG_EMBEDDING_DP_EPSILON), or
  (b) a structural gap: FaissProtectedVectorIndex (hp_rag/retrieval/vector_index
      /faiss_index.py) ranks with a raw, UNNORMALIZED faiss.IndexFlatIP inner
      product, while the E0/E1 baseline path in workload.py explicitly
      L2-normalizes both corpus and query vectors before search (true cosine
      similarity). E2+ never normalizes DP-noised document vectors or the
      query vector at all.

This script does NOT modify any production hp_rag code path. It is read-only
measurement: it loads the exact 30-question Enron manifest already used by
results/stagewise/enron/E0.json, runs the same ingestion + real Ollama
embedding + real OpenDP protection classes the E2-E5 stagewise run uses, and
compares THREE parallel, in-memory retrieval branches built from those same
vectors:

  CURRENT     - exactly the real E2 code path: OpenDPEmbeddingPrivacyProvider
                noise, then FaissProtectedVectorIndex (unnormalized IndexFlatIP).
  NORMALIZED  - the SAME noised vectors (no second noise draw) indexed and
                queried with L2 normalization applied, isolating the
                normalization gap from the noise itself.
  IDENTITY_DP - a TEST-ONLY zero-noise provider (_IdentityNoiseDPProvider
                below) that performs the real L1 clip but adds NO Laplace
                noise, run through the real (unnormalized) FaissProtectedVectorIndex.
                This isolates "clip + unnormalized search" from "noise".
                The vectors this branch produces carry NO differential-privacy
                guarantee and MUST NEVER be used outside this diagnostic.

Also reported per epsilon: L1/L2 norms before and after clipping and noising,
cosine similarity between each original and protected embedding
(mean/median/p5/p95), and top-k overlap between CURRENT and the E1 baseline
ranking.

What this script does NOT do
-----------------------------
  * No MinIO / OpenABE / KMA / PEP - retrieval-only, no encrypted storage.
  * No Ollama generation - retrieval-only, matches the "no full N=30
    generation pipeline" diagnostic constraint.
  * No writes under results/stagewise/ - all output goes to
    results/diagnostics/dp_normalization/ instead.
  * No commits / pushes.

Usage (run inside the project's real venv, from the repository root)
----------------------------------------------------------------------
    python scripts/diagnostics/dp_normalization_diagnostic.py
    python scripts/diagnostics/dp_normalization_diagnostic.py --epsilon 1 5 20 50 100 250 --top-k 5

Requires the same environment variables as the real stagewise run:
    HP_RAG_OLLAMA_BASE_URL, HP_RAG_EMBEDDING_MODEL
"""
from __future__ import annotations

import argparse
import json
import os
import secrets
import statistics
import sys
from dataclasses import replace as dataclass_replace
from pathlib import Path
from typing import Sequence

# Allow running this script directly (`python scripts/diagnostics/...py`) from
# any working directory. Python puts the *script's own folder* on sys.path,
# not the caller's cwd, so `experiments`/`hp_rag` (which live at the repo
# root) are otherwise unimportable regardless of where you `cd` first.
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import faiss
import numpy as np

from experiments.hp_rag.workload import _ingestion, load_enron_workload_for_question_ids, unique_workload_documents
from hp_rag.domain.models import Embedding, PrivacyBudget, PrivacyLevel, PrivacyOperation
from hp_rag.embeddings import EmbeddingService, OllamaEmbeddingProvider
from hp_rag.exceptions import ExternalServiceError
from hp_rag.privacy import (
    AdaptiveEmbeddingPrivacyConfiguration,
    EmbeddingPrivacyConfiguration,
    EmbeddingPrivacyService,
    OpenDPEmbeddingPrivacyProvider,
    PrivacyBudgetManager,
    ProtectedEmbeddingAttestor,
)
from hp_rag.vector_index import FaissProtectedVectorIndex


DEFAULT_EPSILONS = (1.0, 5.0, 20.0, 50.0, 100.0, 250.0)
DEFAULT_MANIFEST_SOURCE = Path("results/stagewise/enron/E0.json")
DEFAULT_DATA_DIR = Path("baselines/enron/data")
DEFAULT_OUTPUT_DIR = Path("results/diagnostics/dp_normalization")


class _IdentityNoiseDPProvider(OpenDPEmbeddingPrivacyProvider):
    """TEST-ONLY. Zero-noise variant of OpenDPEmbeddingPrivacyProvider.

    Performs the exact same L1 clip the real provider performs, but skips the
    Laplace draw entirely. The configured epsilon is still attached to the
    returned PrivacyOperation so it satisfies EmbeddingPrivacyService's
    bookkeeping/attestation checks -- that epsilon label is for plumbing
    compatibility only and is NOT an accurate privacy accounting; the
    resulting vector provides NO differential-privacy guarantee.

    Never import or use this class outside this diagnostic script.
    """

    def protect_embedding(self, embedding: Embedding, budget: PrivacyBudget, parameters: object | None = None):
        configuration = parameters if isinstance(parameters, EmbeddingPrivacyConfiguration) else None
        epsilon = configuration.epsilon if configuration else budget.epsilon_remaining
        clipping_bound = configuration.clipping_bound if configuration else self._clipping_bound
        sensitivity = configuration.sensitivity if configuration else self._sensitivity
        values = self._clip_l1(embedding.values, clipping_bound)  # identical clip step to production
        operation = PrivacyOperation(
            operation_id=f"dp:embedding:{embedding.metadata.vector_id}",
            operation_type="opendp_vector_laplace",  # required by ProtectedEmbeddingAttestor.verify()
            epsilon=epsilon,
            delta=0.0,
        )
        metadata = dataclass_replace(
            embedding.metadata,
            configuration={
                **embedding.metadata.configuration,
                "dp_mechanism": "IDENTITY_NOISE_TEST_ONLY_NOT_PRIVATE",
                "l1_clipping_bound": str(clipping_bound),
                "l1_sensitivity": str(sensitivity),
                "delta": "0.0",
            },
            privacy_operation_id=operation.operation_id,
        )
        return Embedding(metadata, values), operation


def _l1_norm(values: Sequence[float]) -> float:
    return float(sum(abs(v) for v in values))


def _l2_norm(values: Sequence[float]) -> float:
    return float(np.linalg.norm(np.asarray(values, dtype="float64")))


def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    va, vb = np.asarray(a, dtype="float64"), np.asarray(b, dtype="float64")
    na, nb = np.linalg.norm(va), np.linalg.norm(vb)
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(np.dot(va, vb) / (na * nb))


def _percentile(values: Sequence[float], pct: float) -> float:
    if not values:
        return float("nan")
    return float(np.percentile(np.asarray(values, dtype="float64"), pct))


def _summary(values: Sequence[float]) -> dict[str, float]:
    if not values:
        return {"mean": float("nan"), "median": float("nan"), "p5": float("nan"), "p95": float("nan"), "min": float("nan"), "max": float("nan")}
    return {
        "mean": float(statistics.fmean(values)),
        "median": float(statistics.median(values)),
        "p5": _percentile(values, 5),
        "p95": _percentile(values, 95),
        "min": float(min(values)),
        "max": float(max(values)),
    }


def _full_ranking(index: faiss.Index, row_chunk_ids: Sequence[str], query_vector: np.ndarray) -> list[str]:
    """Return every indexed chunk_id ordered by descending score for one query."""
    scores, rows = index.search(query_vector.reshape(1, -1), len(row_chunk_ids))
    return [row_chunk_ids[row] for row in rows[0] if row >= 0]


def _rank_of(gold_chunk_id: str, ranking: Sequence[str]) -> int | None:
    try:
        return ranking.index(gold_chunk_id) + 1
    except ValueError:
        return None


def _recall_mrr(gold_chunk_id: str, ranking: Sequence[str], top_k: int) -> tuple[float, float]:
    rank = _rank_of(gold_chunk_id, ranking[:top_k])
    if rank is None:
        return 0.0, 0.0
    return 1.0, 1.0 / rank


def _topk_overlap(ranking_a: Sequence[str], ranking_b: Sequence[str], top_k: int) -> float:
    set_a, set_b = set(ranking_a[:top_k]), set(ranking_b[:top_k])
    if not set_a and not set_b:
        return 1.0
    return len(set_a & set_b) / top_k


def _build_unnormalized_index(dimension: int, chunk_ids: Sequence[str], vectors: Sequence[Sequence[float]]) -> faiss.Index:
    index = faiss.IndexFlatIP(dimension)
    index.add(np.asarray(vectors, dtype="float32"))
    return index


def _build_normalized_index(dimension: int, chunk_ids: Sequence[str], vectors: Sequence[Sequence[float]]) -> faiss.Index:
    matrix = np.asarray(vectors, dtype="float32").copy()
    faiss.normalize_L2(matrix)
    index = faiss.IndexFlatIP(dimension)
    index.add(matrix)
    return index


def run_diagnostic(
    *,
    epsilons: Sequence[float],
    top_k: int,
    ollama_base_url: str,
    embedding_model: str,
    data_dir: Path,
    manifest_source: Path,
    dataset: str = "enron",
) -> dict[str, object]:
    question_ids = json.loads(manifest_source.read_text(encoding="utf-8"))["manifest"]["question_ids"]
    print(f"Loaded {len(question_ids)} question IDs from {manifest_source}")

    workload = load_enron_workload_for_question_ids(data_dir, question_ids)
    prepared = [_ingestion().prepare_document(document) for document in unique_workload_documents(workload)]
    chunks = tuple(chunk for item in prepared for chunk in item.chunks)
    print(f"Prepared {len(chunks)} chunks from {len(prepared)} documents")

    embedding_service = EmbeddingService(OllamaEmbeddingProvider(ollama_base_url, embedding_model))
    embedded = embedding_service.embed_chunks(chunks)
    dimension = embedded.embeddings[0].metadata.dimension
    original_by_chunk = {chunk.chunk_id: embedding.values for chunk, embedding in zip(embedded.chunks, embedded.embeddings, strict=True)}

    l1_norms = [_l1_norm(v) for v in original_by_chunk.values()]
    l2_norms = [_l2_norm(v) for v in original_by_chunk.values()]
    print(f"Original embedding norms -- mean L1: {statistics.fmean(l1_norms):.3f}, mean L2: {statistics.fmean(l2_norms):.5f}")

    # E1 baseline: true cosine-similarity ranking over the raw (unprotected)
    # embeddings, exactly mirroring workload.py's E0/E1 `else:` branch.
    baseline_vectors = np.asarray([embedded_v for embedded_v in original_by_chunk.values()], dtype="float32")
    baseline_ids = list(original_by_chunk.keys())
    faiss.normalize_L2(baseline_vectors)
    baseline_index = faiss.IndexFlatIP(dimension)
    baseline_index.add(baseline_vectors)

    query_vectors: dict[str, np.ndarray] = {}
    gold_by_item: dict[str, str] = {}
    baseline_rankings: dict[str, list[str]] = {}
    for position, item in enumerate(workload):
        vector = embedding_service.embed_query(dataset, f"diagnostic-{position}", item.question)
        query_vectors[item.document.document_id] = np.asarray(vector, dtype="float32")
        gold_by_item[item.document.document_id] = next(chunk.chunk_id for chunk in chunks if chunk.document_id == item.document.document_id)
        query = np.asarray([vector], dtype="float32")
        faiss.normalize_L2(query)
        baseline_rankings[item.document.document_id] = _full_ranking(baseline_index, baseline_ids, query[0])

    baseline_recall = statistics.fmean(_recall_mrr(gold_by_item[doc_id], ranking, top_k)[0] for doc_id, ranking in baseline_rankings.items())
    print(f"E1 baseline (sanity check, should be high): recall@{top_k} = {baseline_recall:.3f}")

    # IDENTITY_DP branch is epsilon-independent (clipping_bound is fixed at 1.0
    # regardless of epsilon in production config), so it is computed once.
    identity_configuration = EmbeddingPrivacyConfiguration(1.0, 0.0, 1.0, 1.0)
    identity_budget = PrivacyBudgetManager((PrivacyBudget(f"embedding:{dataset}", "embedding", len(chunks) * identity_configuration.epsilon, delta_limit=0.0),))
    identity_attestor = ProtectedEmbeddingAttestor(secrets.token_bytes(32))
    identity_privacy = EmbeddingPrivacyService(
        _IdentityNoiseDPProvider(1.0, 1.0), identity_budget,
        AdaptiveEmbeddingPrivacyConfiguration({level: identity_configuration for level in PrivacyLevel}), identity_attestor,
    )
    identity_index = FaissProtectedVectorIndex(dimension, identity_privacy._attestor)
    identity_cosines: list[float] = []
    for chunk, embedding in zip(embedded.chunks, embedded.embeddings, strict=True):
        protected = identity_privacy.protect(embedding, chunk.classification.privacy_level)
        identity_index.insert(chunk, protected)
        identity_cosines.append(_cosine(original_by_chunk[chunk.chunk_id], protected.values))
    identity_rankings = {
        doc_id: [candidate.chunk_id for candidate in identity_index.search(tuple(float(v) for v in query_vectors[doc_id]), len(chunks))]
        for doc_id in query_vectors
    }
    identity_recall = statistics.fmean(_recall_mrr(gold_by_item[doc_id], ranking, top_k)[0] for doc_id, ranking in identity_rankings.items())
    identity_overlap = statistics.fmean(_topk_overlap(identity_rankings[doc_id], baseline_rankings[doc_id], top_k) for doc_id in query_vectors)
    print(f"IDENTITY_DP (zero noise, clip + unnormalized search only): recall@{top_k} = {identity_recall:.3f}, top-{top_k} overlap vs E1 = {identity_overlap:.3f}, mean cosine(original, protected) = {statistics.fmean(identity_cosines):.6f}")

    results: dict[str, object] = {
        "dataset": dataset,
        "top_k": top_k,
        "sample_size": len(workload),
        "chunk_count": len(chunks),
        "embedding_dimension": dimension,
        "original_embedding_norms": {"l1": _summary(l1_norms), "l2": _summary(l2_norms)},
        "e1_baseline_recall_at_k": baseline_recall,
        "identity_dp_zero_noise": {
            "note": "TEST-ONLY zero-noise ablation via _IdentityNoiseDPProvider; NOT a privacy guarantee.",
            "recall_at_k": identity_recall,
            "top_k_overlap_vs_e1": identity_overlap,
            "cosine_original_vs_protected": _summary(identity_cosines),
        },
        "epsilon_sweep": [],
    }

    for epsilon in epsilons:
        configuration = EmbeddingPrivacyConfiguration(float(epsilon), 0.0, 1.0, 1.0)
        budget = PrivacyBudgetManager((PrivacyBudget(f"embedding:{dataset}", "embedding", len(chunks) * configuration.epsilon, delta_limit=0.0),))
        attestor = ProtectedEmbeddingAttestor(secrets.token_bytes(32))
        privacy = EmbeddingPrivacyService(
            OpenDPEmbeddingPrivacyProvider(1.0, 1.0), budget,
            AdaptiveEmbeddingPrivacyConfiguration({level: configuration for level in PrivacyLevel}), attestor,
        )

        current_index = FaissProtectedVectorIndex(dimension, privacy._attestor)
        protected_values: dict[str, tuple[float, ...]] = {}
        cosines: list[float] = []
        protected_l1: list[float] = []
        protected_l2: list[float] = []
        for chunk, embedding in zip(embedded.chunks, embedded.embeddings, strict=True):
            protected = privacy.protect(embedding, chunk.classification.privacy_level)
            current_index.insert(chunk, protected)
            protected_values[chunk.chunk_id] = protected.values
            cosines.append(_cosine(original_by_chunk[chunk.chunk_id], protected.values))
            protected_l1.append(_l1_norm(protected.values))
            protected_l2.append(_l2_norm(protected.values))

        normalized_index = _build_normalized_index(dimension, list(protected_values), list(protected_values.values()))
        normalized_ids = list(protected_values.keys())

        current_rankings, normalized_rankings = {}, {}
        for doc_id, vector in query_vectors.items():
            current_rankings[doc_id] = [candidate.chunk_id for candidate in current_index.search(tuple(float(v) for v in vector), len(chunks))]
            normalized_query = vector.reshape(1, -1).copy()
            faiss.normalize_L2(normalized_query)
            normalized_rankings[doc_id] = _full_ranking(normalized_index, normalized_ids, normalized_query[0])

        def _aggregate(rankings: dict[str, list[str]]) -> dict[str, float]:
            recalls, mrrs, overlaps = [], [], []
            for doc_id, ranking in rankings.items():
                recall, mrr = _recall_mrr(gold_by_item[doc_id], ranking, top_k)
                recalls.append(recall); mrrs.append(mrr)
                overlaps.append(_topk_overlap(ranking, baseline_rankings[doc_id], top_k))
            return {"recall_at_k": statistics.fmean(recalls), "mrr": statistics.fmean(mrrs), "top_k_overlap_vs_e1": statistics.fmean(overlaps)}

        current_metrics = _aggregate(current_rankings)
        normalized_metrics = _aggregate(normalized_rankings)
        print(
            f"eps={epsilon:<7g} CURRENT(unnormalized, real code path): recall@{top_k}={current_metrics['recall_at_k']:.3f} mrr={current_metrics['mrr']:.3f} | "
            f"NORMALIZED(same vectors, L2-normalized): recall@{top_k}={normalized_metrics['recall_at_k']:.3f} mrr={normalized_metrics['mrr']:.3f} | "
            f"mean cosine(orig,protected)={statistics.fmean(cosines):.6f}"
        )

        results["epsilon_sweep"].append({
            "epsilon": epsilon,
            "protected_vector_norms": {"l1": _summary(protected_l1), "l2": _summary(protected_l2)},
            "cosine_original_vs_protected": _summary(cosines),
            "current_unnormalized_real_code_path": current_metrics,
            "normalized_same_vectors": normalized_metrics,
            "normalization_recall_delta": normalized_metrics["recall_at_k"] - current_metrics["recall_at_k"],
        })

    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--epsilon", type=float, nargs="+", default=list(DEFAULT_EPSILONS))
    parser.add_argument("--top-k", type=int, default=5, help="Matches the real top_k=5 used by evaluation.stagewise.runner for E2-E5.")
    parser.add_argument("--ollama-base-url", default=os.environ.get("HP_RAG_OLLAMA_BASE_URL"))
    parser.add_argument("--embedding-model", default=os.environ.get("HP_RAG_EMBEDDING_MODEL"))
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--manifest-source", type=Path, default=DEFAULT_MANIFEST_SOURCE, help="Existing stage artifact whose manifest.question_ids to reuse (default: results/stagewise/enron/E0.json).")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()

    if not args.ollama_base_url or not args.embedding_model:
        raise SystemExit("HP_RAG_OLLAMA_BASE_URL and HP_RAG_EMBEDDING_MODEL must be set (env vars or --ollama-base-url/--embedding-model).")

    results = run_diagnostic(
        epsilons=args.epsilon, top_k=args.top_k, ollama_base_url=args.ollama_base_url, embedding_model=args.embedding_model,
        data_dir=args.data_dir, manifest_source=args.manifest_source,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.output_dir / "dp_normalization_diagnostic.json"
    out_path.write_text(json.dumps(results, indent=2, sort_keys=True), encoding="utf-8")
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()
