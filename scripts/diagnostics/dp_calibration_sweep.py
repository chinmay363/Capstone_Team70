"""DP calibration sweep for the two-track retrieval pipeline (diagnostic only).

Question it answers
-------------------
With the side-by-side design, FAISS (DP-noised vectors) and BM25 only pick
*candidates*; the encrypted index re-ranks them by exact similarity. So the
privacy/accuracy trade-off is governed by three knobs:

  * epsilon            - Laplace noise on stored and query vectors (FAISS track)
  * sensitivity mode   - "configured" (sensitivity = clip, the current default)
                         vs "replace_one" (sensitivity = 2 x clip, the correct
                         bound when any vector may be replaced by any other)
  * dense_k            - how many FAISS candidates reach the exact re-rank

For every combination it reports recall@k / MRR of the *end-to-end* candidate
pipeline: FAISS(DP) top-dense_k  U  BM25 top-lexical_k  ->  exact cosine
re-rank  ->  top_k. The exact re-rank is computed in plaintext here as a
stand-in for CKKS, which matches it to ~1e-3 (see tests/security/test_he.py).

It also reports reference rows: exact full scan (upper bound), BM25 + re-rank
only (FAISS contributes nothing), and FAISS(DP) alone without re-rank.

Nothing here touches MinIO/ABE/KMA or the production stores; it writes only
under results/diagnostics/dp_calibration/.

Usage (repo root, inside the project venv, Ollama running):
    python scripts/diagnostics/dp_calibration_sweep.py
    python scripts/diagnostics/dp_calibration_sweep.py --epsilon 1 5 10 50 --dense-k 10 25 50 --distractors 500
Requires HP_RAG_OLLAMA_BASE_URL and HP_RAG_EMBEDDING_MODEL.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import statistics
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np

from hp_rag.domain.models import DocumentChunk
from hp_rag.privacy.query import OpenDPQueryVectorPrivacy
from hp_rag.retrieval.lexical import BM25LexicalIndex

DEFAULT_EPSILONS = (1.0, 5.0, 10.0, 20.0, 50.0)
DEFAULT_DENSE_K = (10, 25, 50)
DEFAULT_OUTPUT_DIR = Path("results/diagnostics/dp_calibration")
SENSITIVITY_MODES = {"configured": 1.0, "replace_one": 2.0}  # multiplier on the L1 clip


@dataclass(frozen=True)
class Corpus:
    chunk_ids: tuple[str, ...]
    chunks: tuple[DocumentChunk, ...]
    vectors: np.ndarray                     # exact embeddings, one row per chunk
    queries: tuple[str, ...]
    query_vectors: np.ndarray               # exact query embeddings
    gold_chunk_ids: tuple[frozenset[str], ...]  # any chunk of the gold document counts


def _unit(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return matrix / norms


def _metrics(rankings: Sequence[Sequence[str]], gold: Sequence[frozenset[str]], top_k: int) -> dict[str, float]:
    recalls, mrrs = [], []
    for ranking, expected in zip(rankings, gold, strict=True):
        rank = next((position for position, chunk_id in enumerate(ranking[:top_k], start=1) if chunk_id in expected), None)
        recalls.append(0.0 if rank is None else 1.0)
        mrrs.append(0.0 if rank is None else 1.0 / rank)
    return {"recall_at_k": statistics.fmean(recalls), "mrr": statistics.fmean(mrrs)}


def _privatize(mechanism: OpenDPQueryVectorPrivacy, matrix: np.ndarray, label: str) -> np.ndarray:
    return np.asarray([mechanism.release(f"{label}:{row}", tuple(float(v) for v in values))[0] for row, values in enumerate(matrix)], dtype="float64")


def run_sweep(corpus: Corpus, *, epsilons: Sequence[float], dense_ks: Sequence[int], lexical_k: int, top_k: int, clip: float = 1.0, repeats: int = 1) -> dict[str, object]:
    ids = corpus.chunk_ids
    exact_docs, exact_queries = _unit(corpus.vectors), _unit(corpus.query_vectors)
    exact_scores = exact_queries @ exact_docs.T

    def exact_rerank(row: int, candidates: set[str]) -> list[str]:
        positions = [ids.index(chunk_id) for chunk_id in candidates]
        return [ids[p] for p in sorted(positions, key=lambda p: -exact_scores[row, p])]

    full_scan = [[ids[p] for p in np.argsort(-exact_scores[row])] for row in range(len(corpus.queries))]
    lexical = BM25LexicalIndex()
    for chunk in corpus.chunks:
        lexical.insert(chunk)
    lexical_hits = [[item.chunk_id for item in lexical.search(query, lexical_k)] for query in corpus.queries]
    bm25_rerank = [exact_rerank(row, set(hits)) for row, hits in enumerate(lexical_hits)]

    results: dict[str, object] = {
        "chunk_count": len(ids), "query_count": len(corpus.queries), "top_k": top_k, "lexical_k": lexical_k,
        "l1_clip": clip, "repeats": repeats,
        "reference": {
            "exact_full_scan_upper_bound": _metrics(full_scan, corpus.gold_chunk_ids, top_k),
            "bm25_plus_exact_rerank": _metrics(bm25_rerank, corpus.gold_chunk_ids, top_k),
            "random_recall_at_k": min(1.0, top_k / max(1, len(ids))),
        },
        "sweep": [],
    }
    for mode, multiplier in SENSITIVITY_MODES.items():
        for epsilon in epsilons:
            mechanism = OpenDPQueryVectorPrivacy(float(epsilon), clip, clip * multiplier)
            dense_only: dict[int, list[dict[str, float]]] = {k: [] for k in dense_ks}
            pipeline: dict[int, list[dict[str, float]]] = {k: [] for k in dense_ks}
            dense_no_lexical: dict[int, list[dict[str, float]]] = {k: [] for k in dense_ks}
            for _ in range(repeats):
                noised_docs = _unit(_privatize(mechanism, corpus.vectors, "doc"))
                noised_queries = _unit(_privatize(mechanism, corpus.query_vectors, "query"))
                faiss_rankings = [[ids[p] for p in np.argsort(-(noised_queries[row] @ noised_docs.T))] for row in range(len(corpus.queries))]
                for k in dense_ks:
                    dense_only[k].append(_metrics(faiss_rankings, corpus.gold_chunk_ids, top_k))
                    dense_no_lexical[k].append(_metrics([exact_rerank(row, set(r[:k])) for row, r in enumerate(faiss_rankings)], corpus.gold_chunk_ids, top_k))
                    pipeline[k].append(_metrics([exact_rerank(row, set(r[:k]) | set(lexical_hits[row])) for row, r in enumerate(faiss_rankings)], corpus.gold_chunk_ids, top_k))
            for k in dense_ks:
                def mean(values: list[dict[str, float]]) -> dict[str, float]:
                    return {key: statistics.fmean(item[key] for item in values) for key in values[0]}
                row = {
                    "sensitivity_mode": mode, "sensitivity": clip * multiplier, "epsilon": float(epsilon), "dense_k": k,
                    "faiss_dp_only": mean(dense_only[k]),
                    "faiss_dp_plus_exact_rerank": mean(dense_no_lexical[k]),
                    "pipeline_faiss_dp_bm25_exact_rerank": mean(pipeline[k]),
                }
                results["sweep"].append(row)
    return results


def markdown(results: dict[str, object]) -> str:
    ref = results["reference"]
    lines = [
        "# DP calibration sweep",
        "",
        f"Chunks: {results['chunk_count']}, queries: {results['query_count']}, top_k: {results['top_k']}, "
        f"BM25 k: {results['lexical_k']}, L1 clip: {results['l1_clip']}, repeats: {results['repeats']}",
        "",
        f"- Exact full scan (upper bound): recall@k {ref['exact_full_scan_upper_bound']['recall_at_k']:.3f}",
        f"- BM25 + exact re-rank (no FAISS): recall@k {ref['bm25_plus_exact_rerank']['recall_at_k']:.3f}",
        f"- Random: recall@k {ref['random_recall_at_k']:.3f}",
        "",
        "| sensitivity | epsilon | dense_k | FAISS(DP) only | FAISS(DP)+re-rank | full pipeline (FAISS+BM25+re-rank) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in results["sweep"]:
        lines.append(
            f"| {row['sensitivity_mode']} ({row['sensitivity']:g}) | {row['epsilon']:g} | {row['dense_k']} | "
            f"{row['faiss_dp_only']['recall_at_k']:.3f} | {row['faiss_dp_plus_exact_rerank']['recall_at_k']:.3f} | "
            f"{row['pipeline_faiss_dp_bm25_exact_rerank']['recall_at_k']:.3f} |"
        )
    return "\n".join(lines) + "\n"


def load_enron_corpus(data_dir: Path, manifest_source: Path, distractors: int, seed: int, embed_texts: Callable[[Sequence[str]], np.ndarray], max_words: int = 160) -> Corpus:
    from experiments.hp_rag.workload import _ingestion, load_enron_workload_for_question_ids, unique_workload_documents
    from hp_rag.domain.models import Document

    question_ids = json.loads(manifest_source.read_text(encoding="utf-8"))["manifest"]["question_ids"]
    workload = load_enron_workload_for_question_ids(data_dir, question_ids, max_words)
    documents = list(unique_workload_documents(workload))
    gold_sources = {item.document.source_reference for item in workload}
    pool = [item for item in json.loads((data_dir / "dev_documents.json").read_text(encoding="utf-8"))]
    random.Random(seed).shuffle(pool)
    for item in pool:
        if len(documents) - len(set(gold_sources)) >= distractors:
            break
        opaque = hashlib.sha256(str(item["doc_id"]).encode("utf-8")).hexdigest()[:24]
        if f"enron:{opaque}" in gold_sources:
            continue
        words = str(item.get("text", "")).split()[:max_words]
        if words:
            documents.append(Document("enron", f"distractor-{opaque}", f"enron:{opaque}", " ".join(words)))
    ingestion = _ingestion()
    chunks = tuple(chunk for document in documents for chunk in ingestion.prepare_document(document).chunks)
    vectors = embed_texts([chunk.content for chunk in chunks])
    queries = tuple(item.question for item in workload)
    gold = tuple(frozenset(chunk.chunk_id for chunk in chunks if chunk.document_id == item.document.document_id) for item in workload)
    return Corpus(tuple(chunk.chunk_id for chunk in chunks), chunks, vectors, queries, embed_texts(queries), gold)


def _ollama_embedder(base_url: str, model: str) -> Callable[[Sequence[str]], np.ndarray]:
    from hp_rag.embeddings import OllamaEmbeddingProvider

    provider = OllamaEmbeddingProvider(base_url, model, timeout_seconds=120.0)

    def embed(texts: Sequence[str]) -> np.ndarray:
        rows = []
        for start in range(0, len(texts), 32):
            batch = [DocumentChunk("enron", "calibration", f"calibration:{start + i}", 0, text) for i, text in enumerate(texts[start:start + 32])]
            rows.extend(embedding.values for embedding in provider.embed(batch))
        return np.asarray(rows, dtype="float64")

    return embed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--epsilon", type=float, nargs="+", default=list(DEFAULT_EPSILONS))
    parser.add_argument("--dense-k", type=int, nargs="+", default=list(DEFAULT_DENSE_K))
    parser.add_argument("--lexical-k", type=int, default=10)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--distractors", type=int, default=300, help="Extra non-gold Enron documents so the corpus is not trivially small.")
    parser.add_argument("--repeats", type=int, default=3, help="Noise draws averaged per setting.")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--data-dir", type=Path, default=Path("baselines/enron/data"))
    parser.add_argument("--manifest-source", type=Path, default=Path("results/stagewise/enron/E0.json"))
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--ollama-base-url", default=os.environ.get("HP_RAG_OLLAMA_BASE_URL"))
    parser.add_argument("--embedding-model", default=os.environ.get("HP_RAG_EMBEDDING_MODEL"))
    args = parser.parse_args()
    if not args.ollama_base_url or not args.embedding_model:
        raise SystemExit("Set HP_RAG_OLLAMA_BASE_URL and HP_RAG_EMBEDDING_MODEL (or pass --ollama-base-url/--embedding-model).")

    corpus = load_enron_corpus(args.data_dir, args.manifest_source, args.distractors, args.seed, _ollama_embedder(args.ollama_base_url, args.embedding_model))
    print(f"Corpus: {len(corpus.chunk_ids)} chunks, {len(corpus.queries)} queries")
    results = run_sweep(corpus, epsilons=args.epsilon, dense_ks=args.dense_k, lexical_k=args.lexical_k, top_k=args.top_k, repeats=args.repeats)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "dp_calibration_sweep.json").write_text(json.dumps(results, indent=2, sort_keys=True), encoding="utf-8")
    table = markdown(results)
    (args.output_dir / "dp_calibration_sweep.md").write_text(table, encoding="utf-8")
    print(table)
    print(f"Wrote {args.output_dir / 'dp_calibration_sweep.md'}")


if __name__ == "__main__":
    main()
