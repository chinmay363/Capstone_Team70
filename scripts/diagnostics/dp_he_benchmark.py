"""DP + HE benchmark: recall and latency per stage, with and without HE.

Backs the claim "DP protects the stored index; encrypted exact re-ranking
recovers retrieval quality at a small latency cost". Unlike
dp_calibration_sweep.py (which stands in for CKKS with plaintext cosine), every
HE number here comes from real TenSEAL CKKS: the key holder encrypts the query
and decrypts scores, and a scorer built from the public context only computes
the encrypted dot products.

Methods compared (same corpus, queries and gold labels):

  plaintext_dense       exact vectors, flat inner-product search. No privacy (reference).
  dp_only               FAISS over DP-noised vectors, DP-noised query. No HE.
  bm25_only             BM25 top-k. No DP, no HE.
  bm25_he_rerank        BM25 candidates -> CKKS exact re-rank.
  dp_bm25_he_rerank     FAISS(DP) top dense_k U BM25 -> CKKS exact re-rank (HP-RAG default).
  he_full_scan          CKKS score of every chunk (upper bound; timed on a subset of queries).

Latency is measured per query and per stage (median and p95, milliseconds).
LLM generation is not run; pass --llm-seconds (e.g. the ~12 s you see per answer)
to also report the HE share of an end-to-end answer.

Usage (repo root, project venv, Ollama running for embeddings):
    python scripts/diagnostics/dp_he_benchmark.py
    python scripts/diagnostics/dp_he_benchmark.py --epsilon 1 10 50 --distractors 500 --llm-seconds 12
Writes results/diagnostics/dp_he_benchmark/dp_he_benchmark.{json,md}.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import statistics
import sys
import time
from pathlib import Path
from typing import Sequence

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import faiss
import numpy as np

from hp_rag.privacy.query import OpenDPQueryVectorPrivacy
from hp_rag.retrieval.lexical import BM25LexicalIndex
from hp_rag.security.homomorphic.tenseal_provider import CKKSEncryptedScorer, CKKSKeyHolder


def _load_sweep():
    name = "dp_calibration_sweep"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(f"{name}.py"))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


_sweep = _load_sweep()
Corpus = _sweep.Corpus
_unit = _sweep._unit
_metrics = _sweep._metrics

DEFAULT_EPSILONS = (1.0, 10.0, 50.0)


class _Timer:
    def __init__(self) -> None:
        self.samples: dict[str, list[float]] = {}

    def add(self, stage: str, seconds: float) -> None:
        self.samples.setdefault(stage, []).append(seconds * 1000.0)

    def summary(self) -> dict[str, dict[str, float]]:
        out = {}
        for stage, values in self.samples.items():
            ordered = sorted(values)
            p95 = ordered[min(len(ordered) - 1, int(round(0.95 * (len(ordered) - 1))))]
            out[stage] = {"median_ms": statistics.median(ordered), "p95_ms": p95, "n": len(ordered)}
        return out


def _timed(timer: _Timer, stage: str, function, *args):
    started = time.perf_counter()
    value = function(*args)
    timer.add(stage, time.perf_counter() - started)
    return value


def _flat_index(matrix: np.ndarray) -> faiss.IndexFlatIP:
    index = faiss.IndexFlatIP(matrix.shape[1])
    index.add(np.ascontiguousarray(matrix, dtype="float32"))
    return index


def run_benchmark(
    corpus: Corpus,
    *,
    epsilons: Sequence[float] = DEFAULT_EPSILONS,
    dense_k: int = 25,
    lexical_k: int = 10,
    top_k: int = 5,
    clip: float = 1.0,
    full_scan_queries: int = 5,
    llm_seconds: float | None = None,
    poly_modulus_degree: int = 8192,
) -> dict[str, object]:
    ids = corpus.chunk_ids
    position = {chunk_id: row for row, chunk_id in enumerate(ids)}
    gold = corpus.gold_chunk_ids
    dimension = corpus.vectors.shape[1]
    exact_docs, exact_queries = _unit(corpus.vectors), _unit(corpus.query_vectors)
    query_count = len(corpus.queries)

    # ---- one-time (ingestion) costs -------------------------------------
    ingestion = _Timer()
    holder = _timed(ingestion, "ckks_key_generation", CKKSKeyHolder.generate, dimension, poly_modulus_degree)
    scorer = CKKSEncryptedScorer(dimension, holder.public_context_bytes())
    ciphertexts: dict[str, bytes] = {}
    for row, chunk_id in enumerate(ids):
        ciphertexts[chunk_id] = _timed(ingestion, "ckks_encrypt_per_chunk", scorer.encrypt_serialized, tuple(float(v) for v in exact_docs[row]))
    lexical = BM25LexicalIndex()
    for chunk in corpus.chunks:
        _timed(ingestion, "bm25_insert_per_chunk", lexical.insert, chunk)
    plain_index = _timed(ingestion, "faiss_build_plaintext", _flat_index, exact_docs)

    def he_rank(timer: _Timer, row: int, candidates: Sequence[str], prefix: str) -> list[str]:
        encrypted_query = _timed(timer, f"{prefix}ckks_encrypt_query", holder.encrypt_query, tuple(float(v) for v in exact_queries[row]))
        encrypted_scores = _timed(timer, f"{prefix}ckks_score_candidates", scorer.score, encrypted_query, {c: ciphertexts[c] for c in candidates})
        scores = _timed(timer, f"{prefix}ckks_decrypt_scores", holder.decrypt_scores, encrypted_scores)
        return sorted(scores, key=lambda chunk_id: -scores[chunk_id])

    # ---- methods that do not depend on epsilon ---------------------------
    shared = _Timer()
    plaintext_rank, bm25_rank, bm25_he_rank, lexical_hits = [], [], [], []
    for row, query in enumerate(corpus.queries):
        _, found = _timed(shared, "plaintext_dense_search", plain_index.search, np.ascontiguousarray(exact_queries[row:row + 1], dtype="float32"), top_k)
        plaintext_rank.append([ids[p] for p in found[0] if p >= 0])
        hits = [item.chunk_id for item in _timed(shared, "bm25_search", lexical.search, query, lexical_k)]
        lexical_hits.append(hits)
        bm25_rank.append(hits)
        bm25_he_rank.append(he_rank(shared, row, hits, "bm25_") if hits else [])

    full_scan = _Timer()
    full_scan_rank, scanned_rows = [], list(range(min(full_scan_queries, query_count)))
    for row in scanned_rows:
        full_scan_rank.append(he_rank(full_scan, row, ids, "full_scan_"))

    methods: dict[str, object] = {
        "plaintext_dense": _metrics(plaintext_rank, gold, top_k),
        "bm25_only": _metrics(bm25_rank, gold, top_k),
        "bm25_he_rerank": _metrics(bm25_he_rank, gold, top_k),
        "he_full_scan": {**_metrics(full_scan_rank, [gold[r] for r in scanned_rows], top_k), "queries": len(scanned_rows)} if scanned_rows else None,
    }

    # ---- DP-dependent methods -------------------------------------------
    per_epsilon = []
    for epsilon in epsilons:
        mechanism = OpenDPQueryVectorPrivacy(float(epsilon), clip, 2.0 * clip)  # replace-one sensitivity
        timer = _Timer()
        noised_docs = np.asarray(
            [_timed(ingestion if epsilon == epsilons[0] else _Timer(), "dp_noise_per_chunk", mechanism.release, f"doc:{r}", tuple(float(v) for v in exact_docs[r]))[0] for r in range(len(ids))],
            dtype="float64",
        )
        dp_index = _flat_index(_unit(noised_docs))
        dp_rank, ours_rank, candidate_sizes = [], [], []
        for row in range(query_count):
            started = time.perf_counter()
            noised_query, _ = _timed(timer, "dp_noise_query", mechanism.release, f"query:{row}", tuple(float(v) for v in exact_queries[row]))
            query_matrix = np.ascontiguousarray(_unit(np.asarray([noised_query])), dtype="float32")
            _, found = _timed(timer, "faiss_dp_search", dp_index.search, query_matrix, dense_k)
            dense_hits = [ids[p] for p in found[0] if p >= 0]
            dp_rank.append(dense_hits)
            candidates = list(dict.fromkeys(dense_hits + lexical_hits[row]))
            candidate_sizes.append(len(candidates))
            ours_rank.append(he_rank(timer, row, candidates, ""))
            # BM25 for this query was timed once in `shared`; add it to the end-to-end figure.
            timer.add("retrieval_total_dp_bm25_he", time.perf_counter() - started + shared.samples["bm25_search"][row] / 1000.0)
        latency = timer.summary()
        he_ms = sum(latency[s]["median_ms"] for s in ("ckks_encrypt_query", "ckks_score_candidates", "ckks_decrypt_scores"))
        entry = {
            "epsilon": float(epsilon), "sensitivity": 2.0 * clip, "dense_k": dense_k,
            "dp_only": _metrics(dp_rank, gold, top_k),
            "dp_bm25_he_rerank": _metrics(ours_rank, gold, top_k),
            "median_candidates": statistics.median(candidate_sizes),
            "latency": latency,
            "he_overhead_median_ms": he_ms,
        }
        if llm_seconds:
            entry["he_share_of_answer"] = he_ms / (llm_seconds * 1000.0 + latency["retrieval_total_dp_bm25_he"]["median_ms"])
        per_epsilon.append(entry)

    ingestion_summary = ingestion.summary()
    return {
        "chunk_count": len(ids), "query_count": query_count, "dimension": dimension, "top_k": top_k,
        "dense_k": dense_k, "lexical_k": lexical_k, "l1_clip": clip, "poly_modulus_degree": poly_modulus_degree,
        "random_recall_at_k": min(1.0, top_k / max(1, len(ids))),
        "ciphertext_bytes_per_chunk": statistics.fmean(len(v) for v in ciphertexts.values()),
        "methods": methods,
        "per_epsilon": per_epsilon,
        "shared_latency": shared.summary(),
        "full_scan_latency": full_scan.summary(),
        "ingestion_latency": ingestion_summary,
        "llm_seconds": llm_seconds,
    }


def markdown(results: dict[str, object]) -> str:
    m = results["methods"]
    lat = results["shared_latency"]
    fs = results["full_scan_latency"]
    ing = results["ingestion_latency"]

    def r(metric):
        return "n/a" if metric is None else f"{metric['recall_at_k']:.3f} / {metric['mrr']:.3f}"

    def ms(summary, stage):
        item = summary.get(stage)
        return "n/a" if item is None else f"{item['median_ms']:.1f} / {item['p95_ms']:.1f}"

    lines = [
        "# DP + HE benchmark", "",
        f"Chunks: {results['chunk_count']}, queries: {results['query_count']}, dim: {results['dimension']}, "
        f"top_k: {results['top_k']}, dense_k: {results['dense_k']}, BM25 k: {results['lexical_k']}, "
        f"CKKS N={results['poly_modulus_degree']}, ciphertext {results['ciphertext_bytes_per_chunk'] / 1024:.0f} KiB/chunk. "
        f"Random recall@k: {results['random_recall_at_k']:.3f}.", "",
        "## Retrieval quality (recall@k / MRR)", "",
        "| method | DP | HE | " + " | ".join(f"eps={e['epsilon']:g}" for e in results["per_epsilon"]) + " |",
        "|---|:-:|:-:|" + "---:|" * len(results["per_epsilon"]),
        "| plaintext dense (reference) | - | - | " + " | ".join(r(m["plaintext_dense"]) for _ in results["per_epsilon"]) + " |",
        "| BM25 only | - | - | " + " | ".join(r(m["bm25_only"]) for _ in results["per_epsilon"]) + " |",
        "| DP only (FAISS on noised vectors) | yes | - | " + " | ".join(r(e["dp_only"]) for e in results["per_epsilon"]) + " |",
        "| BM25 + HE re-rank | - | yes | " + " | ".join(r(m["bm25_he_rerank"]) for _ in results["per_epsilon"]) + " |",
        "| **DP + BM25 + HE re-rank (HP-RAG)** | yes | yes | " + " | ".join(f"**{r(e['dp_bm25_he_rerank'])}**" for e in results["per_epsilon"]) + " |",
    ]
    if m["he_full_scan"]:
        lines.append(f"| HE full scan (upper bound, {m['he_full_scan']['queries']} queries) | - | yes | " + " | ".join(r(m["he_full_scan"]) for _ in results["per_epsilon"]) + " |")
    lines += ["", "## Per-query latency (median / p95 ms)", "",
              "| stage | " + " | ".join(f"eps={e['epsilon']:g}" for e in results["per_epsilon"]) + " |",
              "|---|" + "---:|" * len(results["per_epsilon"])]
    lines.append("| plaintext dense search (no privacy) | " + " | ".join(ms(lat, "plaintext_dense_search") for _ in results["per_epsilon"]) + " |")
    lines.append("| BM25 search | " + " | ".join(ms(lat, "bm25_search") for _ in results["per_epsilon"]) + " |")
    for stage, label in (("dp_noise_query", "DP noise on query"), ("faiss_dp_search", "FAISS search (DP vectors)"),
                         ("ckks_encrypt_query", "CKKS encrypt query"), ("ckks_score_candidates", "CKKS score candidates"),
                         ("ckks_decrypt_scores", "CKKS decrypt scores"), ("retrieval_total_dp_bm25_he", "**retrieval total (HP-RAG)**")):
        lines.append(f"| {label} | " + " | ".join(ms(e["latency"], stage) for e in results["per_epsilon"]) + " |")
    lines.append("| median candidates re-ranked | " + " | ".join(f"{e['median_candidates']:g}" for e in results["per_epsilon"]) + " |")
    lines.append("| **HE overhead (encrypt + score + decrypt)** | " + " | ".join(f"**{e['he_overhead_median_ms']:.1f}**" for e in results["per_epsilon"]) + " |")
    if results.get("llm_seconds"):
        lines.append(f"| HE share of an answer (LLM {results['llm_seconds']:g} s) | " + " | ".join(f"{100 * e['he_share_of_answer']:.1f}%" for e in results["per_epsilon"]) + " |")
    if fs:
        lines += ["", f"HE full scan of {results['chunk_count']} chunks: score {ms(fs, 'full_scan_ckks_score_candidates')} ms "
                  f"(about {fs['full_scan_ckks_score_candidates']['median_ms'] / max(1, results['chunk_count']):.1f} ms per chunk)."]
    lines += ["", "## One-time ingestion cost (median / p95 ms)", "",
              "| step | time |", "|---|---:|",
              f"| CKKS key generation | {ms(ing, 'ckks_key_generation')} |",
              f"| CKKS encrypt, per chunk | {ms(ing, 'ckks_encrypt_per_chunk')} |",
              f"| DP noise, per chunk | {ms(ing, 'dp_noise_per_chunk')} |",
              f"| BM25 insert, per chunk | {ms(ing, 'bm25_insert_per_chunk')} |", ""]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--epsilon", type=float, nargs="+", default=list(DEFAULT_EPSILONS))
    parser.add_argument("--dense-k", type=int, default=25)
    parser.add_argument("--lexical-k", type=int, default=10)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--full-scan-queries", type=int, default=5, help="Queries timed with an encrypted scan of every chunk (slow).")
    parser.add_argument("--llm-seconds", type=float, default=None, help="Typical generation time, to report the HE share of an answer.")
    parser.add_argument("--distractors", type=int, default=300)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--data-dir", type=Path, default=Path("baselines/enron/data"))
    parser.add_argument("--manifest-source", type=Path, default=Path("results/stagewise/enron/E0.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/diagnostics/dp_he_benchmark"))
    parser.add_argument("--ollama-base-url", default=os.environ.get("HP_RAG_OLLAMA_BASE_URL"))
    parser.add_argument("--embedding-model", default=os.environ.get("HP_RAG_EMBEDDING_MODEL"))
    args = parser.parse_args()
    if not args.ollama_base_url or not args.embedding_model:
        raise SystemExit("Set HP_RAG_OLLAMA_BASE_URL and HP_RAG_EMBEDDING_MODEL (or pass --ollama-base-url/--embedding-model).")

    corpus = _sweep.load_enron_corpus(args.data_dir, args.manifest_source, args.distractors, args.seed, _sweep._ollama_embedder(args.ollama_base_url, args.embedding_model))
    print(f"Corpus: {len(corpus.chunk_ids)} chunks, {len(corpus.queries)} queries. Encrypting chunks with CKKS...")
    results = run_benchmark(corpus, epsilons=args.epsilon, dense_k=args.dense_k, lexical_k=args.lexical_k, top_k=args.top_k,
                            full_scan_queries=args.full_scan_queries, llm_seconds=args.llm_seconds)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "dp_he_benchmark.json").write_text(json.dumps(results, indent=2, sort_keys=True), encoding="utf-8")
    table = markdown(results)
    (args.output_dir / "dp_he_benchmark.md").write_text(table, encoding="utf-8")
    print(table)
    print(f"Wrote {args.output_dir / 'dp_he_benchmark.md'}")


if __name__ == "__main__":
    main()
