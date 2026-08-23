"""
Runs the pipeline over a QA split and reports:
  - Retrieval Recall@k   (was the gold email among the retrieved docs?)
  - Answer Accuracy      (LLM-as-judge, matching the paper's methodology)
  - Latency stats        (mean / p95 total_s, vs your 5s budget)
  - Cross-user leakage   (did retrieval return docs NOT owned by the asker?
                          this number should be 0 for single_user mode even
                          in the baseline, and becomes the headline metric
                          once ABE is real -- track it from day one)

Usage:
    python evaluate.py --split dev --n 200 --run_name baseline
    python evaluate.py --split dev --n 200 --run_name abe_only --mode single_user
"""

import argparse
import json
import os
import random
import statistics

import config
import scoring
from rag_pipeline import RAGPipeline


def load_split(split: str):
    path = os.path.join(config.DATA_DIR, f"{split}_qa.json")
    with open(path, "r", encoding="utf-8") as f:
        qa_pairs = json.load(f)

    # If the index was built on a subsample (config.MAX_DOCS), drop QA pairs
    # whose gold email isn't actually in the index -- otherwise recall looks
    # artificially bad because the correct document is unsearchable, not
    # because retrieval failed.
    with open(config.METADATA_PATH, "r", encoding="utf-8") as f:
        indexed_doc_ids = {item["doc_id"] for item in json.load(f)}

    before = len(qa_pairs)
    qa_pairs = [qa for qa in qa_pairs if qa["gold_doc_id"] in indexed_doc_ids]
    if len(qa_pairs) < before:
        print(f"Filtered {before - len(qa_pairs)}/{before} QA pairs whose gold "
              f"email isn't in the current index (indexed corpus = "
              f"{len(indexed_doc_ids)} docs).")
    return qa_pairs


def load_content_id_map() -> dict:
    """doc_id -> canonical content_id, from dedup.py. Falls back to an
    identity map (doc_id -> doc_id) with a warning if dedup.py hasn't been
    run yet, so evaluate.py still works, just without the recall fix."""
    if not os.path.exists(config.CONTENT_CLUSTERS_PATH):
        print("WARNING: content_clusters.json not found -- recall will use "
              "strict doc_id matching, which undercounts retrieval success "
              "on near-duplicate emails. Run `python dedup.py` to fix this.")
        return {}
    with open(config.CONTENT_CLUSTERS_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def run_eval(split: str, n: int, run_name: str, mode: str = None, seed: int = 42,
             use_llm_judge: bool = False):
    qa_pairs = load_split(split)
    random.Random(seed).shuffle(qa_pairs)
    qa_pairs = qa_pairs[:n]

    content_id_map = load_content_id_map()

    def content_id(doc_id: str) -> str:
        return content_id_map.get(doc_id, doc_id)

    pipeline = RAGPipeline()
    judge = None
    if use_llm_judge:
        from generator import Judge  # only import/load if explicitly requested
        judge = Judge()

    records = []
    for i, qa in enumerate(qa_pairs):
        result = pipeline.run(
            qa["question"], user_id=qa["user_id"], mode=mode
        )

        gold_cid = content_id(qa["gold_doc_id"])
        retrieved_cids = {content_id(d) for d in result["retrieved_doc_ids"]}
        recall_hit = gold_cid in retrieved_cids

        cross_user_hits = sum(
            1 for owner in result["retrieved_owners"] if owner != qa["user_id"]
        )

        answer_f1 = scoring.f1_score(result["answer"], qa["answer"])
        correct_f1 = scoring.is_correct(result["answer"], qa["answer"])

        record = {
            **result,
            "gold_answer": qa["answer"],
            "gold_doc_id": qa["gold_doc_id"],
            "recall_hit": recall_hit,
            "cross_user_hits": cross_user_hits,
            "answer_f1": round(answer_f1, 4),
            "judge_correct": correct_f1,   # primary metric, always computed, free
        }

        if use_llm_judge:
            # Additional cross-check computed in the SAME pass -- no second
            # eval run needed. Costs one extra LLM call per query (same as
            # before), but you get both numbers for the price of one run.
            correct_llm = judge.is_correct(qa["question"], qa["answer"], result["answer"])
            record["judge_correct_llm"] = correct_llm

        records.append(record)

        if (i + 1) % 20 == 0:
            print(f"  ...{i + 1}/{len(qa_pairs)}")

    accuracy = sum(r["judge_correct"] for r in records) / len(records)
    recall_at_k = sum(r["recall_hit"] for r in records) / len(records)
    avg_cross_user = sum(r["cross_user_hits"] for r in records) / len(records)
    latencies = [r["timing"]["total_s"] for r in records]
    mean_latency = statistics.mean(latencies)
    p95_latency = sorted(latencies)[int(0.95 * len(latencies)) - 1]
    over_budget = sum(1 for lat in latencies if lat > config.LATENCY_BUDGET_SECONDS)

    summary = {
        "run_name": run_name,
        "split": split,
        "n": len(records),
        "mode": mode or config.RETRIEVAL_MODE,
        "accuracy": round(accuracy, 4),
        "scoring_method": "token_f1",
        "retrieval_recall_at_k": round(recall_at_k, 4),
        "avg_cross_user_leakage_per_query": round(avg_cross_user, 4),
        "latency_mean_s": round(mean_latency, 4),
        "latency_p95_s": round(p95_latency, 4),
        "queries_over_budget": over_budget,
        "latency_budget_s": config.LATENCY_BUDGET_SECONDS,
    }

    if use_llm_judge:
        accuracy_llm = sum(r["judge_correct_llm"] for r in records) / len(records)
        agree = sum(
            1 for r in records if r["judge_correct"] == r["judge_correct_llm"]
        ) / len(records)
        summary["accuracy_llm_judge_crosscheck"] = round(accuracy_llm, 4)
        summary["f1_vs_llm_judge_agreement"] = round(agree, 4)

    out_path = os.path.join(config.RESULTS_DIR, f"{run_name}.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "records": records}, f,
                   ensure_ascii=False, indent=2)

    print("\n=== Summary ===")
    for k, v in summary.items():
        print(f"{k}: {v}")
    print(f"\nSaved full results to {out_path}")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="dev", choices=config.SPLITS)
    parser.add_argument("--n", type=int, default=100)
    parser.add_argument("--run_name", default=config.DEFAULT_RUN_NAME)
    parser.add_argument("--mode", default=None, choices=["single_user", "multi_user"])
    parser.add_argument("--seed", type=int, default=42,
                         help="Shuffle seed for sampling the split. Default 42 reproduces "
                              "every run so far (locked_final, scoring_v2, hybrid_rerank all "
                              "used the same 100 questions in the same order). Use a "
                              "different seed to draw an independent sample -- needed to "
                              "get real statistical power on an A/B (e.g. reranker on/off) "
                              "instead of repeatedly testing the same 100 questions.")
    parser.add_argument("--backend", default=None, choices=["dense", "bm25", "hybrid"],
                         help="Overrides config.RETRIEVER_BACKEND for this run.")
    parser.add_argument("--llm_model", default=None,
                         help="Overrides config.LLM_MODEL, e.g. 'qwen2.5:14b-instruct' "
                              "or 'gemma2:9b', for a quick model comparison.")
    parser.add_argument("--judge_model", default=None,
                         help="Overrides config.JUDGE_MODEL. This runs offline, once, "
                              "not in the live pipeline -- so it's fine to use something "
                              "much bigger/slower than your pipeline LLM for a more "
                              "trustworthy accuracy number (the paper used a 70B judge).")
    parser.add_argument("--top_k", type=int, default=None,
                         help="Overrides config.TOP_K (docs fed to the LLM).")
    parser.add_argument("--fetch_k_per_backend", type=int, default=None,
                         help="Overrides config.FETCH_K_PER_BACKEND (hybrid mode only).")
    parser.add_argument("--bm25_weight", type=float, default=None,
                         help="Overrides config.BM25_WEIGHT (hybrid mode only).")
    parser.add_argument("--dense_weight", type=float, default=None,
                         help="Overrides config.DENSE_WEIGHT (hybrid mode only).")
    parser.add_argument("--use_llm_judge", action="store_true",
                         help="Use LLM-as-judge instead of the default fast/deterministic "
                              "token-F1 scoring. Slower and empirically unstable across "
                              "judge models (see chat history) -- only use this for a "
                              "specific one-off comparison, not routine iteration.")
    parser.add_argument("--use_reranker", action="store_true",
                         help="Overrides config.USE_RERANKER=True for this run. Widens the "
                              "retrieval candidate pool to config.RERANK_CANDIDATE_POOL and "
                              "re-scores with a cross-encoder before truncating to top_k. "
                              "Tag the run distinctly (e.g. --run_name hybrid_rerank) so "
                              "compare_runs.py can show the before/after against 'baseline'.")
    parser.add_argument("--rerank_pool", type=int, default=None,
                         help="Overrides config.RERANK_CANDIDATE_POOL (only used if "
                              "--use_reranker is also set).")
    parser.add_argument("--gen_num_predict", type=int, default=None,
                         help="Overrides config.GEN_NUM_PREDICT (max output tokens).")
    parser.add_argument("--gen_max_chars_per_doc", type=int, default=None,
                         help="Overrides config.GEN_MAX_CHARS_PER_DOC (per-email context cap).")
    args = parser.parse_args()

    if args.backend:
        config.RETRIEVER_BACKEND = args.backend
    if args.llm_model:
        config.LLM_MODEL = args.llm_model
    if args.judge_model:
        config.JUDGE_MODEL = args.judge_model
    if args.top_k:
        config.TOP_K = args.top_k
    if args.fetch_k_per_backend:
        config.FETCH_K_PER_BACKEND = args.fetch_k_per_backend
    if args.bm25_weight is not None:
        config.BM25_WEIGHT = args.bm25_weight
    if args.dense_weight is not None:
        config.DENSE_WEIGHT = args.dense_weight
    if args.use_reranker:
        config.USE_RERANKER = True
    if args.rerank_pool:
        config.RERANK_CANDIDATE_POOL = args.rerank_pool
    if args.gen_num_predict:
        config.GEN_NUM_PREDICT = args.gen_num_predict
    if args.gen_max_chars_per_doc:
        config.GEN_MAX_CHARS_PER_DOC = args.gen_max_chars_per_doc

    run_eval(args.split, args.n, args.run_name, args.mode, seed=args.seed,
              use_llm_judge=args.use_llm_judge)