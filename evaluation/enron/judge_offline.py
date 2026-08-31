"""
Runs the LLM-as-judge pass as a separate, offline step over an existing
results file -- decoupled from generation so the judge model (gemma2:9b)
and the generator model (config.LLM_MODEL, e.g. qwen2.5:7b-instruct) are
never both "hot" on the GPU at the same time.

Why this exists: evaluate.py's --judge_model help text already claimed
judging "runs offline, once, not in the live pipeline" -- but the actual
--use_llm_judge code path calls judge.is_correct() inside the SAME
per-query loop as generation. Confirmed via `ollama ps` / `nvidia-smi`
on this machine (2026-08-19): gemma2:9b alone reports a 27%/73% CPU/GPU
split -- it doesn't fully fit on the GPU on its own, on an 8GB card with
~5.9GB already claimed by the desktop/browser/IDE before Ollama starts.
Alternating between two multi-GB models every single query forces Ollama
to evict and reload one of them on most iterations. A model reload is
multi-second -- almost certainly the dominant, unaccounted-for cost
behind the latency numbers measured so far (locked_final, scoring_v2,
hybrid_rerank all used --use_llm_judge), not num_predict/context length.
It also plausibly explains why retrieval_s -- a code path untouched by
the generation changes -- got noisier too: the embedding model shares
the same GPU and stalls while Ollama is juggling model loads.

Usage:
    # 1. Generate WITHOUT --use_llm_judge, so the generator is the only
    #    model touching the GPU during the timed run. This is the number
    #    to trust for latency/queries_over_budget:
    python evaluate.py --split dev --n 100 --run_name latency_clean

    # 2. Judge the saved answers in a separate pass -- gemma2:9b loads
    #    once, judges all N records back-to-back, no swapping. This adds
    #    judge_correct_llm/accuracy_llm_judge_crosscheck to the same file
    #    for accuracy comparison, without touching the timing fields:
    python judge_offline.py --results results/latency_clean.json
"""
import argparse
import json

from baselines.enron_rag import config
from baselines.enron_rag.generator import Judge


def judge_results(results_path: str):
    with open(results_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    judge = Judge()
    records = data["records"]
    for i, r in enumerate(records):
        r["judge_correct_llm"] = judge.is_correct(
            r["question"], r["gold_answer"], r["answer"]
        )
        if (i + 1) % 20 == 0:
            print(f"  ...{i + 1}/{len(records)}")

    accuracy_llm = sum(r["judge_correct_llm"] for r in records) / len(records)
    agree = sum(
        1 for r in records if r["judge_correct"] == r["judge_correct_llm"]
    ) / len(records)
    data["summary"]["accuracy_llm_judge_crosscheck"] = round(accuracy_llm, 4)
    data["summary"]["f1_vs_llm_judge_agreement"] = round(agree, 4)

    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

    print("\n=== Judge summary ===")
    print(f"accuracy_llm_judge_crosscheck: {data['summary']['accuracy_llm_judge_crosscheck']}")
    print(f"f1_vs_llm_judge_agreement: {data['summary']['f1_vs_llm_judge_agreement']}")
    print(f"\nUpdated {results_path} in place (timing fields untouched --")
    print("still reflects the clean, judge-free generation run.)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", required=True,
                         help="Path to a results JSON produced by evaluate.py "
                              "WITHOUT --use_llm_judge (e.g. results/latency_clean.json).")
    parser.add_argument("--judge_model", default=None,
                         help="Overrides config.JUDGE_MODEL.")
    args = parser.parse_args()

    if args.judge_model:
        config.JUDGE_MODEL = args.judge_model

    judge_results(args.results)
