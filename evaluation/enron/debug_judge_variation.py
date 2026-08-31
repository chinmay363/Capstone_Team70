"""
Prints the RAW, unparsed completion from each judge model on the same
handful of question/gold/model-answer triples -- so you can see whether
judge disagreement is genuine calibration difference, or a model just not
following the "end with CORRECT/INCORRECT" instruction as cleanly, which
would silently trip generator.Judge's fail-closed default (counts as
INCORRECT if no verdict word is found) and masquerade as "stricter."

Usage:
    python debug_judge_variation.py --results results/fixed_measurement.json \
        --n 6 --judges "llama3.1:latest,gemma2:9b"
"""

import argparse
import json

from baselines.enron_rag.generator import Judge


def main(results_path: str, n: int, judge_models: list[str]):
    with open(results_path, "r", encoding="utf-8") as f:
        records = json.load(f)["records"][:n]

    for name in judge_models:
        judge = Judge(model_name=name)
        print(f"\n{'=' * 70}\nJUDGE MODEL: {name}\n{'=' * 70}")
        for r in records:
            raw = judge.chain.invoke({
                "question": r["question"],
                "gold_answer": r["gold_answer"],
                "model_answer": r["answer"],
            })
            parsed = judge.is_correct(r["question"], r["gold_answer"], r["answer"])

            print(f"\nQ: {r['question'][:90]}")
            print(f"GOLD:  {r['gold_answer'][:90]}")
            print(f"MODEL: {r['answer'][:90]}")
            print(f"--- RAW JUDGE OUTPUT ---\n{raw}")
            print(f"--- PARSED AS: {'CORRECT' if parsed else 'INCORRECT'} ---")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", required=True)
    parser.add_argument("--n", type=int, default=6)
    parser.add_argument("--judges", default="llama3.1:latest,gemma2:9b")
    args = parser.parse_args()
    main(args.results, args.n, [j.strip() for j in args.judges.split(",")])
