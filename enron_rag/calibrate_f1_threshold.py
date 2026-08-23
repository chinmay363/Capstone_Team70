"""
Calibrates the token-F1 correctness threshold (scoring.is_correct's
f1_threshold param, currently hardcoded to 0.5) against the LLM-judge
verdicts you already collected -- no new LLM calls needed.

Why this matters: scoring.py picked F1 as the DEFAULT scorer because two
LLM judges disagreed by 31 points and F1 is deterministic/reproducible.
But 0.5 was never actually validated as the right cutoff -- it's a common
default (same shape as the SQuAD F1>=0.5 convention), not something swept
against your data. This script uses the accuracy_llm_judge_crosscheck
records (any results/*.json produced with --use_llm_judge) as a reference
signal and finds the threshold that best AGREES with the semantic judge --
then reports where they disagree, which is exactly the ambiguous middle
band worth spot-checking by hand.

Usage:
    python calibrate_f1_threshold.py --results results/locked_final.json
"""

import argparse
import json


def load_records(path: str) -> list[dict]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    records = data["records"]
    missing = [r for r in records if "judge_correct_llm" not in r]
    if missing:
        raise ValueError(
            f"{len(missing)}/{len(records)} records have no judge_correct_llm "
            f"-- rerun evaluate.py with --use_llm_judge to get a reference "
            f"signal to calibrate against."
        )
    return records


def sweep(records: list[dict], thresholds: list[float]) -> list[dict]:
    results = []
    for t in thresholds:
        agree = 0
        for r in records:
            f1_says_correct = (r["answer_f1"] >= t)
            agree += (f1_says_correct == r["judge_correct_llm"])
        results.append({
            "threshold": t,
            "agreement_with_llm_judge": round(agree / len(records), 4),
        })
    return results


def show_disagreements(records: list[dict], threshold: float, limit: int = 10):
    disagreements = [
        r for r in records
        if (r["answer_f1"] >= threshold) != r["judge_correct_llm"]
    ]
    print(f"\n{len(disagreements)}/{len(records)} records disagree at "
          f"threshold={threshold} -- these are the ones worth eyeballing "
          f"by hand (this is the actual ambiguous band, not the whole "
          f"dataset):\n")
    for r in disagreements[:limit]:
        f1_verdict = "CORRECT" if r["answer_f1"] >= threshold else "INCORRECT"
        llm_verdict = "CORRECT" if r["judge_correct_llm"] else "INCORRECT"
        print(f"  F1={r['answer_f1']:.2f} (F1 says {f1_verdict}, "
              f"LLM judge says {llm_verdict})")
        print(f"    Q:    {r['question'][:100]}")
        print(f"    GOLD: {r['gold_answer'][:100]}")
        print(f"    PRED: {r['answer'][:100]}")
        print()


def main(results_path: str):
    records = load_records(results_path)
    thresholds = [round(0.1 * i, 2) for i in range(1, 10)]  # 0.1 .. 0.9
    swept = sweep(records, thresholds)

    print(f"{'threshold':<12}{'agreement_with_llm_judge'}")
    print("-" * 40)
    best = max(swept, key=lambda s: s["agreement_with_llm_judge"])
    for s in swept:
        marker = "  <-- current default" if s["threshold"] == 0.5 else ""
        marker = "  <-- best" if s["threshold"] == best["threshold"] else marker
        print(f"{s['threshold']:<12}{s['agreement_with_llm_judge']}{marker}")

    current = next(s for s in swept if s["threshold"] == 0.5)
    print(f"\nCurrent default (0.5): {current['agreement_with_llm_judge']} agreement")
    print(f"Best threshold found:  {best['threshold']} "
          f"({best['agreement_with_llm_judge']} agreement)")

    show_disagreements(records, best["threshold"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", required=True,
                         help="Path to a results/*.json produced with --use_llm_judge")
    parser.add_argument("--disagreement_limit", type=int, default=10)
    args = parser.parse_args()
    main(args.results)
