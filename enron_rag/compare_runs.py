"""
This is the script that produces your "before/after privacy layers" table.

Usage (once you have several results/*.json from evaluate.py):
    python compare_runs.py baseline abe_only abe_dp hp_rag_full
"""

import argparse
import json
import os

import config


def load_summary(run_name: str) -> dict:
    path = os.path.join(config.RESULTS_DIR, f"{run_name}.json")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)["summary"]


def print_table(run_names: list[str]):
    summaries = [load_summary(r) for r in run_names]

    cols = [
        "run_name", "mode", "n", "accuracy", "retrieval_recall_at_k",
        "avg_cross_user_leakage_per_query", "latency_mean_s",
        "latency_p95_s", "queries_over_budget",
    ]
    widths = {c: max(len(c), max(len(str(s[c])) for s in summaries)) + 2 for c in cols}

    header = "".join(c.ljust(widths[c]) for c in cols)
    print(header)
    print("-" * len(header))
    for s in summaries:
        print("".join(str(s[c]).ljust(widths[c]) for c in cols))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run_names", nargs="+",
                         help="e.g. baseline abe_only abe_dp hp_rag_full")
    args = parser.parse_args()
    print_table(args.run_names)
