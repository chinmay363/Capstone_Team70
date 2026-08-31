"""Compare independently produced baseline evaluation artifacts.

Protected HP-RAG experiments are recorded by the separate ``hp_rag``
experiment harness and must not be enabled from this baseline script.
"""

import argparse
import json
import os

from baselines.enron_rag import config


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
                         help="e.g. baseline_20260825 baseline_rerank")
    args = parser.parse_args()
    print_table(args.run_names)
