"""Mean and spread of E0-E5 metrics over repeated stagewise runs.

DP noise is drawn fresh on every run, so one run of E2-E5 is a single sample.
Usage:
    python scripts/diagnostics/summarize_stagewise_repeats.py results/stagewise/final-r1 results/stagewise/final-r2 results/stagewise/final-r3
Writes <first folder>/../<common prefix>-summary.md (or --output) and prints it.
"""
from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

STAGES = ("E0", "E1", "E2", "E3", "E4", "E5")
COLUMNS = (
    ("retrieval_recall_at_k", "Recall@5"),
    ("retrieval_mrr", "MRR"),
    ("answer_threshold_accuracy", "Accuracy"),
    ("answer_fact_accuracy", "Key-fact acc"),
    ("answer_fact_accuracy_redaction_aware", "Key-fact acc (redaction-aware)"),
    ("answer_fact_accuracy_released_redaction_aware", "Key-fact acc (released, redaction-aware)"),
    ("answer_token_f1", "F1 (all)"),
    ("answer_token_f1_released", "F1 (released)"),
    ("legitimate_answer_retention_rate", "Released"),
    ("retrieval_latency_seconds", "Retrieval s"),
    ("end_to_end_latency_seconds", "End-to-end s"),
)


# The independent E0 baseline reports latency under its own names.
FALLBACKS = {
    "retrieval_latency_seconds": ("latency_retrieval_mean_s",),
    "end_to_end_latency_seconds": ("latency_end_to_end_mean_s",),
}


def collect(folders: list[Path], dataset: str = "enron") -> dict[str, dict[str, list[float]]]:
    values: dict[str, dict[str, list[float]]] = {stage: {name: [] for name, _ in COLUMNS} for stage in STAGES}
    for folder in folders:
        for stage in STAGES:
            path = folder / dataset / f"{stage}.json"
            if not path.is_file():
                continue
            artifact = json.loads(path.read_text(encoding="utf-8"))
            if artifact.get("run_status") != "COMPLETED":
                continue
            for name, _ in COLUMNS:
                metrics = artifact.get("metrics", {})
                metric = metrics.get(name) or {}
                for alternative in FALLBACKS.get(name, ()):
                    if metric.get("value") is not None:
                        break
                    metric = metrics.get(alternative) or {}
                if metric.get("value") is not None:
                    values[stage][name].append(float(metric["value"]))
    return values


def cell(samples: list[float]) -> str:
    if not samples:
        return "–"
    mean = statistics.fmean(samples)
    if len(samples) == 1:
        return f"{mean:.3f}"
    return f"{mean:.3f} ± {statistics.stdev(samples):.3f}"


def markdown(values: dict[str, dict[str, list[float]]], runs: int) -> str:
    lines = [f"# Stagewise results, mean ± sd over {runs} runs", "",
             "| Stage | " + " | ".join(label for _, label in COLUMNS) + " | n runs |",
             "|---|" + "---:|" * (len(COLUMNS) + 1)]
    for stage in STAGES:
        counts = [len(v) for v in values[stage].values() if v]
        lines.append(f"| {stage} | " + " | ".join(cell(values[stage][name]) for name, _ in COLUMNS) + f" | {max(counts) if counts else 0} |")
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folders", nargs="+", type=Path)
    parser.add_argument("--dataset", default="enron")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    table = markdown(collect(args.folders, args.dataset), len(args.folders))
    output = args.output or args.folders[0].parent / (args.folders[0].name.rsplit("-r", 1)[0] + "-summary.md")
    output.write_text(table, encoding="utf-8")
    print(table)
    print(f"Wrote {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
