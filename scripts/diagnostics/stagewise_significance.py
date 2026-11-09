"""Confidence intervals and paired significance tests for stagewise runs.

Reads the per-question records of each run folder (E0 from the baseline
results file it points to, E1-E5 from <stage>_provider_measurements.json),
puts every stage in manifest order, and reports:

* per stage and metric: mean, 95% CI (Wilson for 0/1 metrics, percentile
  bootstrap otherwise), n, pooled over all runs;
* paired tests on the same questions: exact McNemar per run, and a paired
  question-level bootstrap CI for the difference pooled over runs
  (E0 vs E4, E0 vs E5, E4 vs E5);
* retrieval recall against analytic chance (E1-E5 record it per question).

Usage:
    python scripts/diagnostics/stagewise_significance.py results/stagewise/big-r1 results/stagewise/big-r2 results/stagewise/big-r3
Writes <common prefix>-significance.md and .json beside the folders (or --output).
Standard library only; the bootstrap is seeded (--seed) so the output is reproducible.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import statistics
import sys
from pathlib import Path
from typing import Iterable, Sequence

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

STAGES = ("E0", "E1", "E2", "E3", "E4", "E5")
BINARY = ("retrieval_recall_at_k", "answer_threshold_accuracy", "answer_fact_accuracy", "answer_fact_accuracy_redaction_aware", "answer_exact_match")
CONTINUOUS = ("retrieval_mrr", "answer_token_f1", "latency_end_to_end_s", "latency_retrieval_s", "latency_reconstruction_s", "latency_llm_s", "latency_pprg_s")
PAIRS = (("E0", "E4"), ("E0", "E5"), ("E4", "E5"))
PAIRED_METRICS = (
    ("answer_fact_accuracy", "answer_fact_accuracy"),
    ("answer_fact_accuracy", "answer_fact_accuracy_redaction_aware"),
    ("answer_threshold_accuracy", "answer_threshold_accuracy"),
    ("retrieval_recall_at_k", "retrieval_recall_at_k"),
)


def question_id(gold_doc_id: str, user_id: str, question: str, answer: str) -> str:
    """Same identifier as evaluation.stagewise.manifests / workload_question_id."""
    canonical = "\t".join(str(value) for value in (gold_doc_id, user_id, question, answer))
    return "enron-" + hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:24]


def wilson(successes: float, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n == 0:
        return (math.nan, math.nan)
    p = successes / n
    denominator = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denominator
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denominator
    return (max(0.0, centre - half), min(1.0, centre + half))


def bootstrap_mean(values: Sequence[float], rng: random.Random, resamples: int) -> tuple[float, float]:
    if not values:
        return (math.nan, math.nan)
    n = len(values)
    means = sorted(statistics.fmean(values[rng.randrange(n)] for _ in range(n)) for _ in range(resamples))
    return (means[int(0.025 * resamples)], means[min(resamples - 1, int(0.975 * resamples))])


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value from discordant counts b (A right, B wrong) and c."""
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(0, min(b, c) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def _e0_records(folder: Path, dataset: str) -> tuple[list[str], dict[str, dict]] | None:
    from evaluation.enron import scoring
    artifact_path = folder / dataset / "E0.json"
    if not artifact_path.is_file():
        return None
    artifact = json.loads(artifact_path.read_text(encoding="utf-8"))
    if artifact.get("run_status") != "COMPLETED" or not artifact.get("source_artifacts"):
        return None
    source = Path(artifact["source_artifacts"][0])
    if not source.is_absolute() and not source.is_file():
        source = ROOT / source
    payload = json.loads(source.read_text(encoding="utf-8"))
    top_k = int(payload.get("experiment", {}).get("configuration", {}).get("top_k", 5) or 5)
    by_id: dict[str, dict] = {}
    for record in payload.get("records", []):
        qid = question_id(record["gold_doc_id"], record.get("user_id", ""), record["question"], record["gold_answer"])
        rank = record.get("relevant_rank")
        timing = record.get("timing", {})
        by_id[qid] = {
            "retrieval_recall_at_k": float(rank is not None and rank <= top_k),
            "retrieval_mrr": (1.0 / rank) if rank else 0.0,
            "answer_threshold_accuracy": float(bool(record.get("judge_correct"))),
            "answer_fact_accuracy": float(scoring.is_correct_key_fact(record["answer"], record["gold_answer"], record["question"])),
            "answer_exact_match": float(scoring.exact_match(record["answer"], record["gold_answer"])),
            "answer_token_f1": float(scoring.f1_score(record["answer"], record["gold_answer"])),
            "latency_end_to_end_s": timing.get("total_s"),
            "latency_retrieval_s": timing.get("retrieval_s"),
            "latency_llm_s": timing.get("generation_s"),
        }
    return list(artifact["manifest"]["question_ids"]), by_id


def load_run(folder: Path, dataset: str = "enron") -> dict[str, list[dict]]:
    """stage -> per-question records in manifest order (missing stages omitted)."""
    stages: dict[str, list[dict]] = {}
    e0 = _e0_records(folder, dataset)
    if e0 is not None:
        order, by_id = e0
        if all(qid in by_id for qid in order):
            stages["E0"] = [by_id[qid] for qid in order]
        else:
            print(f"warning: {folder}: E0 records do not cover the manifest; E0 skipped", file=sys.stderr)
    for stage in STAGES[1:]:
        artifact = folder / dataset / f"{stage}.json"
        source = folder / dataset / f"{stage}_provider_measurements.json"
        if not artifact.is_file() or not source.is_file():
            continue
        if json.loads(artifact.read_text(encoding="utf-8")).get("run_status") != "COMPLETED":
            continue
        records = json.loads(source.read_text(encoding="utf-8")).get("metric_records", [])
        if records and all("item_index" in record for record in records):
            records = sorted(records, key=lambda record: record["item_index"])
        stages[stage] = records
    return stages


def _values(records: Iterable[dict], name: str) -> list[float]:
    return [float(record[name]) for record in records if record.get(name) is not None]


def analyse(runs: Sequence[dict[str, list[dict]]], resamples: int = 5000, seed: int = 0) -> dict:
    rng = random.Random(seed)
    summary: dict = {"runs": len(runs), "stages": {}, "paired": [], "chance": {}}
    for stage in STAGES:
        stage_runs = [run[stage] for run in runs if stage in run]
        if not stage_runs:
            continue
        pooled = [record for records in stage_runs for record in records]
        rows = {}
        for name in BINARY + CONTINUOUS:
            values = _values(pooled, name)
            if not values:
                continue
            mean = statistics.fmean(values)
            if name in BINARY and set(values) <= {0.0, 1.0}:
                low, high = wilson(sum(values), len(values)); method = "wilson"
            else:
                low, high = bootstrap_mean(values, rng, resamples); method = "bootstrap"
            rows[name] = {"mean": mean, "ci95": [low, high], "n": len(values), "method": method}
        summary["stages"][stage] = rows
        recall = _values(pooled, "retrieval_recall_at_k")
        chance = _values(pooled, "retrieval_recall_at_k_chance")
        if stage != "E0" and recall and len(chance) == len(recall):
            differences = [a - b for a, b in zip(recall, chance)]
            summary["chance"][stage] = {"recall": statistics.fmean(recall), "chance": statistics.fmean(chance), "difference_ci95": list(bootstrap_mean(differences, rng, resamples)), "n": len(recall)}
    for first, second in PAIRS:
        for metric_a, metric_b in PAIRED_METRICS:
            if metric_a != metric_b and first != "E0":
                continue  # the redaction-aware variant is only compared with E0's plain score
            per_run = []
            differences_by_question: dict[int, list[float]] = {}
            for index, run in enumerate(runs):
                a_records, b_records = run.get(first), run.get(second)
                if not a_records or not b_records or len(a_records) != len(b_records):
                    continue
                a = [record.get(metric_a) for record in a_records]
                b = [record.get(metric_b) for record in b_records]
                if any(value is None for value in a + b):
                    continue
                both = sum(1 for x, y in zip(a, b) if x and y)
                only_a = sum(1 for x, y in zip(a, b) if x and not y)
                only_b = sum(1 for x, y in zip(a, b) if y and not x)
                per_run.append({"run": index + 1, "n": len(a), "both_correct": both, "only_first": only_a, "only_second": only_b, "mcnemar_p": mcnemar_exact(only_a, only_b)})
                for position, (x, y) in enumerate(zip(a, b)):
                    differences_by_question.setdefault(position, []).append(float(y) - float(x))
            if not per_run:
                continue
            question_means = [statistics.fmean(values) for values in differences_by_question.values()]
            summary["paired"].append({
                "first": first, "second": second, "metric_first": metric_a, "metric_second": metric_b,
                "mean_difference": statistics.fmean(question_means), "difference_ci95": list(bootstrap_mean(question_means, rng, resamples)),
                "questions": len(question_means), "per_run": per_run,
            })
    return summary


def _fmt(value: float) -> str:
    return "–" if value is None or (isinstance(value, float) and math.isnan(value)) else f"{value:.3f}"


def markdown(summary: dict) -> str:
    lines = [f"# Stagewise confidence intervals and paired tests ({summary['runs']} runs pooled)", "",
             "95% CIs: Wilson for 0/1 metrics, percentile bootstrap otherwise. Repeats of the same questions are pooled, so the",
             "intervals treat question x run as the unit; the paired bootstrap below resamples questions instead.", ""]
    names = BINARY + CONTINUOUS
    lines += ["| Stage | " + " | ".join(names) + " |", "|---|" + "---:|" * len(names)]
    for stage, rows in summary["stages"].items():
        cells = []
        for name in names:
            row = rows.get(name)
            cells.append("–" if row is None else f"{_fmt(row['mean'])} [{_fmt(row['ci95'][0])}, {_fmt(row['ci95'][1])}] (n={row['n']})")
        lines.append(f"| {stage} | " + " | ".join(cells) + " |")
    if summary["chance"]:
        lines += ["", "## Recall@k vs a random ranking", "", "| Stage | Recall@k | Chance | Difference 95% CI | n |", "|---|---:|---:|---|---:|"]
        for stage, row in summary["chance"].items():
            lines.append(f"| {stage} | {_fmt(row['recall'])} | {_fmt(row['chance'])} | [{_fmt(row['difference_ci95'][0])}, {_fmt(row['difference_ci95'][1])}] | {row['n']} |")
    if summary["paired"]:
        lines += ["", "## Paired comparisons on the same questions", "",
                  "| Comparison | Metric | Mean difference (second − first) | 95% CI (question bootstrap) | McNemar p per run (only first / only second) |",
                  "|---|---|---:|---|---|"]
        for row in summary["paired"]:
            runs = "; ".join(f"r{item['run']}: p={item['mcnemar_p']:.3g} ({item['only_first']}/{item['only_second']})" for item in row["per_run"])
            metric = row["metric_first"] if row["metric_first"] == row["metric_second"] else f"{row['metric_first']} vs {row['metric_second']}"
            lines.append(f"| {row['first']} vs {row['second']} | {metric} | {row['mean_difference']:+.3f} | [{_fmt(row['difference_ci95'][0])}, {_fmt(row['difference_ci95'][1])}] | {runs} |")
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folders", nargs="+", type=Path)
    parser.add_argument("--dataset", default="enron")
    parser.add_argument("--resamples", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, help="Output path without extension.")
    args = parser.parse_args(argv)
    runs = [load_run(folder, args.dataset) for folder in args.folders]
    summary = analyse(runs, args.resamples, args.seed)
    text = markdown(summary)
    if args.output is not None:
        base = args.output
    else:
        names = [folder.name for folder in args.folders]
        prefix = names[0]
        for name in names[1:]:
            while not name.startswith(prefix):
                prefix = prefix[:-1]
        base = args.folders[0].parent / ((prefix.rstrip("-_r") or "stagewise") + "-significance")
    base.with_suffix(".md").write_text(text, encoding="utf-8")
    base.with_suffix(".json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(text)
    print(f"Wrote {base.with_suffix('.md')} and {base.with_suffix('.json')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
