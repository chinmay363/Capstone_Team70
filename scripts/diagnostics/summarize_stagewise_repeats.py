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

# Second table: the leakage, access-control and cost-breakdown metrics (printed
# only when at least one run reports them, e.g. a multi-user run).
EXTRA_COLUMNS = (
    ("retrieval_recall_at_k_chance", "Recall@5 by chance"),
    ("cross_user_candidates_per_query", "Other-mailbox docs in top-k"),
    ("unauthorized_denial_rate", "PEP denial (probe)"),
    ("pdp_bypass_denied_by_cpabe_rate", "CP-ABE denial (PDP bypassed)"),
    ("unauthorized_plaintext_exposure_rate", "Unauthorized exposure"),
    ("sensitive_information_leakage_rate", "PII leak after PPRG"),
    ("raw_output_pii_exposure_rate", "PII in raw LLM output"),
    ("context_reconstruction_latency_seconds", "Authz + decrypt s"),
    ("llm_latency_seconds", "LLM s"),
    ("pprg_latency_seconds", "PPRG s"),
    ("decrypted_items_per_query", "Chunks decrypted"),
)

# Checks behind specific paper claims (CKKS fidelity, DP distortion, policy
# matrix, attacks, PPRG false positives, lifecycle, audit).
CLAIM_COLUMNS = (
    ("ckks_score_mae", "CKKS score MAE"),
    ("ckks_top_k_agreement", "CKKS top-k = plaintext"),
    ("dp_top_k_overlap", "DP top-k overlap"),
    ("embedding_cosine_similarity", "DP cosine"),
    ("policy_decision_correctness", "Policy matrix correct"),
    ("adversarial_extraction_success_rate", "Attack success (released)"),
    ("attack_raw_success_rate", "Attack success (raw)"),
    ("pprg_false_positive_block_rate", "PPRG false block"),
    ("post_deletion_retrieval_rate", "Retrieved after delete"),
    ("superseded_version_retrieval_rate", "Old version retrieved"),
    ("tamper_detection_rate", "Tamper detected"),
    ("audit_event_coverage", "Audit coverage"),
    ("latency_p95_seconds", "p95 latency s"),
)


# The independent E0 baseline reports latency under its own names.
FALLBACKS = {
    "retrieval_latency_seconds": ("latency_retrieval_mean_s",),
    "end_to_end_latency_seconds": ("latency_end_to_end_mean_s",),
}


def collect(folders: list[Path], dataset: str = "enron") -> dict[str, dict[str, list[float]]]:
    values: dict[str, dict[str, list[float]]] = {stage: {name: [] for name, _ in COLUMNS + EXTRA_COLUMNS + CLAIM_COLUMNS} for stage in STAGES}
    for folder in folders:
        for stage in STAGES:
            path = folder / dataset / f"{stage}.json"
            if not path.is_file():
                continue
            artifact = json.loads(path.read_text(encoding="utf-8"))
            if artifact.get("run_status") != "COMPLETED":
                continue
            for name, _ in COLUMNS + EXTRA_COLUMNS + CLAIM_COLUMNS:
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
    if any(values[stage][name] for stage in STAGES for name, _ in EXTRA_COLUMNS):
        lines += ["", "## Leakage, access control and cost breakdown", "",
                  "| Stage | " + " | ".join(label for _, label in EXTRA_COLUMNS) + " |",
                  "|---|" + "---:|" * len(EXTRA_COLUMNS)]
        for stage in STAGES:
            lines.append(f"| {stage} | " + " | ".join(cell(values[stage][name]) for name, _ in EXTRA_COLUMNS) + " |")
    if any(values[stage][name] for stage in STAGES for name, _ in CLAIM_COLUMNS):
        lines += ["", "## Claim checks", "",
                  "| Stage | " + " | ".join(label for _, label in CLAIM_COLUMNS) + " |",
                  "|---|" + "---:|" * len(CLAIM_COLUMNS)]
        for stage in STAGES:
            lines.append(f"| {stage} | " + " | ".join(cell(values[stage][name]) for name, _ in CLAIM_COLUMNS) + " |")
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
