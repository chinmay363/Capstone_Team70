"""Read-only validation and metric expansion for historical baseline runs."""

from __future__ import annotations

import argparse
import json
import os

from baselines.enron_rag import config
from evaluation.enron.metrics import EvaluationSuite, rank_metrics


def _load_content_ids() -> dict[str, str]:
    if not os.path.exists(config.CONTENT_CLUSTERS_PATH):
        return {}
    with open(config.CONTENT_CLUSTERS_PATH, "r", encoding="utf-8") as handle:
        return json.load(handle)


def analyze(path: str, content_ids: dict[str, str] | None = None) -> dict:
    """Return metrics for a result file without altering it."""
    with open(path, "r", encoding="utf-8") as handle:
        data = json.load(handle)
    records = data.get("records", [])
    if not records:
        raise ValueError("The results file has no records to analyze.")
    if data.get("summary", {}).get("n") not in (None, len(records)):
        raise ValueError("The summary sample size does not match the stored records.")

    content_ids = content_ids if content_ids is not None else _load_content_ids()
    enriched = []
    for record in records:
        copied = dict(record)
        gold = content_ids.get(record["gold_doc_id"], record["gold_doc_id"])
        rank = next(
            (position for position, doc_id in enumerate(record["retrieved_doc_ids"], start=1)
             if content_ids.get(doc_id, doc_id) == gold),
            None,
        )
        copied.update(rank_metrics(rank, config.TOP_K))
        enriched.append(copied)

    results = EvaluationSuite().evaluate(enriched)
    return {
        "source_results": os.path.abspath(path),
        "source_run_name": data.get("summary", {}).get("run_name"),
        "sample_size": len(enriched),
        "read_only": True,
        "metrics": [result.as_dict() for result in results],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Read and validate a baseline result file without modifying it.")
    parser.add_argument("--results", required=True, help="Existing baseline results JSON.")
    args = parser.parse_args()
    print(json.dumps(analyze(args.results), indent=2, sort_keys=True))
