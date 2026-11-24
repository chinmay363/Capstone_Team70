"""Re-score saved stagewise outputs for the round-1 review (scores only, no e-mail text).

What it reports (all paired on the same questions, differences = later stage minus baseline):
  1. E0, E0-F, E0-F256 under the SAME redaction-aware rule as E4/E5
     (answer passed through the PPRG sanitizer, gold passed through the same sanitizer).
  2. E4/E5 redaction-aware accuracy with the release gate OFF
     (a gate-withheld answer is replaced by what PPRG would have released).
  3. Raw-vs-raw key-fact accuracy (E0 raw vs E4/E5 raw model output, before PPRG).
  4. Where E5 loses answers E0 got right: withheld by gate / blocked / no source / released but wrong.
  5. Recall@5 of E3, E4, E5 vs E0 (exact McNemar + paired bootstrap CI).
  6. Size of each asker's eligible pool (chunks) at E3.

Usage, from the repo root on the eval machine (same venv as the runs):
  python scripts/diagnostics/review_rescore.py results/stagewise/big-20k-n300-r1 \
      --e0f results/stagewise/big-20k-n300-r1-e0f [--e0f256 <folder of the 256-word-chunk E0-F run>]
The run folder must hold enron/E4_answers.jsonl and enron/E5_answers.jsonl
(written when the run used HP_RAG_EVAL_LOG_ANSWERS=1). Nothing from those files is printed.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import random
import statistics
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
_spec = importlib.util.spec_from_file_location("sig", ROOT / "scripts/diagnostics/stagewise_significance.py")
sig = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(sig)

from evaluation.enron import scoring  # noqa: E402
from experiments.hp_rag.workload import _redacted_gold, _sanitize_like_pprg  # noqa: E402
from hp_rag.generation.privacy import OutputSanitizer  # noqa: E402

SANITIZER = OutputSanitizer(4000)  # same limit as the run's OutputPrivacyConfiguration
RNG = random.Random(0)


def kf(answer, gold, question):
    return float(scoring.is_correct_key_fact(answer or "", gold, question))


def e0_answers(folder: Path):
    """manifest-ordered list of (question, gold, answer) for an E0 run folder."""
    artifact = json.loads((folder / "enron" / "E0.json").read_text(encoding="utf-8"))
    source = Path(artifact["source_artifacts"][0])
    if not source.is_absolute() and not source.is_file():
        source = ROOT / source
    payload = json.loads(source.read_text(encoding="utf-8"))
    by_id = {}
    for r in payload.get("records", []):
        qid = sig.question_id(r["gold_doc_id"], r.get("user_id", ""), r["question"], r["gold_answer"])
        by_id[qid] = (r["question"], r["gold_answer"], r["answer"])
    order = artifact["manifest"]["question_ids"]
    missing = [q for q in order if q not in by_id]
    if missing:
        sys.exit(f"{folder}: {len(missing)} manifest questions missing from E0 records")
    return [by_id[q] for q in order]


def stage_answers(folder: Path, stage: str):
    """item_index -> last logged entry for that question (attack rows skipped)."""
    path = folder / "enron" / f"{stage}_answers.jsonl"
    if not path.is_file():
        return None
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if "attack_id" in row or "item_index" not in row:
            continue
        out[int(row["item_index"])] = row
    return out


def boot(diffs, n=5000):
    means = sorted(statistics.fmean(RNG.choices(diffs, k=len(diffs))) for _ in range(n))
    return means[int(0.025 * n)], means[int(0.975 * n) - 1]


def compare(label, base, other):
    """paired 0/1 lists; prints means, difference (other - base), CI and exact McNemar."""
    assert len(base) == len(other)
    b = sum(1 for x, y in zip(base, other) if x == 1 and y == 0)
    c = sum(1 for x, y in zip(base, other) if x == 0 and y == 1)
    d = [y - x for x, y in zip(base, other)]
    lo, hi = boot(d)
    print(f"  {label:<46} base {statistics.fmean(base):.3f}  other {statistics.fmean(other):.3f}  "
          f"diff {statistics.fmean(d):+.3f}  CI [{lo:+.3f}, {hi:+.3f}]  McNemar p={sig.mcnemar_exact(b, c):.3f}  (b={b}, c={c}, n={len(d)})")


def e0_scores(rows):
    raw = [kf(a, g, q) for q, g, a in rows]
    ra = [kf(_sanitize_like_pprg(a, SANITIZER), _redacted_gold(g), q) for q, g, a in rows]
    return raw, ra


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path)
    ap.add_argument("--e0f", type=Path)
    ap.add_argument("--e0f256", type=Path)
    args = ap.parse_args()

    e0 = e0_answers(args.run)
    n = len(e0)
    e0_raw, e0_ra = e0_scores(e0)
    print(f"Run: {args.run}  ({n} questions)\n")
    print("1) Baselines under the same redaction-aware rule (answer and gold both sanitized)")
    print(f"  E0      raw {statistics.fmean(e0_raw):.3f}   redaction-aware {statistics.fmean(e0_ra):.3f}")
    extra = {}
    for name, folder in (("E0-F", args.e0f), ("E0-F256", args.e0f256)):
        if folder:
            rows = e0_answers(folder)
            if [r[0] for r in rows] != [r[0] for r in e0]:
                print(f"  {name}: question order differs from the run; skipped"); continue
            extra[name] = e0_scores(rows)
            print(f"  {name:<7} raw {statistics.fmean(extra[name][0]):.3f}   redaction-aware {statistics.fmean(extra[name][1]):.3f}")

    stages = sig.load_run(args.run)
    for st in ("E4", "E5"):
        log = stage_answers(args.run, st)
        if log is None:
            print(f"\n{st}: no {st}_answers.jsonl; skipped"); continue
        if len(log) != n:
            print(f"\n{st}: {len(log)} logged answers for {n} questions; skipped"); continue
        mismatched = sum(1 for i in range(n) if log[i]["question"] != e0[i][0])
        ra, ra_gate_off, raw_kf, outcome = [], [], [], []
        for i in range(n):
            row, (q, g, _a) = log[i], e0[i]
            gold_r = _redacted_gold(g)
            out = row.get("release_outcome") or "none"
            final = row.get("final_answer") or ""
            raw = row.get("raw_model_output")
            ra.append(kf(final if out == "released" else "", gold_r, q))
            passed = final if out == "released" else (_sanitize_like_pprg(raw, SANITIZER) if out == "withheld_by_privacy_gate" else "")
            ra_gate_off.append(kf(passed, gold_r, q))
            raw_kf.append(kf(raw, g, q) if raw is not None else 0.0)
            outcome.append(out)
        print(f"\n{st}  (question text mismatches vs E0: {mismatched})")
        print(f"  outcomes: {dict(Counter(outcome))}")
        print(f"  redaction-aware {statistics.fmean(ra):.3f}   gate off {statistics.fmean(ra_gate_off):.3f}   raw model output {statistics.fmean(raw_kf):.3f}")
        print("2-3) Paired comparisons")
        compare(f"{st} RA vs E0 RA (matched rule)", e0_ra, ra)
        compare(f"{st} RA gate-off vs E0 RA (matched rule)", e0_ra, ra_gate_off)
        compare(f"{st} raw output vs E0 raw", e0_raw, raw_kf)
        for name, (x_raw, x_ra) in extra.items():
            compare(f"{st} RA vs {name} RA (matched rule)", x_ra, ra)
            compare(f"{st} RA gate-off vs {name} RA", x_ra, ra_gate_off)
        lost = Counter(outcome[i] if outcome[i] != "released" else "released_but_wrong"
                       for i in range(n) if e0_ra[i] == 1 and ra[i] == 0)
        print(f"4) E0-right / {st}-wrong (matched rule), by outcome: {dict(lost)}")

    print("\n5) Recall@5 vs E0")
    base = stages.get("E0")
    for st in ("E3", "E4", "E5"):
        if base and st in stages and len(stages[st]) == len(base):
            compare(f"{st} vs E0 recall", [r["retrieval_recall_at_k"] for r in base], [float(r["retrieval_recall_at_k"]) for r in stages[st]])
    if "E3" in stages:
        pools = sorted(r["ranked_pool_size"] for r in stages["E3"] if r.get("ranked_pool_size") is not None)
        if pools:
            print(f"\n6) Eligible chunks per question at E3: median {statistics.median(pools)}, "
                  f"min {pools[0]}, max {pools[-1]}, mean {statistics.fmean(pools):.1f}")


if __name__ == "__main__":
    main()
