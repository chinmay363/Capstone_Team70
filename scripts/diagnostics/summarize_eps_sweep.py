"""Privacy-vs-utility table for an output-DP epsilon sweep of the E4 stage.

Usage:
    python scripts/diagnostics/summarize_eps_sweep.py --baseline results/stagewise/final-n30-v6 --sweep results/stagewise/eps-sweep-n30
Reads <baseline>-r*/ (output epsilon 1, the main run) and <sweep>-eps<E>-r*/ folders,
writes <sweep>-summary.md and prints it.
"""
from __future__ import annotations

import argparse
import importlib.util
import math
import re
import sys
from pathlib import Path

_SPEC = importlib.util.spec_from_file_location("summarize_stagewise_repeats", Path(__file__).with_name("summarize_stagewise_repeats.py"))
_repeats = importlib.util.module_from_spec(_SPEC)
sys.modules["summarize_stagewise_repeats"] = _repeats
_SPEC.loader.exec_module(_repeats)  # type: ignore[union-attr]

COLUMNS = (
    ("legitimate_answer_retention_rate", "Released"),
    ("answer_fact_accuracy_redaction_aware", "Key-fact acc (redaction-aware)"),
    ("answer_fact_accuracy_released_redaction_aware", "Key-fact acc (released)"),
    ("answer_token_f1", "F1 (all)"),
    ("end_to_end_latency_seconds", "End-to-end s"),
)


def _folders(prefix: Path) -> list[Path]:
    return sorted(path for path in prefix.parent.glob(prefix.name + "-r*") if path.is_dir() and re.fullmatch(r".*-r\d+", path.name))


def sweep_points(baseline: Path | None, sweep: Path, baseline_epsilon: float = 1.0) -> dict[float, list[Path]]:
    points: dict[float, list[Path]] = {}
    if baseline is not None and _folders(baseline):
        points[baseline_epsilon] = _folders(baseline)
    for path in sweep.parent.glob(sweep.name + "-eps*-r*"):
        match = re.fullmatch(re.escape(sweep.name) + r"-eps([0-9.]+)-r\d+", path.name)
        if match and path.is_dir():
            points.setdefault(float(match.group(1)), []).append(path)
    return dict(sorted(points.items()))


def markdown(points: dict[float, list[Path]], stage: str = "E4", title: str = "Output-DP epsilon sweep") -> str:
    lines = [f"# {title} ({stage}), mean ± sd over runs", "",
             "| Output ε | Expected release | " + " | ".join(label for _, label in COLUMNS) + " | n runs |",
             "|---:|---:|" + "---:|" * (len(COLUMNS) + 1)]
    for epsilon, folders in points.items():
        values = _repeats.collect(sorted(folders))[stage]
        cells = [_repeats.cell(values.get(name, [])) if name in values else "–" for name, _ in COLUMNS]
        expected = 1.0 / (1.0 + math.exp(-epsilon))
        lines.append(f"| {epsilon:g} | {expected:.3f} | " + " | ".join(cells) + f" | {len(folders)} |")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, help="Prefix of the main run folders.")
    parser.add_argument("--baseline-epsilon", type=float, default=1.0, help="Output epsilon the baseline runs used (default 1; the v7 main run used 3).")
    parser.add_argument("--title", default="Output-DP epsilon sweep", help="Table title, e.g. 'Neighbour context (top 2)' for a neighbours run.")
    parser.add_argument("--sweep", type=Path, required=True, help="Prefix of the sweep folders.")
    args = parser.parse_args(argv)
    points = sweep_points(args.baseline, args.sweep, args.baseline_epsilon)
    if not points:
        print("No sweep folders found.")
        return 1
    text = markdown(points, title=args.title)
    output = args.sweep.parent / f"{args.sweep.name}-summary.md"
    output.write_text(text, encoding="utf-8")
    print(text)
    print(f"Wrote {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
