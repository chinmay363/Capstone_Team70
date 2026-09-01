"""Summarize pytest JUnit and coverage.py artifacts without running tests."""

from __future__ import annotations

import argparse
import csv
import json
import xml.etree.ElementTree as element_tree
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable, Sequence


_CATEGORY_PREFIXES = (
    ("tests/unit/", "unit"),
    ("tests/integration/", "integration_provider"),
    ("tests/security/", "security"),
    ("tests/evaluation/", "evaluation"),
    ("tests/datasets/", "dataset"),
    ("tests/regression/", "regression"),
)

_MODULE_PATHS: dict[str, tuple[str, ...]] = {
    "IAM / PIP / PDP / PEP": ("hp_rag/identity/", "hp_rag/policy/"),
    "KMA / CP-ABE": ("hp_rag/key_management/", "hp_rag/security/encryption/openabe.py", "hp_rag/security/encryption/policy_translation.py"),
    "Encrypted storage / MinIO": ("hp_rag/security/encryption/storage.py",),
    "Differential privacy / OpenDP": ("hp_rag/privacy/budgets.py", "hp_rag/privacy/configuration.py", "hp_rag/privacy/opendp_provider.py", "hp_rag/privacy/protected_embedding.py", "hp_rag/privacy/service.py"),
    "Protected FAISS / retrieval": ("hp_rag/retrieval/",),
    "CKKS / TenSEAL": ("hp_rag/security/homomorphic/",),
    "Authorized generation / Ollama": ("hp_rag/generation/ollama.py", "hp_rag/generation/service.py", "hp_rag/generation/calculation/"),
    "PPRG / output privacy": ("hp_rag/generation/privacy.py", "hp_rag/privacy/output.py"),
    "Audit / monitoring": ("hp_rag/audit/",),
    "Lifecycle / revocation / deletion": ("hp_rag/lifecycle/",),
    "Enron baseline / evaluation": ("baselines/enron/", "evaluation/enron/"),
    "FinanceBench baseline / evaluation": ("baselines/financebench/", "evaluation/financebench/"),
    "Stagewise evaluation": ("evaluation/stagewise/",),
    "Experiment workloads": ("experiments/",),
}

_MODULE_TESTS: dict[str, tuple[str, ...]] = {
    "IAM / PIP / PDP / PEP": ("tests/security/test_iam.py", "tests/security/test_policy.py"),
    "KMA / CP-ABE": ("tests/security/test_kma.py", "tests/integration/test_openabe_envelope.py"),
    "Encrypted storage / MinIO": ("tests/security/test_encrypted_storage.py", "tests/integration/test_minio_integration.py"),
    "Differential privacy / OpenDP": ("tests/security/test_privacy.py",),
    "Protected FAISS / retrieval": ("tests/security/test_vector_index.py", "tests/security/test_query_protection.py", "tests/unit/test_hybrid_retrieval.py"),
    "CKKS / TenSEAL": ("tests/security/test_he.py",),
    "Authorized generation / Ollama": ("tests/unit/test_generation.py", "tests/integration/test_ollama_generation_integration.py"),
    "PPRG / output privacy": ("tests/security/test_response_privacy.py",),
    "Audit / monitoring": ("tests/security/test_audit.py",),
    "Lifecycle / revocation / deletion": ("tests/security/test_continual_learning.py", "tests/security/test_deletion.py"),
    "Enron baseline / evaluation": ("tests/evaluation/test_baseline_rag.py",),
    "FinanceBench baseline / evaluation": ("tests/evaluation/test_financebench_baseline_pipeline.py", "tests/evaluation/test_financebench_evaluation.py", "tests/datasets/test_financebench.py"),
    "Stagewise evaluation": ("tests/evaluation/test_stagewise_evaluation.py", "tests/evaluation/test_stagewise_module_benchmarks.py"),
    "Experiment workloads": ("tests/evaluation/test_ablations.py", "tests/evaluation/test_performance_experiments.py"),
}


def _percent(covered: int, total: int) -> float | None:
    return round(100 * covered / total, 2) if total else None


def _matches(path: str, patterns: Iterable[str]) -> bool:
    return any(path == pattern or path.startswith(pattern) for pattern in patterns)


def _case_path(case: element_tree.Element) -> str:
    file_name = case.get("file")
    if file_name:
        return file_name.replace("\\", "/")
    class_name = case.get("classname", "")
    if class_name.startswith("tests."):
        return class_name.replace(".", "/") + ".py"
    return class_name.replace(".", "/")


def parse_junit(path: Path) -> dict[str, Any]:
    root = element_tree.parse(path).getroot()
    cases = tuple(root.iter("testcase"))
    counts = {"passed": 0, "failed": 0, "skipped": 0, "errors": 0}
    category_counts: dict[str, int] = defaultdict(int)
    subcategory_counts: dict[str, int] = defaultdict(int)
    module_test_counts: dict[str, int] = defaultdict(int)
    durations: list[dict[str, Any]] = []
    for case in cases:
        if case.find("failure") is not None:
            status = "failed"
        elif case.find("error") is not None:
            status = "errors"
        elif case.find("skipped") is not None:
            status = "skipped"
        else:
            status = "passed"
        counts[status] += 1
        case_path = _case_path(case)
        category = next((name for prefix, name in _CATEGORY_PREFIXES if case_path.startswith(prefix)), None)
        if category:
            category_counts[category] += 1
        if case_path.startswith("tests/integration/"):
            subcategory_counts["provider_opt_in"] += 1
        if case_path in _MODULE_TESTS["Stagewise evaluation"]:
            subcategory_counts["stagewise"] += 1
        for module, paths in _MODULE_TESTS.items():
            if case_path in paths:
                module_test_counts[module] += 1
        try:
            duration = float(case.get("time", "0"))
        except ValueError:
            duration = 0.0
        durations.append({"node": f"{case.get('classname', '')}::{case.get('name', '')}".strip(":"), "path": case_path, "seconds": round(duration, 6), "status": status})
    executed = counts["passed"] + counts["failed"] + counts["errors"]
    try:
        total_seconds = float(root.get("time", ""))
    except ValueError:
        total_seconds = sum(item["seconds"] for item in durations)
    return {
        "tests": {"collected": len(cases), **counts, "executed": executed, "pass_rate": _percent(counts["passed"], executed)},
        "timing": {"total_test_time_seconds": round(total_seconds, 6), "slowest_tests": sorted(durations, key=lambda item: item["seconds"], reverse=True)[:20]},
        "categories": dict(sorted(category_counts.items())),
        "subcategories": dict(sorted(subcategory_counts.items())),
        "module_test_counts": dict(module_test_counts),
    }


def _file_counts(file_data: dict[str, Any]) -> dict[str, int]:
    summary = file_data["summary"]
    statements_total = int(summary.get("num_statements", 0))
    statements_missed = int(summary.get("missing_lines", statements_total - int(summary.get("covered_lines", 0))))
    branches_total = int(summary.get("num_branches", 0))
    branches_missed = int(summary.get("missing_branches", branches_total - int(summary.get("covered_branches", 0))))
    missing = {tuple(item) for item in file_data.get("missing_branches", ())}
    executed = {tuple(item) for item in file_data.get("executed_branches", ())}
    partial = len({line for line, _destination in missing} & {line for line, _destination in executed})
    return {"statements_total": statements_total, "statements_missed": statements_missed, "branches_total": branches_total, "branches_missed": branches_missed, "partial_branches": partial}


def parse_coverage(path: Path, module_test_counts: dict[str, int]) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    meta = payload.get("meta", {})
    if meta.get("branch_coverage") is not True:
        raise ValueError("Coverage JSON does not confirm branch_coverage=true.")
    files = payload.get("files")
    if not isinstance(files, dict):
        raise ValueError("Coverage JSON does not contain file data.")
    totals = {"statements_total": 0, "statements_missed": 0, "branches_total": 0, "branches_missed": 0, "partial_branches": 0}
    missing_statements: dict[str, list[int]] = {}
    missing_branches: dict[str, list[list[int]]] = {}
    normalized_files: dict[str, dict[str, Any]] = {}
    for raw_path, file_data in files.items():
        normalized = raw_path.replace("\\", "/")
        counts = _file_counts(file_data)
        normalized_files[normalized] = {"data": file_data, "counts": counts}
        for name, value in counts.items():
            totals[name] += value
        if file_data.get("missing_lines"):
            missing_statements[normalized] = list(file_data["missing_lines"])
        if file_data.get("missing_branches"):
            missing_branches[normalized] = [list(item) for item in file_data["missing_branches"]]
    coverage = {
        "branch_coverage_enabled": True,
        **totals,
        "statement_percent": _percent(totals["statements_total"] - totals["statements_missed"], totals["statements_total"]),
        "branch_percent": _percent(totals["branches_total"] - totals["branches_missed"], totals["branches_total"]),
        "missing_statements": missing_statements,
        "missing_branches": missing_branches,
    }
    modules = []
    for module, patterns in _MODULE_PATHS.items():
        selected = [entry["counts"] for file_name, entry in normalized_files.items() if _matches(file_name, patterns)]
        if not selected:
            continue
        values = {name: sum(item[name] for item in selected) for name in totals}
        modules.append({
            "module": module,
            "files": len(selected),
            "direct_test_count": module_test_counts.get(module, 0),
            **values,
            "statement_percent": _percent(values["statements_total"] - values["statements_missed"], values["statements_total"]),
            "branch_percent": _percent(values["branches_total"] - values["branches_missed"], values["branches_total"]),
        })
    return {"coverage": coverage, "modules": modules}


def build_summary(coverage_path: Path, junit_path: Path) -> dict[str, Any]:
    junit = parse_junit(junit_path)
    coverage = parse_coverage(coverage_path, junit["module_test_counts"])
    return {"schema_version": 1, "tests": junit["tests"], "timing": junit["timing"], "test_categories": junit["categories"], "test_subcategories": junit["subcategories"], **coverage}


def _format_percent(value: float | None) -> str:
    return "N/A" if value is None else f"{value:.2f}%"


def write_summary(summary: dict[str, Any], output_dir: Path) -> tuple[Path, Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "testing_summary.json"
    csv_path = output_dir / "testing_summary.csv"
    markdown_path = output_dir / "testing_summary.md"
    json_path.write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    fields = ("module", "files", "direct_test_count", "statements_total", "statements_missed", "statement_percent", "branches_total", "branches_missed", "branch_percent", "partial_branches")
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader(); writer.writerows(summary["modules"])
    tests, coverage, timing = summary["tests"], summary["coverage"], summary["timing"]
    lines = [
        "# Software Testing Summary", "",
        "This report covers software tests and code coverage only; it does not contain RAG benchmark metrics.", "",
        "## Test execution", "",
        "| Collected | Passed | Failed | Skipped | Errors | Executed | Executed-test pass rate | Runtime |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
        f"| {tests['collected']} | {tests['passed']} | {tests['failed']} | {tests['skipped']} | {tests['errors']} | {tests['executed']} | {_format_percent(tests['pass_rate'])} | {timing['total_test_time_seconds']:.2f}s |", "",
        "## Test categories", "",
        "| Category | Tests |", "|---|---:|",
    ]
    for category, count in summary["test_categories"].items():
        lines.append(f"| {category} | {count} |")
    for category, count in summary["test_subcategories"].items():
        lines.append(f"| {category} (overlapping) | {count} |")
    lines.extend([
        "", "## Coverage", "",
        "| Statement coverage | Branch coverage | Statements missed | Branches missed | Partial branch points |",
        "|---:|---:|---:|---:|---:|",
        f"| {_format_percent(coverage['statement_percent'])} | {_format_percent(coverage['branch_percent'])} | {coverage['statements_missed']} / {coverage['statements_total']} | {coverage['branches_missed']} / {coverage['branches_total']} | {coverage['partial_branches']} |", "",
        "## Module coverage", "",
        "| Module | Direct tests | Statement coverage | Branch coverage | Status |",
        "|---|---:|---:|---:|---|",
    ])
    for module in summary["modules"]:
        status = "Pass" if module["direct_test_count"] else "No direct test-file mapping"
        lines.append(f"| {module['module']} | {module['direct_test_count']} | {_format_percent(module['statement_percent'])} | {_format_percent(module['branch_percent'])} | {status} |")
    lines.extend(["", "## Slowest tests", "", "| Test | Seconds | Status |", "|---|---:|---|"])
    for item in timing["slowest_tests"]:
        lines.append(f"| `{item['node']}` | {item['seconds']:.3f} | {item['status']} |")
    markdown_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return json_path, csv_path, markdown_path


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Summarize coverage.py and pytest JUnit test artifacts.")
    parser.add_argument("--coverage", type=Path, default=Path("coverage.json"))
    parser.add_argument("--junit", type=Path, default=Path("test-results.xml"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/testing"))
    args = parser.parse_args(argv)
    for path in (args.coverage, args.junit):
        if not path.is_file():
            parser.error(f"Required input artifact does not exist: {path}")
    for path in write_summary(build_summary(args.coverage, args.junit), args.output_dir):
        print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
