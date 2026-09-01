from __future__ import annotations

import json
from pathlib import Path

from evaluation.testing.summarize import build_summary, main


def _write_artifacts(root: Path) -> tuple[Path, Path]:
    coverage = root / "coverage.json"
    junit = root / "test-results.xml"
    coverage.write_text(json.dumps({
        "meta": {"branch_coverage": True},
        "files": {
            "hp_rag/identity/service.py": {
                "summary": {"num_statements": 10, "covered_lines": 8, "missing_lines": 2, "num_branches": 4, "covered_branches": 2, "missing_branches": 2},
                "missing_lines": [10, 11], "executed_branches": [[5, 6], [7, 8]], "missing_branches": [[5, 9], [7, 10]],
            },
            "baselines/financebench/runner.py": {
                "summary": {"num_statements": 5, "covered_lines": 5, "missing_lines": 0, "num_branches": 0, "covered_branches": 0, "missing_branches": 0},
                "missing_lines": [], "executed_branches": [], "missing_branches": [],
            },
        },
    }), encoding="utf-8")
    junit.write_text(
        "<testsuites time=\"4.5\"><testsuite><testcase classname=\"tests.security.test_iam\" name=\"ok\" time=\"1.5\"/>"
        "<testcase classname=\"tests.integration.test_minio_integration\" name=\"skip\" time=\"1.0\"><skipped/></testcase>"
        "<testcase classname=\"tests.evaluation.test_financebench_evaluation\" name=\"fail\" time=\"2.0\"><failure/></testcase>"
        "<testcase classname=\"tests.unit.test_embeddings\" name=\"error\" time=\"0.0\"><error/></testcase></testsuite></testsuites>",
        encoding="utf-8",
    )
    return coverage, junit


def test_testing_metrics_summary_keeps_skips_out_of_executed_pass_rate(tmp_path: Path):
    coverage, junit = _write_artifacts(tmp_path)
    summary = build_summary(coverage, junit)
    assert summary["tests"] == {"collected": 4, "passed": 1, "failed": 1, "skipped": 1, "errors": 1, "executed": 3, "pass_rate": 33.33}
    assert summary["coverage"]["statement_percent"] == 86.67
    assert summary["coverage"]["branch_percent"] == 50.0
    assert summary["coverage"]["partial_branches"] == 2
    assert summary["test_categories"] == {"evaluation": 1, "integration_provider": 1, "security": 1, "unit": 1}
    assert summary["test_subcategories"] == {"provider_opt_in": 1}


def test_testing_metrics_script_writes_json_csv_and_markdown(tmp_path: Path):
    coverage, junit = _write_artifacts(tmp_path)
    output = tmp_path / "results"
    assert main(["--coverage", str(coverage), "--junit", str(junit), "--output-dir", str(output)]) == 0
    assert json.loads((output / "testing_summary.json").read_text(encoding="utf-8"))["coverage"]["branches_total"] == 4
    assert "Software Testing Summary" in (output / "testing_summary.md").read_text(encoding="utf-8")
    assert (output / "testing_summary.csv").is_file()


def test_testing_metrics_rejects_line_only_coverage_json(tmp_path: Path):
    coverage, junit = _write_artifacts(tmp_path)
    payload = json.loads(coverage.read_text(encoding="utf-8")); payload["meta"]["branch_coverage"] = False
    coverage.write_text(json.dumps(payload), encoding="utf-8")
    try:
        build_summary(coverage, junit)
        assert False, "branch coverage must be explicit"
    except ValueError as exc:
        assert "branch_coverage" in str(exc)
