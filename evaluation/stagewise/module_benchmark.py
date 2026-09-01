"""Focused module benchmark CLI with dry-run and fixture-input support."""
from __future__ import annotations
import argparse, importlib, json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence
from evaluation.stagewise.benchmarks import access_control_benchmark, audit_benchmark, dp_benchmark, ckks_benchmark, pprg_benchmark, deletion_benchmark
from evaluation.stagewise.live import LiveModuleRequest, run_live_module
from evaluation.stagewise.manifests import build_enron_manifest, build_financebench_manifest
from evaluation.stagewise.reporting import refresh_reports


def _write(path: Path, payload: dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True); path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8"); return path


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run one evaluation-only HP-RAG module benchmark.")
    parser.add_argument("--dataset", required=True, choices=("enron", "financebench")); parser.add_argument("--module", required=True, choices=("access_control", "dp", "ckks", "pprg", "audit", "deletion")); parser.add_argument("--mode", choices=("fixture", "live"), default="fixture"); parser.add_argument("--input", type=Path); parser.add_argument("--live-adapter", help="import path module:callable returning a real protected-service adapter"); parser.add_argument("--n", type=int); parser.add_argument("--seed", type=int, default=42); parser.add_argument("--embedding-provider", choices=("ollama", "local_huggingface"), default="ollama"); parser.add_argument("--embedding-model"); parser.add_argument("--ollama-base-url"); parser.add_argument("--generation-model"); parser.add_argument("--output-root", type=Path, default=Path("results/stagewise")); parser.add_argument("--output", type=Path); parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv); output = args.output or args.output_root / "modules" / f"{args.dataset}_{args.module}.json"
    base = {"schema_version": 1, "dataset": args.dataset, "module": args.module, "created_at_utc": datetime.now(timezone.utc).isoformat()}
    if args.dry_run:
        path = _write(output, {**base, "status": "NOT_RUN", "reason": "FULL_EVALUATION_DEFERRED_TO_MORE_POWERFUL_MACHINE", "sample_size": 0, "metrics": {}, "records": []}); refresh_reports(args.output_root); print(path); return 0
    if args.mode == "live":
        if args.input is not None: parser.error("--input is fixture-only; live mode consumes a manifest through a protected adapter")
        if args.n is None or args.n < 1: parser.error("live mode requires --n")
        if args.live_adapter:
            module_name, separator, attribute = args.live_adapter.partition(":")
            if not separator: parser.error("--live-adapter must be module:callable")
            factory = getattr(importlib.import_module(module_name), attribute)
        else:
            from evaluation.stagewise.default_live_adapter import factory
        manifest = build_enron_manifest(args.n, args.seed) if args.dataset == "enron" else build_financebench_manifest(args.n, dataset_path=Path("data/financebench"))
        result = run_live_module(factory(), LiveModuleRequest(args.dataset, args.module, manifest, args.embedding_provider, args.embedding_model, args.ollama_base_url, args.generation_model))
        path = _write(output, {**base, "status": "COMPLETED", "mode": "live", "sample_size": len(result["records"]), "manifest": manifest.as_dict(), **result}); refresh_reports(args.output_root); print(path); return 0
    if args.input is None: parser.error("--input is required in fixture mode unless --dry-run is used")
    fixture = json.loads(args.input.read_text(encoding="utf-8"))
    if args.module == "access_control": result = access_control_benchmark(fixture["scenarios"], lambda scenario: scenario["observed"])
    elif args.module == "dp": result = dp_benchmark(fixture["queries"], lambda query: query["plain"], lambda query: query["dp"], int(fixture.get("top_k", 5)))
    elif args.module == "ckks": result = ckks_benchmark(fixture["queries"], lambda _query, _vectors, _k: _query["ckks_results"], int(fixture.get("top_k", 5)))
    elif args.module == "pprg": result = pprg_benchmark(fixture["challenges"], lambda challenge: challenge["observed"])
    elif args.module == "deletion": result = deletion_benchmark(**fixture)
    else: raise ValueError("Audit fixture execution requires real AuditEvent objects; use --mode live with a protected adapter.")
    path = _write(output, {**base, "status": "COMPLETED", "mode": "fixture", "sample_size": len(result["records"]), **result}); refresh_reports(args.output_root); print(path)
    return 0

if __name__ == "__main__": raise SystemExit(main())
