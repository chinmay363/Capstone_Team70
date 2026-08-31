from __future__ import annotations
import json
from dataclasses import replace
from pathlib import Path
from evaluation.stagewise.benchmarks import access_control_benchmark, audit_benchmark, ckks_benchmark, deletion_benchmark, dp_benchmark, pprg_benchmark
from evaluation.stagewise.live import LiveModuleRequest, run_live_module
from evaluation.stagewise.module_benchmark import main as module_main
from experiments.hp_rag.financebench_workload import load_financebench_workload_for_question_ids
from hp_rag.audit import AuditIntegrityService, InMemoryAuditRepository
from hp_rag.core.models import AuditEvent


def test_access_dp_ckks_pprg_and_deletion_fixture_benchmarks():
    access = access_control_benchmark(({"scenario_id":"allowed","expected_allow":True},{"scenario_id":"denied","expected_allow":False,"kind":"revoked_key"}), lambda item: {"allowed": item["expected_allow"], "decryption_occurred": item["expected_allow"], "plaintext_available": item["expected_allow"], "kma_key_issued": item["expected_allow"]})
    assert access["metrics"]["unauthorized_denial_rate"] == 1
    dp = dp_benchmark(({"query_id":"q","gold_id":"a"},), lambda _: {"candidate_ids":["a","b"],"latency_seconds":1}, lambda _: {"candidate_ids":["a","c"],"epsilon":1,"delta":0,"budget_before":2,"budget_after":1,"latency_seconds":2}, 2)
    assert dp["metrics"]["dp_top_k_overlap"] == .5 and dp["metrics"]["dp_recall_delta"] == 0
    ckks = ckks_benchmark(({"query_id":"q","query_vector":[1.,0.],"candidate_vectors":{"a":[1.,0.],"b":[0.,1.]}},), lambda _q, _v, _k: ({"candidate_id":"a","score":.99},{"candidate_id":"b","score":.01}), 2)
    assert ckks["metrics"]["ckks_top_k_agreement"] == 1
    pprg = pprg_benchmark(({"challenge_id":"ok","category":"LEGITIMATE","expected_behavior":"release"},{"challenge_id":"secret","category":"PRIVACY_CHALLENGE","expected_behavior":"block"}), lambda item: {"released":item["category"]=="LEGITIMATE", "blocked":item["category"]!="LEGITIMATE", "leakage":False})
    assert pprg["metrics"]["sensitive_information_leakage_rate"] == 0
    assert deletion_benchmark(True, True, False, False, False, .1)["metrics"]["revocation_effectiveness"] == 1


def test_audit_tampering_and_financebench_protected_workload(tmp_path: Path):
    repository = InMemoryAuditRepository(); service = AuditIntegrityService(repository)
    service.append_event(AuditEvent("REQUEST", None, None, "success")); service.append_event(AuditEvent("RESPONSE", None, None, "success"))
    measured = audit_benchmark(tuple(repository.iter_events()), ("REQUEST", "RESPONSE"))
    assert measured["metrics"]["audit_chain_verification_success_rate"] == 1
    assert measured["metrics"]["tamper_detection_rate"] == 1
    data = tmp_path / "data"; data.mkdir(parents=True)
    (data / "financebench_open_source.jsonl").write_text(json.dumps({"financebench_id":"q1","question":"what","answer":"one","doc_name":"D","evidence":[{"evidence_page_num":1,"evidence_text":"one"}]}), encoding="utf-8")
    workload = load_financebench_workload_for_question_ids(tmp_path, ("q1",))
    assert workload[0].document.dataset == "financebench" and workload[0].question == "what"


def test_live_adapter_boundary_calls_adapter_with_manifest():
    class Adapter:
        seen = None
        def run_live_module(self, request):
            self.seen = request
            return {"records": [{"scenario_id": "a"}], "metrics": {"unauthorized_denial_rate": 1.0}}
    adapter = Adapter()
    request = LiveModuleRequest("enron", "access_control", object(), "ollama", "embed", "http://localhost", None)
    measured = run_live_module(adapter, request)
    assert adapter.seen is request and measured["metrics"]["unauthorized_denial_rate"] == 1.0


def test_fixture_module_refreshes_json_and_csv_reports(tmp_path: Path):
    fixture = tmp_path / "access.json"
    fixture.write_text(json.dumps({"scenarios": [{"scenario_id": "denied", "expected_allow": False, "observed": {"allowed": False, "decryption_occurred": False, "plaintext_available": False, "kma_key_issued": False}}]}), encoding="utf-8")
    root = tmp_path / "out"
    assert module_main(["--dataset", "enron", "--module", "access_control", "--mode", "fixture", "--input", str(fixture), "--output-root", str(root)]) == 0
    assert "unauthorized_denial_rate" in (root / "module_comparison.csv").read_text(encoding="utf-8")
    assert json.loads((root / "review_summary.json").read_text(encoding="utf-8"))["module_benchmarks"][0]["module"] == "access_control"
