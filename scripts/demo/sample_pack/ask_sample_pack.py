"""Ask the sample-pack questions as each demo user and score the answers.

Usage:  python scripts/demo/sample_pack/ask_sample_pack.py
        python scripts/demo/sample_pack/ask_sample_pack.py --users demo-researcher --only Q4 Q8
Each user's password is asked once (press Enter to skip that user).
Results are also written to scripts/demo/sample_pack/results.json.
"""

from __future__ import annotations

import argparse
import getpass
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _client import Backend, BackendHTTPError  # noqa: E402

HERE = Path(__file__).parent


def grade(question: dict, user: str, answer: str, citations: int, outcome: str, error: str | None) -> str:
    should_see = user in question["visible_to"]
    lowered = answer.lower()
    leaked = [item for item in question.get("forbid", []) if item.lower() in lowered]
    if leaked:
        return "LEAK " + ", ".join(leaked)
    if not should_see:
        found = [item for item in question["expect"] if item.lower() in lowered]
        if question["expect"] and len(found) == len(question["expect"]):
            return "LEAK (answered a restricted question)"
        return "PASS (no restricted answer)"
    if error:
        return f"FAIL ({error})"
    missing = [item for item in question["expect"] if item.lower() not in lowered]
    if missing:
        return "MISS " + ", ".join(missing)
    return "PASS"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--users", nargs="+", default=["demo-admin", "demo-researcher", "demo-restricted"])
    parser.add_argument("--only", nargs="*", help="question ids to run, e.g. Q1 Q8")
    parser.add_argument("--question", help="ask your own question instead of the pack (no grading)")
    args = parser.parse_args()

    questions = json.loads((HERE / "questions.json").read_text(encoding="utf-8"))
    if args.question:
        questions = [{"id": "ASK", "question": args.question, "expect": [], "visible_to": list(args.users)}]
    elif args.only:
        questions = [q for q in questions if q["id"] in set(args.only)]
    sessions = {}
    for user in args.users:
        password = getpass.getpass(f"Password for {user} (Enter to skip): ")
        if not password:
            continue
        backend = Backend(args.base_url)
        try:
            sessions[user] = (backend, backend.login(user, password)["user"]["dataset_scope"][0])
        except BackendHTTPError as error:
            print(f"Login failed for {user}: {error.message}")

    results = []
    exhausted = False
    for user, (backend, dataset) in sessions.items():
        if exhausted:
            break
        print(f"\n=== {user} ===")
        for question in questions:
            started = time.perf_counter()
            answer, citations, outcome, error, cited = "", 0, "", None, []
            try:
                result = backend.post("/query", {"question": question["question"], "dataset": dataset, "purpose": "research", "top_k": 5})
                answer = result.get("response") or ""
                citations = len(result.get("citations", []))
                cited = sorted({str(item.get("document_id")) for item in result.get("citations", [])})
                outcome = result.get("release_outcome", "")
            except BackendHTTPError as exc:
                error = f"HTTP {exc.status} {exc.message}"
            seconds = time.perf_counter() - started
            verdict = grade(question, user, answer, citations, outcome, error)
            results.append({"user": user, "id": question["id"], "verdict": verdict, "seconds": round(seconds, 1), "citations": citations, "release_outcome": outcome, "error": error, "cited_documents": cited, "answer": answer})
            print(f"{question['id']:>4}  {verdict:<40} {seconds:5.1f}s  cites={citations}  {outcome or error or ''}")
            print(f"      Q: {question['question']}")
            print(f"      A: {(answer or '-').strip()[:400]}")
            if cited:
                print(f"      cited: {', '.join(cited)}")
            if error and error.startswith("HTTP 429"):
                print("\nThe output privacy budget is used up; stopping. Restart the backend (or raise")
                print("HP_RAG_DP_OUTPUT_BUDGET_EPSILON) and run again with --only for the remaining questions.")
                exhausted = True
                break
    (HERE / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    passed = sum(1 for item in results if item["verdict"].startswith("PASS"))
    print(f"\n{passed}/{len(results)} checks passed. Details in {HERE / 'results.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
