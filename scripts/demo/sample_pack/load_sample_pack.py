"""Upload the sample document pack to a running local HP-RAG backend.

Usage (backend already running):  python scripts/demo/sample_pack/load_sample_pack.py
Optional: --base-url http://127.0.0.1:8000  --user demo-admin
The password is asked interactively and never stored.
"""

from __future__ import annotations

import argparse
import getpass
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _client import Backend, BackendHTTPError  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--user", default="demo-admin")
    args = parser.parse_args()

    backend = Backend(args.base_url)
    profile = backend.login(args.user, getpass.getpass(f"Password for {args.user}: "))
    dataset = profile["user"]["dataset_scope"][0]
    documents = json.loads((Path(__file__).parent / "docs.json").read_text(encoding="utf-8"))
    print(f"Uploading {len(documents)} documents to dataset '{dataset}' as {args.user}.")
    failures = 0
    for document in documents:
        body = {"dataset": dataset, "version": 1, **document}
        try:
            backend.post("/admin/documents", body)
            print(f"  ok      {document['document_id']}")
        except BackendHTTPError as error:
            failures += 1
            print(f"  FAILED  {document['document_id']}: HTTP {error.status} {error.message}")
    print("Done." if not failures else f"{failures} upload(s) failed (an existing document id fails; delete it first in the admin page).")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
