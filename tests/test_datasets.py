import json
from pathlib import Path

import pytest

from hp_rag.datasets import EnronAdapter, default_dataset_registry
from hp_rag.exceptions import DatasetError


def write_enron_fixture(root: Path) -> None:
    raw = root / "raw"
    raw.mkdir(parents=True)
    records = [
        {
            "path": "maildir/a/1",
            "email": "File: maildir/a/1\r\nFrom: a@example.com\r\n\r\nHello   team",
            "user": "a",
        },
        {
            "doc_id": "maildir/b/2",
            "text": "Second email",
            "user": "b",
        },
    ]
    (raw / "emails.jsonl").write_text("\n".join(json.dumps(record) for record in records), encoding="utf-8")


def test_enron_adapter_maps_source_records_to_common_documents(tmp_path: Path) -> None:
    write_enron_fixture(tmp_path)

    documents = list(EnronAdapter(tmp_path).iter_documents())

    assert [document.document_id for document in documents] == ["maildir/a/1", "maildir/b/2"]
    assert documents[0].dataset == "enron"
    assert documents[0].source_reference == "maildir/a/1"
    assert "File:" not in documents[0].content
    assert documents[0].metadata["user"] == "a"


def test_registry_selects_enron_without_core_dataset_conditionals(tmp_path: Path) -> None:
    write_enron_fixture(tmp_path)
    registry = default_dataset_registry()

    adapter = registry.create("enron", tmp_path)

    assert adapter.dataset_name == "enron"
    assert registry.registered_datasets == frozenset({"enron", "financebench"})


def test_unregistered_future_dataset_is_not_silently_supported(tmp_path: Path) -> None:
    registry = default_dataset_registry()

    with pytest.raises(DatasetError):
        registry.create("docvqa", tmp_path)
