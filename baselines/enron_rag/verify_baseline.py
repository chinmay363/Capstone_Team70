"""Validate cached Enron baseline inputs and index artifacts without providers.

It intentionally does not build an index, call Ollama, or import HP-RAG.  Use
this before an expensive run to confirm that the exact normalized corpus and
retrieval artifacts are internally consistent.
"""

from __future__ import annotations

import json
import os

from baselines.enron_rag import config
from baselines.enron_rag.preprocess import clean_email_text


def _read(path: str):
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def verify_cached_artifacts() -> dict:
    split_counts = {}
    train_doc_ids = set()
    for split in config.SPLITS:
        documents = _read(os.path.join(config.DATA_DIR, f"{split}_documents.json"))
        qa_pairs = _read(os.path.join(config.DATA_DIR, f"{split}_qa.json"))
        doc_ids = {document["doc_id"] for document in documents}
        if len(doc_ids) != len(documents):
            raise ValueError(f"{split} documents contain duplicate doc_id values.")
        if any(not document["text"] for document in documents):
            raise ValueError(f"{split} documents contain an empty email record.")
        if any(pair["gold_doc_id"] not in doc_ids for pair in qa_pairs):
            raise ValueError(f"{split} QA records reference a missing normalized document.")
        split_counts[split] = {"documents": len(documents), "qa_pairs": len(qa_pairs)}
        if split == "train":
            train_doc_ids = doc_ids

    metadata = _read(config.METADATA_PATH)
    metadata_ids = {record["doc_id"] for record in metadata}
    if metadata_ids != train_doc_ids:
        raise ValueError("Index metadata does not describe exactly the normalized train corpus.")
    if [record["row_idx"] for record in metadata] != list(range(len(metadata))):
        raise ValueError("Index metadata row ordering is not contiguous.")
    if any(record["text"] != clean_email_text(record["text"]) for record in metadata):
        raise ValueError("Index metadata does not contain normalized baseline email records.")

    required = (config.FAISS_INDEX_PATH, config.EMBEDDINGS_PATH, config.BM25_INDEX_PATH)
    absent = [path for path in required if not os.path.isfile(path) or os.path.getsize(path) == 0]
    if absent:
        raise FileNotFoundError(f"Missing or empty baseline index artifacts: {absent}")

    return {
        "status": "verified",
        "dataset": config.HF_DATASET_NAME,
        "dataset_version": config.DATASET_VERSION,
        "split_counts": split_counts,
        "indexed_documents": len(metadata),
        "index_manifest_present": os.path.exists(config.INDEX_MANIFEST_PATH),
        "privacy_security_services": "none",
    }


if __name__ == "__main__":
    print(json.dumps(verify_cached_artifacts(), indent=2, sort_keys=True))
