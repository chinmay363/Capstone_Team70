"""
Loads the EnronQA dataset and normalizes it into two flat structures:

  documents: list[{doc_id, user_id, text}]
  qa_pairs:  list[{question, answer, user_id, gold_doc_id, split}]

Run this file directly first -- it will print the raw column names so you
can confirm/adjust config.FIELD_MAP before anything downstream depends on it.
"""

import json
import os
import argparse
from hashlib import sha256

try:
    from datasets import load_dataset
except ModuleNotFoundError:  # permits cached-artifact inspection without HF extras
    load_dataset = None

from baselines.enron_rag import config


def inspect_schema():
    """
    Print the raw HF dataset schema. Confirmed once already (see README) --
    kept here mainly so you can rerun it if the dataset is ever updated
    upstream. Loads the full DatasetDict, which will hit the HF cache after
    the first run rather than re-downloading.
    """
    if load_dataset is None:
        raise RuntimeError("Install enron_rag/requirements.txt to download or inspect EnronQA.")
    ds = load_dataset(config.HF_DATASET_NAME)
    for split in ds:
        print(f"\nSplit: {split}  (n={len(ds[split])})")
        print("Columns:", ds[split].column_names)
        print("Example questions_count:", ds[split][0]["questions_count"])
    return ds


def load_normalized(split: str):
    """
    Returns (documents, qa_pairs) for a given split.

    Actual schema (confirmed against the real dataset, not the paper text):
      - one row PER EMAIL (not per question)
      - 'path' is the unique per-email identifier (there is no 'doc_id' column)
      - 'questions' / 'gold_answers' are LISTS -- an email can have 0..N
        questions assigned to this particular split. Same email content
        appears in every split's file; only the attached question list
        differs per split.

    We flatten the per-email question lists into individual QA records here.
    """
    if load_dataset is None:
        raise RuntimeError("Install enron_rag/requirements.txt to download or normalize EnronQA.")
    ds = load_dataset(config.HF_DATASET_NAME, split=split)

    documents = {}
    qa_pairs = []

    for row in ds:
        doc_id = row["path"]
        user_id = row["user"]
        text = row["email"]

        if doc_id not in documents:
            documents[doc_id] = {
                "doc_id": doc_id,
                "user_id": user_id,
                "text": text,
            }

        questions = row.get("questions") or []
        answers = row.get("gold_answers") or []
        for q, a in zip(questions, answers):
            if not q or not a:
                continue
            qa_pairs.append({
                "question": q,
                "answer": a,
                "user_id": user_id,
                "gold_doc_id": doc_id,
                "split": split,
            })

    return list(documents.values()), qa_pairs


def save_split(split: str, overwrite: bool = False):
    out_docs = os.path.join(config.DATA_DIR, f"{split}_documents.json")
    out_qa = os.path.join(config.DATA_DIR, f"{split}_qa.json")
    manifest_path = os.path.join(config.DATA_DIR, f"{split}_manifest.json")
    existing = [path for path in (out_docs, out_qa, manifest_path) if os.path.exists(path)]
    if existing and not overwrite:
        raise FileExistsError(
            f"Refusing to overwrite normalized {split} artifacts: {existing}. "
            "Use a new ENRON_BASELINE_DATA_DIR or pass --overwrite after preserving prior artifacts."
        )
    documents, qa_pairs = load_normalized(split)

    with open(out_docs, "w", encoding="utf-8") as f:
        json.dump(documents, f, ensure_ascii=False, indent=2)
    with open(out_qa, "w", encoding="utf-8") as f:
        json.dump(qa_pairs, f, ensure_ascii=False, indent=2)

    def digest(path: str) -> str:
        with open(path, "rb") as f:
            return sha256(f.read()).hexdigest()

    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump({
            "dataset": config.HF_DATASET_NAME,
            "dataset_version": config.DATASET_VERSION,
            "split": split,
            "documents": len(documents),
            "qa_pairs": len(qa_pairs),
            "documents_sha256": digest(out_docs),
            "qa_sha256": digest(out_qa),
        }, f, indent=2, sort_keys=True)

    print(f"[{split}] {len(documents)} documents, {len(qa_pairs)} QA pairs -> "
          f"{out_docs}, {out_qa} (manifest: {manifest_path})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Normalize EnronQA into reproducible baseline artifacts.")
    parser.add_argument("--splits", nargs="+", default=config.SPLITS, choices=config.SPLITS)
    parser.add_argument("--overwrite", action="store_true",
                        help="Replace existing normalized artifacts only after preserving prior files.")
    args = parser.parse_args()
    print("=== Normalizing and caching splits to disk ===")
    for split in args.splits:
        save_split(split, overwrite=args.overwrite)
