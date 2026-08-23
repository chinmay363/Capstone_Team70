"""
Loads the EnronQA dataset and normalizes it into two flat structures:

  documents: list[{doc_id, user_id, text}]
  qa_pairs:  list[{question, answer, user_id, gold_doc_id, split}]

Run this file directly first -- it will print the raw column names so you
can confirm/adjust config.FIELD_MAP before anything downstream depends on it.
"""

import json
import os

from datasets import load_dataset

import config


def inspect_schema():
    """
    Print the raw HF dataset schema. Confirmed once already (see README) --
    kept here mainly so you can rerun it if the dataset is ever updated
    upstream. Loads the full DatasetDict, which will hit the HF cache after
    the first run rather than re-downloading.
    """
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


def save_split(split: str):
    documents, qa_pairs = load_normalized(split)
    out_docs = os.path.join(config.DATA_DIR, f"{split}_documents.json")
    out_qa = os.path.join(config.DATA_DIR, f"{split}_qa.json")

    with open(out_docs, "w", encoding="utf-8") as f:
        json.dump(documents, f, ensure_ascii=False, indent=2)
    with open(out_qa, "w", encoding="utf-8") as f:
        json.dump(qa_pairs, f, ensure_ascii=False, indent=2)

    print(f"[{split}] {len(documents)} documents, {len(qa_pairs)} QA pairs -> "
          f"{out_docs}, {out_qa}")


if __name__ == "__main__":
    print("=== Normalizing and caching splits to disk ===")
    for split in config.SPLITS:
        save_split(split)
