"""
Builds a BM25 lexical index over the same document set used for the FAISS
dense index -- reads metadata.json (produced by embed_index.py) so both
backends resolve to identical doc_id/user_id/row ordering.

Why this exists: the EnronQA paper found BM25 dramatically outperforms
dense retrieval on this specific benchmark (Recall@5 = 87.5 vs. 54.1 for
ColBERTv2) because their question-generation pipeline optimized questions
to be "specific" by naming particular entities/proper-nouns from the
target email -- which is exactly what lexical search is good at and dense
embeddings often blur together. See retriever.py for how this gets fused
with dense search via Reciprocal Rank Fusion.
"""

import json
import pickle
import re

from rank_bm25 import BM25Okapi

from baselines.enron_rag import config


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def build_bm25_index():
    with open(config.METADATA_PATH, "r", encoding="utf-8") as f:
        metadata = json.load(f)

    print(f"Tokenizing {len(metadata)} documents for BM25...")
    tokenized_corpus = [tokenize(item["text"]) for item in metadata]

    print("Building BM25 index (this is CPU-bound, no GPU needed)...")
    bm25 = BM25Okapi(tokenized_corpus)

    with open(config.BM25_INDEX_PATH, "wb") as f:
        pickle.dump(bm25, f)

    print(f"Saved BM25 index -> {config.BM25_INDEX_PATH}")


if __name__ == "__main__":
    import os

    if not os.path.exists(config.METADATA_PATH):
        raise FileNotFoundError(
            f"{config.METADATA_PATH} not found. Run embed_index.py first "
            f"(BM25 reuses its metadata.json for consistent doc ordering)."
        )
    build_bm25_index()
