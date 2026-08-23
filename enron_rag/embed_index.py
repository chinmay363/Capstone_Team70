"""
Builds ONE global FAISS index over all documents (all users' emails).

Why one global index and not 150 per-user indexes: single-user retrieval is
implemented as global-search + post-filter-by-user_id (see retriever.py).
This is deliberate -- it's the same pattern your ABE access-control layer
will later replace: "search broadly, then enforce who's allowed to see the
result." Building that seam now means Layer 1 (ABE) plugs in without
touching the retrieval code path.
"""

import json

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

import config
from preprocess import clean_documents


def build_index(documents: list[dict]):
    documents = clean_documents(documents)

    print(f"Loading embedding model: {config.EMBEDDING_MODEL}")
    model = SentenceTransformer(config.EMBEDDING_MODEL)

    texts = [d["text"] for d in documents]
    print(f"Embedding {len(texts)} documents...")
    embeddings = model.encode(
        texts,
        batch_size=32,
        show_progress_bar=True,
        normalize_embeddings=config.EMBED_NORMALIZE,  # required for IndexFlatIP
    )
    embeddings = np.asarray(embeddings, dtype="float32")

    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)  # inner product == cosine sim, since normalized
    index.add(embeddings)

    faiss.write_index(index, config.FAISS_INDEX_PATH)
    np.save(config.EMBEDDINGS_PATH, embeddings)

    # metadata order MUST match embedding row order -- FAISS returns row indices
    metadata = [
        {
            "row_idx": i,
            "doc_id": d["doc_id"],
            "user_id": d["user_id"],   # <- future ABE attribute
            "text": d["text"],
        }
        for i, d in enumerate(documents)
    ]
    with open(config.METADATA_PATH, "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)

    print(f"Index built: {index.ntotal} vectors, dim={dim}")
    print(f"Saved: {config.FAISS_INDEX_PATH}, {config.METADATA_PATH}, "
          f"{config.EMBEDDINGS_PATH}")


if __name__ == "__main__":
    import os

    train_docs_path = os.path.join(config.DATA_DIR, "train_documents.json")
    if not os.path.exists(train_docs_path):
        raise FileNotFoundError(
            f"{train_docs_path} not found. Run data_loader.py first."
        )

    with open(train_docs_path, "r", encoding="utf-8") as f:
        documents = json.load(f)

    build_index(documents)
