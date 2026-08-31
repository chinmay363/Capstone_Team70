"""
Builds ONE global FAISS index over all documents (all users' emails).

Why one global index and not 150 per-user indexes: single-user retrieval is
implemented as global-search + post-filter-by-user_id (see retriever.py).
This is deliberate for the baseline experiment: a single index keeps the
retrieval benchmark independent of the protected HP-RAG runtime. Any optional
owner post-filter belongs only to baseline evaluation and is not access
control.
"""

import argparse
import json
import os

import numpy as np

from baselines.enron_rag import config
from baselines.enron_rag.preprocess import clean_documents


def build_index(documents: list[dict], model=None, faiss_module=None, overwrite: bool = False):
    outputs = (config.FAISS_INDEX_PATH, config.EMBEDDINGS_PATH, config.METADATA_PATH, config.INDEX_MANIFEST_PATH)
    existing = [path for path in outputs if os.path.exists(path)]
    if existing and not overwrite:
        raise FileExistsError(
            f"Refusing to overwrite baseline index artifacts: {existing}. "
            "Use a new ENRON_BASELINE_INDEX_DIR or pass --overwrite after preserving prior artifacts."
        )
    documents = clean_documents(documents)
    if config.MAX_DOCS is not None:
        documents = documents[:config.MAX_DOCS]
    if not documents:
        raise ValueError("No non-empty documents are available for baseline indexing.")

    if faiss_module is None:
        import faiss as faiss_module
    if model is None:
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer(config.EMBEDDING_MODEL)

    print(f"Loading embedding model: {config.EMBEDDING_MODEL}")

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
    index = faiss_module.IndexFlatIP(dim)  # inner product == cosine sim, since normalized
    index.add(embeddings)

    faiss_module.write_index(index, config.FAISS_INDEX_PATH)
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

    with open(config.INDEX_MANIFEST_PATH, "w", encoding="utf-8") as f:
        json.dump({
            "dataset": config.HF_DATASET_NAME,
            "dataset_version": config.DATASET_VERSION,
            "documents": len(metadata),
            "embedding_dimension": dim,
            "embedding_model": config.EMBEDDING_MODEL,
            "normalize_embeddings": config.EMBED_NORMALIZE,
            "max_docs": config.MAX_DOCS,
        }, f, indent=2, sort_keys=True)

    print(f"Index built: {index.ntotal} vectors, dim={dim}")
    print(f"Saved: {config.FAISS_INDEX_PATH}, {config.METADATA_PATH}, "
          f"{config.EMBEDDINGS_PATH} (manifest: {config.INDEX_MANIFEST_PATH})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build the reproducible Enron baseline embedding index.")
    parser.add_argument("--overwrite", action="store_true",
                        help="Replace existing index artifacts only after preserving prior files.")
    args = parser.parse_args()
    train_docs_path = os.path.join(config.DATA_DIR, "train_documents.json")
    if not os.path.exists(train_docs_path):
        raise FileNotFoundError(
            f"{train_docs_path} not found. Run data_loader.py first."
        )

    with open(train_docs_path, "r", encoding="utf-8") as f:
        documents = json.load(f)

    build_index(documents, overwrite=args.overwrite)
