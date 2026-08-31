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

from baselines.enron import config
from baselines.common.embeddings import EmbeddingProvider, create_embedding_provider
from baselines.enron.preprocess import clean_documents


def build_index(documents: list[dict], model=None, embedding_provider: EmbeddingProvider | None = None,
                faiss_module=None, overwrite: bool = False):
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
    if embedding_provider is None:
        if model is not None:
            class _LegacySentenceTransformerProvider:
                provider_name = "local_huggingface"
                model_name = config.EMBEDDING_MODEL
                def embed_documents(self, texts):
                    return model.encode(texts, batch_size=32, show_progress_bar=True,
                                        normalize_embeddings=config.EMBED_NORMALIZE)
            embedding_provider = _LegacySentenceTransformerProvider()
        else:
            embedding_provider = create_embedding_provider(
                config.EMBEDDING_PROVIDER, config.EMBEDDING_MODEL,
                ollama_base_url=config.OLLAMA_BASE_URL,
                timeout_seconds=config.EMBEDDING_TIMEOUT_SECONDS,
                normalize=config.EMBED_NORMALIZE,
            )

    print(f"Loading embedding provider/model: {embedding_provider.provider_name}/{embedding_provider.model_name}")

    texts = [d["text"] for d in documents]
    print(f"Embedding {len(texts)} documents...")
    embeddings = embedding_provider.embed_documents(texts)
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
            "embedding_provider": embedding_provider.provider_name,
            "embedding_model": embedding_provider.model_name,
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
    parser.add_argument("--embedding-provider", choices=("local_huggingface", "ollama"))
    parser.add_argument("--embedding-model")
    parser.add_argument("--ollama-base-url")
    args = parser.parse_args()
    train_docs_path = os.path.join(config.DATA_DIR, "train_documents.json")
    if not os.path.exists(train_docs_path):
        raise FileNotFoundError(
            f"{train_docs_path} not found. Run data_loader.py first."
        )

    with open(train_docs_path, "r", encoding="utf-8") as f:
        documents = json.load(f)

    if args.embedding_provider:
        config.EMBEDDING_PROVIDER = args.embedding_provider
    if args.embedding_model:
        config.EMBEDDING_MODEL = args.embedding_model
    if args.ollama_base_url:
        config.OLLAMA_BASE_URL = args.ollama_base_url
    build_index(documents, overwrite=args.overwrite)
