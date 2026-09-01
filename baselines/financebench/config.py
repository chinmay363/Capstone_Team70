"""Configuration for the independent plaintext FinanceBench baseline."""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(frozen=True, slots=True)
class FinanceBenchBaselineConfig:
    dataset_path: Path = Path("data/financebench")
    index_dir: Path = Path("index/financebench_baseline")
    embedding_model: str = "BAAI/bge-base-en-v1.5"
    embedding_provider: str = "local_huggingface"
    ollama_base_url: str = "http://127.0.0.1:11434"
    embedding_timeout_seconds: float = 120.0
    embedding_batch_size: int = 16
    embedding_normalize: bool = True
    embed_query_prefix: str = "Represent this sentence for searching relevant passages: "
    generator_model: str = "qwen2.5:7b-instruct"
    generator_temperature: float = 0.0
    generator_num_predict: int = 512  # was 128; too tight for multi-step financial ratio derivations, truncated answers mid-computation
    generator_num_ctx: int = 8192  # was 4096; raised alongside num_predict so the longer completion has room within the context budget
    max_chars_per_chunk: int = 3000
    retrieval_backend: str = "hybrid"
    retrieval_mode: str = "global_retrieval"
    dense_k: int = 20
    lexical_k: int = 20
    fused_k: int = 15
    top_k: int = 5
    rrf_rank_constant: int = 60
    dense_weight: float = 1.0
    lexical_weight: float = 1.0
    chunk_size_words: int = 240
    chunk_overlap_words: int = 40
    reranker_enabled: bool = False
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    reranker_candidate_k: int = 15
    calculator_enabled: bool = False
    source_mode: str = "evidence"

    def __post_init__(self) -> None:
        if self.embedding_provider not in {"local_huggingface", "ollama"}: raise ValueError("FinanceBench embedding provider is invalid.")
        if self.embedding_timeout_seconds <= 0: raise ValueError("FinanceBench embedding timeout must be positive.")
        if self.embedding_batch_size <= 0: raise ValueError("FinanceBench embedding batch size must be positive.")
        if self.retrieval_backend not in {"dense", "bm25", "hybrid"}:
            raise ValueError("FinanceBench retrieval backend must be dense, bm25, or hybrid.")
        if self.retrieval_mode not in {"global_retrieval", "document_scoped_retrieval"}:
            raise ValueError("FinanceBench retrieval mode is invalid.")
        if self.source_mode not in {"evidence", "pdf", "auto"}:
            raise ValueError("FinanceBench source mode must be evidence, pdf, or auto.")
        if min(self.dense_k, self.lexical_k, self.fused_k, self.top_k, self.chunk_size_words) <= 0:
            raise ValueError("FinanceBench retrieval and chunk sizes must be positive.")
        if not 0 <= self.chunk_overlap_words < self.chunk_size_words:
            raise ValueError("FinanceBench chunk overlap must be smaller than chunk size.")

    @property
    def faiss_index_path(self) -> Path:
        return self.index_dir / "financebench.faiss"

    @property
    def bm25_index_path(self) -> Path:
        return self.index_dir / "financebench_bm25.pkl"

    @property
    def metadata_path(self) -> Path:
        return self.index_dir / "financebench_chunks.json"

    @property
    def manifest_path(self) -> Path:
        return self.index_dir / "manifest.json"

    def summary(self) -> dict[str, str | int | float | bool]:
        values = asdict(self)
        return {key: str(value) if isinstance(value, Path) else value for key, value in values.items()}


def from_environment() -> FinanceBenchBaselineConfig:
    truthy = {"1", "true", "yes", "on"}
    get = os.environ.get
    return FinanceBenchBaselineConfig(
        dataset_path=Path(get("FINANCEBENCH_BASELINE_DATA_DIR", "data/financebench")),
        index_dir=Path(get("FINANCEBENCH_BASELINE_INDEX_DIR", "index/financebench_baseline")),
        embedding_model=get("FINANCEBENCH_BASELINE_EMBEDDING_MODEL", "BAAI/bge-base-en-v1.5"),
        embedding_provider=get("FINANCEBENCH_BASELINE_EMBEDDING_PROVIDER", "local_huggingface"),
        ollama_base_url=get("FINANCEBENCH_BASELINE_OLLAMA_BASE_URL", "http://127.0.0.1:11434"),
        embedding_timeout_seconds=float(get("FINANCEBENCH_BASELINE_EMBEDDING_TIMEOUT", "120")),
        embedding_batch_size=int(get("FINANCEBENCH_BASELINE_EMBEDDING_BATCH_SIZE", "16")),
        generator_model=get("FINANCEBENCH_BASELINE_MODEL", "qwen2.5:7b-instruct"),
        retrieval_backend=get("FINANCEBENCH_BASELINE_RETRIEVER", "hybrid"),
        retrieval_mode=get("FINANCEBENCH_BASELINE_RETRIEVAL_MODE", "global_retrieval"),
        dense_k=int(get("FINANCEBENCH_BASELINE_DENSE_K", "20")),
        lexical_k=int(get("FINANCEBENCH_BASELINE_LEXICAL_K", "20")),
        fused_k=int(get("FINANCEBENCH_BASELINE_FUSED_K", "15")),
        top_k=int(get("FINANCEBENCH_BASELINE_TOP_K", "5")),
        reranker_enabled=get("FINANCEBENCH_BASELINE_RERANKER_ENABLED", "false").lower() in truthy,
        calculator_enabled=get("FINANCEBENCH_BASELINE_CALCULATOR_ENABLED", "false").lower() in truthy,
        source_mode=get("FINANCEBENCH_BASELINE_SOURCE_MODE", "evidence"),
    )
