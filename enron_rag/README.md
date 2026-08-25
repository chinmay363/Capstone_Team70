# EnronQA Baseline RAG

A standalone, plaintext EnronQA RAG used as the non-private experimental
control for HP-RAG. It has its own local corpus, FAISS/BM25 retrieval, Ollama
generation, and evaluation harness; it does not import or invoke HP-RAG IAM,
ABE/KMA, differential privacy, HE/CKKS, PPRG, encrypted storage, or deletion
services.

## Setup

```bash
python -m pip install -r requirements.txt
# The canonical baseline generator is qwen2.5:7b-instruct.
# Confirm it is available before running generation; do not silently substitute a model.
ollama list
```

## Run order

```bash
# 0. Validate the preserved normalized corpus and retrieval artifacts without
# downloading, generating, or changing historical results.
python verify_baseline.py

# 1. Download + normalize EnronQA into a new ENRON_BASELINE_DATA_DIR, or use
# --overwrite only after preserving existing artifacts.
python data_loader.py --splits train dev test

# 2. Build the embedding index in a new ENRON_BASELINE_INDEX_DIR, or use
# --overwrite only after preserving existing artifacts.
python embed_index.py
python bm25_index.py
python dedup.py

# 3. Sanity check a single query end-to-end
python rag_pipeline.py

# 4. Run the benchmark harness on a sample of the dev set
python evaluate.py --split dev --n 100 --seed 42 --run_name baseline_YYYYMMDD

# 5. Validate a historical result without modifying it.
python analyze_results.py --results results/latency_clean.json

# 6. Compare baseline result files side by side.
python compare_runs.py baseline_s7 latency_clean
```

## Baseline boundary

`NoOpPrivacyLayer` is retained only as a local pass-through compatibility
seam. The baseline must remain non-private: do not implement or select an
HP-RAG privacy/security layer in this directory. Protected comparisons are
performed by the separate `hp_rag/` runtime and must use independently named
experiments.

## Metrics tracked from day one

- **answer_threshold_accuracy / answer_token_f1 / answer_exact_match** —
  deterministic answer-quality measures against EnronQA gold answers.
- **retrieval_recall_at_k** — was the gold email actually retrieved?
- **retrieval_precision_at_k / retrieval_mrr / retrieval_ndcg_at_k** —
  additional single-gold-document ranking measures.
- **avg_cross_user_leakage_per_query** — retrieved docs NOT owned by the
  asking user. This is 0 by construction in `single_user` mode today, but
  it's the metric that will actually validate your ABE layer once access
  control is real (not just a mode flag).
- **latency_mean_s / latency_p95_s / queries_over_budget** — measured
  against your stated 5-second requirement, so HE's overhead is visible
  immediately when you add it.
- **latency_retrieval_mean_s / latency_generation_mean_s / process_cpu_time**
  — independently reported stage/resource measures. Faithfulness and full
  process memory are explicitly `NOT_APPLICABLE` until the dataset provides
  grounding annotations and a portable sampler is configured.

## Confirmed dataset schema (differs from the paper's prose)

Each row is **one email**, not one QA pair:

| Column | Type | Notes |
|---|---|---|
| `email` | str | full email text |
| `path` | str | unique per-email ID (there's no `doc_id` column) |
| `user` | str | inbox owner -> the future ABE attribute |
| `questions` | list[str] | 0..N questions attached to *this split* |
| `gold_answers` | list[str] | matching answers |
| `rephrased_questions` | list[str] | for the memorization case study, unused here |
| `include_email` | list[int] | per-question flag from the paper's pipeline, unused here |

**Important:** the *same* 73,772 emails appear in every split's parquet
file -- only the attached `questions`/`gold_answers` lists differ per split
(some emails have an empty list in a given split). `data_loader.py` flattens
these lists into individual QA records and dedupes documents on `path`.

Because the document set is identical across splits, `embed_index.py`
indexing only `train_documents.json` already covers the full corpus --
no need to concatenate across splits.
