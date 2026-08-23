# EnronQA Baseline RAG

A functional baseline RAG built specifically so each privacy layer (ABE,
DP, HE, local-LLM sanitization, cryptographic unlearning) can be added
without rewriting the pipeline, and so you always have a benchmark to
compare each layer against.

## Setup

```bash
pip install -r requirements.txt
ollama pull llama3.1
ollama serve   # if not already running
```

## Run order

```bash
# 1. Download + normalize EnronQA (prints schema first -- verify config.FIELD_MAP)
python data_loader.py

# 2. Build the embedding index over all documents (train split)
python embed_index.py

# 3. Sanity check a single query end-to-end
python rag_pipeline.py

# 4. Run the benchmark harness on a sample of the dev set
python evaluate.py --split dev --n 100 --run_name baseline

# 5. (later) after implementing a privacy layer, rerun with a new tag:
python evaluate.py --split dev --n 100 --run_name abe_only --mode single_user

# 6. Compare any set of runs side by side
python compare_runs.py baseline abe_only
```

## Where each future layer plugs in

All four hooks live in `privacy_hooks.py` as an abstract `PrivacyLayer`
class. Today, `NoOpPrivacyLayer` makes every hook a pass-through -- that IS
the baseline. To add a real layer:

```python
# privacy_hooks.py
class ABEPrivacyLayer(PrivacyLayer):
    def filter_access(self, candidates, user_id):
        # real CP-ABE policy check goes here
        ...
    def is_deleted(self, doc_id):
        return doc_id in self.revoked_keys
    def sanitize_output(self, answer, context_docs):
        return answer  # DP output layer goes here later
```

```python
# rag_pipeline.py or a new run script
from privacy_hooks import ABEPrivacyLayer
pipeline = RAGPipeline(privacy_layer=ABEPrivacyLayer(...))
```

Nothing in `retriever.py`, `generator.py`, or `evaluate.py` needs to change.

## Metrics tracked from day one

- **accuracy** — LLM-as-judge match rate against gold answers (paper's method)
- **retrieval_recall_at_k** — was the gold email actually retrieved?
- **avg_cross_user_leakage_per_query** — retrieved docs NOT owned by the
  asking user. This is 0 by construction in `single_user` mode today, but
  it's the metric that will actually validate your ABE layer once access
  control is real (not just a mode flag).
- **latency_mean_s / latency_p95_s / queries_over_budget** — measured
  against your stated 5-second requirement, so HE's overhead is visible
  immediately when you add it.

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
