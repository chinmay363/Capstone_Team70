# Datasets

## Active dataset: Enron

- Source: EnronQA data handled by the preserved `enron_rag` baseline.
- Configured directory: `data/enron/raw/` and `data/enron/processed/`.
- Current adapter: `hp_rag.datasets.EnronAdapter`.
- Current adapter format: local JSON Lines or JSON lists under `raw/` (or the
  dataset root). A record needs an identifier field (`document_id`, `doc_id`,
  or `path`) and content field (`content`, `text`, or `email`).
- Existing baseline format: email text with a source path and mailbox owner,
  normalized by `enron_rag/data_loader.py`.
- The preserved baseline cache contains 73,772 documents in each split, with
  333,473 train, 105,515 dev, and 89,316 test QA pairs. The baseline FAISS and
  BM25 indexes each cover 73,772 normalized emails; FAISS dimension is 768.
- Baseline paths default to `enron_rag/data`, `enron_rag/index`, and
  `enron_rag/results`, and may be redirected with `ENRON_BASELINE_DATA_DIR`,
  `ENRON_BASELINE_INDEX_DIR`, and `ENRON_BASELINE_RESULTS_DIR`. They remain
  independent from protected `data/enron` and HP-RAG storage.
- A future normalization writes a split manifest with source, dataset version,
  counts, and SHA-256 values. Existing historical cache files are preserved
  without retroactive rewriting; use `verify_baseline.py` to validate their
  document/QA/index relationships.
- Domain representation: future adapters return `Document` objects with
  `dataset`, `document_id`, and `source_reference`; each chunk keeps dataset,
  document, and chunk identity.
- PII/sensitivity: deterministic chunk-level PII and sensitivity classifiers
  are active during trusted preparation. Email content can contain personal
  and sensitive information and must be handled accordingly.
- Dataset files: not committed to Git.

## Active dataset: FinanceBench

- Source: local `data/financebench/data/financebench_open_source.jsonl`,
  document information JSONL, and optional local PDFs.
- Current adapter: `hp_rag.datasets.FinanceBenchDatasetAdapter`.
- Default ingestion representation: deduplicated supplied evidence-page text,
  which retains available page/source-document metadata without requiring OCR.
  `source_mode=pdf` uses optional `pypdf` page text; `auto` prefers evidence.
- Available descriptive metadata is normalized only when supplied: company,
  ticker, fiscal/filing year, report type, source document, page, section, and
  source filename. Security metadata remains separate from these fields.
- Evaluation supports distinct global and document-scoped modes. No current
  FinanceBench retrieval or generation accuracy claim is recorded.
- Dataset files are not committed to Git.

## Future dataset: DocVQA

DocVQA is not implemented, is not registered, and is not required for this
development cycle. It will use `data/docvqa/` and a separate `DocVQAAdapter`. The
`DatasetAdapter` contract is intentionally dataset-agnostic so that adding
the adapter does not require core policy, cryptography, retrieval, or
generation changes.

## Dataset selection

`HP_RAG_DATASET` selects the active dataset name and `HP_RAG_DATA_ROOT`
selects the parent directory. `DatasetAdapterRegistry` selects adapters by
registration. Dataset-specific parsing remains inside an adapter rather than
being scattered through the pipeline.
