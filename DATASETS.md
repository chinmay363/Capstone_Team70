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
- Domain representation: future adapters return `Document` objects with
  `dataset`, `document_id`, and `source_reference`; each chunk keeps dataset,
  document, and chunk identity.
- PII/sensitivity: deterministic chunk-level PII and sensitivity classifiers
  are active during trusted preparation. Email content can contain personal
  and sensitive information and must be handled accordingly.
- Dataset files: not committed to Git.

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
