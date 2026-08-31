# Dataset Adapters

## Common contract

`DatasetAdapter` is the dataset boundary. Each adapter implements:

- `parse_document` and `extract_metadata` for source records;
- `normalize_document` before generic chunking;
- `normalize_query_metadata` for high-confidence optional scopes;
- `build_citation_metadata` for fields actually present on an authorized chunk;
- `iter_documents` and source-deletion evidence.

The shared `Document` and `DocumentChunk` schema keeps descriptive metadata
separate from classification, policy, lifecycle, encryption, and key fields.
No adapter decides access, encrypts content, adds DP noise, or decrypts a chunk.

## EnronDatasetAdapter

`EnronAdapter` reads JSON or JSONL data below its supplied root. It supports
`document_id`, `doc_id`, or `path` identity and `content`, `text`, or `email`
content. It preserves only present source fields, including useful aliases
for `message_id`, `sender`, `recipients`, `cc`, `bcc`, `subject`, `mailbox`,
`department`, `timestamp`, `thread_id`, and `source_file`. It removes an
Enron `File:` prefix while preserving the message headers/body relationship.

Known source security labels and policy-like fields are placed in
`security_metadata`, not descriptive metadata. Enron citations expose only
available dataset/message/source/mailbox/thread/subject metadata, along with
the common document/chunk/version identifiers.

## FinanceBenchDatasetAdapter

`FinanceBenchDatasetAdapter` supports the local layout:

```text
data/financebench/
  data/financebench_open_source.jsonl
  data/financebench_document_information.jsonl
  pdfs/<doc_name>.pdf
```

The default `source_mode="evidence"` builds deduplicated page documents from
the benchmark's supplied `evidence_text_full_page` (falling back to
`evidence_text`) and preserves the provided evidence page. This avoids an OCR
dependency and uses the representation FinanceBench supplies. Each document
is associated with its local PDF when present.

`source_mode="pdf"` performs optional page-level text extraction with the
already installed `pypdf` package. It does not perform OCR. `source_mode="auto"`
uses supplied evidence when available, otherwise PDFs. PDF extraction may be
less reliable for table-heavy reports and should be evaluated before treating
it as a replacement for the supplied evidence text.

FinanceBench metadata is included only when present or directly supplied by
document information: `company`, `ticker`, `fiscal_year`, `filing_year`,
`report_type`, `source_document_id`, `page`, `section`, and `source_file`.
The adapter never fabricates a ticker, filing year, section, or page. Finance
citations use these available fields plus common document/chunk/version IDs.

`iter_questions()` exposes benchmark IDs, questions, answers, source-document
IDs, evidence pages, and metadata to evaluation code. `document_scope_for()`
produces a `RetrievalScope` for the source document; global and document-scoped
evaluation remain distinct modes.

## Chunking

`TextChunker` preserves paragraph blocks when a document has them, splitting a
block only when it exceeds `chunk_size_words`. It retains the existing
configurable overlap for word-window splits. This preserves email
headers/subject-body context and lets a FinanceBench page keep nearby table
labels and paragraphs together where the supplied text has block boundaries.
Chunk-size, overlap, and paragraph preference remain explicit configuration;
the chunker does not introduce an OCR or dataset-specific parser.

## Reproducible protected ingestion

Use `DatasetIngestionRunner` with an explicitly composed protected runtime's
`continual_learning` service. It derives stable request IDs from
dataset/document/version identity, then invokes the existing protected update
path for every adapter document. The continual service independently binds the
full document for safe retry, so a stable ID cannot substitute different
content.
