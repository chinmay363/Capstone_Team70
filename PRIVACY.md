# Privacy

## Current status

The current package performs deterministic, local PII detection and separate
sensitivity/privacy classification per `DocumentChunk`. It does not yet
perform differential privacy, query protection, output protection, PPRG, or
deletion. AES-GCM encrypted chunk storage with an OpenABE CP-ABE DEK envelope
is implemented separately from the preserved plaintext baseline.

## Privacy design

The target pipeline detects PII per chunk after chunking, then derives
sensitivity and privacy levels from findings, content, metadata, dataset, and
organizational configuration. The implemented detectors cover structured
email, phone, IP address, identifier, and Luhn-valid financial patterns plus
a conservative person-name heuristic. Detection outcomes use
`NONE_DETECTED`, `POSSIBLE`, and `DETECTED`; absence of a finding is not
treated as proof that no personal data exists. Findings retain category,
confidence, detector, and span only, not matched plaintext values.

`DocumentIngestionService` enforces the ordering normalize → chunk → detect
PII → classify sensitivity/privacy → assign policy. Its output is encrypted
with AES-GCM before storage; the repository does not retain plaintext chunk
content. OpenABE CP-ABE protects the per-chunk DEK when its WSL provider is
configured; its authority material remains outside the application database.

`OllamaEmbeddingProvider` receives plaintext chunks only transiently in the
trusted offline indexing path. It records model, dimension, dataset,
timestamp, and non-secret configuration with each returned vector. It does
not persist raw vectors, and it must not embed encrypted ciphertext. Phase 9
will apply DP before any permanent vector storage.

Phase 9 implements OpenDP vector-Laplace protection after explicit L1
clipping. Each protected embedding has a structured operation reference and
records the mechanism, clipping bound, and sensitivity. Embedding budgets are
named separately from future query and output budgets; unavailable or
exhausted budgets deny the operation. Epsilon, delta, clipping, and sensitivity
are research configuration, not legal defaults. The current Laplace mechanism
uses delta 0; a configured delta is accounting metadata, not a claim of an
approximate-DP mechanism.

The Phase 10 HP-RAG FAISS index accepts only embeddings bearing a Phase 9
privacy-operation reference. It retains no plaintext chunk content or key
material and returns candidate chunk references only.

Separate configurable privacy budgets will be used for embeddings, queries,
and output. Epsilon values in `.env.example` are development defaults for
configuration validation only; they are not GDPR requirements and no DP
mechanism consumes them yet.

Phase 11 retains raw query text only transiently. It derives a keyed HMAC
reference for correlation, hands a transient encoded vector to FAISS, and
creates audit metadata containing the reference rather than query content.
The reference is not query encryption or semantic confidentiality. A separate
query budget gate fails closed when configured and unavailable or exhausted.

## Data minimization and limits

The domain model records source identity needed for access and deletion.
Future audit events must avoid plaintext document content and raw PII. The
legacy baseline contains plaintext processing and is not a privacy-preserving
mode. PII detection, DP, and LLM output safeguards all have known false
positive, false negative, and utility limitations that will be measured rather
than assumed away.
