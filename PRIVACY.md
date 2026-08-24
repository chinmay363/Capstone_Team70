# Privacy

PII detection and sensitivity classification run independently for each chunk
after chunking. Findings retain category, confidence, detector, and span—not
matched values. Automated detection remains fallible and does not establish
legal status.

OpenDP applies pure vector Laplace noise after explicit L1 clipping. The
privacy level selects epsilon, clipping bound, and sensitivity for each
embedding operation. Pure Laplace releases report delta `0.0`; configurable
delta capacity is not presented as an approximate-DP guarantee.

Only privacy-service-issued, attested protected embeddings may enter the
HP-RAG FAISS index. Query budgets are separate from embedding budgets. Current
query handling minimizes persistence with a keyed reference but does not claim
query encryption, semantic privacy, or query DP: query text/vector are
transient within the trusted retrieval process before CKKS candidate refinement.

Generation receives transient, already-authorized plaintext context only. The
Ollama generation provider does not persist or log that context and returns
non-content source citations. Output privacy and response sanitization are
deferred to Phase 15; Phase 14 does not claim output DP.
