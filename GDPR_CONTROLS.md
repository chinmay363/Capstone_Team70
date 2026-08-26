# GDPR-Aligned Technical Controls

This prototype records technical controls relevant to GDPR-aligned design; it
does not assert legal compliance.

| Control | Current state | Limitation |
|---|---|---|
| Data minimization | Chunk PII findings omit values; query audit metadata uses a keyed reference; PPRG redacts detected output PII and source-label reflections | Trusted transient plaintext remains necessary for indexing/retrieval/generation |
| Access control | IAM, PIP/PDP/PEP, signed capabilities, KMA, per-chunk reconstruction, context-bound generation, citation validation, and the backend API adapter are composed | Production service isolation, TLS, and identity deployment remain required |
| Confidentiality/integrity | AES-GCM, CP-ABE envelope, encrypted MinIO records, local context-bound generation, and output release gate | Output DP applies to the release decision, not all semantic inference; production TLS, identity, and secret-provider review remain required |
| Purpose limitation | PDP checks user/resource/request purpose before every context decrypt | Production policy persistence remains a deployment requirement |
| Accountability | Structured pseudonymous audit events have a tamper-evident hash chain; deletion operation evidence is retained without plaintext/reasons | Local audit persistence is not immutable and needs protected production retention |
| Storage limitation | Authenticated deletion removes encrypted records/metadata, DP-FAISS entries, and unused policies; per-chunk keys are revoked then destroyed and verification evidence is produced. Protected version replacement keeps pending/stale versions out of context. | Does not claim model-weight unlearning; source-dataset deletion and retention decisions remain deployment/legal workflows |
