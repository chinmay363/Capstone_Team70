# GDPR-Aligned Technical Controls

This prototype records technical controls relevant to GDPR-aligned design; it
does not assert legal compliance.

| Control | Current state | Limitation |
|---|---|---|
| Data minimization | Chunk PII findings omit values; query audit metadata uses a keyed reference; PPRG redacts detected output PII and source-label reflections | Trusted transient plaintext remains necessary for indexing/retrieval/generation |
| Access control | IAM, PIP/PDP/PEP, signed capabilities, KMA, per-chunk reconstruction, context-bound generation, and citation validation are composed | No HTTP/service deployment boundary yet |
| Confidentiality/integrity | AES-GCM, CP-ABE envelope, encrypted MinIO records, local context-bound generation, and output release gate | Output DP applies to the release decision, not all semantic inference; production TLS, identity, and secret-provider review remain required |
| Purpose limitation | PDP checks user/resource/request purpose before every context decrypt | Production policy persistence remains a deployment requirement |
| Accountability | Audit event model and minimized query event exist | Tamper-evident audit repository is not implemented |
| Storage limitation | Active-index lifecycle synchronization exists | Full deletion/unlearning is not implemented |
