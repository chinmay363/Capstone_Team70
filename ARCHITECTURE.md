# Architecture

## Protected runtime

`ProtectedRuntimeFactory` composes the current protected path:

```text
IAM -> PIP -> PDP -> PEP -> signed AuthorizationGrant -> KMA
    -> AES-GCM chunk encryption + OpenABE CP-ABE DEK envelope -> MinIO

plaintext chunk -> Ollama embedding -> OpenDP -> attested protected embedding
    -> FAISS candidate IDs -> TenSEAL CKKS refinement -> ranked candidate IDs
    -> per-chunk PIP/PDP/PEP -> KMA -> authorized minimal context
    -> local Ollama generation -> bounded PPRG checks/sanitization
    -> OpenDP release/abstain decision -> privacy-protected response/citations
    -> structured audit evidence + separate non-content operational aggregates
```

The `AuthorizationGrant` is issued only after PEP enforcement and is HMAC
verified, resource-bound, policy-bound, and short-lived. KMA rejects raw
`PolicyDecision` values. OpenABE attributes are derived from the signed grant,
not from decryption caller input.

FAISS holds DP-protected values and non-content metadata only. It has no CKKS
context. CKKS vectors and scores are created only for the current candidate set
and are not persisted. Query text and its vector are transient in the trusted
retrieval process; the HMAC query reference is correlation metadata only.

`ContextReconstructionService` authenticates the retrieval credential before
using refined candidates. It reads only encrypted-record metadata for PEP
evaluation, resolves the assigned policy from an injected policy repository,
and passes a PEP-issued grant to KMA only for an ALLOW. Plaintext is produced
only after this sequence and consists solely of successfully authorized chunks.

## Monitoring and audit

`ObservabilityService` is composed once for the protected runtime and is
injected at security-relevant boundaries. `AuditService` accepts only a narrow
allow-list of correlation/provenance fields, HMAC-pseudonymizes actor and
resource identifiers, and rejects content and secret-bearing field names.
`AuditIntegrityService` stores canonical SHA-256 hash-chain events in the
configured JSONL audit repository. The chain is checked before append and read,
making mutation detectable; it is not an immutability claim for the local file.

`MonitoringService` is deliberately separate: it keeps service/event counters
and failure totals, not audit records or request payloads. Audit reads use an
`AuditAccessService` that reuses IAM authentication and PIP/PDP/PEP
authorization and records the read. IAM, PEP, KMA, encrypted storage,
retrieval/context reconstruction, privacy accounting/PPRG, and generation all
emit privacy-minimized lifecycle/outcome events through this shared boundary.

## Current limits

Protected composition is implemented; real OpenABE/WSL, Windows-host Ollama
embeddings and generation, and live Windows MinIO verification passed.
`GenerationService` only accepts the result of context reconstruction and
builds citations from the authorized chunks it sends to Ollama. Before return,
`ResponsePrivacyService` validates that provenance, performs bounded PPRG
sanitization/blocking, and applies separately accounted OpenDP randomized
response to the release/abstain decision. There is still no HTTP API, full
deletion workflow, or frontend.
