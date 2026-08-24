# Architecture

## Protected runtime

`ProtectedRuntimeFactory` composes the current protected path:

```text
IAM -> PIP -> PDP -> PEP -> signed AuthorizationGrant -> KMA
    -> AES-GCM chunk encryption + OpenABE CP-ABE DEK envelope -> MinIO

plaintext chunk -> Ollama embedding -> OpenDP -> attested protected embedding
    -> FAISS candidate IDs -> TenSEAL CKKS refinement -> ranked candidate IDs
    -> per-chunk PIP/PDP/PEP -> KMA -> authorized minimal context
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

## Current limits

Protected composition is implemented; real OpenABE/WSL, Windows-host Ollama,
and live Windows MinIO verification passed. There is still no
HTTP API, generation, audit chain, deletion workflow, or frontend.
