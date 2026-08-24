# Architecture

## Protected runtime

`ProtectedRuntimeFactory` composes the current protected path:

```text
IAM -> PIP -> PDP -> PEP -> signed AuthorizationGrant -> KMA
    -> AES-GCM chunk encryption + OpenABE CP-ABE DEK envelope -> MinIO

plaintext chunk -> Ollama embedding -> OpenDP -> attested protected embedding
    -> FAISS candidate IDs -> TenSEAL CKKS refinement -> ranked candidate IDs
```

The `AuthorizationGrant` is issued only after PEP enforcement and is HMAC
verified, resource-bound, policy-bound, and short-lived. KMA rejects raw
`PolicyDecision` values. OpenABE attributes are derived from the signed grant,
not from decryption caller input.

FAISS holds DP-protected values and non-content metadata only. It has no CKKS
context. CKKS vectors and scores are created only for the current candidate set
and are not persisted. Query text and its vector are transient in the trusted
retrieval process; the HMAC query reference is correlation metadata only.

## Current limits

Protected composition is implemented and real OpenABE/WSL verification passed.
It cannot be declared deployed until live MinIO and Ollama validation is
available. There is still no
HTTP API, context reconstruction, generation, audit chain, deletion workflow,
or frontend.
