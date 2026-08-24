# Architectural Decisions

## AD-001 — Chunk-first protection

Documents are normalized and chunked before PII detection, sensitivity,
policy assignment, encryption, and embedding. Every chunk has its own identity
and policy attributes.

## AD-002 — Capability-bound KMA authorization

KMA no longer accepts an unverified policy decision. PEP issues a short-lived,
signed `AuthorizationGrant` after PIP/PDP evaluation. KMA verifies the grant
and its policy/resource binding before releasing or authorizing key material.

## AD-003 — CP-ABE policy derivation

`CPABEPolicyTranslator` deterministically derives OpenABE expressions from
dataset, roles, departments, clearance, and purpose. User attributes are
derived only from the signed authorization grant.

## AD-004 — Mandatory protected storage providers

Protected runtime requires OpenABE and MinIO. In-memory and JSON repositories
remain limited to tests and local demonstrations; protected mode refuses a
missing CP-ABE provider or a non-MinIO storage selection.

## AD-005 — Attested DP vector boundary

The privacy service creates canonical operation metadata and HMAC-attests each
DP-protected embedding. FAISS validates that attestation instead of trusting a
caller-controlled metadata field.

## AD-006 — Candidate-only CKKS refinement

FAISS performs ANN selection on attested DP vectors. TenSEAL encrypts and
reranks only those candidate vectors. CKKS representations are ephemeral and
FAISS never receives the CKKS context.

## AD-007 — Policy-resolved context reconstruction

CKKS-refined candidate IDs are not authorization evidence. Context
reconstruction authenticates the caller, resolves each candidate's encrypted
metadata and assigned policy through an injected `PolicyRepository`, then uses
the existing PIP/PDP/PEP capability path before KMA-backed decryption. A
missing policy or denied decision contributes no plaintext context.
