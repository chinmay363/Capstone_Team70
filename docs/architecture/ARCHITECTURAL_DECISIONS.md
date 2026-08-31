# Architectural Decisions

## Phase 19 — backend-authoritative frontend API

The Next.js frontend is a same-origin proxy client, not a security boundary.
`FrontendApiService` and `FrontendHttpApplication` form a small,
dependency-injected Python application/API layer. Login depends on an injected
credential verifier; no user-ID-to-token shortcut exists. Admin routes use IAM
and a PEP-backed administrative resource before delegating to existing lifecycle
services. Audit reads are unavailable unless an injected AuditAccessService
adapter authorizes them.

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

## AD-008 — Context-bound local generation

Generation has no parallel raw-context path. `GenerationService` invokes the
policy-resolved context reconstruction boundary and passes only its authorized
chunks to the configured local Ollama provider. The generated result carries
non-content source citations derived from those chunks. Empty context does not
invoke a model, and provider failures surface as fail-closed errors.

## AD-009 — Bounded PPRG and explicit output-DP scope

Every protected generated response is screened by `ResponsePrivacyService`
before release. `OutputSanitizer` iterates no more than the configured limit,
redacts structured PII, and blocks secret/extraction disclosures. A distinct
OpenDP Boolean Randomized Response mechanism then privatizes the binary
release/abstain decision under an output-only budget; it does not claim to make
unbounded natural-language semantics differentially private. A DP abstention
returns no citations.

## AD-010 — Preserve a truly non-private baseline

The final audit removed the unused baseline no-op privacy seam. The standalone
`enron_rag` retrieval and generation path is plain BGE/FAISS/BM25/Ollama code
with no HP-RAG privacy/security hook. This preserves its historical behavior
and keeps protected components exclusively in `hp_rag`; result artifacts remain
read-only.

## AD-011 — Login is the sole unauthenticated API operation

`FrontendHttpApplication` selects `POST /auth/login` before requiring a bearer
credential so an injected external verifier can issue an IAM token. Every
other allow-listed route authenticates through IAM and, where required, PEP.
This corrects route ordering without adding a backend authorization bypass.
