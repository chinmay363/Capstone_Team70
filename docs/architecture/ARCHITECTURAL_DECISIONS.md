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

## AD-012 — Per-item credential re-issuance in the Phase 21 experiment loop

`run_real_variant()` previously issued one 5-minute IAM bearer token before
its entire N-item protected loop and reused it for every
`context.reconstruct()`/`generation.generate()` call. A sufficiently long
real-generation run (E4/E5, observed 13-19 s/item at N=30) could outlast
that single token and fail the whole stage with `AuthenticationError:
Credential has expired.` rather than any per-item failure. The loop now
re-issues a fresh token immediately before each protected-path item,
mirroring how a real client refreshes an expiring credential rather than
holding one token for an unbounded run. This decision is scoped to the
Phase 21 stagewise experiment adapter; production IAM/`HMACTokenCodec` TTL
configuration is unchanged.

## AD-013 — Phase 21 DP epsilon is a runtime-configurable research parameter

`experiments/hp_rag/workload.py` hardcoded both `EmbeddingPrivacyConfiguration`'s
and `OutputPrivacyConfiguration`'s epsilon to `1.0`. This both violated the
project's own configuration rule (never hard-code epsilon) and concealed a
measured miscalibration: at epsilon=1.0, the existing L1-clipped
vector-Laplace mechanism adds noise with mean magnitude roughly 700x the
surviving per-dimension signal for this project's actual 768-dimension
bge-base-en-v1.5 embeddings (L2-normalized to 1.0, L1 norm approximately
21.5), collapsing retrieval recall from 1.0 to roughly 0.17-0.2 from E2
onward and propagating into E3-E5 answer quality. `HP_RAG_EMBEDDING_DP_EPSILON`
and `HP_RAG_OUTPUT_DP_EPSILON` environment variables now control these
values (defaulting to the prior `1.0` for backward compatibility), enabling
an epsilon sweep to find a usable operating point and to report a genuine
measured privacy/utility trade-off curve rather than a single collapsed data
point. These are distinct from the existing production
`HP_RAG_DP_OUTPUT_EPSILON`/`HP_RAG_DP_OUTPUT_BUDGET_EPSILON` variables that
configure `ProtectedRuntimeFactory`'s generation path -- see DEVELOPMENT.md.
See `PRIVACY.md` for the full derivation.


## AD-014 — Embedding-DP mechanism retained; recall collapse documented as a measured research limitation

Context: the 2026-09-01 embedding-DP epsilon sweep (see AD-013,
`EXPERIMENTS.md`) showed recall improving with epsilon but not fully
recovering even at epsilon=250. An external review raised the possibility
that this was an implementation defect (double perturbation, a missing
`FaissProtectedVectorIndex` L2-normalization step, or a separate
sensitivity/clipping-bound bug) rather than a genuine mechanism/utility
tradeoff. A TEST-ONLY retrieval diagnostic
(`scripts/diagnostics/dp_normalization_diagnostic.py`) tested each
hypothesis directly against the real Enron N=30 manifest and the project's
real DP/FAISS classes.

Original alternatives considered: (1) treat the collapse as an
implementation defect and patch `FaissProtectedVectorIndex` and/or the DP
provider; (2) replace the L1-clip vector-Laplace mechanism with an
L2-bounded (Gaussian/analytic Gaussian) mechanism, which is more
dimension-efficient for this project's L2-normalized embeddings; (3)
document the measured behavior as-is and leave the mechanism unchanged.

Decision: (3). The diagnostic empirically ruled out double perturbation and
the missing-normalization hypothesis as causes of the recall collapse (a
zero-noise ablation through the real unnormalized index reached
recall@5=1.000, and normalized vs. unnormalized search were
statistically indistinguishable at every swept epsilon, because L1
clipping already forces near-uniform vector magnitudes in this pipeline).
The confirmed root cause -- the L1-clip vector-Laplace mechanism's poor fit
for this project's 768-dimension, L2-normalized embedding geometry -- is a
mechanism/calibration property, not a bug, so the existing
`OpenDPEmbeddingPrivacyProvider` mechanism was left unchanged. The missing
`FaissProtectedVectorIndex` normalization step remains a real, separately
tracked correctness gap (`LIMITATIONS.md`) independent of this decision.

Reason: no evidence of an implementation defect survived direct empirical
testing; changing the DP mechanism (option 2) is a substantive
privacy-relevant redesign that the project's own rules ("do not silently
change architectural boundaries", "DP mechanism is a replaceable component")
require to be a deliberate, separately scoped decision with its own tests
and documented tradeoffs, not a reactive patch applied mid-diagnosis.

Security implications: none -- no production code path was changed.

Privacy implications: none changed. The measured epsilon/recall curve is
now honestly documented as a real privacy/utility limitation of the current
mechanism rather than an assumed or hidden one.

Research implications: this is itself a legitimate measured result for the
paper (the master spec's Ablation Experiments / Research Metrics sections
ask for exactly this kind of trade-off characterization). An L2-bounded
(Gaussian) mechanism is identified as the most promising concrete next step
if better utility at a defensible epsilon is later required, and is
recorded as future work rather than committed to.

Implementation status: documented (`PRIVACY.md`, `LIMITATIONS.md`,
`EXPERIMENTS.md`, `RESEARCH_NOTES.md`); no code changed. This decision is
reversible -- if a future session implements and validates an alternative
mechanism, that would be recorded as a new architectural decision, not a
silent replacement of this one.
