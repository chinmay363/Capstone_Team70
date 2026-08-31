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
Ollama generation provider does not persist or log that context. Before return,
PPRG validates authorized citation provenance, redacts detected PII indicators and
source-label reflections, and blocks secret/extraction disclosures under a
configured iteration limit.

Output DP is separately budgeted from embedding DP. `OpenDPOutputPrivacyProvider`
uses Boolean Randomized Response for the binary release/abstain decision, with
the configured output epsilon recorded in the resulting privacy operation. An
abstention returns no citations. This is not a claim that arbitrary generated
natural-language content is itself semantically differentially private; PPRG
and the Phase 13 authorization boundary remain the disclosure controls.

Phase 16 audit and monitoring do not persist response text, generated context,
raw query text, document plaintext, credentials, DEKs, master/ABE secrets, or
raw embeddings. Audit correlation uses an injected-key HMAC pseudonym for
actors and resources; monitoring retains only aggregate service/event and
failure counts. Privacy-budget events record budget scope, operation reference,
epsilon/delta, and outcome without retaining protected payloads.

Phase 17 deletion removes the protected runtime's document-derived encrypted
records, DP-protected FAISS values, associated metadata, and unreferenced
policies, then uses per-chunk KMA key destruction for cryptographic erasure.
The deletion journal deliberately excludes the request reason and plaintext;
audit evidence is similarly minimized. This is not a claim to erase facts from
Ollama model weights: this runtime has no model training or persistent response
cache to unlearn.

Phase 18 continual learning means protected corpus/index evolution only. New
or replacement documents still pass classification, per-chunk policy/ABE
encryption, transient embedding, DP protection, and FAISS attestation. The
version/operation journals and audit events retain non-content identifiers and
state only; an `updating` version is denied before any context decrypt. This is
not model fine-tuning or a claim of model-weight unlearning.

## Phase 21 experiment boundary

Ablation conditions that omit embedding DP, query minimization, or PPRG are
research-only configurations and are explicitly marked as such in immutable
experiment manifests. They cannot be set on `ProtectedRuntimeFactory` or the
normal application. Experiment result artifacts accept only numeric per-query
metrics, so prompts, responses, plaintext chunks, raw embeddings, DEKs, and
secrets cannot be recorded as ablation evidence. Missing privacy/grounding
measurements are reported as unavailable rather than inferred from a variant's
configuration.

The bounded real Phase 21 execution used OpenDP for embedding protection in
the DP conditions and the output release gate in full HP-RAG. It records only
epsilon consumption (2.0 for embedding-only conditions and 4.0 total for the
full two-query run), never a protected embedding, response, or DP random draw.
These values are execution evidence, not a semantic privacy-leakage score.
