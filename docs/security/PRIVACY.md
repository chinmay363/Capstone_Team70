# Privacy

PII detection and sensitivity classification run independently for each chunk
after chunking. Findings retain category, confidence, detector, and span—not
matched values. Automated detection remains fallible and does not establish
legal status.

OpenDP applies pure vector Laplace noise after explicit L1 clipping. The
privacy level selects epsilon, clipping bound, and sensitivity for each
embedding operation. Pure Laplace releases report delta `0.0`; configurable
delta capacity is not presented as an approximate-DP guarantee.

**Measured epsilon/utility characteristic (2026-09-01, Phase 21 stagewise
Enron N=30).** The mechanism L1-clips each embedding to `clipping_bound`,
then adds i.i.d. Laplace(scale = `sensitivity / epsilon`) noise to every
dimension. Measuring this project's actual bge-base-en-v1.5 output (500
vectors, 768 dimensions, `index/stagewise_enron_e0/enron_embeddings.npy`)
found L2 norm exactly 1.0 (the model normalizes it) but L1 norm approximately
21.5. At the previously hardcoded `clipping_bound=1.0`, `sensitivity=1.0`,
`epsilon=1.0`, every embedding was L1-clipped to roughly 1/21.5 of its true
magnitude before noise was added, and the mean per-dimension Laplace noise
magnitude was approximately 700x the mean per-dimension clipped-signal
magnitude -- effectively replacing the embedding with near-pure noise. This
was measured as a retrieval recall collapse from 1.0 (E0/E1, no DP) to
roughly 0.17-0.2 once DP is enabled (E2 onward), which then propagates into
E3-E5 answer quality since the LLM is given the wrong retrieved context.
Because `sensitivity` is kept equal to `clipping_bound` in this
configuration, scaling both together does not change the noise-to-signal
ratio -- only `epsilon` does. This is not a mechanism defect: pure epsilon-DP
is being correctly applied; `epsilon=1.0` is simply an extremely strict
(high-noise) operating point for a 768-dimension vector-Laplace release at
this embedding scale. The Phase 21 experiment adapter's epsilon is now
runtime-configurable (`HP_RAG_EMBEDDING_DP_EPSILON`,
`HP_RAG_OUTPUT_DP_EPSILON`; default `1.0`, unchanged unless set) specifically
so an epsilon sweep can be run and a real privacy/utility trade-off curve
reported, rather than treating one collapsed data point as representative.
No production `ProtectedRuntimeFactory` default was changed by this
finding.

A 2026-09-01 diagnostic (`scripts/diagnostics/dp_normalization_diagnostic.py`,
TEST-ONLY, retrieval-only) investigated whether this recall collapse was
actually an implementation defect rather than an epsilon/utility tradeoff --
specifically whether `FaissProtectedVectorIndex`'s use of raw
`faiss.IndexFlatIP` (it does not L2-normalize document or query vectors,
unlike the E0/E1 baseline path, which explicitly normalizes both) was the
cause. A TEST-ONLY zero-noise ablation through the real unnormalized index
reached `recall@5 = 1.000`, empirically ruling this out: because L1 clipping
forces every embedding to nearly the same L1 norm, raw inner product and
cosine similarity rank candidates almost identically here, and normalized
vs. unnormalized search produced statistically indistinguishable results at
every swept epsilon. The missing normalization is still a real, tracked gap
(`LIMITATIONS.md`) worth fixing for robustness against future embedding
models, but it is not the source of the measured collapse. The confirmed
cause is the L1-clip vector-Laplace mechanism's dimensional inefficiency for
this project's L2-normalized, 768-dimension embeddings -- see `EXPERIMENTS.md`
"DP recall-collapse diagnostic" for the full evidence. This remains an
open, documented research limitation; the mechanism itself was not changed.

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
