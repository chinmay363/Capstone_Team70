# API

No HTTP API is implemented. `hp_rag.composition.ProtectedRuntimeFactory` is an
internal Python composition boundary, not a network service. It requires
injected secret material, a real MinIO client, and an assigned-policy
repository in protected mode.

The protected Python retrieval handoff is
`runtime.context_reconstruction.retrieve_and_reconstruct(request, credential,
query_vector)`. It authenticates the credential, runs protected retrieval, and
returns only chunks that independently pass PIP/PDP/PEP and KMA-backed
decryption. A future HTTP route must call this boundary rather than decrypting
retrieval candidates directly.

The protected generation handoff is
`runtime.generation.generate(request, credential, query_vector)`. It always
performs that reconstruction before calling Ollama, never accepts caller-supplied
raw context, and returns citations derived from the authorized chunks actually
used. Before return, PPRG validates those citations, sanitizes or blocks unsafe
output, and applies the configured output-DP release/abstain decision. Empty
context returns a safe response without a model call; provider, privacy, or
budget errors are surfaced rather than falling back to an alternate path.

Future HTTP routes must authenticate through IAM and use the composed PEP
authorization path; routes must never construct `PolicyDecision` values for
KMA or storage directly.

The protected continual-learning handoff is
`runtime.continual_learning.ingest(request_id, document, requested_by,
credential)` with `retry(...)` using the same request ID. It evolves corpus and
index representations only after the existing protected ingestion stages
complete; it is not an LLM fine-tuning endpoint. While a document version is
pending, retrieval/context reconstruction denies it. A future route must not
write encrypted records, policies, or FAISS entries directly.

The protected deletion handoff is
`runtime.deletion.delete(deletion_request, credential)`, with idempotent
`retry(...)` and `verify(request_id)` operations. It authenticates the
requester, authorizes document chunks through the composed PEP, and returns
only non-content deletion/verification identifiers and booleans. There is no
HTTP deletion route yet; a future route must pass the IAM credential to this
boundary and must not expose deletion reasons, plaintext, DEKs, or audit data.
