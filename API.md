# API

`hp_rag.api.FrontendHttpApplication` is the allow-listed backend boundary for
the Phase 19 Next.js client. It is constructed from an injected
`FrontendApiService`; deployment must inject real protected runtime services,
the authoritative user repository, an external login verifier, and an
`AuditAccessService`-backed audit reader where audit views are enabled.

For an explicitly enabled **local development demo** only, `python -m
hp_rag.api serve` performs that composition with real protected providers,
ignored local runtime secrets, a PBKDF2-HMAC local credential verifier, durable
local user/policy records, and an IAM/PEP-protected audit reader. It requires
`HP_RAG_LOCAL_DEMO=true` and `HP_RAG_ENVIRONMENT=development` (or
`local-demo`); it is not a production identity or secret-management service.

The routes are `/auth/login`, `/auth/me`, `/query`, `/admin/documents`,
`/admin/deletions/{request_id}`, `/admin/monitoring`, `/admin/audit`,
`/admin/users`, `/admin/policies`, and `/admin/key-lifecycle`. Every route
except login requires a bearer credential. Administrative routes authenticate
through IAM and then use a PEP-backed administrative operation resource; the
browser role view is only UX and conveys no authority.

Responses expose only authorized answer/citation provenance, public identity
attributes, sanitized document lifecycle summaries, aggregate monitoring, and
privacy-minimized audit fields. They never serialize document plaintext,
policy rules, DEKs, root/ABE secrets, key identifiers/material, capabilities,
raw embeddings/vectors, raw audit metadata, or provider logs.

The protected Python retrieval handoff is
`runtime.context_reconstruction.retrieve_and_reconstruct(request, credential,
query_vector)`. It authenticates the credential, runs protected retrieval, and
returns only chunks that independently pass PIP/PDP/PEP and KMA-backed
decryption. The live `/api/query` route reaches the generation handoff below;
it never decrypts retrieval candidates directly.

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
pending, retrieval/context reconstruction denies it. The administrative
document route invokes this boundary and never writes encrypted records,
policies, or FAISS entries directly.

The protected deletion handoff is
`runtime.deletion.delete(deletion_request, credential)`, with idempotent
`retry(...)` and `verify(request_id)` operations. It authenticates the
requester, authorizes document chunks through the composed PEP, and returns
only non-content deletion/verification identifiers and booleans. The existing
`DELETE /admin/documents/{id}` route passes the IAM credential to this boundary
and does not expose deletion reasons, plaintext, DEKs, or audit data.
