# Security

Protected mode requires composition through `ProtectedRuntimeFactory`. It
rejects incomplete provider configuration instead of silently falling back to
unencrypted local storage.

- IAM authenticates HMAC-SHA-256 bearer credentials and supplies current user
  attributes; it does not make resource decisions.
- PIP/PDP/PEP evaluates policy. PEP issues a signed, short-lived, resource- and
  policy-bound capability. KMA verifies this capability before DEK operations.
- AES-GCM encrypts each chunk under a unique 256-bit DEK. CP-ABE protects the
  DEK in protected mode. MinIO receives encrypted records and non-secret
  metadata only.
- FAISS receives only verified DP-protected vectors. TenSEAL CKKS secret
  context remains inside the HE provider and is not exposed to FAISS.
- Query text is not persisted by query protection; its keyed HMAC reference is
  not encryption or semantic confidentiality.
- Context reconstruction authenticates its credential through IAM, compares the
  authenticated identity with the retrieval request, then evaluates every
  refined candidate independently through PIP/PDP/PEP. Candidate IDs have no
  key-release authority. Only a signed allow grant reaches KMA, and only the
  resulting successful decrypt enters plaintext context.
- Generation calls that context-reconstruction boundary rather than consuming
  candidates or caller-supplied context. Ollama receives only its authorized
  output, while citations are derived from the same chunk identities. Provider
  failures and malformed responses fail closed; plaintext context and secrets
  are not logged or persisted by the generation provider.
- Every generated result is provenance-validated against the active authorized
  chunks before it leaves `GenerationService`. Bounded PPRG redacts detected
  PII and reflected source labels, blocks secrets and extraction-style output,
  then runs the output-DP release gate. Privacy failures expose neither raw
  output, citations, secret values, nor debug data.
- Security-relevant activity is recorded through structured audit events, not
  ad hoc print logging. Actors and resources are HMAC pseudonyms; allowed
  metadata is limited to correlation, policy, outcome, count, version, and
  non-content error-type fields. Audit persistence rejects plaintext chunks,
  prompts, responses, credentials, DEKs, ABE/KMA secrets, master keys, and raw
  embeddings/vectors. Canonical SHA-256 hash chaining detects mutation before
  a later append or read, and audit reads themselves require IAM plus PEP
  authorization and are recorded.
- Deletion authenticates the requester, checks dataset scope, and executes the
  existing PIP/PDP/PEP path for each current chunk before mutation. It revokes
  the existing KMA per-chunk key before deleting FAISS entries, ciphertext and
  metadata, and unused policy records, then destroys the wrapped key material.
  A failed deletion remains retryable but fail-closed: any ciphertext left by
  an interrupted operation has a revoked key. Deletion verification and audit
  records contain only pseudonymous/non-content correlation data.
- Continual additions and replacements enter the same IAM → PEP → KMA →
  encrypted-storage → DP → FAISS pipeline. A version gate denies every
  candidate for a document while it is updating; predecessor keys are revoked
  and destroyed before the replacement becomes context-eligible. Lifecycle
  journals and audit events exclude plaintext, vectors, DEKs, and secrets.
- The Next.js client is a presentation layer only. It retains a bearer token
  only in browser session storage and proxies only allow-listed backend routes.
  IAM plus the backend PEP-backed administrative operation gate remain
  authoritative for every user/admin route. API serializers omit plaintext,
  policy rules, key IDs/material, credentials, capabilities, embeddings,
  raw audit metadata, and provider/debug logs.
- `POST /auth/login` is intentionally the sole API operation without a bearer
  credential; it invokes an injected external verifier and then IAM token
  issuance. All other allow-listed routes require IAM authentication, and
  administrative operations also require PEP authorization.
- The explicit local-demo launcher is limited to loopback development use and
  requires `HP_RAG_LOCAL_DEMO=true`. Its local credential verifier uses random
  salt plus PBKDF2-HMAC and never stores or logs plaintext passwords. Its
  generated runtime-secret file is ignored, uses cryptographically secure
  random material, persists across restarts until an explicit reset, and is
  separate from MinIO credentials. Local login still only proves identity;
  every query, ingestion, lifecycle, and audit operation traverses IAM and
  the existing PEP/KMA boundaries. It is not a production identity, KMS,
  service-identity, TLS, or secret-provider implementation.
- Phase 21 intermediate ABE/DP/HE configurations are experiment-adapter-only
  and never production runtime selections. Both `HP_RAGApplication` and
  `ProtectedRuntimeFactory` reject `HP_RAG_ABLATION_VARIANT`; the only full
  HP-RAG condition observes normal all-layer composition. Ablation result
  records are append-only and content-minimized to numeric measurements, which
  prevents protected content or key material from being written as experiment
  data.
- The bounded Phase 21 protected runs used real OpenABE, MinIO, OpenDP,
  TenSEAL, and Ollama providers. Their temporary encrypted objects were
  removed and temporary KMA keys revoked/destroyed after successful execution;
  artifacts preserve only numeric evidence and configuration fingerprints.

The local file root key and in-process capability boundary are prototype
controls, not an HSM, KMS, cross-process security boundary, or immutable audit
ledger. OpenABE, MinIO, and Ollama production deployment still require TLS,
secret-provider, service identity, authorization, protected audit retention,
and operational review.
