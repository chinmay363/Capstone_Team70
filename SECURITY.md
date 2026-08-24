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

The local file root key and in-process capability boundary are prototype
controls, not an HSM, KMS, or cross-process security boundary. OpenABE, MinIO,
and Ollama production deployment still require TLS, secret-provider, service
identity, authorization, and operational review.
