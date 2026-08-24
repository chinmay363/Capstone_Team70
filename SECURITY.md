# Security

## Current status

Implemented: security-relevant domain entities, provider boundaries,
environment validation, typed failure classes, and signed bearer-token IAM.
`HMACTokenCodec` validates issuer, signature, structure, and expiry before a
token subject is resolved through the current user repository; inactive and
unknown identities are denied. IAM returns identity attributes only.
PIP/PDP/PEP and a prototype KMA/key hierarchy are active. No CP-ABE,
encrypted chunk storage, TLS enforcement, or tamper-evident audit
implementation is active yet.

## Threat model

The target system considers unauthorized users, unavailable or untrusted
policy/key services, honest-but-curious retrieval infrastructure, protected
content and embedding leakage, repeated-query inference, compromised service
boundaries, stale deleted data, unauthorized key requests, excessive logging,
and extraction attacks against generation.

The current foundation does not mitigate these threats beyond not presenting
stub interfaces as working protections.

## Planned controls

- IAM provides active user identity and verified user attributes. The current
  codec uses HMAC-SHA-256 with an injected key of at least 32 bytes.
- PIP/PDP/PEP is implemented. The PIP validates identity, resource, and
  request attributes; the PDP evaluates lifecycle, dataset scope, clearance,
  role, department, purpose, and declarative policy rules; the PEP permits
  only an explicit allow and denies unavailable or malformed evaluations.
- KMA controls key generation, release, rotation, revocation, and destruction
  independently of storage. The implemented KMA generates one random 256-bit
  DEK per chunk and stores it only AES-GCM wrapped by a separate root-key
  provider. Release requires an allow decision whose policy ID matches the
  protected-key record. Key lifecycle states prevent release after revocation
  or destruction.
- Per-chunk envelope encryption will use AES-GCM for content with a protected
  DEK; the CP-ABE provider will be selected and documented before Phase 7 is
  marked complete.
- Audit will minimize protected content and maintain a hash chain.
- Networked production deployment will require TLS and authenticated service
  channels. Local development startup does not provide TLS.

## Current limitations

The `LocalFileMasterKeyProvider` stores a development root key on local disk;
it is not an HSM, cloud KMS, or production key-custody solution. It attempts
POSIX-style owner-only file permissions, but Windows ACL enforcement remains a
deployment responsibility. CP-ABE DEK protection and encrypted chunk storage
are not implemented yet.

Plaintext is currently permitted only in the local, trusted in-memory
preparation path. It is normalized, chunked, classified, and policy-assigned
before any planned persistent representation. This is not a substitute for
encryption at rest.

The local in-memory user repository is not a production identity store, and
the current token issuer does not implement credential login, revocation
lists, refresh tokens, or multi-service asymmetric verification. A secret
provider must supply the signing key at composition time; no local
configuration value is treated as an HSM or production KMS.
