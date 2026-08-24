# GDPR-Aligned Technical Controls

This document records technical controls relevant to GDPR-aligned design. It
does not assert legal compliance, which depends on deployment, governance,
and organizational processes beyond this prototype.

| Control | Current implementation | Code location | Status | Limitation |
|---|---|---|---|---|
| Privacy by design | Explicit privacy, policy, KMA, and audit interfaces | `hp_rag/interfaces/` | Foundation implemented | Several providers remain pending |
| Data minimization | PII findings exclude matched values; source-linked entities support scoped handling | `hp_rag/classification/`, `hp_rag/domain/models.py` | Partially implemented | Legacy baseline stores plaintext artifacts |
| Purpose limitation | PIP/PDP/PEP checks request purpose against user/resource policy | `hp_rag/policy/` | Partially implemented | No HTTP endpoint integration yet |
| Access control | IAM attributes and explicit PIP/PDP/PEP enforcement | `hp_rag/identity/`, `hp_rag/policy/` | Implemented in backend modules | Retrieval integration pending |
| Integrity/confidentiality | KMA DEK wrapping and AES-GCM encrypted chunk storage | `hp_rag/kma/`, `hp_rag/encryption/` | Partially implemented | CP-ABE protection is blocked |
| Storage limitation/deletion | Lifecycle and deletion evidence models | `hp_rag/domain/models.py` | Foundation implemented | Deletion workflow pending |
| Accountability | Audit event model and repository contract | `hp_rag/domain/models.py`, `hp_rag/interfaces/` | Foundation implemented | Persisted audit chain pending |

Future changes must update this table to reflect actual rather than intended
controls.
