# GDPR-Aligned Technical Controls

This document records technical controls relevant to GDPR-aligned design. It
does not assert legal compliance, which depends on deployment, governance,
and organizational processes beyond this prototype.

| Control | Current implementation | Code location | Status | Limitation |
|---|---|---|---|---|
| Privacy by design | Explicit privacy, policy, KMA, and audit interfaces | `hp_rag/interfaces/` | Foundation implemented | Several providers remain pending |
| Data minimization | PII findings exclude matched values; source-linked entities support scoped handling | `hp_rag/classification/`, `hp_rag/domain/models.py` | Partially implemented | Legacy baseline stores plaintext artifacts |
| Purpose limitation | User and request models contain purpose fields | `hp_rag/domain/models.py` | Foundation implemented | PDP enforcement pending |
| Access control | Policy context and decision model | `hp_rag/domain/models.py` | Foundation implemented | IAM/PDP/PEP pending |
| Integrity/confidentiality | KMA wraps per-chunk DEKs; content encryption pending | `hp_rag/kma/` | Partially implemented | CP-ABE and encrypted storage pending |
| Storage limitation/deletion | Lifecycle and deletion evidence models | `hp_rag/domain/models.py` | Foundation implemented | Deletion workflow pending |
| Accountability | Audit event model and repository contract | `hp_rag/domain/models.py`, `hp_rag/interfaces/` | Foundation implemented | Persisted audit chain pending |

Future changes must update this table to reflect actual rather than intended
controls.
