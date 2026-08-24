# API

No HTTP API is implemented in Phase 0. `python -m hp_rag` is a local
configuration/startup check, not a network service.

The planned backend API will expose endpoints for authentication, ingestion,
retrieval, document lifecycle operations, and auditable administration. Each
endpoint will document its authentication requirement, policy behavior,
request/response schema, errors, and audit behavior before implementation is
marked complete.

The current provider contracts are internal Python interfaces and are not a
public API guarantee.
