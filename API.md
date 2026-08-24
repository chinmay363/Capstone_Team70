# API

No HTTP API is implemented. `hp_rag.composition.ProtectedRuntimeFactory` is an
internal Python composition boundary, not a network service. It requires
injected secret material and a real MinIO client in protected mode.

Future HTTP routes must authenticate through IAM and use the composed PEP
authorization path; routes must never construct `PolicyDecision` values for
KMA or storage directly.
