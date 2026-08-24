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

Future HTTP routes must authenticate through IAM and use the composed PEP
authorization path; routes must never construct `PolicyDecision` values for
KMA or storage directly.
