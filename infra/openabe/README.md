# OpenABE command-tool image

HP-RAG uses the real `NyuB/openABE-tools` workflow through the configured
`HP_RAG_OPENABE_IMAGE`. The Python adapter is
`hp_rag.security.encryption.openabe`; it runs Docker with network isolation and
mounts authority material only for the command invocation. It remains
fail-closed and never falls back to plaintext encryption.

Build the already verified local image from the upstream checkout, then export:

```powershell
$env:HP_RAG_OPENABE_IMAGE='hp-rag-openabe-tool:local'
```

Run the focused live integration command in
`docs/development/COMMANDS.md` afterwards.
