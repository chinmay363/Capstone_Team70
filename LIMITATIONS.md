# Limitations

- Ollama embeddings and generation, and MinIO are verified against the existing
  Windows-host services.
- The WSL Python environment used for OpenABE verification does not currently
  have TenSEAL, OpenDP, or FAISS for a complete WSL regression run.
- The local KMA root-key provider and in-process authorization capability are
  development boundaries, not enterprise HSM/KMS or service isolation.
- Embedding DP guarantees depend on configured clipping/sensitivity. Output DP
  is limited to the separately budgeted randomized release/abstain decision;
  it does not make arbitrary natural-language semantics private or eliminate
  all model inference/hallucination risks. Query DP is not implemented.
- CKKS performance and approximation error have not been measured on realistic
  embeddings or candidate sets.
- Continual learning is protected corpus/index evolution, not LLM fine-tuning.
  The FAISS implementation is in-process; after an unexpected process restart,
  a pending operation remains fail-closed and requires an explicit protected
  retry/reindex. Phase 17 removes protected document representations and
  destroys their per-chunk key material, but cannot claim source-dataset
  deletion, immutable audit storage, or model-weight/mathematical unlearning.
  PPRG detects structured PII/secrets and extraction patterns but
  cannot guarantee recognition of every sensitive disclosure. The injected
  in-memory policy
  repository is suitable only for tests/local demonstrations; a production
  deployment needs durable policy persistence and service identity.
- The frontend remains a presentation layer: deployments must compose it with
  a real protected backend, external login provider, and separately authorized
  audit-access adapter. Missing adapters fail closed.
- Phase 20's canonical Enron baseline generator is `qwen2.5:7b-instruct`,
  which is not installed on the Windows host. The explicitly labeled available
  `llama3.1:latest` smoke also could not run: Ollama reported 896.3 MiB
  available memory for a model requiring 4.8 GiB. No alternate-model baseline
  result was recorded. The live Hugging Face source-loader check remained
  pending beyond its bounded window; cached normalized artifacts and indexes
  were verified instead.
- The verified frontend install reports three high-severity npm audit advisories
  in the pinned dependency graph. They require a separately reviewed dependency
  upgrade and were not changed as part of this Phase 19 verification remediation.
- Phase 21 has a verified immutable ablation catalog and a read-only 100-query
  baseline import, but no real `baseline_abe`, `baseline_abe_dp`,
  `baseline_abe_dp_he`, or `full_hp_rag` corpus experiment has yet run. Those
  require a provisioned protected Enron workload and explicit adapters around
  the already verified real providers; configuration, unit coverage, or prior
  provider smoke results are not performance/utility/privacy measurements.
