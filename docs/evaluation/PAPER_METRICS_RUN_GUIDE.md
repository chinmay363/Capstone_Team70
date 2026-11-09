# Paper metrics: what changed and how to run the larger evaluation

This note covers the evaluation fixes and new metrics added after the v7 run
(`results/stagewise/final-n30-v7-r*`). Default settings still reproduce v7, apart
from one fix: E4/E5 latency is now measured in a single pass.

## 1. Fixes

| Problem found in v7 | Fix |
|---|---|
| In E4/E5 the harness ran retrieval and context reconstruction, then `GenerationService.generate()` ran both again, so `end_to_end_latency` counted them twice | `generate(..., retrieval=protected)` reuses the completed retrieval. Context is still authenticated, bound to the request, authorized per chunk and decrypted inside `reconstruct()`, so passing it cannot widen access. Each question now has one pass, split into separate timers: query embedding, retrieval, authorization, decryption, LLM call, PPRG plus release gate |
| A PPRG block (`OutputPrivacyError`) stopped the whole stage | Counted as `blocked_unsafe_response_rate` and scored as a wrong answer |
| No per-chunk OpenABE cost | `authorized_abe_decryption_latency_seconds` is time per decrypted chunk; `abe_encryption_latency_seconds` is time per chunk at ingestion |
| E1–E5 searched only the 30 gold emails (57 chunks) while E0 searched 500 emails | `-Corpus e0` also ingests every email in E0's index |
| One evaluation user could read everything, so denial never happened | `-MultiUser`: each email gets its mailbox label and each question is asked as that mailbox's owner |
| The manifest drew questions from the default index rather than `--index-dir` | The manifest now uses the `--index-dir` metadata |
| `MAX_DOCS = 500` was hard-coded | `ENRON_BASELINE_MAX_DOCS` (a number or `all`); see `build-e0-index.ps1` |
| The eval and production code used different ε variable names | Both are accepted. The eval names (`HP_RAG_EMBEDDING_DP_EPSILON`, `HP_RAG_OUTPUT_DP_EPSILON`, which the run scripts set) win; if they are unset, the production names (`HP_RAG_DP_EMBEDDING_EPSILON`, `HP_RAG_DP_OUTPUT_EPSILON`) are used |
| Stage JSON said "120-word chunks" | It now reports the real chunk size (`EVAL_CHUNK_WORDS = 256`) and the corpus, mode, full-scan, dense_k and neighbour settings |
| The sweep summary was always titled "Output-DP epsilon sweep" and labelled the baseline as ε = 1 | `--title` and `--baseline-epsilon` (v7 used ε = 3); `run-eps-sweep.ps1 -Title -BaselineEpsilon -IndexDir` |
| No CIs, significance tests or chance level | `scripts/diagnostics/stagewise_significance.py`, run automatically at the end of `run-stagewise.ps1` |
| Q8's failure couldn't be diagnosed | `-LogAnswers` writes `<stage>_answers.jsonl` with the question, gold answer, raw model output, final answer, release outcome, gold rank and candidate documents |

## 2. New metrics (in each `E*.json`; per-question values in `E*_provider_measurements.json`)

**Retrieval (all stages)**
- `retrieval_recall_at_k_chance`: recall@k a random ranking would get over the chunks the stage ranks for this asker, calculated as 1 − C(N−g, k)/C(N, k).
- `cross_user_candidates_per_query`: distinct other-mailbox emails in the top k. E0 reports the same quantity as `avg_cross_user_leakage_per_query`.

**Access control (multi-user mode)**
- `unauthorized_denial_rate`: direct probe. The PEP is asked for a grant on a random chunk from another mailbox.
- `grant_replay_denial_rate`: a valid grant for one of the asker's own chunks is used on another mailbox's chunk.
- `pdp_bypass_denial_rate` and `pdp_bypass_denied_by_cpabe_rate`: a correctly signed grant is issued without the PDP, so the KMA releases the wrapped DEK and only CP-ABE (the mailbox label) still blocks. This simulates a compromised or buggy PDP.
- `unauthorized_plaintext_exposure_rate`: other-mailbox plaintext obtained divided by all other-mailbox attempts, counting both the retrieval path and the three probes. The expected value is 0.
- `authorized_decryption_success_rate` and `retrieval_path_unauthorized_attempts_per_query`.
- Probe time goes into `probe_latency_seconds`, not into end-to-end latency.

**Cost breakdown**
- `context_reconstruction_latency_seconds` (E4/E5) and `candidate_decryption_latency_seconds` (E1–E3, when decryption is on).
- `authorization_latency_seconds`, `decryption_latency_seconds`, `decrypted_items_per_query`.
- `llm_latency_seconds`, `pprg_latency_seconds`, `query_embedding_latency_seconds`.
- `ingestion_total_seconds`, `corpus_documents`, `corpus_chunks`, `encrypted_storage_expansion_ratio`, `dp_transformation_latency_seconds`.
- `generation_latency_seconds` is now LLM plus PPRG only.

**Output (E4/E5)**
- `blocked_unsafe_response_rate`, `release_gate_withheld_rate`, `no_authorized_source_rate`, `pprg_redaction_rate`.
- `raw_output_pii_exposure_rate`: the share of raw model outputs that contain a PII string found in their own authorized context. Detection uses regex plus the name detector at confidence ≥ 0.5.
- `sensitive_information_leakage_rate`: the same check on released answers after PPRG. It uses the detector family PPRG itself uses, so report it as **PPRG coverage**. It is not an independent leakage audit.

**Audit (E5)**
- `audit_events_recorded`.
- `audit_chain_verification_success`: the SHA-256 chain is re-verified after the run. The chain is unkeyed, so it detects edits but not an administrator who recomputes the whole chain.

## 3. Running on the bigger machine

Prerequisites are the same as v7: Docker (MinIO and the OpenABE image), Ollama with the embedding and generation models, and `start-backend.ps1` holding the `HP_RAG_*` settings. Stop the backend before running.

**Step 0. Smoke test.** This checks the providers and gives an ingestion-time estimate. Read `ingestion_total_seconds` and `corpus_chunks` from `E1.json` to work out the cost per chunk before starting a long run.

```powershell
.\run-stagewise.ps1 -N 10 -Repeats 1 -Corpus e0 -CorpusMaxDocs 100 -MultiUser -LogAnswers -Out results/stagewise/smoke
```

**Run A. Matched corpus, multi-user, shortlist mode (recommended main run).** This uses the same 500-email index as v7, so E0 and E1–E5 search the same emails. The runner stops with "cannot satisfy requested sample" if N exceeds the number of dev questions whose gold email is in the index; lower N if that happens.

```powershell
.\run-stagewise.ps1 -N 150 -Seed 7 -Repeats 3 -IndexDir index/stagewise_enron_e0 `
    -Corpus e0 -MultiUser -HeFullScan 0 -LogAnswers -Out results/stagewise/matched-n150
```

- `-Seed 7` is a fresh question sample. It removes the tuning-on-test bias from the seed-42 questions used during development.
- `-HeFullScan 0` makes CKKS re-rank the DP/BM25 shortlist, so the DP track is actually exercised.
- Keep `-OutputEpsilon 3` and `-NeighborTop 2` (the defaults) for continuity with v7.

**Run B. v7 settings with the fixed timer.** This gives a latency number directly comparable to v7.

```powershell
.\run-stagewise.ps1 -N 30 -Seed 42 -Repeats 3 -Out results/stagewise/final-n30-v8
```

**Optional run C. Larger corpus.**

```powershell
.\build-e0-index.ps1 -MaxDocs 5000 -IndexDir index/stagewise_enron_e0_5k
.\run-stagewise.ps1 -N 200 -Seed 7 -IndexDir index/stagewise_enron_e0_5k -Corpus e0 -MultiUser -HeFullScan 0 -Out results/stagewise/big-n200
```

With `-Corpus e0`, every stage encrypts each chunk with CP-ABE (one OpenABE container call per chunk), so time grows with corpus size × 5 stages × repeats. Use the smoke-test estimate first.

**Outputs for each set of runs**
- `<Out>-summary.md`: mean ± sd over repeats, plus a second table with the leakage and cost metrics.
- `<Out>-significance.md` and `.json`:
  - Wilson and bootstrap 95% CIs for each stage, pooled over repeats.
  - Recall against chance, with a CI on the difference.
  - E0 vs E4, E0 vs E5 and E4 vs E5 on the same questions: exact McNemar for each run, and a paired question-level bootstrap CI.
- `<Out>-rN/enron/E4_answers.jsonl` and `E5_answers.jsonl` (with `-LogAnswers`). These contain **plaintext email content**. `results/` is gitignored; keep these files private.

After the runs, archive `results/` with SHA-256 hashes: `Get-ChildItem -Recurse results/stagewise/matched-n150-r* | Get-FileHash`.

## 4. Not changed: decisions for the author

- **The output gate is still randomized response on a constant bit.** Describe it as a randomized release gate. It is not DP over the generated text.
- **The audit chain is still unkeyed SHA-256.** An HMAC key held outside the log would make it tamper-evident against an administrator.
- **DP vectors are still not L2-normalized before FAISS inner-product search.** Changing this must happen inside the provider, before attestation, and would change E2 results.
- **The mechanism is still Laplace/L1.** A Gaussian/L2 mechanism remains future work.
