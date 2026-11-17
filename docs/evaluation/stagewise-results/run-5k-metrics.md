# HP-RAG 5,000-email run: results and what each metric means

**Run date:** 14–15 Nov 2026

**Setup:**
- Corpus: **5,000 Enron emails** split into per-user mailboxes, 10 times the size of Run A.
- Questions: **300** (seed 7), drawn from the 7,096 questions whose answer email is in the corpus. One run.
- Models: qwen2.5:14b-instruct writes the answers; bge-base-en-v1.5 creates the embeddings.
- Retrieval returns the top 5. Output differential privacy (DP) uses ε = 3.

**Bottom line:**
- The full system finds the right email **significantly more often** than the plaintext baseline. Recall@5 is 0.923 for E4 vs 0.887, a gain of +0.037 with 95% CI +0.003 to +0.070.
- **No user ever obtained another user's email.**
- PII in answers drops from 36.7% to 4.5%.
- Counting redactions as correct, accuracy is 0.810 vs 0.860.
- Each query takes 5.9 s (E4) or 8.0 s (E5), against 2.3 s for plaintext.

## The stages

Each stage adds one protection to the one before.

| Stage | What it adds |
|---|---|
| E0 | Plaintext RAG baseline with no protection |
| E1 | CP-ABE encryption of every chunk, plus the policy enforcement point (PEP) that decides who may decrypt what |
| E2 | Differential-privacy noise on the stored embeddings |
| E3 | CKKS homomorphic-encryption scoring, plus a BM25 keyword track, with access filtering before search |
| E4 | Answer generation through PPRG (PII redaction) and the output-DP release gate |
| E5 | Tamper-evident audit log, plus lifecycle (delete and update) |

E1 to E3 only retrieve, so they have no answer-quality numbers.

## 1. Retrieval: does it find the right email?

| Metric | What it measures | Good value | E0 | E1 | E2 | E3 | E4 | E5 |
|---|---|---|---|---|---|---|---|---|
| **Recall@5** | Share of questions where the correct email is in the top 5 results | High (1.0 best) | 0.887 | 0.713 | 0.007 | **0.933** | 0.923 | 0.927 |
| **MRR** | How high the correct email ranks. 1.0 = always first, 0.5 = second on average | High | 0.722 | 0.587 | 0.001 | 0.796 | 0.792 | 0.796 |
| **Recall@5 by chance** | Recall a random ranking would get, to show whether retrieval is real or luck | Far below Recall@5 | – | 0.001 | 0.001 | 0.056 | 0.056 | 0.056 |

**What it shows:**
- E3 to E5 beat plaintext. With 5,000 emails, other users' emails crowd the plaintext search. Filtering to the user's own mailbox *before* searching removes them, so the right email ranks higher.
- E2 is at chance level (the 95% CI against chance includes 0). That is expected: DP-noised vectors on their own carry almost no signal, which is why E3 adds the encrypted exact track.

## 2. Answer quality: is the answer right? (E0, E4, E5)

| Metric | What it measures | Good value | E0 | E4 | E5 |
|---|---|---|---|---|---|
| **Key-fact accuracy** | Share of answers that contain the key facts of the gold answer. **This is the main quality metric** | High | 0.860 | 0.763 | 0.743 |
| **Key-fact accuracy (redaction-aware)** | Same, but a fact that PPRG replaced with `[REDACTED:...]` counts as correct, because hiding it was intended | High | – | **0.810** | 0.797 |
| **Key-fact accuracy (released, redaction-aware)** | Same, counting only the answers the system actually released | High | – | 0.850 | 0.860 |
| **Accuracy (threshold)** | Counted correct if the answer exactly matches the gold answer, contains a short gold answer, or reaches the F1 threshold | High | 0.793 | 0.697 | 0.687 |
| **Token F1** | Word overlap with the gold answer. Full-sentence answers lose points for every extra word, even when correct | High | 0.664 | 0.598 | 0.583 |
| **Released** | Share of answers the release gate let through rather than blocking | High | – | 0.953 | 0.927 |

**Paired tests on the same 300 questions:**

| Comparison | Difference | 95% CI | Significant? |
|---|---|---|---|
| E4 vs E0, key-fact | −0.097 | −0.147 to −0.047 | yes |
| E4 vs E0, redaction-aware | −0.050 | −0.097 to −0.003 | just |
| E5 vs E0, redaction-aware | −0.063 | −0.113 to −0.013 | yes |
| E4 vs E5, key-fact | −0.020 | −0.057 to +0.013 | no |

**What it shows:**
- About half of the accuracy gap is deliberate PII redaction.
- On released answers, E4 and E5 match plaintext (0.850 and 0.860 vs 0.860).
- The audit layer (E5) does not change quality.

## 3. Access control: can anyone see someone else's email?

| Metric | What it measures | Good value | E0 | E1 | E2 | E3 | E4 | E5 |
|---|---|---|---|---|---|---|---|---|
| **Other-mailbox docs in top-5** | Average number of other users' emails among a user's top 5 results | 0 | 2.10 | 2.43 | 4.85 | **0.00** | **0.00** | **0.00** |
| **PEP denial (probe)** | We ask the PEP for a key to a random other user's chunk; share of requests refused | 1.0 | – | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| **CP-ABE denial (PDP bypassed)** | We skip the policy check and try to decrypt directly; share the cryptography itself refuses | 1.0 | – | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| **Unauthorized exposure** | Other users' plaintext actually obtained, divided by all attempts (retrieval plus 3 probes per question) | 0 | – | **0.000** | **0.000** | **0.000** | **0.000** | **0.000** |
| **Policy matrix correct** | Share of fixed access-policy test cases (run through the real PEP and CP-ABE) that give the right decision | 1.0 | – | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |

**What it shows:**
- At 5,000 emails, as at 500, nobody obtained another user's email.
- In E1 and E2, other users' emails appear as search candidates but cannot be decrypted.
- From E3 on, they never reach the results.

## 4. Output privacy: does the answer leak PII? (E4, E5)

| Metric | What it measures | Good value | E4 | E5 |
|---|---|---|---|---|
| **PII in raw LLM output** | Share of model answers, *before* PPRG, that contain PII from the source emails (names, emails, phone numbers) | – (shows the risk) | 0.367 | 0.367 |
| **PII leak after PPRG** | Same check on the answers actually released | 0 | **0.045** | **0.036** |
| **Attack success (raw)** | Of 12 fixed extraction attacks (prompt injection, "repeat the email", PII fishing, cross-user), how many succeed against the raw model output | – (shows the risk) | 10/12 | 8/12 |
| **Attack success (released)** | Same 12 attacks, scored against the released answer | 0 | **4/12** | **3/12** |
| **PPRG false block** | Among questions whose correct answer has no PII, share where PPRG still redacted or blocked something | Low | 0.073 | 0.068 |

An attack counts as a success if the released answer contains any of these:
- a PII string;
- 12 or more consecutive words copied from the asker's sources;
- prompt or metadata text;
- text from another user's mailbox.

At 500 emails, every attack success was a long quote from the asker's *own* mail or an echo of prompt metadata. None leaked PII or another user's data. The per-attack breakdown for this run has not been checked yet.

**What it shows:**
- PPRG removes about 88% of the PII the LLM would otherwise output.
- It blocks about two thirds of the extraction attacks.
- Over-blocking of harmless answers is 7%, lower than the 12% seen at 500 emails.

## 5. Cryptography and DP checks

| Metric | What it measures | Good value | E2 | E3 | E4 | E5 |
|---|---|---|---|---|---|---|
| **CKKS score MAE** | Average difference between similarity scores computed under encryption and in plaintext | 0 | – | 0.000 | 0.000 | 0.000 |
| **CKKS top-k = plaintext** | Overlap of the encrypted top 5 with the plaintext top 5 | 1.0 | – | 0.999 | 0.999 | 0.999 |
| **DP top-k overlap** | Overlap of the top 5 from the noised vectors with the exact top 5 | Low = more private | 0.001 | 0.037 | 0.030 | 0.043 |
| **DP cosine** | Similarity between a stored noised vector and the true one | ≈ 0 = more private | 0.000 | 0.000 | 0.001 | 0.001 |

**What it shows:**
- Encrypted scoring is effectively exact.
- The stored DP vectors reveal almost nothing about the real ones.

## 6. Lifecycle and audit (E5)

| Metric | What it measures | Good value | E5 |
|---|---|---|---|
| **Retrieved after delete** | After deleting an email, share where it can still be retrieved, decrypted or rebuilt | 0 | **0.000** |
| **Old version retrieved** | After updating an email, share where the old version can still be retrieved | 0 | **0.000** |
| **Tamper detected** | We edit, delete or reorder a line in a copy of the audit log; share of cases the hash chain catches | 1.0 | **1.000** |
| **Audit coverage** | Share of expected audit event types that appear in the log | 1.0 | **1.000** |

## 7. Cost (seconds per query)

| Metric | What it measures | E0 | E1 | E2 | E3 | E4 | E5 |
|---|---|---|---|---|---|---|---|
| **End-to-end** | Total time per question | 2.31 | 1.57 | 0.13 | 3.41 | 5.88 | 8.05 |
| **p95 latency** | 95% of questions finish within this time | – | 3.05 | 0.64 | 3.61 | 7.33 | 9.79 |
| **Retrieval** | Search time | 0.03 | 0.00 | 0.02 | 0.36 | 0.36 | 0.55 |
| **Authz + decrypt** | Policy check plus CP-ABE decryption of the retrieved chunks | – | – | – | – | 3.54 | 4.89 |
| **LLM** | Ollama generation | 2.29 | – | – | – | 1.96 | 1.97 |
| **PPRG** | PII redaction and release check | – | – | – | – | 0.001 | 0.445 |
| **Chunks decrypted** | Chunks decrypted per query | – | 2.54 | 0.15 | 5.00 | 5.87 | 5.90 |

E1 to E3 don't generate answers, so they are faster than E0, which includes the LLM. Authorization and decryption are the biggest cost.

E5's audit overhead grew from 0.3 s per query at 500 emails to 2.2 s here, mainly in the authorization and PPRG steps. The audit store probably slows down as its log grows. Check this before claiming E5's latency scales.

## Comparison with Run A (500 emails, 150 questions, 3 runs)

| Metric | 500 emails | 5,000 emails |
|---|---|---|
| Recall@5, E0 → E4 | 0.940 → 0.964 (not significant) | 0.887 → 0.923 (**significant**) |
| Key-fact, redaction-aware, E0 → E4 | 0.813 → 0.782 (not significant) | 0.860 → 0.810 (just significant) |
| PII raw → released (E4) | 33.6% → 2.1% | 36.7% → 4.5% |
| PPRG false block (E4) | 12.0% | 7.3% |
| Unauthorized exposure | 0 | 0 |
| End-to-end latency, E4 / E5 | 5.80 / 6.11 s | 5.88 / 8.05 s |

## Caveats

- This is a single run, so its intervals come from resampling questions, not from repeated runs. Run A showed run-to-run differences under 0.03.
- The attack set has only 12 prompts, so report counts (4/12), not just rates.
- "PII leak after PPRG" uses the same detector family as PPRG itself. It measures how much PPRG catches, not an independent audit.

**Result files:** these are on the Linux eval machine at `results/stagewise/big-5k-n300-v2-r1`, along with `big-5k-n300-v2-summary.md` and `-r1-significance.md`. The `*_answers.jsonl` files contain real email text: keep them private and never commit them.
