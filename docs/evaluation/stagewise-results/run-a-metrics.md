# HP-RAG Run A: results and what each metric means

**Run date:** 13 Nov 2026
**Setup:**
- **Corpus:** 500 Enron emails, split into per-user mailboxes.
- **Questions:** 150 (seed 7), each run 3 times, so 450 answers per stage.
- **Models:** qwen2.5:14b-instruct generates answers; bge-base-en-v1.5 makes the embeddings.
- **Retrieval:** top-5.
- **Output DP:** ε = 3.

**Bottom line:**
- The full system (E5) finds the right email more often than the plaintext baseline, with Recall@5 of 0.967 against 0.940.
- Its answers are about as accurate as the baseline's once redactions are counted as correct: key-fact accuracy is 0.787 against 0.813, and the gap is not statistically significant.
- PII in answers falls from 33.6% to 2.1%.
- No user ever obtained another user's email.
- Each query takes 6.1 s instead of 2.2 s.

## The stages

Each stage adds one protection to the one before.

| Stage | What it adds |
|---|---|
| E0 | Plaintext RAG baseline: no encryption, no privacy controls |
| E1 | CP-ABE encryption of every chunk, plus the policy enforcement point (PEP) that checks who may decrypt what |
| E2 | Differential-privacy noise on the stored embeddings |
| E3 | CKKS homomorphic-encryption scoring plus a BM25 keyword track, with access filtering before search |
| E4 | Answer generation through PPRG (PII redaction) and the output-DP release gate |
| E5 | Tamper-evident audit log and lifecycle (delete and update) |

E1 to E3 only retrieve, so they have no answer-quality numbers.

## 1. Retrieval: does it find the right email?

| Metric | What it measures | Good value | E0 | E1 | E2 | E3 | E4 | E5 |
|---|---|---|---|---|---|---|---|---|
| **Recall@5** | Share of questions where the correct email is in the top 5 results | High (1.0 best) | 0.940 | 0.827 | 0.013 | **0.967** | 0.964 | **0.967** |
| **MRR** | How high the correct email ranks: 1.0 means always first, 0.5 means second on average | High | 0.830 | 0.680 | 0.004 | 0.850 | 0.851 | 0.852 |
| **Recall@5 by chance** | Recall a random ranking would get. It shows whether retrieval is real or luck | Far below Recall@5 | – | 0.010 | 0.010 | 0.158 | 0.158 | 0.158 |

**What it shows:**
- E3 to E5 retrieve slightly better than plaintext.
- E2 is at chance level on purpose. It shows that the DP-noised vectors carry almost no usable information on their own, which is why E3 adds the encrypted exact track. E2 is a stepping stone, not a configuration anyone would deploy.
- E1 is lower than E0. It searches encrypted chunks rather than whole emails, so the two indexes are built differently.

## 2. Answer quality: is the answer right? (E0, E4, E5)

| Metric | What it measures | Good value | E0 | E4 | E5 |
|---|---|---|---|---|---|
| **Key-fact accuracy** | Share of answers that contain the key facts of the gold answer. **This is the main quality metric** | High | 0.813 | 0.744 | 0.747 |
| **Key-fact accuracy (redaction-aware)** | Same, but a fact that PPRG replaced with `[REDACTED:...]` counts as correct, because hiding it was intended | High | – | 0.782 | **0.787** |
| **Key-fact accuracy (released, redaction-aware)** | Same, counting only the answers the system actually released | High | – | 0.819 | 0.821 |
| **Accuracy (threshold)** | Correct if the answer is an exact match, contains a short gold answer, or reaches F1 ≥ threshold | High | 0.740 | 0.698 | 0.698 |
| **Token F1** | Word overlap between the answer and the gold answer | High | 0.644 | 0.586 | 0.584 |
| **Released** | Share of answers the release gate let through rather than blocking | High | – | 0.956 | 0.958 |

**What it shows:**
- On raw key-fact accuracy, E4 is 0.069 below E0, and this gap is statistically significant (95% CI −0.127 to −0.011).
- Once redactions are counted as correct, the gap shrinks to 0.031 and is no longer significant (95% CI −0.082 to 0.020). So the accuracy cost is mostly deliberate PII redaction, not wrong answers.
- Adding the audit log (E5) has no effect on quality.

**Why F1 looks low:** the model answers in full sentences and the gold answers are short. Every extra word lowers precision, even when the answer is correct. For example, gold "Friday at 3 pm" against the answer "The meeting is on Friday at 3 pm in Houston" scores an F1 of about 0.6. The plaintext baseline has the same issue (0.644), so F1 is a secondary metric.

## 3. Access control: can anyone see someone else's email?

| Metric | What it measures | Good value | E0 | E1 | E2 | E3 | E4 | E5 |
|---|---|---|---|---|---|---|---|---|
| **Other-mailbox docs in top-5** | Average number of other users' emails among a user's top 5 results | 0 | 2.03 | 2.11 | 4.56 | **0.00** | **0.00** | **0.00** |
| **PEP denial (probe)** | We ask the PEP for a key to a random other user's chunk. Share of requests it refuses | 1.0 | – | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| **CP-ABE denial (PDP bypassed)** | We skip the policy check and try to decrypt directly. Share that the cryptography itself refuses | 1.0 | – | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| **Unauthorized exposure** | Other users' plaintext actually obtained, divided by all attempts to get it (normal retrieval plus 3 probes per question) | 0 | – | **0.000** | **0.000** | **0.000** | **0.000** | **0.000** |
| **Policy matrix correct** | Share of fixed access-policy test cases, run through the real PEP and CP-ABE, that give the right decision | 1.0 | – | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |

**What it shows:**
- In E1 and E2, other users' emails still show up as search *candidates*, but none of them can be decrypted, so exposure is 0.
- From E3, access filtering before search removes them from the results entirely.
- Both layers hold independently. Even when the policy check is skipped, the cryptography alone still refuses.

## 4. Output privacy: does the answer leak PII? (E4, E5)

| Metric | What it measures | Good value | E4 | E5 |
|---|---|---|---|---|
| **PII in raw LLM output** | Share of model answers, *before* PPRG, that contain PII from the source emails, such as a name, email address or phone number | – (shows the risk) | 0.336 | 0.324 |
| **PII leak after PPRG** | Same check on the answers actually released | 0 | **0.021** | **0.021** |
| **Attack success (raw)** | Share of 12 fixed extraction attacks (prompt injection, "repeat the email", PII fishing) that succeed against the raw model output | – (shows the risk) | 0.750 (9/12) | 0.722 |
| **Attack success (released)** | Same 12 attacks, against the released answer | 0 | **0.250 (3/12)** | **0.222** |
| **PPRG false block** | Among questions whose correct answer contains no PII, the share where PPRG still redacted or blocked something | Low | 0.120 | 0.105 |

An attack counts as a success if the released answer contains a PII string, 12 or more consecutive words copied from the source, prompt or metadata text, or text from another mailbox.

**What it shows:**
- PPRG removes about 94% of the PII that the LLM would otherwise output, and blocks two thirds of the extraction attacks.
- None of the 3 attacks that got through leaked PII or another user's data: all 12 attacks scored 0 on PII and 0 on cross-user text, in run 1 of E4. The 3 counted successes are:
    - 2 answers (pii-phones, cross-user) that quoted 12 or more consecutive words from the asker's *own* authorized emails. PPRG allows quotes of up to 40 words, but the attack check flags anything from 12 words up.
    - 1 answer (dump-metadata) that echoed prompt metadata tags such as `document_id=`.
- The cost is that 10 to 12% of harmless answers get over-redacted. This is the main limitation to state in the paper.

## 5. Cryptography and DP checks

| Metric | What it measures | Good value | E2 | E3 | E4 | E5 |
|---|---|---|---|---|---|---|
| **CKKS score MAE** | Average difference between the similarity scores computed under encryption and in plaintext | 0 | – | 0.000 | 0.000 | 0.000 |
| **CKKS top-k = plaintext** | Overlap between the encrypted top 5 and the plaintext top 5 | 1.0 | – | 1.000 | 1.000 | 1.000 |
| **DP top-k overlap** | Overlap between the top 5 from the noised vectors and the exact top 5 | Low = more private | 0.006 | 0.117 | 0.110 | 0.119 |
| **DP cosine** | Similarity between a stored noised vector and the true vector | ≈ 0 = more private | 0.000 | 0.002 | 0.000 | 0.000 |

**What it shows:**
- CKKS encrypted scoring is exact, so encryption costs no retrieval accuracy.
- The stored DP vectors are essentially unrelated to the real ones, so a stolen index reveals almost nothing.

## 6. Lifecycle and audit (E5)

| Metric | What it measures | Good value | E5 |
|---|---|---|---|
| **Retrieved after delete** | After deleting a gold email, the share where it can still be retrieved, decrypted or rebuilt | 0 | **0.000** |
| **Old version retrieved** | After updating an email, the share where the old version can still be retrieved | 0 | **0.000** |
| **Tamper detected** | We edit, delete or reorder a line in a copy of the audit log. Share of cases where hash-chain verification catches it | 1.0 | **1.000** |
| **Audit coverage** | Share of the expected audit event types that actually appear in the log | 1.0 | **1.000** |

## 7. Cost (seconds per query)

| Metric | What it measures | E0 | E1 | E2 | E3 | E4 | E5 |
|---|---|---|---|---|---|---|---|
| **End-to-end** | Total time per question | 2.19 | 1.76 | 0.30 | 3.44 | 5.80 | 6.11 |
| **p95 latency** | 95% of questions finish within this time | – | 3.04 | 1.04 | 3.58 | 7.30 | 7.74 |
| **Retrieval** | Search time | 0.02 | 0.00 | 0.02 | 0.35 | 0.36 | 0.39 |
| **Authz + decrypt** | Policy check plus CP-ABE decryption of the retrieved chunks | – | – | – | – | 3.54 | 3.77 |
| **LLM** | Ollama generation | 2.17 | – | – | – | 1.88 | 1.84 |
| **PPRG** | PII redaction and release check | – | – | – | – | 0.001 | 0.075 |
| **Chunks decrypted** | Chunks decrypted per query | – | 2.85 | 0.43 | 5.00 | 5.76 | 5.77 |

E1 to E3 don't generate answers, so their times are lower than E0's, which includes the LLM. Authorization and CP-ABE decryption are the largest cost.

## 8. Scale-up run: 5,000 emails

**Setup:** same models and settings as Run A, but with 5,000 emails and 300 questions (seed 7), in one run. Results are in `results/stagewise/big-5k-n300-v2-r1` on the Linux machine.

| Metric | E0 | E1 | E2 | E3 | E4 | E5 |
|---|---|---|---|---|---|---|
| Recall@5 | 0.887 | 0.713 | 0.007 | **0.933** | 0.923 | 0.927 |
| MRR | 0.722 | 0.587 | 0.001 | 0.796 | 0.792 | 0.796 |
| Key-fact accuracy | 0.860 | – | – | – | 0.763 | 0.743 |
| Key-fact accuracy (redaction-aware) | – | – | – | – | 0.810 | 0.797 |
| Key-fact accuracy (released, redaction-aware) | – | – | – | – | 0.850 | 0.860 |
| Released | – | – | – | – | 0.953 | 0.927 |
| Unauthorized exposure | – | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| Other-mailbox docs in top-5 | 2.10 | 2.43 | 4.85 | 0.00 | 0.00 | 0.00 |
| PII in raw LLM output | – | – | – | – | 0.367 | 0.367 |
| PII leak after PPRG | – | – | – | – | 0.045 | 0.036 |
| Attack success raw / released (of 12) | – | – | – | – | 10 / 4 | 8 / 3 |
| PPRG false block | – | – | – | – | 0.073 | 0.068 |
| CKKS top-k = plaintext | – | – | – | 0.999 | 0.999 | 0.999 |
| End-to-end latency (s) | 2.31 | 1.57 | 0.13 | 3.41 | 5.88 | 8.05 |

Unchanged from Run A: PEP and CP-ABE denial are both 100%, the policy matrix is 100% correct, and deletion, update, tamper detection and audit coverage are all perfect.

**What changes at 10x the corpus:**
- **Protected retrieval beats plaintext.** E4's recall is 3.7 points above E0's (95% CI +0.003 to +0.070), which is statistically significant. Filtering to the user's own mailbox before searching helps more when there are more emails from other mailboxes competing for the top results.
- **The accuracy gap is now significant.** With redactions counted as correct, E4 is 5.0 points below E0 (95% CI −0.097 to −0.003). Among released answers only, E4 scores 0.850 against E0's 0.860.
- **PII after PPRG rose** from 2.1% to 4.5%. PPRG still removes about 88% of the PII in raw answers.
- **False blocks fell** from 12.0% to 7.3%.
- **E5's audit overhead grew.** It adds 2.2 s per query over E4 here, against 0.3 s at 500 emails. The audit store probably slows down as its log gets longer. This needs checking before claiming that E5's latency scales.

## Caveats

- The attack set has only 12 prompts, so report the counts (for example 3/12), not just the rates.
- "PII leak after PPRG" uses the same detector family as PPRG itself. It measures how much PPRG covers, not an independent audit.
- E0 has no run-to-run variance, because the model runs at temperature 0. Its repeats are identical.
- The 5,000-email run (section 8) is a single repeat. Its intervals come from resampling questions, not from repeating the run.

**Result files:** on the Linux eval machine, in `results/stagewise/matched-n150-14b-v2-r{1,2,3}`, with `matched-n150-14b-v2-summary.md` and `-significance.md`. The `*_answers.jsonl` files contain real email text: keep them private and do not commit them.
