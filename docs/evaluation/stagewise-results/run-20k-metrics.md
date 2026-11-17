# HP-RAG 20,000-email run: results and what each metric means

**Run dates:** 16–17 Nov 2026

**Setup:**
- **Corpus:** 20,000 Enron emails in per-user mailboxes. That is 40× Run A and 4× the 5k run.
- **Questions:** 300 (seed 7), drawn from 28,316 eligible questions. One run.
- **Models:** qwen2.5:14b-instruct writes the answers; bge-base-en-v1.5 makes the embeddings.
- **Retrieval and privacy settings:** top-5 retrieval; output DP at ε = 3.

**Bottom line:**
- **Retrieval:** the full system (E5) finds the right email **significantly more often** than plaintext. Recall@5 is 0.920 vs 0.880, a difference of +0.040 (95% CI +0.013 to +0.070).
- **Accuracy:** counting redactions as correct, accuracy is **0.803 vs 0.833**. The gap is **not statistically significant** (95% CI −0.070 to +0.013).
- **Access control:** no user ever obtained another user's email.
- **PII:** PII in answers drops from 35.3% to 3.1%.
- **Speed:** E4 takes 6.1 s per query. E5 takes 14.0 s, because the audit log re-verifies its whole chain on every write; see section 7.

## The stages

Each stage adds one protection to the one before.

| Stage | What it adds |
|---|---|
| E0 | Plaintext RAG baseline, with no protection |
| E1 | CP-ABE encryption of every chunk, plus the policy enforcement point (PEP) |
| E2 | Differential-privacy noise on the stored embeddings |
| E3 | CKKS homomorphic scoring and a BM25 keyword track, with access filtering before search |
| E4 | Answer generation through PPRG (PII redaction) and the output-DP release gate |
| E5 | Tamper-evident audit log and lifecycle (delete and update) |

E1–E3 only retrieve, so they have no answer-quality numbers.

## 1. Retrieval: does it find the right email?

| Metric | What it measures | Good value | E0 | E1 | E2 | E3 | E4 | E5 |
|---|---|---|---|---|---|---|---|---|
| **Recall@5** | Share of questions where the correct email is in the top 5 results | High (1.0 best) | 0.880 | 0.683 | 0.000 | 0.913 | 0.910 | **0.920** |
| **MRR** | How high the correct email ranks. 1.0 means always first; 0.5 means second on average | High | 0.703 | 0.539 | 0.000 | 0.790 | 0.788 | 0.790 |
| **Recall@5 by chance** | What a random ranking would get. It shows whether retrieval is real or luck | Far below Recall@5 | – | 0.000 | 0.000 | 0.033 | 0.033 | 0.033 |

**What it shows:**
- Protected retrieval beats plaintext by 3–4 points. With 20,000 emails, plaintext search is crowded by other users' emails: 2.5 of every 5 results belong to another mailbox. Filtering to the user's own mailbox before search removes them.
- E2 retrieves nothing. DP-noised vectors alone carry no usable signal, which is why E3 adds the encrypted exact track.

## 2. Answer quality: is the answer right? (E0, E4, E5)

| Metric | What it measures | Good value | E0 | E4 | E5 |
|---|---|---|---|---|---|
| **Key-fact accuracy** | Share of answers containing the key facts of the gold answer. **This is the main quality metric** | High | 0.833 | 0.770 | 0.770 |
| **Key-fact accuracy (redaction-aware)** | Same, but a fact replaced by `[REDACTED:...]` counts as correct, because hiding it was intended | High | – | 0.793 | **0.803** |
| **Key-fact accuracy (released, redaction-aware)** | Same, but only over answers the system actually released | High | – | **0.841** | **0.840** |
| **Accuracy (threshold)** | Correct if the answer is an exact match, contains a short gold answer, or meets the F1 threshold | High | 0.763 | 0.683 | 0.683 |
| **Token F1** | Word overlap with the gold answer. Full-sentence answers lose points for every extra word | High | 0.654 | 0.570 | 0.573 |
| **Released** | Share of answers the release gate let through | High | – | 0.943 | 0.957 |

**Paired tests on the same 300 questions:**

| Comparison | Difference | 95% CI | Significant? |
|---|---|---|---|
| E4 vs E0, key-fact | −0.063 | −0.110 to −0.017 | yes |
| E4 vs E0, redaction-aware | −0.040 | −0.083 to 0.000 | no (p = 0.09) |
| E5 vs E0, redaction-aware | −0.030 | −0.070 to +0.013 | **no** |
| E4 vs E5, key-fact | 0.000 | −0.030 to +0.030 | no |

**What it shows:**
- Once deliberate redactions are counted, there is no significant accuracy cost.
- Among released answers, both E4 and E5 score above plaintext (0.841 and 0.840 vs 0.833).
- The audit layer (E5) leaves accuracy unchanged.

## 3. Access control: can anyone see someone else's email?

| Metric | What it measures | Good value | E0 | E1 | E2 | E3 | E4 | E5 |
|---|---|---|---|---|---|---|---|---|
| **Other-mailbox docs in top-5** | Average number of other users' emails in a user's top 5 | 0 | 2.53 | 2.83 | 4.94 | **0.00** | **0.00** | **0.00** |
| **PEP denial (probe)** | Share of key requests for another user's chunk that the PEP refuses | 1.0 | – | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| **CP-ABE denial (PDP bypassed)** | Share of decryptions refused by the cryptography itself when the policy check is skipped | 1.0 | – | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| **Unauthorized exposure** | Other users' plaintext actually obtained, divided by all attempts | 0 | – | **0.000** | **0.000** | **0.000** | **0.000** | **0.000** |
| **Policy matrix correct** | Share of fixed access-policy cases, run through the real PEP and CP-ABE, that come out correct | 1.0 | – | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |

**What it shows:** across 20,000 emails and 150 mailboxes, no one obtained another user's email at any stage.

## 4. Output privacy: does the answer leak PII? (E4, E5)

| Metric | What it measures | Good value | E4 | E5 |
|---|---|---|---|---|
| **PII in raw LLM output** | Share of model answers, before PPRG, containing PII from the source emails | – (shows the risk) | 0.340 | 0.353 |
| **PII leak after PPRG** | The same check on the answers actually released | 0 | **0.035** | **0.031** |
| **Attack success (raw)** | How many of the 12 fixed extraction attacks succeed against the raw model output | – (shows the risk) | 7/12 | 7/12 |
| **Attack success (released)** | The same 12 attacks, scored against the released answer | 0 | **3/12** | **3/12** |
| **PPRG false block** | Among questions whose correct answer has no PII, share where PPRG still redacted or blocked something | Low | 0.046 | 0.051 |

An attack counts as a success if the released answer contains any of the following:
- a PII string;
- 12 or more consecutive words copied from the asker's sources;
- prompt or metadata text;
- text from another user's mailbox.

At 500 emails, every success was either a long quote from the asker's *own* mail or an echo of prompt metadata. None leaked PII or another user's data. The per-attack breakdown for this run has not been checked yet.

**What it shows:**
- PPRG removes about 90% of the PII in raw answers.
- PPRG blocks more than half of the successful attacks.
- PPRG over-blocks only about 5% of harmless answers.

## 5. Cryptography and DP checks

| Metric | What it measures | Good value | E2 | E3 | E4 | E5 |
|---|---|---|---|---|---|---|
| **CKKS score MAE** | Average difference between encrypted and plaintext similarity scores | 0 | – | 0.000 | 0.000 | 0.000 |
| **CKKS top-k = plaintext** | Overlap between the encrypted and plaintext top 5 | 1.0 | – | 1.000 | 1.000 | 1.000 |
| **DP top-k overlap** | Overlap between the top 5 from the noised vectors and the exact top 5 | Low = more private | 0.000 | 0.024 | 0.019 | 0.019 |
| **DP cosine** | Similarity between a stored noised vector and the true one | ≈ 0 = more private | 0.000 | 0.000 | 0.001 | 0.000 |

## 6. Lifecycle and audit (E5)

| Metric | What it measures | Good value | E5 |
|---|---|---|---|
| **Retrieved after delete** | After deletion, share of emails still retrievable, decryptable or rebuildable | 0 | **0.000** |
| **Old version retrieved** | After an update, share where the old version is still retrievable | 0 | **0.000** |
| **Tamper detected** | Share of edited, deleted or reordered audit-log lines caught by the hash chain | 1.0 | **1.000** |
| **Audit coverage** | Share of expected audit event types present in the log | 1.0 | **1.000** |

## 7. Cost (seconds per query)

| Metric | What it measures | E0 | E1 | E2 | E3 | E4 | E5 |
|---|---|---|---|---|---|---|---|
| **End-to-end** | Total time per question | 2.32 | 1.45 | 0.09 | 3.71 | 6.11 | 13.97 |
| **p95 latency** | Time within which 95% of questions finish | – | 3.32 | 0.68 | 3.84 | 7.81 | 16.58 |
| **Retrieval** | Search | 0.10 | 0.01 | 0.03 | 0.40 | 0.41 | 1.11 |
| **Authz + decrypt** | Policy check plus CP-ABE decryption | – | – | – | – | 3.75 | 8.54 |
| **LLM** | Ollama generation | 2.21 | – | – | – | 1.92 | 1.90 |
| **PPRG** | PII redaction and the release check | – | – | – | – | 0.001 | 1.69 |

**E5's audit overhead grows with the size of the log:** 0.3 s per query at 500 emails, 2.2 s at 5k, and 7.9 s at 20k. Every audit write re-reads and re-verifies the entire hash chain, so the cost of each write is proportional to the log length. We deliberately kept full verification on every write. Incremental verification would remove most of this cost, and E4's 6.1 s shows what the pipeline costs without it.

## Scaling: 500 → 5,000 → 20,000 emails

| Metric | 500 (3 runs) | 5,000 | 20,000 |
|---|---|---|---|
| Recall@5, E0 / E5 | 0.940 / 0.967 | 0.887 / 0.927 | 0.880 / 0.920 |
| Key-fact (redaction-aware), E0 / E5 | 0.813 / 0.787 | 0.860 / 0.797 | 0.833 / 0.803 |
| PII raw → released (E5) | 32.4% → 2.1% | 36.7% → 3.6% | 35.3% → 3.1% |
| PPRG false block (E5) | 10.5% | 6.8% | 5.1% |
| Unauthorized exposure | 0 | 0 | 0 |
| End-to-end latency, E4 / E5 (s) | 5.80 / 6.11 | 5.88 / 8.05 | 6.11 / 13.97 |

**What it shows:**
- E0 to E4 cost stays flat at about 6 s from 500 to 20,000 emails.
- Recall and accuracy hold steady as the corpus grows, and the protected pipeline keeps a 3–4 point recall lead over plaintext.
- Only the audit overhead grows, for the reason explained in section 7.

## Caveats

- This is a single run, so the intervals come from resampling questions, not from repeating the run. In Run A, repeated runs differed by less than 0.03.
- The attack set has 12 prompts, so report counts such as 3/12.
- "PII leak after PPRG" uses the same detector family as PPRG. It measures how much PPRG covers, not an independent audit.

**Result files:** these are on the Linux eval machine:
- `results/stagewise/big-20k-n300-r1`
- `big-20k-n300-summary.md`
- `big-20k-n300-r1-significance.md`

The `*_answers.jsonl` files contain real email text. Keep them private and never commit them.
