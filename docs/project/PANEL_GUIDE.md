# HP-RAG Panel Explanation Guide

**Purpose.** This is a presentation and viva guide for the HP-RAG prototype as it exists in the current repository. It is deliberately precise about what is implemented, verified, bounded, and not claimed. It is not a claim of production deployment or formal legal compliance.

## 1. Project in one paragraph

HP-RAG is a protected retrieval-augmented generation prototype for sensitive enterprise text, evaluated with EnronQA. Ordinary RAG can retrieve relevant text and send it to a model, but it does not by itself ensure that storage operators cannot read chunks, that a retrieved candidate is actually authorized for the requesting user, that embeddings receive privacy treatment, that similarity refinement can run over encrypted candidate vectors, or that unsafe model output is withheld. HP-RAG composes per-chunk CP-ABE/AES-GCM envelope encryption, OpenDP-protected embeddings, FAISS followed by TenSEAL CKKS candidate refinement, per-chunk IAM/PIP/PDP/PEP/KMA authorization before decryption, locally hosted Ollama generation, PPRG output controls, and lifecycle audit/deletion/update controls. It protects the managed HP-RAG runtime representations and authorization boundary; it does **not** claim semantic differential privacy for all text, model-weight unlearning, immutable audit storage, a production IdP/KMS/HSM deployment, or full-corpus scalability/statistical significance.

### 30-second answer

> HP-RAG is a defence-in-depth RAG system for sensitive enterprise documents. Each chunk is encrypted with a unique AES-GCM key, and that key is protected by CP-ABE. Retrieval only returns candidates; it does not grant access. Before a chunk becomes model context, the backend authenticates the user, evaluates the chunk policy, issues a short-lived signed capability, and KMA releases the key only for that capability. Embeddings receive OpenDP noise before FAISS, CKKS refines only the shortlist, and generated output passes PPRG plus a separately budgeted release gate. The result is a real, locally verified prototype with explicit limits rather than an unsupported claim that one technique solves all privacy problems.

## 2. Objectives and evidence

| Objective class | Objective | Implemented mechanism | Evidence |
|---|---|---|---|
| Functional | Ingest, retrieve, generate, cite, administer documents | `DocumentIngestionService`, protected runtime, `GenerationService`, frontend/API | Unit/integration/API tests; local-demo HTTP tests |
| Security | Make storage ciphertext-only and bind decrypt to policy | Random 256-bit DEK, AES-GCM, CP-ABE envelope, PEP capability, KMA | Encrypted-storage/KMA/context tests; real OpenABE (5) and MinIO (1) tests |
| Privacy | Protect indexed embeddings and constrain output release | OpenDP L1-clipped vector Laplace, signed DP attestation, PPRG, output randomized response | Privacy/vector/PPRG tests; real bounded provider workloads |
| Retrieval | Efficient search with protected candidate refinement | DP-vector FAISS ANN followed by ephemeral TenSEAL CKKS | HE/retrieval tests and Phase 21/22 real workloads |
| Authorization | Ensure retrieval never implies plaintext access | IAM -> PIP/PDP/PEP -> signed grant -> KMA -> decrypt | Context reconstruction and security-integration tests |
| Lifecycle | Delete/revoke and safely supersede versions | deletion operations, index/policy cleanup, revoke/destroy, version gate | Deletion and continual-learning security tests |
| Research | Preserve a plain baseline and measured, reproducible comparisons | Separate `enron_rag/`, immutable ablation catalog, append-only artifacts | Baseline validation, Phase 21 ablations, Phase 22 measurements |

The final audit marks Phases 0-22 **IMPLEMENTED / VERIFIED**, while retaining deployment, scale, and privacy-claim boundaries as explicit limitations.

## 3. Complete implemented architecture

```text
Document -> dataset adapter -> chunking -> PII/sensitivity classification
  -> chunk policy assignment -> PEP authorize ingest -> KMA creates DEK
  -> AES-GCM ciphertext + CP-ABE(DEK) -> MinIO encrypted record
  -> transient Ollama embedding -> OpenDP L1 clip + Laplace -> HMAC-attested DP vector -> FAISS

Authenticated query -> transient Ollama query embedding -> HMAC query reference
  -> FAISS ANN candidate IDs -> TenSEAL CKKS dot-product shortlist refinement
  -> for every candidate: lifecycle/version checks -> metadata + policy lookup
  -> PIP/PDP/PEP -> signed authorization grant -> KMA -> OpenABE decrypts DEK -> AES-GCM decrypts chunk
  -> minimal authorized context -> Ollama /api/generate -> citations from those chunks only
  -> PPRG sanitization/provenance checks -> OpenDP release/abstain gate -> response
  -> privacy-minimized audit event + aggregate monitoring
```

| Component | Input -> output | Trust boundary and failure behaviour |
|---|---|---|
| Enron adapter | local Enron records -> `Document` | Parses dataset format only. It never authorizes or encrypts. Missing/malformed fields fail validation. |
| Text chunker | document plaintext -> `DocumentChunk`s | Trusted preparation boundary. Chunk content is transient here; chunking is configured as 120 words with 20-word overlap in the local demo. |
| Classification | chunk -> PII findings, sensitivity, privacy level | Sees transient chunk plaintext. Findings retain category/confidence/span, not the matched value. Heuristic uncertainty remains. |
| Policy assignment | classified chunk -> assigned policy/resource attributes | Creates one policy per chunk. Cannot assign an unclassified chunk. |
| PEP/KMA/storage | authorized chunk -> encrypted record | PEP evaluates; KMA creates/wraps DEK; storage encrypts. A missing policy, denied grant, provider error, or malformed ciphertext fails closed. |
| MinIO repository | encrypted record -> encrypted record/metadata | Sees ciphertext, nonce, CP-ABE envelope, and non-content metadata. It must never receive plaintext chunk, plaintext DEK, ABE master secret, or KMA root key. |
| Embedding/DP/FAISS | transient embedding -> DP vector -> candidate IDs | Ollama sees trusted transient input; FAISS accepts only attested DP vectors, never raw embeddings. Index results are not access decisions. |
| CKKS provider | query vector + ANN candidate vectors -> reranked candidate IDs | TenSEAL owns context/secret material. It sees vector numbers within its trusted provider but returns ranking scores/IDs, not plaintext document content. |
| Context reconstruction | credential + candidates -> authorized plaintext chunks | The only normal plaintext reconstruction gateway. It authenticates, checks lifecycle/version, resolves policy, runs PEP, then decrypts. Any candidate failure is excluded; decryption failures propagate. |
| Generation/PPRG | authorized context -> response/citations | Ollama receives only admitted context. PPRG blocks unsafe output and can abstain; citations are limited to the admitted active chunks. |
| Audit/monitoring | structured events -> pseudonymous audit chain/counters | Rejects content, prompts, responses, credentials, keys, embeddings, and vectors. Hash-chain invalidity fails read/append. |

### Hosting model

- **Windows Python:** local backend, MinIO client, Ollama HTTP client, OpenDP, FAISS, TenSEAL, API server.
- **WSL Ubuntu:** real OpenABE CLI and authority/key material. On Windows, the provider runs `wsl.exe -d Ubuntu -- bash ...`; when Python itself runs in WSL/Linux, it runs native `bash` and never attempts `wsl.exe`.
- **Docker on Windows:** local MinIO development service.
- **Windows host service:** Ollama at `http://127.0.0.1:11434`; verified configured model was `llama3.2:1b` with 2048 embedding dimensions.
- **In process:** IAM, PIP/PDP/PEP, KMA, OpenDP, FAISS, TenSEAL, lifecycle/audit services.
- **Frontend only:** Next.js/TypeScript presentation and same-origin proxy. Role-aware controls are UX; backend authorization remains authoritative.

## 4. Why the architecture is layered

No one layer solves every leakage or authorization problem.

| Layer | Problem reduced | Does not solve | Why another layer remains necessary |
|---|---|---|---|
| CP-ABE + AES-GCM | Storage compromise and unauthorized key recovery | Embedding leakage, ranking leakage, unsafe LLM output | Encrypted documents still require protected retrieval and output controls. |
| OpenDP embeddings | Exposure/utility trade-off of indexed representations | Access control, semantic privacy of queries/output | A noisy vector is not an authorization decision. |
| CKKS refinement | Plain candidate-score computation exposure inside ranking stage | Whole-corpus encrypted search, authorization, document secrecy | It only ranks a shortlist. PEP/KMA still decide decryptability. |
| PPRG + output gate | PII/source/secret/extraction disclosures and binary release decision | Full semantic DP, malicious model guarantees | It is the last gate after context authorization, not a replacement for it. |

The panel-friendly principle is: **encryption protects stored content; policy decides who may decrypt; DP reduces exposure in released embeddings and the release decision; HE protects a limited ranking operation; PPRG constrains what leaves the system.**

## 5. Layer 1 - CP-ABE, AES-GCM, and access control

### Design and provider choice

The implementation uses real OpenABE command-line CP-ABE with scheme `CP`. Charm-Crypto was explored earlier but was abandoned; it was not retained as a production fallback. OpenABE was built in WSL because the working provider/toolchain was Linux-hosted. The provider isolates OS dispatch in `OpenABECommandProvider`: Windows-hosted Python invokes the Ubuntu distribution through `wsl.exe`, whereas WSL/Linux Python invokes `bash` directly. This distinction fixed the real failure where WSL Python attempted to execute the Windows binary `wsl.exe` and received an `Exec format error`.

OpenABE depends on RELIC in its own build tree. In the successful WSL build, headers and libraries live under OpenABE's dependency root (for example `deps/root/include/relic/relic.h` and `deps/root/lib`), and the provider exports that library directory for CLI calls. Authority master public/secret material and user attribute keys remain in the WSL authority directory, outside MinIO/application records.

### Envelope encryption

1. KMA generates a random 32-byte (256-bit) DEK **per chunk**.
2. AES-GCM encrypts the chunk content with a fresh nonce and authenticated additional data bound to key metadata.
3. The CP-ABE provider encrypts/wraps that DEK under the chunk's derived access policy.
4. MinIO stores ciphertext, nonce, CP-ABE-protected DEK, and non-content metadata.

CP-ABE does not encrypt an entire document because ABE is substantially more expensive and less suitable for arbitrary large content. Envelope encryption combines efficient authenticated symmetric encryption for bulk data with attribute-based control over the small DEK. Per-chunk keys avoid giving access to one approved chunk automatically to every chunk in a document, support chunk-specific policies/lifecycle, and make selective revocation/erasure possible.

**Deliberately absent from MinIO:** plaintext chunk content, plaintext DEK, ABE authority root/master secret, and KMA root secret. The real MinIO integration test explicitly inspected stored records for those exclusions.

### Actual access attributes and policies

The runtime domain has these user/resource/request dimensions:

| Dimension | Actual values/source | Role in decision |
|---|---|---|
| `dataset` | user `dataset_scope`; resource `dataset`; request `dataset` | Request must equal resource dataset and be in user scope. CP-ABE: `dataset_enron`. |
| `role` | user role; local demo: `admin`, `researcher`, `restricted` | Must be in chunk `allowed_roles`. CP-ABE uses `role_<role>`. |
| `department` | user department; demo `research` or `external` | Must be in chunk `allowed_departments`. CP-ABE uses `department_<department>`. |
| `clearance_level` | ordered `L0` through `L4` | User clearance must be at least resource required clearance. CP-ABE issuance includes every level from `L0` through the user's level, so an L3 user satisfies a resource requiring `clearance_L3`. |
| `purpose` | user and request purpose; demo `research` | Request must equal resource purpose and user's approved purpose. CP-ABE uses `purpose_research`. |
| lifecycle/version | resource state and deletion/version journals | Active/retrievable state is required before policy/decrypt. This is a gate, not an ABE attribute. |
| policy ID | per-chunk `policy:<dataset>:<chunk_id>:v<version>` | Binds rule evaluation, signed grant, and KMA release to one resource/policy. |

The local demo assignment maps LOW/MEDIUM/HIGH sensitivity to L1/L2/L3, allows roles `{admin, researcher}`, allows department `{research}`, requires purpose `research`, and has retention policy `local-demo`. Example derived expression for a high Enron chunk is:

```text
dataset_enron and (role_admin or role_researcher) and department_research and clearance_L3 and purpose_research
```

An L3 `demo-researcher` in `research`, scoped to `enron`, with purpose `research` is allowed. `demo-restricted` has role `restricted`, department `external`, and L0, so fails role, department, and clearance checks. Exact policy expressions depend on assigned chunk attributes; the expression above is the current local-demo configuration, not a universal organization policy.

### Authorization sequence and anti-forgery design

IAM validates an HMAC-SHA-256 bearer token and looks up the current active user. PIP collects authoritative user/resource/request attributes. PDP (`RuleBasedPolicyEngine`) evaluates dataset, clearance, roles, departments, purpose, and policy rules. PEP records the decision and, on an allow, issues a short-lived (two-minute) HMAC-signed `AuthorizationGrant` bound to subject, chunk ID, policy ID, role, department, clearance, dataset, purpose, and expiry. KMA verifies the signature, expiry, resource binding, policy binding, and active key status before releasing the DEK. OpenABE then uses attributes derived from that signed grant to recover the protected DEK, and AES-GCM authenticates/decrypts the content.

This matters because a plain `PolicyDecision(ALLOW, ...)` is caller-constructible data and was therefore unsafe as KMA authority. The corrected design makes a PEP-issued, secret-signed capability the only accepted KMA authorization evidence. A fabricated grant or changed field fails HMAC verification; a stale grant fails expiry; a grant for a different chunk/policy fails binding checks.

### Key lifecycle and cryptographic erasure

KMA wraps each DEK with a local master/root key using AES-GCM. Key metadata holds key ID, version, policy ID, resource ID, and lifecycle, not plaintext key material. Revocation changes status before mutable representations are removed. Destruction removes wrapped DEK and nonce, making the retained ciphertext unrecoverable through this KMA. The prototype uses a local-file root-key provider; a production deployment would replace it with a KMS/HSM, managed rotation, isolation, and access controls.

## 6. Layer 2 - multi-granular differential privacy

### What is implemented

The real DP mechanism is **OpenDP vector Laplace noise after explicit L1 clipping** of an Ollama embedding. The privacy configuration is selected by chunk privacy level; the current protected composition maps each level to the configured values. Defaults are:

| Setting | Default |
|---|---:|
| Embedding epsilon | 1.0 |
| Embedding delta | 0.0 |
| L1 clipping bound | 1.0 |
| L1 sensitivity | 1.0 |
| Dataset embedding budget epsilon | 10.0 |
| Query epsilon configuration | 1.0, but no query-DP mechanism is composed |
| Output epsilon | 1.0 |
| Output budget epsilon | 10.0 |

The provider clips an embedding's L1 norm to the configured bound, sets Laplace scale to `sensitivity / epsilon`, asks OpenDP to construct/evaluate the measurement, and rejects a mismatch between measured and configured privacy accounting. Pure Laplace is a pure-DP mechanism, so each operation reports and consumes **delta = 0.0**; merely configuring a delta capacity is not claimed as an approximate-DP guarantee.

### What is not DP

- The query HMAC reference is pseudonymous correlation/minimization, not query encryption or semantic query DP.
- Raw query text and raw query vector are transient in the trusted retrieval process; they are not persisted by query protection.
- PPRG text filtering is not DP; its separately implemented randomized response protects only a binary release decision.
- The system does not claim semantic DP over arbitrary document, query, or response meaning.

### Attested FAISS boundary

The privacy service creates canonical `PrivacyOperation` metadata and `ProtectedEmbeddingAttestor` HMAC-attests the vector ID, chunk/dataset identity, dimension, values, and operation accounting. FAISS rejects a raw `Embedding`, a mismatched privacy operation ID, an unexpected operation type, or an invalid HMAC. This fixed the unsafe pattern of treating a caller-provided `privacy_operation_id` as evidence that a vector had received DP. Raw embeddings do not persist in FAISS; it retains only DP vector values and non-content vector metadata.

The optional **local-demo persistent FAISS snapshot** stores DP vector values and non-content metadata so a development restart remains usable. It performs structural/dimension validation when loading; current implementation does not serialize the full attestation for re-verification on load. Treat that ignored local snapshot as a development persistence limitation, not a durable attestation-preserving production index design.

### Utility trade-off

Smaller epsilon increases Laplace noise scale and generally gives stronger formal protection for the released embedding, but can reduce nearest-neighbour retrieval utility. Larger epsilon reduces perturbation and may improve utility while weakening the privacy guarantee. Budget management prevents a configured operation from exceeding the remaining scope budget; it does not solve repeated-query, semantic inference, or all downstream model risks by itself.

## 7. Layer 3 - TenSEAL CKKS refinement

TenSEAL is the real Microsoft SEAL-backed provider. CKKS is appropriate for approximate real-valued vector arithmetic, here dot-product similarity. The current provider uses polynomial modulus degree **8192**, coefficient modulus bits **(60, 40, 40, 60)**, and global scale **2^40**. It rejects a vector dimension that cannot fit the CKKS slot capacity or non-finite/wrong-sized vectors.

The retrieval design is intentionally two-stage:

```text
FAISS inner-product ANN over attested DP vectors -> small candidate set -> CKKS encrypted dot-product refinement -> candidate IDs/scores
```

FAISS is much cheaper for corpus-scale shortlist creation. Applying CKKS to every corpus vector would be impractical on this local prototype; refinement only on the shortlist limits encryption, multiplication, ciphertext size, and latency. TenSEAL owns the CKKS context/secret key and decrypts scores inside its trusted provider. FAISS never receives the CKKS context/secret material; CKKS ciphertexts are ephemeral, not stored in MinIO or FAISS.

CKKS is approximate: rescaling/finite precision can introduce numerical error, so ranking agreement/score-error tests are the meaningful fidelity checks. It does **not** encrypt all FAISS search, authorize the result, reveal document plaintext, or replace PEP/KMA. After refinement, every candidate still must pass lifecycle/version checks, policy resolution, PEP, KMA, OpenABE, and AES-GCM before it becomes context.

## 8. Layer 4 - PPRG and output privacy

`GenerationService` has no raw-context API. It reconstructs authorized chunks first, asks local Ollama to generate only when context exists, attaches citations derived from those chunks, then sends the result to `ResponsePrivacyService`.

PPRG is bounded by defaults of **3** review iterations and **4,000** response characters. `OutputSanitizer` blocks empty/overlong output, extraction-style requests (for example source excerpt/raw context/system prompt), and secret-like key/password/token disclosures. It replaces reflected `[source ...]` labels with `[authorized source]`, detects/redacts structured PII indicators, and blocks if a safe bounded sanitization path is not available. Provenance validation requires citations to match exactly the active authorized context; a mismatch, empty context, inactive chunk, exhausted privacy budget, malformed output, or provider failure fails safely. An empty authorized context returns `I don't know.` without invoking Ollama.

After PPRG, `OpenDPOutputPrivacyProvider` applies Boolean randomized response to the **release/abstain decision**. At epsilon `e`, probability of retaining a `True` release input is `1 / (1 + exp(-e))`; with e=1 this is about 0.731. An abstention returns `I don't know.` and clears citations. Each gate consumes the configured output epsilon from a separate output budget and records delta 0.0.

**Critical panel statement:** this randomized response protects the binary decision to release versus abstain; it does **not** make arbitrary generated natural-language content semantically differentially private. Content safety here comes from authorization, bounded sanitization, citation validation, and fail-closed behaviour, not a claim of text-semantic DP.

## 9. IAM and policy model

### Identity and authentication

`User` holds `user_id`, role, department, ordered clearance, dataset scope, purpose, active/inactive status, and extensible attributes. Authentication and authorization are separate: a valid bearer token proves an active identity; it does not prove access to a particular chunk.

`HMACTokenCodec` issues compact `hp-rag-iam-v1` bearer tokens with canonical URL-safe Base64 payload/signature encoding, issuer, subject, issue time, expiry, and version. Default TTL is **900 seconds (15 minutes)**. Validation rejects malformed/non-canonical Base64, wrong version/issuer, invalid HMAC, impossible lifetime, expired tokens, absent users, and inactive users. Canonical Base64 validation was an important hardening fix: permissive parsing can accept alternate encodings that complicate security reasoning.

The local demo is intentionally development-only: `HP_RAG_LOCAL_DEMO=true` and `HP_RAG_ENVIRONMENT=development` or `local-demo` are required. `bootstrap-users` interactively provisions `demo-admin`, `demo-researcher`, and `demo-restricted`. Passwords are never committed or printed; each verifier is PBKDF2-HMAC-SHA-256 with a random 16-byte salt and **600,000** iterations. User attributes and policies are file-backed only for the ignored local demo state. Runtime secrets are generated as random 32-byte values, persisted in ignored local storage, and survive restart until an explicit reset. This is not a production identity service.

### PIP, PDP, and PEP

- **PIP (Policy Information Point):** validates and gathers active user, complete resource, and required request attributes (`dataset`, `purpose`); verifies request dataset equals resource dataset.
- **PDP (Policy Decision Point):** applies rule and resource checks: dataset scope, clearance ordering, allowed roles/departments, purpose, and policy rules.
- **PEP (Policy Enforcement Point):** invokes policy evaluation at the operation boundary, records allow/deny events, and issues an authorization capability only for a valid allow.

Policies are independently stored per chunk in the injected policy repository. A missing policy is a denial/failure, never permission to infer policy from a retrieval result. The frontend can hide/show buttons but cannot make a policy decision; every HTTP route authenticates in the backend and administrative routes additionally pass a PEP-backed synthetic admin-resource gate.

## 10. KMA design

KMA means **Key Management Authority** in this project. It owns per-chunk DEK lifecycle, creates random DEKs, wraps them under a master/root key, records non-secret metadata, validates PEP grants, releases DEKs only to authorized storage operations, rotates, revokes, and destroys key material. The KMA's root-key provider is local-file in the prototype, and protected key records are file-backed in the demo. It is therefore a real lifecycle boundary in this application but not an HSM, externally isolated KMS, or enterprise key-escrow solution.

The master-key reference is not exposed through settings as a plaintext secret. KMA records root-key version and uses AES-GCM with AAD composed from key ID, DEK version, and policy ID. A destroyed key record retains lifecycle metadata but has no nonce/wrapped DEK, so KMA returns `KeyUnavailableError`. Caller-created policy decisions are rejected because only `AuthorizationGrant` is accepted and verified.

## 11. Storage design

MinIO is used as an S3-compatible local encrypted-record repository. It makes the provider/storage boundary testable with a real local server without pretending that an in-memory map is object storage. Each object is under the configured bucket/prefix (normal default prefix `hp-rag/chunks`; experiment runners use isolated namespaces such as Phase 21/22) and contains the encrypted record plus serializable metadata.

Available pre-authorization: dataset/document/chunk identity, index/version, classification result without PII values, required clearance, allowed roles/departments, purpose, policy ID, retention/lifecycle, encryption key ID/version, AES-GCM nonce/ciphertext, and CP-ABE envelope. Available only after authentication/PEP/KMA/ABE/AES-GCM: the chunk plaintext. MinIO is not authorization; it cannot transform an object read into a decrypted chunk.

Experiments use unique object prefixes/buckets and remove temporary records, revoke/destroy temporary KMA material, and remove temporary WSL authority directories after successful runs. This prevents an experiment from silently modifying historical baseline artifacts or becoming a persistent source of protected test content.

## 12. Dataset and data flow

The active dataset is **Enron/EnronQA**. HP-RAG has an `EnronAdapter` behind a `DatasetAdapter` registry so parsing remains dataset-specific rather than scattered across policy/crypto code. It reads local JSON Lines/JSON records with an identifier (`document_id`, `doc_id`, or `path`) and content (`content`, `text`, or `email`). Dataset files are not committed.

The preserved baseline cache has **73,772 normalized emails**, **333,473 train**, **105,515 dev**, and **89,316 test** QA pairs. The baseline FAISS/BM25 artifacts cover 73,772 emails and FAISS has 768 dimensions. The same Enron corpus grounds both comparison paths, but HP-RAG and baseline storage/configuration are deliberately separate. DocVQA is a future adapter only: it is not registered, implemented, or claimed.

In HP-RAG, plaintext is present transiently inside trusted ingestion for normalization/chunking/classification/embedding, then stored only through the encrypted record path. The PII detector is deterministic/heuristic: it recognizes email, phone, IP, selected identifiers, Luhn-valid financial patterns, and conservative person-like names. Local-demo sensitivity marks financial/identifier or `confidential`/`restricted` indicators high; high-confidence structured PII or `internal`/`project` terms medium; otherwise low. This is useful prototype classification, not a legally complete DLP/NLP classifier.

## 13. Baseline RAG: the non-private control

`enron_rag/` is deliberately a separate plaintext comparison system. It uses BGE `BAAI/bge-base-en-v1.5` embeddings (normalized; query instruction prefix), FAISS, BM25, reciprocal-rank fusion with equal dense/BM25 weights, and local Ollama generation. The canonical model is `qwen2.5:7b-instruct`, temperature 0, with top-k 5. It does not import or call HP-RAG IAM, ABE/KMA, encrypted storage, OpenDP, CKKS, PPRG, authorization, deletion, or lifecycle services.

Scientifically, the baseline asks: *what quality/latency does a conventional RAG control achieve?* Adding HP-RAG mechanisms to it would erase the causal separation and invalidate historic comparison meaning. Shared evaluation/configuration infrastructure is allowed only if it does not alter baseline behaviour; historical baseline result files are read-only.

### Historical validated baseline result

EnronQA dev, `n=100`, historical `latency_clean` result:

| Metric | Value |
|---|---:|
| Recall@5 | 0.8400 |
| Precision@5 | 0.1680 |
| MRR | 0.6582 |
| NDCG@5 | 0.7041 |
| Exact Match | 0.1200 |
| Mean token F1 | 0.6272 |
| Threshold answer accuracy | 0.7300 |
| Mean retrieval latency | 0.6219 s |
| Mean generation latency | 1.8705 s |
| Mean end-to-end / P95 end-to-end | 2.4923 s / 3.6687 s |

Precision@5 of 0.168 is not automatically poor: with one relevant/gold email per query and five returned documents, even consistently returning the one correct document yields a maximum per-query precision of 0.2. Exact Match is stringent and penalizes paraphrase/format differences; token F1 can therefore be much higher. Threshold answer accuracy is a documented deterministic thresholded answer-quality measure and must not be described as human judgment or formal clinical/legal accuracy.

The canonical model was unavailable locally during the latest validation; a `llama3.1:latest` smoke reached Ollama but the host had 896.3 MiB available while the model needed 4.8 GiB. No substitute-model result overwrote or reinterpreted the canonical historical metrics.

## 14. Evaluation metrics glossary

| Metric | Definition / direction | Use and interpretation |
|---|---|---|
| Recall@K | relevant/gold items retrieved in top K divided by relevant items; higher | Retrieval coverage; used baseline and protected workloads. |
| Precision@K | relevant retrieved items divided by K; higher | Ranking purity. With one gold item and K=5, maximum is 0.2. |
| MRR | mean reciprocal rank of first relevant result; higher | Rewards placing the first correct item early. |
| NDCG@K | discounted gain normalized by ideal ranking; higher | Ranking quality with position discount. |
| Top-K overlap | overlap between rankings; higher | Useful when comparing stages/variants if recorded. |
| Rank correlation | agreement between rank orders; higher | CKKS fidelity diagnostic where measured, not a universal result. |
| Exact Match | normalized generated answer exactly equals reference; higher | Strict answer quality. |
| Token F1 | harmonic mean of token precision/recall against reference; higher | Paraphrase-tolerant answer similarity. |
| Threshold answer accuracy | fraction meeting implemented answer-quality threshold; higher | Historical baseline quality measure; define the threshold/method with the result. |
| Mean/median/P95 latency | arithmetic average, central observation, 95th-percentile observation; lower | Mean typical cost; P95 tail responsiveness. |
| Throughput | completed queries divided by observed elapsed time; higher | Bounded workload capacity, not a concurrency guarantee. |
| End-to-end latency | total observed protected request duration; lower | User-facing composite; separate component timers prevent misleading attribution. |
| ABE success/denial rates | authorized decrypt succeeds; unauthorized access denies; false allow/deny lower | Security-invariant validation, generally test evidence rather than a population estimate. |
| Encryption/storage overhead | encrypted bytes/source bytes and timing; lower cost is preferable | Measures envelope/object overhead, not security strength. |
| Epsilon/delta | DP privacy accounting; lower epsilon generally stronger, delta 0 for pure Laplace | Privacy parameter, not an empirical leakage probability. |
| Clipping/sensitivity | bounded input norm and neighbouring-input bound | Determines Laplace scale with epsilon. |
| DP budget consumption | accumulated operations against scope budget | Ensures no configured release exceeds remaining budget. |
| CKKS score error/ranking agreement | numerical/ranking fidelity after approximate encrypted arithmetic | Relevant only where measured; no fabricated zero/error value. |
| CKKS latency/ciphertext expansion | refinement time/representation size | HE overhead where measured. |
| PPRG block/leakage/benign-preservation rates | unsafe output blocked, allowed unsafe output, safe output retained | Security/privacy evaluation if a labelled test protocol exists. Current tests are invariant-focused, not a broad empirical leakage study. |
| Release/abstain rate | output-gate outcomes | Randomized-response result, not semantic output-DP quality. |
| Deletion/version correctness | stale retrieval absent; key/object/index/policy checks pass | Lifecycle correctness is an invariant, not a simple accuracy score. |

Unmeasured metrics are represented as `NOT_MEASURED`, `NOT_APPLICABLE`, or `INSUFFICIENT_DATA`; the project does not report zeros for operations it did not time.

## 15. Why the project uses multiple metric families

There is no defensible single “accuracy” number for protected RAG. Retrieval needs set/rank metrics because a correct answer is impossible if supporting material is absent or low-ranked. Generation needs lexical/reference similarity because ranking quality does not guarantee answer quality. Encryption and authorization are principally correctness/security invariants plus overhead, not a classifier accuracy. DP demands privacy-parameter and utility discussion. HE needs ranking fidelity and cost. PPRG needs block/abstain/benign-utility testing, and deletion/continual learning need state/lifecycle invariants. The multi-metric design prevents, for example, declaring a high-recall system safe while it leaks unauthorized chunks, or declaring a secure system useful without measuring retrieval/generation behaviour.

## 16. Ablation study

The experiment catalog contains five immutable variants. They are explicit experiment configurations with SHA-256 fingerprints, not flags accepted by the normal protected runtime.

| Variant | Active mechanisms | Disabled/isolated mechanisms | What it isolates |
|---|---|---|---|
| `baseline` | Plain Enron BGE/FAISS/BM25/Ollama | All HP-RAG mechanisms | Conventional control. |
| `baseline_abe` | Real OpenABE, AES-GCM, MinIO; experiment retrieval | Embedding DP, CKKS, full authorization-bound generation/PPRG | Storage/envelope cost. |
| `baseline_abe_dp` | ABE/storage plus real OpenDP/attested DP vectors | CKKS, full generation/PPRG | Incremental embedding-privacy effect. |
| `baseline_abe_dp_he` | ABE, DP, FAISS, real CKKS shortlist refinement | Full context/generation/PPRG | Retrieval/refinement cost/fidelity. |
| `full_hp_rag` | Normal protected chain including auth context, Ollama, PPRG/output gate | None of the protected layers | End-to-end protected prototype. |

Phase 21 used a seeded EnronQA development slice: **n=2**, seed **21**, two distinct QA/document pairs, maximum 160 source words and one 256-word chunk per document. The seed controls workload selection, not DP random noise. Results are integration evidence, not statistically significant estimates.

| Variant | Recall@2 | Precision@2 | MRR | NDCG@2 | Additional measured evidence |
|---|---:|---:|---:|---:|---|
| `baseline_abe` | 1.00 | 0.50 | 0.75 | 0.8155 | 12,339 encrypted bytes |
| `baseline_abe_dp` | 1.00 | 0.50 | 1.00 | 1.00 | embedding epsilon 2.0 |
| `baseline_abe_dp_he` | 1.00 | 0.50 | 0.75 | 0.8155 | CKKS refinement 0.096833 s |
| `full_hp_rag` | 1.00 | 0.50 | 0.75 | 0.8155 | total embedding/output epsilon 4.0; reconstruction 4.741632 s; generation path 33.967042 s; E2E 41.199792 s |

Full HP-RAG also recorded exact match 0 and token F1 0 on this two-item run. That small result should not be generalized as a quality conclusion: the artifact intentionally omits response text and the sample is too small for inference. All protected runs used real OpenABE, MinIO, OpenDP, TenSEAL, and Ollama and removed temporary encrypted objects and KMA material after success.

## 17. Performance and scalability evaluation

Phase 22 reuses the real workload adapter and records append-only, content-minimized results. It is a bounded local study, not a full-corpus or concurrent-service benchmark.

| Condition | n | Mean E2E | P95 E2E | Throughput | Encrypted bytes / serialized FAISS bytes |
|---|---:|---:|---:|---:|---|
| Historical baseline | 100 | 2.492346 s | 3.668700 s | 0.401228 q/s | historical artifact; not matched to protected workload |
| ABE+DP+CKKS | 2 | 1.278459 s | 1.396863 s | 0.782192 q/s | 12,265 / 16,429 |
| ABE+DP+CKKS | 3 | 1.464410 s | 1.938057 s | 0.682869 q/s | 18,636 / 24,621 |
| Full HP-RAG | 2 | 35.770551 s | 40.838099 s | 0.027956 q/s | 12,265 / 16,429 |
| Full HP-RAG | 3 | 35.250778 s | 37.089599 s | 0.028368 q/s | 18,636 / 24,621 |

Component means (n=2/n=3): ABE+MinIO 0.960616/1.478810 s per chunk; embedding batch 15.365838/26.366480 s; DP 0.141919/0.150665 s per chunk; CKKS 0.146031/0.145374 s per query; FAISS 0.147492/0.146534 s per query. Full HP-RAG: protected retrieval 0.159089/0.109135 s, context reconstruction 3.477882/4.255669 s, Ollama generation plus re-authorization 30.461976/29.650872 s, and PPRG/output privacy 0.005668/0.002992 s per query. Encrypted-object/source-byte overhead was 6.644095x at n=2 and 6.525210x at n=3.

The defensible conclusion is that **local Ollama generation dominates full-path latency** in these runs; PPRG and measured DP/CKKS components are not the dominant end-to-end cost. It is invalid to claim a causal baseline-versus-HP-RAG slowdown from these numbers because baseline (`n=100`, canonical historical model/result) and protected runs (`n=2/3`, different bounded workload and HP-RAG model/configuration) are not sample/model matched. The n=4 attempt hit the real Ollama `/api/embed` 30-second timeout, retained only a content-free failure artifact, and was not extrapolated.

## 18. Deletion and verifiable unlearning

In this repository, “verifiable unlearning” means coordinated removal/invalidation of managed protected runtime representations plus cryptographic erasure evidence. It does **not** mean erasing information from Ollama model weights or deleting the original Enron source system.

Deletion authenticates the requester, checks dataset scope, authorizes every target chunk through PEP, persists a durable non-content operation, marks the document unavailable (`deleting`), revokes each active KMA DEK, removes FAISS DP-vector entries, deletes encrypted MinIO record/metadata, removes unreferenced policies, destroys wrapped DEK material, and verifies the result. The ordering is intentionally fail-closed: a partial failure can leave ciphertext, but its key was revoked first and the deletion state keeps it from reconstruction. Repeated requests return the prior result safely; retry resumes idempotently. Context reconstruction rejects deleting/deleted documents before decrypting. Audit/journal evidence holds identifiers, lifecycle, counts, and error types—not reason text, chunks, embeddings, DEKs, or secrets.

## 19. Continual learning

“Continual learning” means **protected corpus/index evolution**, not online LLM fine-tuning. A new or updated document goes through the same trusted ingestion, classification, policy assignment, PEP, KMA/AES-GCM/CP-ABE storage, transient embedding, OpenDP, attested FAISS insertion, and audit pipeline.

For an update, a durable version state first becomes `updating`; context reconstruction refuses that document while the update is incomplete. The new version must be encrypted, DP-protected, indexed, and staged. The predecessor's key is revoked, old vectors/objects/policies are removed where unreferenced, and predecessor wrapped keys are destroyed before the new version activates. The request ID has an HMAC binding to the document content/metadata so a retry cannot replace recovery state with a different document. Reingestion can deliberately release a completed deletion hold; the old deletion request cannot be replayed against the reingested version.

## 20. Monitoring and audit

Audit records are structured, privacy-minimized `AuditEvent`s, not print logs. Actor and resource identifiers are HMAC-SHA-256 pseudonyms. Only scalar, whitelisted metadata such as action, policy ID, dataset, purpose, version, count, epsilon/delta, latency, status, and error type is accepted. The audit service rejects keys/fragments suggesting content, plaintext, prompt, response, credentials/tokens/passwords, DEKs/master keys, embeddings, or vectors.

`AuditIntegrityService` serializes canonical event fields and links them with SHA-256 hashes. Before append/read it verifies the full existing chain; mutation is therefore detectable. It is **tamper-evident, not immutable**: a local JSONL file can still be deleted/replaced by a sufficiently privileged actor. Monitoring holds separate aggregate event/failure counters. Audit reads themselves require IAM plus PEP and produce an audit event. In production, an external immutable/WORM audit sink, SIEM, access controls, retention policy, and independent monitoring would replace this prototype file boundary.

## 21. Frontend, API, and local demo

The frontend is a Next.js/TypeScript UI with login, user query/citations, and administrator document/policy/lifecycle/deletion/monitoring/audit views. It proxies allow-listed `/api/backend/...` traffic server-side to `HP_RAG_BACKEND_URL`; it does not hold service secrets or policy logic. The browser retains the IAM bearer token in session storage for the same-origin proxy. HTTP serializers omit plaintext chunks, internal rules, keys/DEKs, capabilities, raw embeddings, raw audit metadata, provider diagnostics, and secrets.

The explicit local demo launcher is the deployment/bootstrap bridge, not a new security architecture:

```powershell
# First-time setup, with the documented real provider variables set.
$env:HP_RAG_LOCAL_DEMO='true'
$env:HP_RAG_ENVIRONMENT='development'
$env:HP_RAG_PROTECTED_MODE='true'
python -m hp_rag.api bootstrap
python -m hp_rag.api bootstrap-users
python -m hp_rag.api serve

# Separate frontend terminal
Set-Location frontend
$env:HP_RAG_BACKEND_URL='http://127.0.0.1:8000'
npm run dev
```

The launcher binds `127.0.0.1:8000`, requires real MinIO credentials via environment, validates configured Ollama models, validates OpenABE/authority setup, constructs `ProtectedRuntimeFactory`, and calls `serve_forever`. It uses ignored local state for random runtime secrets, PBKDF2 credential verifiers, user/policy records, protected-key metadata, lifecycle journals, audit JSONL, and a DP-vector local-demo snapshot. `python -m hp_rag` remains a safe configuration/startup check, not a server. Production would use TLS, a real IdP, database-backed policy/user lifecycle, a KMS/HSM, service identity, secure secret injection, independent audit retention, process supervision, and network controls.

## 22. Practical threat model

| Threat | Mitigation | Residual risk |
|---|---|---|
| Unauthorized employee/cross-role access | IAM + PIP/PDP/PEP + signed grant + KMA + CP-ABE attributes | Local demo identity/policy persistence is not enterprise IAM. |
| Candidate retrieved but unauthorized | Candidate IDs are non-authoritative; per-candidate policy/decrypt checks | Metadata/ranking may still reveal limited non-content correlations inside trusted process. |
| MinIO/object-store compromise | AES-GCM ciphertext and CP-ABE DEK envelope; no plaintext DEK/root secrets stored | Metadata leakage and operational TLS/service-identity concerns remain. |
| Forged allow decision | KMA accepts verified, short-lived, resource/policy-bound HMAC grant only | In-process signing-key compromise defeats this prototype boundary. |
| Forged DP marker | HMAC DP attestation verified on insertion | Local persisted demo vector snapshot is structural-only on reload. |
| Embedding leakage | L1 clip + OpenDP Laplace before FAISS | DP parameter choice/utility trade-off; no claim for raw transient embedding or semantic query DP. |
| Ranking-operation exposure | CKKS encrypts candidate refinement; secret context stays provider-local | FAISS shortlist remains an in-process DP-vector operation, not full encrypted search. |
| Output/extraction/PII leakage | Authorized context only, PPRG, citation validation, release/abstain gate | Sanitizer is heuristic; output DP is not semantic DP. |
| Deleted/stale content resurfacing | deleting/updating gates, index/object/policy cleanup, key revoke/destroy | Source-system data and model weights are outside scope. |
| Frontend role bypass | Backend IAM and PEP gate every protected/admin action | Bearer token protection/browser/XSS hardening need production deployment work. |
| Audit modification | SHA-256 chain verification and authorized audit reads | Local file is tamper-evident, not immutable. |
| Provider failure | Strict provider configuration/response validation; errors fail closed | Availability suffers when OpenABE/MinIO/Ollama is unavailable. |

## 23. Important architectural decisions

| Decision | Why / alternative | Trade-off and consequence |
|---|---|---|
| OpenABE, not Charm-Crypto | Real CP-ABE CLI/provider route that built and was verified in WSL | WSL dependency and command dispatch complexity. |
| WSL OpenABE | Known-working Linux toolchain; Windows dispatch isolated in provider | Windows requires WSL Ubuntu; native WSL must use bash, not `wsl.exe`. |
| Envelope encryption | ABE controls small DEK; AES-GCM handles bulk chunk content | Two cryptographic lifecycles to manage. |
| Per-chunk DEKs/policies | Least privilege, selective lifecycle and deletion | More objects/keys and processing overhead. |
| MinIO | Real S3-compatible local encrypted-record verification | Local Docker deployment still needs production hardening. |
| OpenDP vector Laplace | Real verified DP library after explicit clipping | Utility can degrade; no semantic DP claim. |
| DP attestation | Do not trust caller metadata | Requires secret key boundary and correct insertion path. |
| FAISS then CKKS | Practical ANN shortlist plus encrypted arithmetic refinement | Not full-corpus HE search; two-stage pipeline. |
| CKKS over BFV | Approximate real-valued vector dot products fit CKKS | Approximation/noise and higher compute. |
| Backend-authoritative UI | Frontend cannot be a security principal | More API composition work; UI permissions are only convenience. |
| Signed PEP grant | KMA must not trust caller-created decision objects | Short TTL and signing-key management required. |
| Context-bound generation | No raw context/generation bypass | Generation cannot operate when no authorized context exists. |
| PPRG + release decision DP | Constrain unsafe output and state exact DP scope | Does not make arbitrary response semantics DP. |
| Append-only experiment artifacts | Preserve historical results/no protected payloads | More explicit manifests and limited detail. |
| Separate baseline | Valid non-private control | It must not inherit HP-RAG security features. |
| Corpus/index continual learning | Safely update representations without LLM retraining claim | No model-weight learning/unlearning. |
| Cryptographic erasure | Honest managed-representation deletion claim | Does not remove source systems/model knowledge. |
| Explicit local-demo bootstrap | Demonstrable real composition without changing normal startup | Development-only, loopback/file-backed prototype. |

## 24. Technology choices

| Technology | Purpose | Why chosen | Trade-off/alternative |
|---|---|---|---|
| Python | protected services/orchestration | Existing backend and provider ecosystem | In-process prototype boundaries. |
| Next.js/TypeScript | UI and typed presentation | Modular frontend with proxy | Not an authorization boundary. |
| OpenABE | CP-ABE DEK envelopes | Real verified provider | WSL/Linux dependency. |
| AES-GCM | chunk encryption and KMA wrapping | Confidentiality plus integrity, efficient bulk crypto | Nonce/key lifecycle required. |
| MinIO | encrypted S3-like objects | Real local object storage | Docker/local credentials/TLS production work. |
| OpenDP | vector Laplace and randomized response | Real DP measurement/accounting | Narrow, explicitly stated DP scopes. |
| FAISS | ANN candidate retrieval | Fast vector index | Not encrypted search; receives DP vectors. |
| TenSEAL / CKKS | encrypted dot-product refinement | SEAL-backed approximate vector arithmetic | Cost, approximation, shortlist only. |
| Ollama | local embeddings/generation | Local provider avoids cloud LLM transfer | Model availability/RAM/latency limitations. |
| BGE | baseline embeddings | Strong established dense baseline | Baseline only; HP-RAG uses configured Ollama embeddings. |
| BM25 | baseline lexical retrieval | Complementary lexical signal | Baseline control only. |
| Docker | MinIO local service | Reproducible local development | Not production orchestration. |
| WSL | OpenABE Linux runtime | Known working toolchain | Cross-host operational complexity. |
| SHA-256 | audit event chain | Canonical tamper-evidence | Not immutable storage. |
| HMAC-SHA-256 | tokens, grants, pseudonyms, DP attestation | Fast integrity/authenticity with injected secrets | Secret compromise is a boundary failure. |

## 25. Important bugs and design corrections

These are engineering validation/remediation evidence, not hidden failures.

1. **Charm-Crypto path abandoned.** It did not become a mock fallback; OpenABE was selected and verified as the real CP-ABE path.
2. **Windows/WSL OpenABE dispatch.** WSL-hosted Python tried `wsl.exe` and failed with `Exec format error`. The provider now detects host platform: Windows -> WSL; Linux -> native bash. Real suite: 5 passed.
3. **Caller-created `PolicyDecision`.** A data object is not proof of an authoritative decision. KMA now accepts only signed, short-lived PEP grants bound to policy/resource/subject.
4. **Caller-controlled DP marker.** Metadata such as `privacy_operation_id` can be forged. FAISS now verifies an HMAC attestation issued by the privacy service.
5. **DP semantics/accounting.** The implementation now uses configuration-selected OpenDP vector Laplace after clipping and correctly records pure-Laplace delta 0.0 rather than implying approximate DP.
6. **MinIO verification gap.** The repository added an opt-in live test that checks real stored records contain ciphertext/envelope/metadata but not plaintext/key secrets.
7. **CKKS orchestration gap.** Primitive HE was insufficient; real TenSEAL was connected to FAISS shortlist refinement while preserving authorization after ranking.
8. **Login route ordering.** Only `POST /auth/login` is deliberately unauthenticated. Earlier generic bearer validation could prevent an injected login verifier from being reached; the corrected ordering does not open other protected routes.
9. **Base64 token validation.** Canonical Base64 checking hardened malformed/alternate token encoding rejection.
10. **Frontend generic type and ESLint 9 configuration.** Client error-envelope narrowing was made type-safe and ESLint flat configuration was added; checks were not disabled.
11. **Performance reporting.** The n=4 Ollama embedding timeout is recorded as a failure artifact, not reported as a zero/extrapolated performance result.

## 26. Testing strategy and current evidence

The suite combines fast unit tests, integration/security tests, opt-in real-provider tests, frontend verification, and experiment-integrity tests. Test doubles are limited to fast tests; production composition has no fake provider fallback.

- Latest backend regression after local-demo integration: **137 passed, 8 expected opt-in skips**.
- Local protected-demo bootstrap/vector tests: **6 passed**; the HTTP integration covers bootstrap/login/token, admin ingest, authorized query/citation, restricted denial, deletion/post-delete response, and audit access using permitted test doubles.
- Real providers: Windows Python -> WSL OpenABE **5 passed**; temporary real Docker MinIO encrypted-record test **1 passed**; Windows Ollama embedding plus generation/PPRG **2 passed**.
- Preserved OpenDP, TenSEAL, and FAISS are exercised by privacy/HE/vector tests and bounded real workloads.
- Python compilation and safe `python -m hp_rag` startup previously passed.
- Frontend `npm run typecheck` and `npm run lint` passed. The source production build previously passed in the audited normal Windows environment; the latest Codex desktop environment compiled source but then hit a worker-process `spawn EPERM` sandbox restriction. That is documented as an execution-environment limitation, not a reason to weaken the build/type configuration.

External tests are opt-in because they require actual services, credentials, WSL tooling, models, and potentially expensive operations. A skip means preconditions were intentionally absent in an ordinary regression run; it is not evidence that a provider test passed. The separate successful live smoke evidence is what supports provider authenticity.

## 27. Limitations and defensible future work

| Limitation | Impact | Why prototype remains valid / next step |
|---|---|---|
| Protected samples n=2/n=3 | No statistical significance or full-corpus scaling claim | Demonstrates real integration; run repeated, matched, larger workloads. |
| n=4 embedding timeout | Stops local scaling study at n=3 | Record provider timeout honestly; improve model/host capacity and timeout policy. |
| Heuristic PII detection | False positives/negatives possible | Layered architecture still enforces policy/crypto; replace with validated DLP/NER and review. |
| No semantic query DP | Queries are transient, not semantically privatized | Do not overclaim; add formally specified query mechanism if required. |
| Output DP scope is binary | Does not protect arbitrary response semantics | State release/abstain scope; research semantic/private generation separately. |
| Local audit chain | Detects mutation but not immutable retention | Use WORM/ledger/SIEM with independent access controls. |
| Local-file KMA/demo state | Not HSM/KMS/enterprise persistence | Use KMS/HSM, database, secret manager, service isolation. |
| Local loopback demo | Not production TLS/IdP/service identity | Deploy with TLS, IdP, least-privilege roles, network segmentation. |
| Baseline canonical model unavailable | No fresh canonical generation rerun | Preserve historical metrics; provision canonical model/capacity under a new run tag. |
| No model-weight unlearning/source deletion | Cannot erase external corpus/model knowledge | Integrate source retention/deletion workflow; do not call this model unlearning. |
| Local DP-vector snapshot reload | Current local-demo reload validates structure/dimensions but not serialized attestation | Treat it as ignored development state; design authenticated durable index persistence for production. |

## 28. GDPR-oriented technical controls

The project is GDPR-aligned in selected technical controls; it makes **no formal GDPR compliance certification claim**.

- **Data minimization:** PII findings omit values; audit uses HMAC pseudonyms; query audit uses keyed reference; experiment artifacts are numeric/content-minimized.
- **Access limitation/purpose limitation:** IAM/PIP/PDP/PEP evaluates dataset, role, department, clearance, and purpose before decrypt.
- **Confidentiality/integrity:** AES-GCM, CP-ABE envelope, signed grants/attestations, and protected storage protect managed data.
- **Storage/lifecycle limitation:** deletion removes object/index/policy representations and destroys keys; continual versioning prevents stale context.
- **Accountability:** structured audit and hash chain provide evidence, subject to non-immutability limitation.
- **Privacy budgets:** embedding and output operations use separately tracked epsilon budgets; this is not a blanket privacy guarantee.

Legal basis, controller/processor roles, data-subject workflow, retention schedules, DPIA, breach procedure, source-system deletion, and production controls need organizational/legal governance beyond this prototype.

## 29. Panel questions and answers

1. **Why combine CP-ABE and AES-GCM?** AES-GCM efficiently encrypts bulk chunks; CP-ABE protects the small DEK under attributes.
2. **Why not ABE-encrypt the whole document?** It is expensive and unsuitable for large bulk text; envelope encryption is the standard practical split.
3. **Why chunk-level encryption?** It enables least privilege, chunk policy, citation provenance, selective deletion, and independent DEK lifecycle.
4. **What if FAISS retrieves an unauthorized chunk?** It remains a candidate only; reconstruction independently checks lifecycle, policy, PEP grant, KMA, ABE, and AES-GCM before plaintext admission.
5. **Why use DP when data is encrypted?** Encryption protects stored/retrieved plaintext, while DP reduces exposure in indexed/released embedding representations; they address different boundaries.
6. **Why use HE if FAISS already ranks candidates?** CKKS refines candidate similarity inside encrypted arithmetic; it does not replace efficient ANN shortlist creation.
7. **Why CKKS rather than BFV?** The task is approximate real-valued dot products; CKKS is designed for that.
8. **Where is plaintext visible?** Transiently in trusted ingestion, embedding, authorized reconstruction, and local generation; not in MinIO, FAISS raw input, audit, or experiment artifacts.
9. **Can a MinIO administrator read chunks?** They see encrypted records/metadata, not plaintext DEKs, ABE secrets, KMA root secrets, or plaintext chunks through this repository.
10. **What does epsilon mean?** A configured DP privacy-loss bound for the specific mechanism; smaller generally means more noise/stronger protection, not a direct probability of leakage.
11. **Why is delta zero?** The implemented vector Laplace and Boolean randomized-response mechanisms are pure-DP mechanisms, so they report delta 0.
12. **Is output fully differentially private?** No. Only the binary release/abstain decision uses randomized response; text semantics are not claimed DP.
13. **What happens after revocation?** KMA rejects revoked keys; a new PEP grant cannot release them, and deletion/update removes associated representations.
14. **How do deleted chunks stay gone?** Deleting state blocks context, vector/object/policy representations are removed, and keys are revoked/destroyed; retries are durable/idempotent.
15. **Is this machine unlearning?** No. It is managed corpus/index deletion plus cryptographic erasure, not Ollama weight unlearning.
16. **Why is full HP-RAG slower?** The bounded data shows local Ollama generation dominates; authorization/context has smaller but material cost. Samples/models are not matched for causal baseline comparison.
17. **What is the largest latency bottleneck?** In Phase 22 full runs, local Ollama generation: about 30 seconds mean component time.
18. **Why is baseline Precision@5 0.168?** With one gold document and K=5, theoretical maximum per query is 0.2; recall/rank metrics provide context.
19. **Why is exact match low but token F1 higher?** Exact match punishes equivalent paraphrase/format; token F1 gives partial lexical credit.
20. **How do you know encryption is real?** Real OpenABE and real MinIO opt-in tests passed and inspect stored records for ciphertext/envelope and secret/plaintext exclusion.
21. **How do you know HE is real?** `TenSEALCKKSProvider` uses actual TenSEAL CKKS and is exercised in tests and real protected workloads.
22. **Can the frontend bypass authorization?** No; it only proxies requests. Backend IAM/PEP/KMA controls every sensitive API operation.
23. **What if KMA is compromised?** The prototype's key release boundary is compromised; production needs KMS/HSM, isolation, rotation, and access controls.
24. **Why is audit not immutable?** SHA-256 chaining detects mutation but a local JSONL repository is not append-only hardware/WORM storage.
25. **Why MinIO?** It is S3-compatible real object storage suitable for local reproducible encrypted-record tests.
26. **Why Ollama/local models?** Local provider keeps model calls on the host rather than sending context to a cloud API; capacity/latency remain trade-offs.
27. **Why WSL instead of native Windows OpenABE?** The verified OpenABE toolchain is Linux-hosted; dispatch is explicit and tested.
28. **Why not Dockerize OpenABE?** It was not necessary for the verified WSL provider path; adding a new deployment architecture was out of scope.
29. **What happens on partial deletion?** Keys are revoked first and `deleting` blocks reconstruction; durable state records failure and retry resumes safely.
30. **How do updates work?** New version stages through the protected pipeline while `updating` blocks retrieval; predecessor keys/representations are removed before activation.
31. **How are privacy budgets enforced?** A scope budget checks remaining epsilon before provider operation and consumes only verified operation accounting.
32. **What exactly does PPRG protect?** It blocks/redacts selected unsafe output patterns and validates provenance; it does not prove full semantic privacy.
33. **What are the four layers?** ABE/access control, embedding DP, CKKS candidate refinement, and PPRG/output release controls.
34. **What is the key research contribution?** An integrated, fail-closed, auditable composition where authorization is enforced after retrieval but before context/generation, with real providers and bounded measurements.
35. **What would change for production?** Real IdP, TLS, KMS/HSM, durable policy/index stores, service identity, immutable audit, validated classification, capacity tests, and governance workflows.
36. **Does encrypted MinIO metadata leak something?** Yes, non-content identity/policy/lifecycle metadata is available for authorization; metadata minimization/encrypted metadata designs are future work.
37. **Does CKKS hide the query from every component?** No. The query is transient in the trusted retrieval process and FAISS; CKKS protects only candidate refinement arithmetic.
38. **Does DP make an individual email anonymous?** No such broad claim is made. It is an implementation-specific vector-release mechanism with stated parameters.
39. **Could a forged privacy attestation enter FAISS?** Not without the attestation key; insertion verifies HMAC binding to vector values and operation metadata.
40. **Could a forged policy grant decrypt a key?** Not without the PEP signing key; KMA verifies signature, expiry, resource, policy, and key state.
41. **Why separate embedding and output budgets?** They protect different releases/operations and should not silently share accounting.
42. **Why use purpose as an attribute?** It expresses purpose limitation beyond identity/role; a user approved for one purpose cannot reuse access for another.
43. **What are local demo users for?** Reproducible development demonstration of admin, allowed user, and restricted denial; not production credentials.
44. **Does a restricted user see an error or content?** Backend denial/filtering prevents admitted plaintext/context; API should not expose sensitive debug detail.
45. **Why retain a baseline without privacy?** It is the experimental control needed to understand utility/cost trade-offs rather than hiding them.
46. **Why are Phase 21 results n=2?** They are bounded real integration verification due local provider cost; they prove execution path, not significance.
47. **Why no full-corpus performance claim?** n=4 embedding timed out and no fabricated extrapolation was permitted.
48. **What happens if OpenABE/MinIO/Ollama fails?** Protected composition or operation fails closed; no plaintext/in-memory/mocked fallback is selected.
49. **Can audit records leak prompts or responses?** The audit metadata whitelist rejects those categories and uses pseudonymous actor/resource references.
50. **What is the strongest limitation to admit first?** Output DP is release-decision DP only, and performance evidence is bounded local measurement—not semantic DP or production-scale proof.

## 30. Speaking scripts

### Two-minute overview

> Our project is HP-RAG, a privacy-aware RAG prototype for sensitive enterprise documents. The central problem is that normal RAG retrieves text and gives it to a model, but retrieval relevance is not authorization. We therefore protect each chunk with AES-GCM under a unique 256-bit DEK and protect that DEK using CP-ABE. At query time, IAM authenticates the user, the policy system evaluates dataset, role, department, clearance, and purpose, and only a short-lived signed PEP grant lets KMA release a key. So an unauthorized FAISS candidate never becomes plaintext context. For retrieval, Ollama embeddings are clipped and perturbed using OpenDP before FAISS; CKKS refines only the shortlist. The locally hosted model receives only authorized chunks. Finally PPRG validates citations, redacts or blocks unsafe output, and applies randomized response only to release versus abstain. We verified real OpenABE, MinIO, Ollama, OpenDP, FAISS, and TenSEAL paths. The honest limitations are bounded experiments, heuristic PII detection, local prototype key/audit storage, and no claim of semantic output DP or model-weight unlearning.

### Five-minute technical explanation

> Start with ingestion. An Enron document is chunked, classified for PII and sensitivity, and assigned a per-chunk policy. In the demo, high sensitivity requires L3, allowed roles are admin or researcher, department is research, and purpose is research. KMA creates a random DEK per chunk; AES-GCM encrypts content, while OpenABE CP-ABE encrypts the DEK under attributes such as dataset_enron, role_researcher, department_research, clearance_L3, and purpose_research. MinIO only receives encrypted records and metadata. The embedding provider produces a transient vector. OpenDP L1 clips it and applies vector Laplace noise, and the privacy service HMAC-attests that protected vector before FAISS accepts it. Query text is transient; only an HMAC reference is persisted for correlation. FAISS produces candidates, then TenSEAL CKKS performs approximate encrypted dot-product refinement on that shortlist. Crucially, that ranking still gives no decryption right. Context reconstruction authenticates the bearer token, verifies request/user binding, checks deletion/version state, resolves the exact policy, runs PIP/PDP/PEP, and receives a signed two-minute grant. KMA validates that grant before OpenABE recovers the DEK and AES-GCM decrypts. Ollama sees only those chunks, and citations are built from them. PPRG then validates citation provenance, removes/block unsafe output patterns, and applies a separately budgeted OpenDP randomized release/abstain gate. We compare this to a completely separate plain BGE/FAISS/BM25 baseline. The prototype is evidence of integration, not a claim of production scale or fully semantic DP.

### Ten-minute architecture and evaluation explanation

> [Use the five-minute explanation, then add:] The four layers solve distinct problems. ABE/envelope encryption protects stored content and key release, but not vector leakage. OpenDP protects the embedding release to the index, but does not authorize a user. CKKS protects candidate refinement arithmetic, but only on a shortlist because full encrypted search is expensive. PPRG is a final disclosure control, but it cannot repair an authorization failure; that is why Phase 13 context reconstruction is the critical boundary. We measured a historical baseline at n=100: Recall@5 .84, MRR .6582, NDCG .7041, mean end-to-end 2.49 seconds. In Phase 21, all protected variants ran on a real n=2 EnronQA slice through real providers. In Phase 22, protected n=2/3 measurements show full-path latency around 35 seconds and identify local Ollama generation, about 30 seconds, as the dominant component. DP, CKKS, and PPRG are not the dominant end-to-end cost in these bounded measurements. But we do not compare those timings causally to the historical baseline because workloads/models are not matched. Deletion revokes keys before removing objects/vectors/policies, so a partial failure is fail-closed. Continual learning stages a version as updating and blocks it until encrypted/indexed; it is corpus/index evolution, not LLM training. Testing is layered: 137 backend tests passed with eight intentional external skips, plus real OpenABE 5, MinIO 1, and Ollama embedding/generation 2 checks. The precise claim is a real, auditable prototype with explicit deployment, scale, and privacy limits.

## 31. Recommended live demonstration

1. **Show provider status and start backend/frontend.** Say: “Protected mode refuses to compose without real OpenABE, MinIO, Ollama, TenSEAL, DP configuration, policy repository, and injected secrets.”
2. **Admin login.** Say: “Login proves identity only; it does not grant document access.”
3. **Add a small document.** Say: “This uses continual-learning ingestion: chunk/classify/policy/encrypt/OpenDP/index, not a bypass endpoint.”
4. **Authorized researcher query.** Show response/citations. Say: “Only independently authorized/decrypted chunks entered this context.”
5. **Restricted-user query.** Show denial/no disclosed content. Say: “FAISS may identify a candidate, but retrieval is not authorization.”
6. **Admin monitoring/audit view.** Say: “This shows pseudonymous structured event evidence, not plaintext prompts/responses.”
7. **Update/reingest version.** Say: “The document is unavailable while updating; predecessor material is revoked/removed before activation.”
8. **Delete document.** Say: “Keys are revoked before mutable representation deletion.”
9. **Query after deletion and show verification/audit.** Say: “No context reconstruction occurs from deleted content; this is cryptographic erasure of managed representations, not model-weight unlearning.”

## 32. One-page cheat sheet

- **Problem:** ordinary RAG relevance does not equal authorization; sensitive chunks can leak through storage, retrieval, or generation.
- **Four layers:** CP-ABE/AES-GCM access protection; OpenDP embedding DP; FAISS shortlist + CKKS refinement; PPRG plus release/abstain DP.
- **Access attributes:** dataset, role, department, clearance L0-L4, purpose, lifecycle/version, policy ID.
- **Demo policy:** roles admin/researcher; department research; purpose research; sensitivity LOW/MEDIUM/HIGH -> L1/L2/L3.
- **Encryption:** random 256-bit DEK per chunk; AES-GCM content; CP-ABE DEK; MinIO has no plaintext chunk/DEK/root secrets.
- **DP defaults:** embedding epsilon 1, delta 0, L1 clip 1, sensitivity 1, embedding budget 10; output epsilon 1/budget 10. Query HMAC is not query DP.
- **Retrieval:** transient query embedding -> FAISS candidate IDs -> CKKS rerank -> per-chunk IAM/PIP/PDP/PEP/KMA -> decrypt -> Ollama -> PPRG.
- **CKKS:** degree 8192, coeff moduli 60/40/40/60, scale 2^40; candidate shortlist only.
- **Baseline n=100:** Recall@5 .84; MRR .6582; NDCG@5 .7041; token F1 .6272; mean E2E 2.4923 s; P95 3.6687 s.
- **Protected Phase 22:** full n=2/n=3 mean E2E 35.770551/35.250778 s; Ollama generation dominates; do not make causal comparison to baseline.
- **Tests:** backend 137 passed/8 expected skips; real OpenABE 5, MinIO 1, Ollama embedding+generation 2.
- **Top limitations:** bounded n=2/3 protected runs; heuristic PII; local file KMA/audit/demo; no query semantic DP; output DP is release-decision only; no model-weight/source deletion; no production TLS/IdP/KMS/immutable audit.
- **Contribution:** an integrated, fail-closed protected RAG runtime in which retrieval is never authorization and only authorized, decrypted chunks reach the LLM.

## Accuracy notes and reconciliations

- Current `TEST_STATUS.md` is the latest test-count authority for the local-demo checkpoint: **137 passed, 8 skipped**. Older final-audit/status passages still report the pre-bootstrap count **134 passed, 8 skipped**; that is historical evidence, not the latest count.
- The audited normal Windows frontend production build passed. The later Codex desktop environment’s `spawn EPERM` is a sandbox limitation after source compilation, not an application TypeScript/lint failure.
- The local-demo launcher checkpoint in the current checkout is `97b8169`; if an external history references a rebased hash, use the current repository `git log` as canonical.
- Any value not listed above should be treated as **NOT EXPLICITLY FIXED IN CURRENT IMPLEMENTATION** rather than inferred.
