"""
Central configuration for the EnronQA baseline RAG.

This module configures only the standalone, non-private experimental control.
HP-RAG provider, privacy, encryption, authorization, deletion, and lifecycle
configuration lives in the separate ``hp_rag`` package.
"""

import os

# ==========================================================
# Paths
# ==========================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
# These default to the historical baseline locations.  Environment overrides
# make a reproducible run portable without redirecting the baseline to HP-RAG
# storage or importing any protected runtime component.
DATA_DIR = os.environ.get("ENRON_BASELINE_DATA_DIR", os.path.join(BASE_DIR, "data"))
INDEX_DIR = os.environ.get("ENRON_BASELINE_INDEX_DIR", os.path.join(BASE_DIR, "index"))
RESULTS_DIR = os.environ.get("ENRON_BASELINE_RESULTS_DIR", os.path.join(BASE_DIR, "results"))

for _d in (DATA_DIR, INDEX_DIR, RESULTS_DIR):
    os.makedirs(_d, exist_ok=True)

# ==========================================================
# Dataset (EnronQA — Ryan et al. 2025, arXiv:2505.00263)
# HF repo: MichaelR207/enron_qa_0922
# ==========================================================
HF_DATASET_NAME = "MichaelR207/enron_qa_0922"
DATASET_VERSION = os.environ.get("ENRON_BASELINE_DATASET_VERSION", "enron_qa_0922")
SPLITS = ["train", "dev", "test"]

# Confirmed schema (differs from the paper's prose description):
#   email (str)          -> full email text
#   path (str)            -> unique per-email identifier (there's no 'doc_id' column)
#   user (str)             -> inbox owner, becomes the ABE attribute later
#   questions (list[str])  -> 0..N questions attached to THIS split for this email
#   gold_answers (list[str]) -> matching answers
# Field-name handling now lives directly in data_loader.load_normalized().

# ==========================================================
# Corpus size for iteration speed. Set to None to embed the full corpus
# (73,772 docs). On GPU (e.g. RTX 5060) this should take minutes, not hours
# -- so None is reasonable even while iterating. Only drop this to a few
# thousand if you're on CPU-only and want faster turnaround while debugging.
# ==========================================================
# ENRON_BASELINE_MAX_DOCS overrides it for a larger run: a number, or "all"/"0"
# for the full corpus. Build the larger index in a NEW ENRON_BASELINE_INDEX_DIR.
def _max_docs(raw: str | None, default: int | None) -> int | None:
    if raw is None or not raw.strip():
        return default
    value = raw.strip().lower()
    if value in {"all", "none", "0"}:
        return None
    count = int(value)
    if count < 0:
        raise ValueError("ENRON_BASELINE_MAX_DOCS must be positive, 0 or 'all'.")
    return count


MAX_DOCS = _max_docs(os.environ.get("ENRON_BASELINE_MAX_DOCS"), 500)  # default 500: subsampled for a faster embedding pass (full corpus: 73,772 docs)

# ==========================================================
# Embedding model
# IMPORTANT: build-time and query-time model MUST match, and both must
# use the same normalization. This was the bug in the DocILE script.
# ==========================================================
EMBEDDING_PROVIDER = os.environ.get("ENRON_BASELINE_EMBEDDING_PROVIDER", "local_huggingface")
EMBEDDING_MODEL = os.environ.get("ENRON_BASELINE_EMBEDDING_MODEL", "BAAI/bge-base-en-v1.5")
OLLAMA_BASE_URL = os.environ.get("ENRON_BASELINE_OLLAMA_BASE_URL", "http://127.0.0.1:11434")
EMBEDDING_TIMEOUT_SECONDS = float(os.environ.get("ENRON_BASELINE_EMBEDDING_TIMEOUT", "120"))
EMBED_NORMALIZE = True
# BGE models expect an instruction prefix on the QUERY side only (asymmetric
# retrieval). Do NOT prefix the documents.
EMBED_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

# ==========================================================
# Generation model for the non-private baseline, served locally through Ollama.
# ==========================================================
LLM_MODEL = "qwen2.5:7b-instruct"  # beat llama3.1:8b on accuracy at similar
                                     # size; NOTE: still exceeds the 5s
                                     # latency budget on this hardware
                                     # (mean ~6.4s) -- see README latency
                                     # tradeoff note before treating this as
                                     # final for a "real-time" claim.
LLM_TEMPERATURE = 0.0

# LLM-as-judge model for automatic scoring. This runs OFFLINE, once, during
# evaluation only -- never part of the live pipeline, so size/latency here
# doesn't matter the way it does for LLM_MODEL.
#
# gemma2:9b + the contradiction-framed JSON prompt (see generator.py) is
# what's actually been VALIDATED: accuracy 0.72, 77% agreement with the
# deterministic token-F1 metric on a real 100-query run. llama3.1 was only
# tested against an earlier, too-strict prompt version (0.38) and has not
# been re-run against the current prompt -- don't assume it would perform
# the same as gemma2:9b without checking.
JUDGE_MODEL = "gemma2:9b"

# ==========================================================
# Retrieval backend
# ==========================================================
# "dense"  -> FAISS/BGE only (weak on this benchmark, see README)
# "bm25"   -> lexical only (BEST recall: 0.87 -- but WORSE end-to-end
#             accuracy than balanced hybrid, 0.59 vs 0.67. BM25's extra
#             candidates beyond the one correct match are noisier -- same
#             named entities in unrelated emails -- which measurably
#             confuses the small generator LLM even when the right doc
#             was found. Recall isn't the real target metric; don't
#             optimize it in isolation. See CHANGES.md for the documented
#             conditional-accuracy analysis.)
# "hybrid" -> RRF fusion (BEST validated end-to-end: recall 0.84, F1
#             accuracy 0.67, LLM-judge crosscheck 0.72 -- USE THIS)
RETRIEVER_BACKEND = "hybrid"
BM25_INDEX_PATH = os.path.join(INDEX_DIR, "enron_bm25.pkl")
RRF_K = 60                  # standard RRF damping constant
FETCH_K_PER_BACKEND = 20    # reverted from 40: empirically HURT recall
                             # (0.83 -> 0.80) -- wider candidate pools can
                             # dilute RRF fusion and displace the correct
                             # doc from top-k, more candidates isn't free.
                             # Sweep with --fetch_k_per_backend if you want
                             # to explore 25/30 as a middle ground.

# Fusion weights: tried weighting BM25 higher (1.5) since the paper found
# BM25 outperforms dense on this dataset -- but empirically this HURT
# end-to-end accuracy (0.67 -> 0.58) despite barely changing recall, same
# mechanism as above: tilting toward BM25 pulls in noisier candidates that
# confuse the generator even when recall looks fine. Equal weighting
# (standard RRF) is the validated best config -- don't re-introduce BM25
# weighting without re-checking END-TO-END accuracy, not just recall.
BM25_WEIGHT = 1.0
DENSE_WEIGHT = 1.0

# ==========================================================
# Retrieval
# ==========================================================
TOP_K = 5
RETRIEVAL_MODE = "multi_user"   # "single_user" or "multi_user" (paper §5)

# ==========================================================
# Index artifacts
# ==========================================================
FAISS_INDEX_PATH = os.path.join(INDEX_DIR, "enron_faiss.bin")
METADATA_PATH = os.path.join(INDEX_DIR, "enron_metadata.json")
EMBEDDINGS_PATH = os.path.join(INDEX_DIR, "enron_embeddings.npy")
INDEX_MANIFEST_PATH = os.path.join(INDEX_DIR, "enron_index_manifest.json")

# doc_id -> canonical content_id, from dedup.py. The Enron corpus has the
# same email under multiple paths (sender's Sent Items, recipient's Inbox,
# repeated forwards) -- strict doc_id equality punishes retrieval for
# finding a duplicate copy of the right content. See dedup.py.
CONTENT_CLUSTERS_PATH = os.path.join(INDEX_DIR, "content_clusters.json")

# ==========================================================
# Reranking (optional cross-encoder stage, inserted between RRF fusion and
# the final top_k truncation in retriever.py)
# ==========================================================
# The tuning notes above (FETCH_K_PER_BACKEND, BM25_WEIGHT) already found
# the same failure mode twice: MORE candidates hurt end-to-end accuracy
# even when recall holds or improves, because extra candidates share named
# entities with the gold email without being it, and confuse the
# generator. A cross-encoder scores (query, doc) jointly -- unlike the
# bi-encoder/BM25 scores used for the initial ranking, which score each
# independently -- and is specifically better at telling "same entities,
# wrong email" apart from "actually relevant."
#
# Off by default so the existing "baseline" run tag stays reproducible.
# Turn on with --use_reranker (or flip this) and tag the run e.g.
# "hybrid_rerank" so compare_runs.py can show the before/after.
USE_RERANKER = False
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"  # already covered by
                                                          # the sentence-transformers
                                                          # dependency you have
RERANK_CANDIDATE_POOL = 15   # candidates fetched pre-rerank; narrowed to
                               # TOP_K after cross-encoder scoring

# ==========================================================
# Generation latency controls
# ==========================================================
# locked_final.json: 100/100 queries over the 5s budget. Generation alone
# averaged 5.85s of the 6.49s total; retrieval was ~0.6s. The bottleneck is
# generation, not retrieval -- these two knobs bound the two things that
# inflate it (unbounded output length, unbounded prompt/context length).
# These are starting values, not validated ones -- sweep them once you can
# rerun evaluate.py and record what you land on in EXPERIMENTS.md.
GEN_NUM_PREDICT = 128     # caps output tokens. The prompt already asks for
                            # "a single, concise sentence" but nothing
                            # currently stops the model from running past
                            # that, which is exactly what drives p95 latency
                            # (7.98s) further above the mean (6.49s) than
                            # you'd expect from a genuinely short-answer task
GEN_NUM_CTX = 8192        # raised from 4096: 5 x 5000-char emails is ~6-7k tokens. explicit context window. Left unset, Ollama's
                            # default may silently truncate a long context
                            # (5 full emails, currently uncapped) instead of
                            # erroring -- worth pinning explicitly either way
GEN_MAX_CHARS_PER_DOC = 5000  # raised from 3000: in the n=30 stagewise run two gold answers sat at chars 3396 and 4483 of their email and were cut off. Truncates each retrieved email's text before
                                # it goes into the generation prompt.
                                # preprocess.py deliberately keeps full email
                                # content (headers carry answers), and
                                # reranking (above) still scores the FULL
                                # text -- only the generation-time context is
                                # capped, since long quoted-reply chains add
                                # prompt tokens with no benefit for short
                                # factual QA

# ==========================================================
# Scoring
# ==========================================================
# calibrate_f1_threshold.py swept the F1 correctness threshold against your
# own accuracy_llm_judge_crosscheck data (locked_final.json): 0.5 turned out
# to already be close to optimal (0.77 vs 0.78 agreement at the best
# threshold found -- within noise on n=100). The bigger, STRUCTURAL issue
# that analysis surfaced: F1's precision term punishes a model for wrapping
# a short, correct gold answer ("Bart Clark.", "December 17.") in a fuller
# sentence, even when every gold token is present. scoring.is_correct's
# short-gold-recall branch below exists specifically for that failure mode
# -- see calibrate_f1_threshold.py's disagreement printout for the real
# examples that motivated this.
F1_THRESHOLD = 0.5
SHORT_GOLD_MAX_TOKENS = 6
SHORT_GOLD_RECALL_THRESHOLD = 0.9

# ==========================================================
# Benchmark bookkeeping
# ==========================================================
# Every eval run is tagged with a run name and written to results/<run_name>.json.
# Baseline runs are always named independently from protected HP-RAG
# experiments. Compare result artifacts; never enable HP-RAG layers here.
DEFAULT_RUN_NAME = "baseline"
LATENCY_BUDGET_SECONDS = 5.0  # the target you already stated in your slides
BASELINE_MODE = "baseline_non_private"
