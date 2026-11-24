#!/usr/bin/env bash
# Review step 3: where does E3's Recall@5 come from at 20k? Retrieval only, no generation.
#   A) BM25 only:            owner filter + BM25 top-5 (no DP track, no encrypted re-rank)
#   B) BM25 + exact re-rank: owner filter + BM25 top-20 + CKKS re-rank + RRF (no DP track)
# Compared, on the same 300 questions, with the original E3 (DP + BM25 + CKKS) and E0.
# Run from the repo root on the eval machine, inside tmux, after:  git apply review-fixes/bm25.patch
#   SRC=results/stagewise/big-20k-n300-r1 INDEX_DIR=index/stagewise_enron_e0_20k bash run-bm25.sh
# Takes about as long as your original E3 stage, twice (once per variant).
set -euo pipefail
source "${HP_RAG_ENV_FILE:-$HOME/hp-rag-env.sh}"
source .venv/bin/activate
SRC=${SRC:?set SRC to the original 20k stagewise run folder}
INDEX_DIR=${INDEX_DIR:?set INDEX_DIR to the E0 index of that run}
N=${N:-300}; SEED=${SEED:-7}
# Same settings as run-stagewise.sh for the 20k run.
export HP_RAG_HE_FULL_SCAN_MAX_CHUNKS=0 HP_RAG_OUTPUT_DP_EPSILON=3 HP_RAG_EVAL_NEIGHBOR_TOP=2
export HP_RAG_EVAL_CORPUS=e0 HP_RAG_EVAL_MULTI_USER=1 HP_RAG_EVAL_LOG_ANSWERS=0
export HP_RAG_EVAL_LIFECYCLE_DOCS=5 HP_RAG_EVAL_ATTACKS=1
export HP_RAG_OLLAMA_BASE_URL=${HP_RAG_OLLAMA_BASE_URL:-http://127.0.0.1:11434}
unset HP_RAG_EVAL_CORPUS_MAX_DOCS
export HP_RAG_RETRIEVAL_DENSE_ENABLED=0

for variant in bm25only bm25rerank; do
  DST="${SRC}-${variant}"
  mkdir -p "$DST/enron"
  cp "$SRC/enron/E0.json" "$DST/enron/"            # same E0 (and manifest) for the paired test
  if [ "$variant" = bm25only ]; then export HP_RAG_RETRIEVAL_RERANK=0; else export HP_RAG_RETRIEVAL_RERANK=1; fi
  echo "== $variant -> $DST"
  python -m evaluation.stagewise.runner --dataset enron --stage E3 --run-protected --n "$N" --seed "$SEED" \
    --embedding-provider ollama --embedding-model hf.co/CompendiumLabs/bge-base-en-v1.5-gguf:latest \
    --ollama-base-url "$HP_RAG_OLLAMA_BASE_URL" --generation-model qwen2.5:14b-instruct \
    --output-root "$DST" --index-dir "$INDEX_DIR"
done

# Paired Recall@5: each variant vs original E3 and vs E0 (scores only). Paste this output back.
python - "$SRC" "${SRC}-bm25only" "${SRC}-bm25rerank" <<'PY'
import importlib.util, statistics, sys, random
from pathlib import Path
spec = importlib.util.spec_from_file_location("sig", "scripts/diagnostics/stagewise_significance.py")
sig = importlib.util.module_from_spec(spec); spec.loader.exec_module(sig)
rng = random.Random(0)
runs = {name: sig.load_run(Path(p)) for name, p in zip(("original", "bm25only", "bm25rerank"), sys.argv[1:])}
rec = lambda recs: [float(r["retrieval_recall_at_k"]) for r in recs]
base = {"E0": rec(runs["original"]["E0"]), "E3 (DP+BM25+CKKS)": rec(runs["original"]["E3"])}
for v in ("bm25only", "bm25rerank"):
    x = rec(runs[v]["E3"])
    print(f"{v}: Recall@5 {statistics.fmean(x):.3f}  (n={len(x)})")
    for bname, b in base.items():
        if len(b) != len(x):
            print(f"  vs {bname}: lengths differ"); continue
        bb = sum(1 for p, q in zip(b, x) if p == 1 and q == 0); cc = sum(1 for p, q in zip(b, x) if p == 0 and q == 1)
        d = [q - p for p, q in zip(b, x)]
        m = sorted(statistics.fmean(rng.choices(d, k=len(d))) for _ in range(5000))
        print(f"  vs {bname} ({statistics.fmean(b):.3f}): diff {statistics.fmean(d):+.3f} CI [{m[124]:+.3f}, {m[4874]:+.3f}] McNemar p={sig.mcnemar_exact(bb, cc):.3f}")
PY
