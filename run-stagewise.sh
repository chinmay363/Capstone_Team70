#!/usr/bin/env bash
# E0-E5 stagewise evaluation (Linux), repeated, then mean +- sd and significance.
# Bash port of run-stagewise.ps1. Defaults reproduce Run A (500 emails, n=150, 3 runs).
#   Smoke:     N=10 REPEATS=1 CORPUS_MAX_DOCS=100 OUT=results/stagewise/smoke ./run-stagewise.sh
#   20k run:   INDEX_DIR=index/stagewise_enron_e0_20k N=300 REPEATS=1 OUT=results/stagewise/big-20k-n300 ./run-stagewise.sh
# Needs ~/hp-rag-env.sh (HP_RAG_* settings incl. the MinIO key; kept outside the repo), .venv,
# Docker (OpenABE image), MinIO and Ollama. Run inside tmux; wrap in `sg docker -c "..."` if needed.
set -euo pipefail
cd "$(dirname "$0")"
source "${HP_RAG_ENV_FILE:-$HOME/hp-rag-env.sh}"
source .venv/bin/activate

N=${N:-150}; SEED=${SEED:-7}; REPEATS=${REPEATS:-3}
OUT=${OUT:-results/stagewise/matched-n150}
INDEX_DIR=${INDEX_DIR:-index/stagewise_enron_e0}
CORPUS=${CORPUS:-e0}                 # gold | e0
CORPUS_MAX_DOCS=${CORPUS_MAX_DOCS:-0}
MULTI_USER=${MULTI_USER:-1}; LOG_ANSWERS=${LOG_ANSWERS:-1}
HE_FULL_SCAN=${HE_FULL_SCAN:-0}; OUTPUT_EPSILON=${OUTPUT_EPSILON:-3}; NEIGHBOR_TOP=${NEIGHBOR_TOP:-2}
LIFECYCLE_DOCS=${LIFECYCLE_DOCS:-5}; ATTACKS=${ATTACKS:-1}; BOOTSTRAP=${BOOTSTRAP:-5000}
GEN_MODEL=${GEN_MODEL:-qwen2.5:14b-instruct}
EMB_MODEL=${EMB_MODEL:-hf.co/CompendiumLabs/bge-base-en-v1.5-gguf:latest}

export HP_RAG_HE_FULL_SCAN_MAX_CHUNKS=$HE_FULL_SCAN
export HP_RAG_OUTPUT_DP_EPSILON=$OUTPUT_EPSILON
export HP_RAG_EVAL_NEIGHBOR_TOP=$NEIGHBOR_TOP
export HP_RAG_EVAL_CORPUS=$CORPUS
if [ "$CORPUS_MAX_DOCS" -gt 0 ]; then export HP_RAG_EVAL_CORPUS_MAX_DOCS=$CORPUS_MAX_DOCS; else unset HP_RAG_EVAL_CORPUS_MAX_DOCS; fi
export HP_RAG_EVAL_MULTI_USER=$MULTI_USER HP_RAG_EVAL_LOG_ANSWERS=$LOG_ANSWERS
export HP_RAG_EVAL_LIFECYCLE_DOCS=$LIFECYCLE_DOCS HP_RAG_EVAL_ATTACKS=$ATTACKS
export HP_RAG_OLLAMA_BASE_URL=${HP_RAG_OLLAMA_BASE_URL:-http://127.0.0.1:11434}

folders=()
for r in $(seq 1 "$REPEATS"); do
  root="$OUT-r$r"; folders+=("$root")
  echo "Run $r of $REPEATS (n=$N, seed=$SEED, corpus $CORPUS, index $INDEX_DIR, model $GEN_MODEL) -> $root"
  python -m evaluation.stagewise.runner --dataset enron --all-stages --run-protected --n "$N" --seed "$SEED" \
    --embedding-provider ollama --embedding-model "$EMB_MODEL" --ollama-base-url "$HP_RAG_OLLAMA_BASE_URL" \
    --generation-model "$GEN_MODEL" --output-root "$root" --index-dir "$INDEX_DIR"
done
python scripts/diagnostics/summarize_stagewise_repeats.py "${folders[@]}"
python scripts/diagnostics/stagewise_significance.py "${folders[@]}" --resamples "$BOOTSTRAP"
