# Run the full E0-E5 stagewise evaluation, repeated, then summarise mean +- sd.
# Loads the HP_RAG_* settings (MinIO, OpenABE, Ollama) from start-backend.ps1
# without starting the backend. Stop the backend first.
# Usage:  .\run-stagewise.ps1                          (3 runs, n=30, seed 42: reproduces v7 settings)
#         .\run-stagewise.ps1 -Repeats 1 -Out results/stagewise/quick
# Larger, matched, multi-user run (build the bigger E0 index first with .\build-e0-index.ps1):
#         .\run-stagewise.ps1 -N 200 -Seed 7 -IndexDir index/stagewise_enron_e0_5k -Corpus e0 -MultiUser -HeFullScan 0 -LogAnswers -Out results/stagewise/big-n200
# -Corpus e0      E1-E5 also ingest every email of E0's index (same corpus as E0), not only the gold emails
# -CorpusMaxDocs  cap on those extra emails (0 = all)
# -MultiUser      each email gets its mailbox label; each question is asked as that mailbox's owner (leakage metrics)
# -HeFullScan 0   turns the encrypted full scan off so the DP/BM25 shortlist is what CKKS re-ranks
# -LogAnswers     writes <stage>_answers.jsonl next to each stage (plaintext: keep private, never commit)
# -LifecycleDocs  E5 deletes this many gold emails and updates as many more, then checks they are gone (default 5, 0 = off)
# -NoAttacks      skip the fixed prompt-injection / extraction set in E4/E5 (experiments/hp_rag/attack_prompts.json)
param(
    [int]$N = 30,
    [int]$Seed = 42,
    [int]$Repeats = 3,
    [string]$Out = "results/stagewise/final-n30-v7",
    [int]$HeFullScan = 500,
    [double]$OutputEpsilon = 3,
    [int]$NeighborTop = 2,
    [string]$GenerationModel = "qwen2.5:7b-instruct",
    [string]$EmbeddingModel = "hf.co/CompendiumLabs/bge-base-en-v1.5-gguf:latest",
    [string]$IndexDir = "index/stagewise_enron_e0",
    [ValidateSet("gold", "e0")][string]$Corpus = "gold",
    [int]$CorpusMaxDocs = 0,
    [switch]$MultiUser,
    [switch]$LogAnswers,
    [int]$LifecycleDocs = 5,
    [switch]$NoAttacks,
    [int]$Bootstrap = 5000
)
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
Get-Content .\start-backend.ps1 | Where-Object { $_ -match '^\s*\$env:HP_RAG_[A-Z0-9_]+\s*=' } | ForEach-Object { Invoke-Expression $_ }
# Encrypted full scan: CKKS-score every eligible chunk when the corpus has at most this many (0 = off).
$env:HP_RAG_HE_FULL_SCAN_MAX_CHUNKS = "$HeFullScan"
# Per-answer output-DP epsilon for E4/E5 (release probability 1/(1+e^-eps); 3 = the sweep knee).
$env:HP_RAG_OUTPUT_DP_EPSILON = "$OutputEpsilon"
# Context widening: chunk before/after each of the top N retrieved chunks (0 = off).
$env:HP_RAG_EVAL_NEIGHBOR_TOP = "$NeighborTop"
# Corpus and access-control options for E1-E5 (see the usage notes above).
$env:HP_RAG_EVAL_CORPUS = $Corpus
if ($CorpusMaxDocs -gt 0) { $env:HP_RAG_EVAL_CORPUS_MAX_DOCS = "$CorpusMaxDocs" } else { Remove-Item Env:HP_RAG_EVAL_CORPUS_MAX_DOCS -ErrorAction SilentlyContinue }
$env:HP_RAG_EVAL_MULTI_USER = $(if ($MultiUser) { "1" } else { "0" })
$env:HP_RAG_EVAL_LOG_ANSWERS = $(if ($LogAnswers) { "1" } else { "0" })
# Claim checks: E5 deletion/update lifecycle and the E4/E5 attack set.
$env:HP_RAG_EVAL_LIFECYCLE_DOCS = "$LifecycleDocs"
$env:HP_RAG_EVAL_ATTACKS = $(if ($NoAttacks) { "0" } else { "1" })
if (-not $env:HP_RAG_OLLAMA_BASE_URL) { $env:HP_RAG_OLLAMA_BASE_URL = "http://127.0.0.1:11434" }
$folders = @()
for ($r = 1; $r -le $Repeats; $r++) {
    $root = "$Out-r$r"
    $folders += $root
    Write-Host "Run $r of $Repeats : E0-E5 (n=$N, seed=$Seed, corpus $Corpus, multi-user $MultiUser, HE full scan <= $HeFullScan chunks, output eps $OutputEpsilon, neighbours top $NeighborTop) -> $root" -ForegroundColor Green
    python -m evaluation.stagewise.runner --dataset enron --all-stages --run-protected --n $N --seed $Seed `
        --embedding-provider ollama --embedding-model $EmbeddingModel --ollama-base-url $env:HP_RAG_OLLAMA_BASE_URL `
        --generation-model $GenerationModel --output-root $root --index-dir $IndexDir
}
python scripts\diagnostics\summarize_stagewise_repeats.py @folders
# 95% CIs, paired McNemar / bootstrap (E0 vs E4/E5) and recall vs chance.
python scripts\diagnostics\stagewise_significance.py @folders --resamples $Bootstrap
