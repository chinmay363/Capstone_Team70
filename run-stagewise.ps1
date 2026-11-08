# Run the full E0-E5 stagewise evaluation, repeated, then summarise mean +- sd.
# Loads the HP_RAG_* settings (MinIO, OpenABE, Ollama) from start-backend.ps1
# without starting the backend. Stop the backend first.
# Usage:  .\run-stagewise.ps1                          (3 runs, n=30, seed 42)
#         .\run-stagewise.ps1 -Repeats 1 -Out results/stagewise/quick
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
    [string]$IndexDir = "index/stagewise_enron_e0"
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
if (-not $env:HP_RAG_OLLAMA_BASE_URL) { $env:HP_RAG_OLLAMA_BASE_URL = "http://127.0.0.1:11434" }
$folders = @()
for ($r = 1; $r -le $Repeats; $r++) {
    $root = "$Out-r$r"
    $folders += $root
    Write-Host "Run $r of $Repeats : E0-E5 (n=$N, seed=$Seed, HE full scan <= $HeFullScan chunks, output eps $OutputEpsilon, neighbours top $NeighborTop) -> $root" -ForegroundColor Green
    python -m evaluation.stagewise.runner --dataset enron --all-stages --run-protected --n $N --seed $Seed `
        --embedding-provider ollama --embedding-model $EmbeddingModel --ollama-base-url $env:HP_RAG_OLLAMA_BASE_URL `
        --generation-model $GenerationModel --output-root $root --index-dir $IndexDir
}
python scripts\diagnostics\summarize_stagewise_repeats.py @folders
