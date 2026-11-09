# Output-DP epsilon sweep: re-runs only E4 at each output epsilon, then writes a
# privacy-vs-utility table. Epsilon 1 comes from the main run (-Baseline), so it is not re-run.
# Loads the HP_RAG_* settings from start-backend.ps1 without starting the backend. Stop the backend first.
# Usage:  .\run-eps-sweep.ps1                       (eps 2,3,5 x 3 runs, ~12 min per E4 run)
#         .\run-eps-sweep.ps1 -Epsilons "2,3" -Repeats 2
#         .\run-eps-sweep.ps1 -Epsilons "3" -Repeats 2 -NeighborTop 2 -Out results/stagewise/neighbors-n30 -Baseline none
param(
    [string]$Epsilons = "2,3,5",
    [int]$Repeats = 3,
    [int]$N = 30,
    [int]$Seed = 42,
    [string]$Out = "results/stagewise/eps-sweep-n30",
    [string]$Baseline = "results/stagewise/final-n30-v6",
    [double]$BaselineEpsilon = 1,
    [string]$Title = "Output-DP epsilon sweep",
    [string]$IndexDir = "index/stagewise_enron_e0",
    [int]$HeFullScan = 500,
    [int]$NeighborTop = 0,
    [string]$GenerationModel = "qwen2.5:7b-instruct",
    [string]$EmbeddingModel = "hf.co/CompendiumLabs/bge-base-en-v1.5-gguf:latest"
)
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
Get-Content .\start-backend.ps1 | Where-Object { $_ -match '^\s*\$env:HP_RAG_[A-Z0-9_]+\s*=' } | ForEach-Object { Invoke-Expression $_ }
$env:HP_RAG_HE_FULL_SCAN_MAX_CHUNKS = "$HeFullScan"
# Context widening: give the model the chunk before/after each of the top N retrieved chunks (0 = off).
$env:HP_RAG_EVAL_NEIGHBOR_TOP = "$NeighborTop"
if (-not $env:HP_RAG_OLLAMA_BASE_URL) { $env:HP_RAG_OLLAMA_BASE_URL = "http://127.0.0.1:11434" }
foreach ($e in ($Epsilons -split ",")) {
    $e = $e.Trim()
    # Per-answer output-DP epsilon for the stagewise workload (release probability 1/(1+e^-eps)).
    $env:HP_RAG_OUTPUT_DP_EPSILON = $e
    for ($r = 1; $r -le $Repeats; $r++) {
        $root = "$Out-eps$e-r$r"
        Write-Host "Output eps $e, run $r of $Repeats : E4 (n=$N) -> $root" -ForegroundColor Green
        python -m evaluation.stagewise.runner --dataset enron --stage E4 --run-protected --n $N --seed $Seed `
            --embedding-provider ollama --embedding-model $EmbeddingModel --ollama-base-url $env:HP_RAG_OLLAMA_BASE_URL `
            --generation-model $GenerationModel --output-root $root --index-dir $IndexDir
    }
}
Remove-Item Env:HP_RAG_OUTPUT_DP_EPSILON
# -BaselineEpsilon: the output epsilon the -Baseline runs used (v7 used 3). -Title: e.g. "Neighbour context (top 2)".
python scripts\diagnostics\summarize_eps_sweep.py --baseline $Baseline --baseline-epsilon $BaselineEpsilon --title $Title --sweep $Out
