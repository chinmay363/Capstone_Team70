# Build a larger E0 baseline index (dense + BM25 + duplicate clusters) for a bigger run.
# The stagewise manifest draws questions only from emails in this index, and -Corpus e0
# makes E1-E5 ingest the same emails, so build it once and pass it as -IndexDir.
# Usage:  .\build-e0-index.ps1                                  (5,000 emails -> index/stagewise_enron_e0_5k)
#         .\build-e0-index.ps1 -MaxDocs 0 -IndexDir index/stagewise_enron_e0_all   (full 73,772-email corpus)
# Then:   .\run-stagewise.ps1 -N 200 -IndexDir index/stagewise_enron_e0_5k -Corpus e0 -MultiUser
# Note: -Corpus e0 encrypts every email with CP-ABE (one OpenABE container call per chunk) in each
# protected stage, so ingestion time grows linearly with MaxDocs; use -CorpusMaxDocs to cap it.
param(
    [int]$MaxDocs = 5000,
    [string]$IndexDir = "index/stagewise_enron_e0_5k",
    [string]$EmbeddingModel = "hf.co/CompendiumLabs/bge-base-en-v1.5-gguf:latest",
    [string]$OllamaBaseUrl = "http://127.0.0.1:11434"
)
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
if (Test-Path (Join-Path $IndexDir "enron_faiss.bin")) { throw "$IndexDir already holds an index; choose a new -IndexDir (existing indexes are never overwritten)." }
$env:ENRON_BASELINE_MAX_DOCS = $(if ($MaxDocs -gt 0) { "$MaxDocs" } else { "all" })
$env:ENRON_BASELINE_INDEX_DIR = $IndexDir
python -m baselines.enron.embed_index --embedding-provider ollama --embedding-model $EmbeddingModel --ollama-base-url $OllamaBaseUrl
python -m baselines.enron.bm25_index
python -m baselines.enron.dedup
Remove-Item Env:ENRON_BASELINE_MAX_DOCS, Env:ENRON_BASELINE_INDEX_DIR
Write-Host "Built $IndexDir. Pass it as -IndexDir to run-stagewise.ps1." -ForegroundColor Green
