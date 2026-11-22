param(
    [switch]$Rebuild
)

# HP-RAG local demo -- backend startup
# Run from a PowerShell terminal at the repo root (C:\Capstone_Latest)

Write-Host "Checking Docker Desktop / MinIO container..." -ForegroundColor Cyan
$containerExists = docker ps -a --filter "name=^hp-rag-local-demo$" --format "{{.Names}}" 2>$null
if (-not $containerExists) {
    Write-Host "Container 'hp-rag-local-demo' does not exist yet. Creating it..." -ForegroundColor Yellow
    docker run -d --name hp-rag-local-demo -p 9000:9000 -p 9001:9001 `
        -e MINIO_ROOT_USER=hp-rag-dev `
        -e MINIO_ROOT_PASSWORD='K7v!mQ9#xL2@pR8$zT4w' `
        minio/minio server /data --console-address ":9001"
    if ($LASTEXITCODE -ne 0) {
        Write-Host "Failed to create the MinIO container. Is Docker Desktop running? Start it and re-run this script." -ForegroundColor Red
        exit 1
    }
    Write-Host "Waiting a few seconds for MinIO to come up..." -ForegroundColor Cyan
    Start-Sleep -Seconds 5
} else {
    docker start hp-rag-local-demo | Out-Null
    if ($LASTEXITCODE -ne 0) {
        Write-Host "Could not start the existing 'hp-rag-local-demo' container. Is Docker Desktop running?" -ForegroundColor Red
        exit 1
    }
}

Write-Host "Activating virtual environment..." -ForegroundColor Cyan
. .\.venv\Scripts\Activate.ps1

Write-Host "Setting environment variables..." -ForegroundColor Cyan
$env:HP_RAG_LOCAL_DEMO='true'
$env:HP_RAG_ENVIRONMENT='development'
$env:HP_RAG_PROTECTED_MODE='true'
$env:HP_RAG_STORAGE_PROVIDER='minio'
$env:HP_RAG_HE_PROVIDER='tenseal'
$env:HP_RAG_KMA_PROVIDER='local-file'
$env:HP_RAG_DATASET='enron'
$env:HP_RAG_DATA_ROOT='var\empty_data'
$env:HP_RAG_DP_EMBEDDING_BUDGET_EPSILON='2000'
$env:HP_RAG_DP_OUTPUT_EPSILON='3'
$env:HP_RAG_DP_OUTPUT_BUDGET_EPSILON='3000'
$env:HP_RAG_STORAGE_ROOT='var'
$env:HP_RAG_APPLICATION_PORT='8000'
$env:HP_RAG_MINIO_ENDPOINT='127.0.0.1:9000'
$env:HP_RAG_MINIO_BUCKET='hp-rag-local-demo-bge'
$env:HP_RAG_MINIO_PREFIX='hp-rag/chunks'
$env:HP_RAG_MINIO_SECURE='false'
$env:HP_RAG_MINIO_ACCESS_KEY='hp-rag-dev'
$env:HP_RAG_MINIO_SECRET_KEY='K7v!mQ9#xL2@pR8$zT4w'
$env:HP_RAG_OPENABE_IMAGE='hp-rag-openabe'
$env:HP_RAG_OPENABE_AUTHORITY_DIRECTORY='C:\hp-rag-authority'
$env:HP_RAG_OLLAMA_BASE_URL='http://localhost:11434'
$env:HP_RAG_EMBEDDING_MODEL='hf.co/CompendiumLabs/bge-base-en-v1.5-gguf:latest'
$env:HP_RAG_OLLAMA_MODEL='qwen2.5:7b-instruct'
$env:HP_RAG_EMBEDDING_DIMENSION='768'

$existing = Get-NetTCPConnection -LocalPort 8000 -State Listen -ErrorAction SilentlyContinue
if ($existing) {
    Write-Host "Port 8000 is already in use by process $($existing.OwningProcess). Stop it first (Stop-Process -Id <pid> -Force) before starting a fresh backend." -ForegroundColor Red
    exit 1
}

Write-Host "Starting HP-RAG backend on http://127.0.0.1:8000 ..." -ForegroundColor Green
python -m hp_rag.api serve $(if ($Rebuild) { "--rebuild" })
