# HP-RAG local demo -- frontend startup
# Run from a SEPARATE PowerShell terminal, from the repo root (C:\Capstone_Latest)
# Keep start-backend.ps1 running in its own terminal at the same time.

Set-Location frontend
$env:HP_RAG_BACKEND_URL='http://127.0.0.1:8000'
Write-Host "Starting frontend on http://localhost:3000 ..." -ForegroundColor Green
npm run dev
