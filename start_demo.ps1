# Starts the CL-IDS demo: FastAPI backend + built React UI on one port.
# Run from the project folder:   powershell -ExecutionPolicy Bypass -File .\start_demo.ps1
# Stop with Ctrl+C.
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

if (-not (Test-Path ".\frontend\dist\index.html")) {
    Write-Host "Building the UI (first run only)..."
    Push-Location frontend; npm run build; Pop-Location
}

Write-Host ""
Write-Host "UI:       http://127.0.0.1:8000/ui"
Write-Host "API docs: http://127.0.0.1:8000/docs"
Write-Host "Press Ctrl+C to stop."
Write-Host ""
Start-Job { Start-Sleep 6; Start-Process "http://127.0.0.1:8000/ui" } | Out-Null
& .\.venv\Scripts\python.exe -m uvicorn src.edge.api:app --host 127.0.0.1 --port 8000
