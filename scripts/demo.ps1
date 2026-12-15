[CmdletBinding()]
param(
    [string]$Config = "configs/laptop.yaml",
    [string]$Data = "data/generated/demo.npz",
    [string]$Run = "results/demo"
)
$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
$Python = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $Python)) { throw "Create the project virtual environment first; expected $Python" }
Push-Location $ProjectRoot
try {
    & $Python -m thermopinn.cli generate --config $Config --output $Data
    if ($LASTEXITCODE -ne 0) { throw "Data generation failed with exit code $LASTEXITCODE" }
    & $Python -m thermopinn.cli train --config $Config --data $Data --output $Run
    if ($LASTEXITCODE -ne 0) { throw "Training failed with exit code $LASTEXITCODE" }
    & $Python -m thermopinn.cli evaluate --data $Data --checkpoint (Join-Path $Run "model.pt") --output (Join-Path $Run "metrics.json")
    if ($LASTEXITCODE -ne 0) { throw "Evaluation failed with exit code $LASTEXITCODE" }
    Write-Host ""
    Write-Host "Five-minute demo artifacts are in $Run."
    Write-Host "Dashboard: .\.venv\Scripts\streamlit.exe run dashboard/app.py"
    Write-Host 'API: set THERMOPINN_CHECKPOINT to the checkpoint, then run .\.venv\Scripts\uvicorn.exe api.main:app --reload'
    Write-Host "All fields are synthetic; this is not a validated battery tool."
}
finally {
    Pop-Location
}

