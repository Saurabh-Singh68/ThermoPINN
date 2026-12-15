[CmdletBinding()]
param(
    [switch]$SkipTests,
    [switch]$SkipMatrix,
    [switch]$SkipEfficiency,
    [switch]$SkipPlots
)
$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
$Python = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $Python)) { throw "Create the project virtual environment first; expected $Python" }
Push-Location $ProjectRoot
try {
    if (-not $SkipTests) {
        & $Python -m pytest -q
        if ($LASTEXITCODE -ne 0) { throw "pytest failed with exit code $LASTEXITCODE" }
        & $Python experiments/solver_refinement.py --output reports/solver_refinement.csv
        if ($LASTEXITCODE -ne 0) { throw "solver refinement failed with exit code $LASTEXITCODE" }
    }
    if (-not $SkipMatrix) {
        & $Python experiments/run_matrix.py --config configs/laptop.yaml --plan configs/experiments.yaml --output results/full_sensor_noise_matrix --resume
        if ($LASTEXITCODE -ne 0) { throw "sensor/noise matrix failed with exit code $LASTEXITCODE" }
    }
    if (-not $SkipEfficiency) {
        & $Python experiments/efficiency_study.py --config configs/laptop.yaml --output results/efficiency_study --seeds 7 21 42 --epochs 100 --device both --resume
        if ($LASTEXITCODE -ne 0) { throw "efficiency study failed with exit code $LASTEXITCODE" }
    }
    $SensorReport = Join-Path $ProjectRoot "reports\sensor_noise_study"
    New-Item -ItemType Directory -Force -Path $SensorReport | Out-Null
    foreach ($File in @("per_run.csv", "aggregate_mean_std_ci95.csv", "failures.csv", "experiment_manifest.json")) {
        $Source = Join-Path $ProjectRoot ("results\full_sensor_noise_matrix\" + $File)
        if (Test-Path $Source) { Copy-Item -LiteralPath $Source -Destination $SensorReport -Force }
    }
    $EfficiencyReport = Join-Path $ProjectRoot "reports\efficiency_study"
    New-Item -ItemType Directory -Force -Path $EfficiencyReport | Out-Null
    foreach ($File in @("per_run.csv", "aggregate.csv", "failures.csv", "manifest.json")) {
        $Source = Join-Path $ProjectRoot ("results\efficiency_study\" + $File)
        if (Test-Path $Source) { Copy-Item -LiteralPath $Source -Destination $EfficiencyReport -Force }
    }

    $EfficiencyFigures = Join-Path $EfficiencyReport "figures"
    New-Item -ItemType Directory -Force -Path $EfficiencyFigures | Out-Null
    Get-ChildItem -LiteralPath (Join-Path $ProjectRoot "results\efficiency_study") -Filter "*.png" -File | Copy-Item -Destination $EfficiencyFigures -Force

    if (-not $SkipPlots) {
        & $Python experiments/plot_results.py --matrix results/full_sensor_noise_matrix --output reports/full_study/figures
        if ($LASTEXITCODE -ne 0) { throw "general figures failed with exit code $LASTEXITCODE" }
        & $Python experiments/plot_sensitivity.py --matrix results/full_sensor_noise_matrix --output reports/sensor_noise_study/figures
        if ($LASTEXITCODE -ne 0) { throw "sensitivity figures failed with exit code $LASTEXITCODE" }
    }
    Write-Host "ThermoPINN research suite completed. Review reports/full_study and reports/sensor_noise_study."
}
finally {
    Pop-Location
}



