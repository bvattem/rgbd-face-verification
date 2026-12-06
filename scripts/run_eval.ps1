# PowerShell script to evaluate FaceID RGBD model

param(
    [string]$Config = "configs\train.yaml",
    [string]$Checkpoint = "checkpoints\best_model.weights.h5"
)

Write-Host "=== FaceID RGBD Evaluation ===" -ForegroundColor Cyan
Write-Host ""

# Check if checkpoint exists
if (-not (Test-Path $Checkpoint)) {
    Write-Host "Error: Checkpoint file not found: $Checkpoint" -ForegroundColor Red
    Write-Host "Usage: .\scripts\run_eval.ps1 [-Config <path>] [-Checkpoint <path>]" -ForegroundColor Yellow
    exit 1
}

Write-Host "Using config: $Config" -ForegroundColor Yellow
Write-Host "Using checkpoint: $Checkpoint" -ForegroundColor Yellow
Write-Host ""

# Set PYTHONPATH to src directory
$env:PYTHONPATH = "src"

# Run evaluation
python -m faceid_rgbd.evaluate --config $Config --checkpoint $Checkpoint --log-level INFO

# Only show success message if evaluation completed successfully
if ($LASTEXITCODE -eq 0) {
    Write-Host ""
    Write-Host "=== Evaluation Complete ===" -ForegroundColor Green
    Write-Host "Check outputs\evaluation_metrics.json for results" -ForegroundColor Cyan
    Write-Host "Check outputs\evaluation_plots\ for visualizations" -ForegroundColor Cyan
} else {
    Write-Host ""
    Write-Host "=== Evaluation Failed ===" -ForegroundColor Red
    Write-Host "Check the error messages above for details" -ForegroundColor Yellow
    exit $LASTEXITCODE
}

