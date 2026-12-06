# PowerShell script to train FaceID RGBD model

param(
    [string]$Config = "configs\train.yaml"
)

Write-Host "=== FaceID RGBD Training ===" -ForegroundColor Cyan
Write-Host ""
Write-Host "Using config: $Config" -ForegroundColor Yellow
Write-Host ""

# Set PYTHONPATH to src directory
$env:PYTHONPATH = "src"

# Run training
python -m faceid_rgbd.train --config $Config --log-level INFO

Write-Host ""
Write-Host "=== Training Complete ===" -ForegroundColor Green
Write-Host "Check outputs\ directory for results" -ForegroundColor Cyan
Write-Host "Check checkpoints\ directory for model weights" -ForegroundColor Cyan
Write-Host "Check plots\ directory for visualizations" -ForegroundColor Cyan



