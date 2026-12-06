# PowerShell script to run tests for FaceID RGBD

Write-Host "=== FaceID RGBD Tests ===" -ForegroundColor Cyan
Write-Host ""

# Set PYTHONPATH to src directory
$env:PYTHONPATH = "src"

Write-Host "Running pytest..." -ForegroundColor Yellow
python -m pytest -q

Write-Host ""
Write-Host "=== Tests Complete ===" -ForegroundColor Green

