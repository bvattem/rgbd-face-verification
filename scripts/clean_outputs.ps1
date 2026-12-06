# PowerShell script to clean generated outputs

Write-Host "=== Cleaning Generated Outputs ===" -ForegroundColor Cyan
Write-Host ""

# Function to safely remove directory contents
function Remove-DirectoryContents {
    param($Path, $Description)
    
    if (Test-Path $Path) {
        $items = Get-ChildItem -Path $Path -Recurse -File
        $count = $items.Count
        $size = ($items | Measure-Object -Property Length -Sum).Sum
        $sizeMB = [math]::Round($size / 1MB, 2)
        
        Write-Host "Removing $Description..." -ForegroundColor Yellow
        Write-Host "  Files: $count" -ForegroundColor Gray
        Write-Host "  Size: $sizeMB MB" -ForegroundColor Gray
        
        Remove-Item -Path "$Path\*" -Recurse -Force
        Write-Host "  Cleaned" -ForegroundColor Green
        Write-Host ""
    } else {
        Write-Host "$Description not found (already clean)" -ForegroundColor Gray
        Write-Host ""
    }
}

# Clean checkpoints (model files)
Remove-DirectoryContents -Path "checkpoints" -Description "Model checkpoints"

# Clean outputs (training/evaluation results)
Remove-DirectoryContents -Path "outputs" -Description "Training/evaluation outputs"

# Clean plots (loss curves, etc.)
Remove-DirectoryContents -Path "plots" -Description "Training plots"

Write-Host "=== Cleanup Complete ===" -ForegroundColor Green
Write-Host ""
Write-Host "Folders preserved but contents removed:" -ForegroundColor Cyan
Write-Host "  - checkpoints/" -ForegroundColor White
Write-Host "  - outputs/" -ForegroundColor White
Write-Host "  - plots/" -ForegroundColor White
Write-Host ""
Write-Host "These will be regenerated when you run training/evaluation" -ForegroundColor Gray
