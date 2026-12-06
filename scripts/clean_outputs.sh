#!/bin/bash
# Bash script to clean generated outputs

echo "=== Cleaning Generated Outputs ==="
echo ""

# Function to safely remove directory contents
remove_directory_contents() {
    local path=$1
    local description=$2
    
    if [ -d "$path" ]; then
        # Count files and calculate size
        local count=$(find "$path" -type f | wc -l)
        local size=$(du -sh "$path" 2>/dev/null | cut -f1)
        
        echo "Removing $description..."
        echo "  Files: $count"
        echo "  Size: $size"
        
        # Remove all contents but keep the directory
        rm -rf "$path"/*
        echo "  Done"
        echo ""
    else
        echo "$description not found (already clean)"
        echo ""
    fi
}

# Clean checkpoints (model files)
remove_directory_contents "checkpoints" "Model checkpoints"

# Clean outputs (training/evaluation results)
remove_directory_contents "outputs" "Training/evaluation outputs"

# Clean plots (loss curves, etc.)
remove_directory_contents "plots" "Training plots"

echo "=== Cleanup Complete ==="
echo ""
echo "Folders preserved but contents removed:"
echo "  - checkpoints/"
echo "  - outputs/"
echo "  - plots/"
echo ""
echo "These will be regenerated when you run training/evaluation"



