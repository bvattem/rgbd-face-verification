#!/bin/bash
# Evaluation script for FaceID RGBD model

echo "=== FaceID RGBD Evaluation ==="
echo ""

# Arguments
CONFIG=${1:-configs/train.yaml}
CHECKPOINT=${2:-checkpoints/best_model.weights.h5}

if [ ! -f "$CHECKPOINT" ]; then
    echo "Error: Checkpoint file not found: $CHECKPOINT"
    echo "Usage: $0 [config_path] [checkpoint_path]"
    exit 1
fi

echo "Using config: $CONFIG"
echo "Using checkpoint: $CHECKPOINT"
echo ""

# Run evaluation
PYTHONPATH=src python -m faceid_rgbd.evaluate \
    --config "$CONFIG" \
    --checkpoint "$CHECKPOINT" \
    --log-level INFO

# Check exit code and only show success message if evaluation completed successfully
EXIT_CODE=$?
echo ""
if [ $EXIT_CODE -eq 0 ]; then
    echo "=== Evaluation Complete ==="
    echo "Check outputs/evaluation_metrics.json for results"
    echo "Check outputs/evaluation_plots/ for visualizations"
else
    echo "=== Evaluation Failed ==="
    echo "Check the error messages above for details"
    exit $EXIT_CODE
fi

