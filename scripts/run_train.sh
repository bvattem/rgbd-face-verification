#!/bin/bash
# Training script for FaceID RGBD model

set -e  # Exit on error

echo "=== FaceID RGBD Training ==="
echo ""

# Default config path
CONFIG=${1:-configs/train.yaml}

echo "Using config: $CONFIG"
echo ""

# Run training
PYTHONPATH=src python -m faceid_rgbd.train --config "$CONFIG" --log-level INFO

echo ""
echo "=== Training Complete ==="
echo "Check outputs/ directory for results"
echo "Check checkpoints/ directory for model weights"
echo "Check plots/ directory for visualizations"

