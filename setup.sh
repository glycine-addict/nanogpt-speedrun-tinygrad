#!/bin/bash
# Setup script for GCP GPU instance
set -e

echo "=== Setting up nanogpt speedrun benchmark ==="

# Clone tinygrad
if [ ! -d "$HOME/tinygrad" ]; then
    echo "Cloning tinygrad..."
    git clone --depth 1 https://github.com/tinygrad/tinygrad.git ~/tinygrad
fi

# Install deps
pip install -q huggingface_hub numpy

# Create working directory
mkdir -p ~/speedrun
cd ~/speedrun

# Download data (10 chunks = ~1B tokens for initial test, 103 for full run)
NUM_CHUNKS=${1:-10}
echo "Downloading FineWeb10B ($NUM_CHUNKS chunks)..."
python data.py $NUM_CHUNKS

echo ""
echo "=== Setup complete ==="
echo "To run: cd ~/speedrun && python train.py"
echo "To run with NV backend: NV=1 python train.py"
echo "To run with CUDA backend: CUDA=1 python train.py"
