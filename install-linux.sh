#!/bin/bash
set -e

echo "[1/3] Creating virtual environment..."
python3.10 -m venv .cellfex

echo "[2/3] Activating and installing dependencies..."
source .cellfex/bin/activate
pip install -e .

echo "[3/3] Installing pyradiomics..."
pip install pyradiomics==3.0.1 --no-build-isolation

echo ""
echo "Done! Run 'source .cellfex/bin/activate' to activate the environment."