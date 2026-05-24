#!/usr/bin/env bash
# One-shot reproduction script.
# Runs every analysis end-to-end: download → features → embeddings →
# behavioural + lag → classifier → figures.
#
# Total runtime ~6-10 minutes on a 2024 MacBook Pro (CPU only, dominated by
# MiniLM encoding of 10k comments).

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

echo "[0/5] Downloading AIDev tables ..."
python3 00_download_data.py

echo "[1/5] Extracting hand-crafted linguistic features ..."
python3 01_linguistic_features.py

echo "[2/5] Encoding sentence embeddings + drift analysis ..."
python3 02_embedding_drift.py

echo "[3/5] Behavioural drift + Granger / cross-correlation ..."
python3 03_behavioral_and_lag.py

echo "[4/5] Habituation phase classifier ..."
python3 04_classifier.py

echo "[5/5] Generating figures ..."
python3 05_figures.py

echo
echo "Done. Inspect:"
echo "  ../results/run/ (all numerical artefacts)"
echo "  ../figures/        (PDF figures used in main.tex)"
