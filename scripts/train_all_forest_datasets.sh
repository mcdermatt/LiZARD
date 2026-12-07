#!/usr/bin/env bash
# ==============================================================================
# scripts/train_all_forest_datasets.sh
# Runs the complete LiZARD training, evaluation, and plotting pipelines across
# all three real-world vegetated/forest datasets sequentially:
#   1. Wytham Woods (Oxford Dense Forests, Hesai QT-64)
#   2. Evo, Finland (Oxford Dense Forests, Hesai XT-32)
#   3. BotanicGarden (Velodyne VLP-16 + Livox Avia, Leica TLS GT)
#
# All extra flags (e.g. --download, --quick, --skip-prepare) are forwarded.
# ==============================================================================
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

echo ">>> [1/3] Running Wytham Woods pipeline..."
./scripts/train_wytham_woods.sh "$@"

echo ">>> [2/3] Running Evo pipeline..."
./scripts/train_evo.sh "$@"

echo ">>> [3/3] Running BotanicGarden pipeline..."
./scripts/train_botanic_garden.sh "$@"

echo ">>> ALL THREE REAL-WORLD FOREST PIPELINES COMPLETE!"
