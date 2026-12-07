#!/usr/bin/env bash
# ==============================================================================
# scripts/train_wytham_woods.sh
# End-to-end download -> prepare -> train -> evaluate -> plot pipeline for
# Oxford Dense Forests: Wytham Woods (Hesai QT-64, 100x100m dense deciduous
# forest with hills & understory, 625 VILENS-SLAM poses).
#
# Usage:
#   ./scripts/train_wytham_woods.sh                   # full benchmark suite
#   ./scripts/train_wytham_woods.sh --download        # auto-download + prepare + train
#   ./scripts/train_wytham_woods.sh --quick           # fast 2-epoch verification
#   ./scripts/train_wytham_woods.sh --live            # open best trained map in 3D viewer
# ==============================================================================
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

# Auto-detect py312 conda env with PyTorch + CUDA
if [[ -z "${PYTHON:-}" ]]; then
    if [[ -x "/home/derm/miniconda3/envs/py312/bin/python" ]]; then
        PYTHON="/home/derm/miniconda3/envs/py312/bin/python"
    else
        PYTHON="$(command -v python3 || command -v python)"
    fi
fi

DATA_DIR="${DATA_DIR:-data_wytham_woods}"
RAW_DIR="${RAW_DIR:-${DATA_DIR}/raw}"
RES_DIR="${RES_DIR:-benchmark_wytham_woods/results}"
PLOT_DIR="${PLOT_DIR:-benchmark_wytham_woods/plots}"
DECODER="${DECODER:-pretrained_decoder.pt}"
DOWNLOAD=0
SKIP_PREPARE=0
QUICK=0
OPEN_LIVE=0

while [[ $# -gt 0 ]]; do
    case "$1" in
        --download) DOWNLOAD=1; shift ;;
        --skip-prepare) SKIP_PREPARE=1; shift ;;
        --quick) QUICK=1; shift ;;
        --live) OPEN_LIVE=1; shift ;;
        -h|--help)
            sed -n '2,14p' "$0"
            exit 0
            ;;
        *) echo "Unknown option: $1"; exit 1 ;;
    esac
done

echo "======================================================================"
echo " LiZARD Pipeline: Wytham Woods (Oxford Dense Forests, Hesai QT-64)"
echo " Python:   $PYTHON"
echo " Data dir: $DATA_DIR"
echo " Out dir:  $RES_DIR"
echo "======================================================================"

# 1. Prepare dataset (download if requested or if training_scans.npz is missing)
if [[ "$SKIP_PREPARE" -eq 0 ]]; then
    if [[ ! -f "${DATA_DIR}/training_scans.npz" || "$DOWNLOAD" -eq 1 ]]; then
        PREP_ARGS=(--raw-dir "$RAW_DIR" --out-dir "$DATA_DIR")
        if [[ "$DOWNLOAD" -eq 1 ]]; then
            PREP_ARGS+=(--download)
        fi
        "$PYTHON" prepare_wytham_woods.py "${PREP_ARGS[@]}"
    else
        echo "[Skip] ${DATA_DIR}/training_scans.npz already exists (pass --download to refresh)."
    fi
fi

DECODER_ARGS=()
if [[ -f "$DECODER" ]]; then
    DECODER_ARGS=(--load-decoder "$DECODER")
fi

if [[ "$QUICK" -eq 1 ]]; then
    EPOCHS=2
    "$PYTHON" train_dataset.py \
        --dataset wytham \
        --name wytham_submap_2p15_quick \
        --data-dir "$DATA_DIR" \
        --out-dir "$RES_DIR" \
        --mode ray_submap \
        --epochs "$EPOCHS" \
        --compile \
        "${DECODER_ARGS[@]}" \
        --loop-closure-test \
        --save-ckpt
    BEST_CKPT="${RES_DIR}/wytham_submap_2p15_quick.pt"
else
    EPOCHS="${EPOCHS:-6}"

    # Exp 1: Single Global Cube baseline (2^19)
    "$PYTHON" train_dataset.py \
        --dataset wytham \
        --name wytham_global_2p19 \
        --data-dir "$DATA_DIR" \
        --out-dir "$RES_DIR" \
        --mode global \
        --log2-hashmap-size 19 \
        --epochs "$EPOCHS" \
        --lr-hash 0.015 --lr-mlp 0.002 \
        --compile \
        --save-ckpt

    # Exp 2: Ray-Routed Keyframe Submap (2^15/KF, warm-started SE(3)-invariant decoder + loop closure test)
    "$PYTHON" train_dataset.py \
        --dataset wytham \
        --name wytham_submap_2p15_warm \
        --data-dir "$DATA_DIR" \
        --out-dir "$RES_DIR" \
        --mode ray_submap \
        --submap-spawn-dist 18.0 --submap-bound 22.0 --submap-hashmap-log2 15 --submap-max-res 2048 \
        --epochs "$EPOCHS" \
        --lr-hash 0.015 --lr-mlp 0.001 \
        "${DECODER_ARGS[@]}" \
        --compile \
        --loop-closure-test \
        --save-ckpt

    # Exp 3: Ray-Routed Keyframe Submap (2^15/KF, frozen density decoder for zero-drift multi-mission)
    if [[ -f "$DECODER" ]]; then
        "$PYTHON" train_dataset.py \
            --dataset wytham \
            --name wytham_submap_2p15_frozen_dens \
            --data-dir "$DATA_DIR" \
            --out-dir "$RES_DIR" \
            --mode ray_submap \
            --submap-spawn-dist 18.0 --submap-bound 22.0 --submap-hashmap-log2 15 --submap-max-res 2048 \
            --epochs "$EPOCHS" \
            --lr-hash 0.010 --lr-mlp 0.002 \
            --load-decoder "$DECODER" --freeze-density-only \
            --compile \
            --save-ckpt
    fi

    # Exp 4: High-Resolution Ray-Routed Submap (2^16/KF, warm-started)
    "$PYTHON" train_dataset.py \
        --dataset wytham \
        --name wytham_submap_2p16_hires \
        --data-dir "$DATA_DIR" \
        --out-dir "$RES_DIR" \
        --mode ray_submap \
        --submap-spawn-dist 18.0 --submap-bound 22.0 --submap-hashmap-log2 16 --submap-max-res 2048 \
        --epochs "$EPOCHS" \
        --lr-hash 0.012 --lr-mlp 0.001 \
        "${DECODER_ARGS[@]}" \
        --compile \
        --save-ckpt

    BEST_CKPT="${RES_DIR}/wytham_submap_2p16_hires.pt"
fi

# 3. Generate diagnostic & benchmark plots
"$PYTHON" plot_dataset_results.py \
    --dataset wytham \
    --data-dir "$DATA_DIR" \
    --results-dir "$RES_DIR" \
    --out-dir "$PLOT_DIR" \
    --prefix wytham

echo "======================================================================"
echo " Wytham Woods pipeline complete!"
echo " Results: $RES_DIR"
echo " Plots:   $PLOT_DIR"
echo " Live 3D viewer command:"
echo "   $PYTHON train_live.py --load-map $BEST_CKPT --show-train-scans"
echo "======================================================================"

if [[ "$OPEN_LIVE" -eq 1 && -f "$BEST_CKPT" ]]; then
    exec "$PYTHON" train_live.py --load-map "$BEST_CKPT" --show-train-scans
fi
