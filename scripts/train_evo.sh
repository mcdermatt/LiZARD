#!/usr/bin/env bash
# ==============================================================================
# scripts/train_evo.sh
# End-to-end download -> prepare -> train -> evaluate -> plot pipeline for
# Oxford Dense Forests: Evo, Finland (Hesai XT-32, 125x50m coniferous &
# broad-leaf forest with S-shape loop closures, 1,002 VILENS-SLAM poses).
#
# Usage:
#   ./scripts/train_evo.sh                   # full benchmark suite
#   ./scripts/train_evo.sh --download        # auto-download + prepare + train
#   ./scripts/train_evo.sh --quick           # fast 1-epoch verification
#   ./scripts/train_evo.sh --live            # open best trained map in 3D viewer
# ==============================================================================
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

if [[ -z "${PYTHON:-}" ]]; then
    if [[ -x "/home/derm/miniconda3/envs/py312/bin/python" ]]; then
        PYTHON="/home/derm/miniconda3/envs/py312/bin/python"
    else
        PYTHON="$(command -v python3 || command -v python)"
    fi
fi

DATA_DIR="${DATA_DIR:-data_evo}"
RAW_DIR="${RAW_DIR:-${DATA_DIR}/raw}"
RES_DIR="${RES_DIR:-benchmark_evo/results}"
PLOT_DIR="${PLOT_DIR:-benchmark_evo/plots}"
DECODER="${DECODER:-pretrained_decoder.pt}"
POSE_STRIDE="${POSE_STRIDE:-1}"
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
        --pose-stride) POSE_STRIDE="$2"; shift 2 ;;
        -h|--help)
            sed -n '2,14p' "$0"
            exit 0
            ;;
        *) echo "Unknown option: $1"; exit 1 ;;
    esac
done

echo "======================================================================"
echo " LiZARD Pipeline: Evo, Finland (Oxford Dense Forests, Hesai XT-32)"
echo " Python:      $PYTHON"
echo " Data dir:    $DATA_DIR (pose_stride=$POSE_STRIDE)"
echo " Out dir:     $RES_DIR"
echo "======================================================================"

if [[ "$SKIP_PREPARE" -eq 0 ]]; then
    if [[ ! -f "${DATA_DIR}/training_scans.npz" || "$DOWNLOAD" -eq 1 ]]; then
        PREP_ARGS=(--raw-dir "$RAW_DIR" --out-dir "$DATA_DIR" --pose-stride "$POSE_STRIDE")
        if [[ "$DOWNLOAD" -eq 1 ]]; then
            PREP_ARGS+=(--download)
        fi
        "$PYTHON" prepare_evo.py "${PREP_ARGS[@]}"
    else
        echo "[Skip] ${DATA_DIR}/training_scans.npz already exists (pass --download to refresh)."
    fi
fi

DECODER_ARGS=()
if [[ -f "$DECODER" ]]; then
    DECODER_ARGS=(--load-decoder "$DECODER")
fi

if [[ "$QUICK" -eq 1 ]]; then
    "$PYTHON" train_dataset.py \
        --dataset evo \
        --name evo_submap_2p15_quick \
        --data-dir "$DATA_DIR" \
        --out-dir "$RES_DIR" \
        --mode ray_submap \
        --epochs 1 \
        --compile \
        "${DECODER_ARGS[@]}" \
        --loop-closure-test \
        --save-ckpt
    BEST_CKPT="${RES_DIR}/evo_submap_2p15_quick.pt"
else
    EPOCHS="${EPOCHS:-4}"

    # Exp 1: Single Global Cube baseline (2^19)
    "$PYTHON" train_dataset.py \
        --dataset evo \
        --name evo_global_2p19 \
        --data-dir "$DATA_DIR" \
        --out-dir "$RES_DIR" \
        --mode global \
        --log2-hashmap-size 19 \
        --epochs "$EPOCHS" \
        --lr-hash 0.015 --lr-mlp 0.002 \
        --compile \
        --save-ckpt

    # Exp 2: Ray-Routed Keyframe Submap (2^15/KF, warm-started + zero-retrain loop closure test)
    "$PYTHON" train_dataset.py \
        --dataset evo \
        --name evo_submap_2p15_warm \
        --data-dir "$DATA_DIR" \
        --out-dir "$RES_DIR" \
        --mode ray_submap \
        --submap-spawn-dist 18.0 --submap-bound 28.0 --submap-hashmap-log2 15 --submap-max-res 2048 \
        --epochs "$EPOCHS" \
        --lr-hash 0.015 --lr-mlp 0.001 \
        "${DECODER_ARGS[@]}" \
        --compile \
        --loop-closure-test \
        --save-ckpt

    # Exp 3: Ray-Routed Keyframe Submap (2^15/KF, frozen density decoder)
    if [[ -f "$DECODER" ]]; then
        "$PYTHON" train_dataset.py \
            --dataset evo \
            --name evo_submap_2p15_frozen_dens \
            --data-dir "$DATA_DIR" \
            --out-dir "$RES_DIR" \
            --mode ray_submap \
            --submap-spawn-dist 18.0 --submap-bound 28.0 --submap-hashmap-log2 15 --submap-max-res 2048 \
            --epochs "$EPOCHS" \
            --lr-hash 0.010 --lr-mlp 0.002 \
            --load-decoder "$DECODER" --freeze-density-only \
            --compile \
            --save-ckpt
    fi

    # Exp 4: High-Resolution Ray-Routed Submap (2^16/KF, warm-started)
    "$PYTHON" train_dataset.py \
        --dataset evo \
        --name evo_submap_2p16_hires \
        --data-dir "$DATA_DIR" \
        --out-dir "$RES_DIR" \
        --mode ray_submap \
        --submap-spawn-dist 18.0 --submap-bound 28.0 --submap-hashmap-log2 16 --submap-max-res 2048 \
        --epochs "$EPOCHS" \
        --lr-hash 0.012 --lr-mlp 0.001 \
        "${DECODER_ARGS[@]}" \
        --compile \
        --save-ckpt

    BEST_CKPT="${RES_DIR}/evo_submap_2p16_hires.pt"
fi

"$PYTHON" plot_dataset_results.py \
    --dataset evo \
    --data-dir "$DATA_DIR" \
    --results-dir "$RES_DIR" \
    --out-dir "$PLOT_DIR" \
    --prefix evo

echo "======================================================================"
echo " Evo pipeline complete!"
echo " Results: $RES_DIR"
echo " Plots:   $PLOT_DIR"
echo " Live 3D viewer command:"
echo "   $PYTHON train_live.py --load-map $BEST_CKPT --show-train-scans"
echo "======================================================================"

if [[ "$OPEN_LIVE" -eq 1 && -f "$BEST_CKPT" ]]; then
    exec "$PYTHON" train_live.py --load-map "$BEST_CKPT" --show-train-scans
fi
