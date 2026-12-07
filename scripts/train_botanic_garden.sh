#!/usr/bin/env bash
# ==============================================================================
# scripts/train_botanic_garden.sh
# End-to-end download -> prepare -> train -> evaluate -> plot pipeline for
# BotanicGarden (Liu et al., RA-L 2024; Velodyne VLP-16 + Livox Avia dual-LiDAR
# + Leica RTC360 TLS-registered 6-DoF GT poses).
#
# Usage:
#   ./scripts/train_botanic_garden.sh                             # default seq 1018_00, dual-LiDAR
#   ./scripts/train_botanic_garden.sh --seq 1018_13 --download    # auto-download + prepare + train
#   ./scripts/train_botanic_garden.sh --sensor-mode vlp16         # VLP-16 only (or livox / both)
#   ./scripts/train_botanic_garden.sh --tls-gt /path/to/tls.pcd   # evaluate against Leica TLS prior map
#   ./scripts/train_botanic_garden.sh --quick                     # fast 2-epoch verification
#   ./scripts/train_botanic_garden.sh --live                      # open best map in 3D viewer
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

SEQ="${SEQ:-1018_00}"
SENSOR_MODE="${SENSOR_MODE:-both}"
DATA_DIR="${DATA_DIR:-data_botanic_garden}"
RAW_DIR="${RAW_DIR:-${DATA_DIR}/raw}"
RES_DIR="${RES_DIR:-benchmark_botanic_garden/results}"
PLOT_DIR="${PLOT_DIR:-benchmark_botanic_garden/plots}"
DECODER="${DECODER:-pretrained_decoder.pt}"
TLS_GT="${TLS_GT:-}"
DOWNLOAD=0
SKIP_PREPARE=0
QUICK=0
OPEN_LIVE=0

while [[ $# -gt 0 ]]; do
    case "$1" in
        --seq) SEQ="$2"; shift 2 ;;
        --sensor-mode) SENSOR_MODE="$2"; shift 2 ;;
        --data-dir) DATA_DIR="$2"; shift 2 ;;
        --tls-gt) TLS_GT="$2"; shift 2 ;;
        --download) DOWNLOAD=1; shift ;;
        --skip-prepare) SKIP_PREPARE=1; shift ;;
        --quick) QUICK=1; shift ;;
        --live) OPEN_LIVE=1; shift ;;
        -h|--help)
            sed -n '2,16p' "$0"
            exit 0
            ;;
        *) echo "Unknown option: $1"; exit 1 ;;
    esac
done

SEQ_CLEAN="${SEQ//-/_}"
echo "======================================================================"
echo " LiZARD Pipeline: BotanicGarden (seq=${SEQ_CLEAN}, sensor=${SENSOR_MODE})"
echo " Python:   $PYTHON"
echo " Data dir: $DATA_DIR"
echo " Out dir:  $RES_DIR"
echo "======================================================================"

if [[ "$SKIP_PREPARE" -eq 0 ]]; then
    if [[ ! -f "${DATA_DIR}/training_scans.npz" || "$DOWNLOAD" -eq 1 ]]; then
        PREP_ARGS=(
            --seq "$SEQ_CLEAN"
            --raw-dir "$RAW_DIR"
            --out-dir "$DATA_DIR"
            --sensor-mode "$SENSOR_MODE"
        )
        if [[ "$DOWNLOAD" -eq 1 ]]; then
            PREP_ARGS+=(--download)
        fi
        "$PYTHON" prepare_botanic_garden.py "${PREP_ARGS[@]}"
    else
        echo "[Skip] ${DATA_DIR}/training_scans.npz already exists (pass --download to refresh)."
    fi
fi

DECODER_ARGS=()
if [[ -f "$DECODER" ]]; then
    DECODER_ARGS=(--load-decoder "$DECODER")
fi

TLS_ARGS=()
if [[ -n "$TLS_GT" && -f "$TLS_GT" ]]; then
    TLS_ARGS=(--tls-gt-cloud "$TLS_GT")
fi

if [[ "$QUICK" -eq 1 ]]; then
    "$PYTHON" train_dataset.py \
        --dataset botanic_garden \
        --name "bg_${SEQ_CLEAN}_submap_2p15_quick" \
        --data-dir "$DATA_DIR" \
        --out-dir "$RES_DIR" \
        --mode ray_submap \
        --epochs 2 \
        --compile \
        "${DECODER_ARGS[@]}" \
        "${TLS_ARGS[@]}" \
        --loop-closure-test \
        --save-ckpt
    BEST_CKPT="${RES_DIR}/bg_${SEQ_CLEAN}_submap_2p15_quick.pt"
else
    EPOCHS="${EPOCHS:-6}"

    # Exp 1: Single Global Cube baseline (2^19)
    "$PYTHON" train_dataset.py \
        --dataset botanic_garden \
        --name "bg_${SEQ_CLEAN}_global_2p19" \
        --data-dir "$DATA_DIR" \
        --out-dir "$RES_DIR" \
        --mode global \
        --log2-hashmap-size 19 \
        --epochs "$EPOCHS" \
        --lr-hash 0.015 --lr-mlp 0.002 \
        --compile \
        "${TLS_ARGS[@]}" \
        --save-ckpt

    # Exp 2: Ray-Routed Keyframe Submap (2^15/KF, warm-started + loop closure test)
    "$PYTHON" train_dataset.py \
        --dataset botanic_garden \
        --name "bg_${SEQ_CLEAN}_submap_2p15_warm" \
        --data-dir "$DATA_DIR" \
        --out-dir "$RES_DIR" \
        --mode ray_submap \
        --submap-spawn-dist 14.0 --submap-bound 22.0 --submap-hashmap-log2 15 --submap-max-res 2048 \
        --epochs "$EPOCHS" \
        --lr-hash 0.015 --lr-mlp 0.001 \
        "${DECODER_ARGS[@]}" \
        "${TLS_ARGS[@]}" \
        --compile \
        --loop-closure-test \
        --save-ckpt

    # Exp 3: Ray-Routed Keyframe Submap (2^15/KF, frozen density decoder)
    if [[ -f "$DECODER" ]]; then
        "$PYTHON" train_dataset.py \
            --dataset botanic_garden \
            --name "bg_${SEQ_CLEAN}_submap_2p15_frozen_dens" \
            --data-dir "$DATA_DIR" \
            --out-dir "$RES_DIR" \
            --mode ray_submap \
            --submap-spawn-dist 14.0 --submap-bound 22.0 --submap-hashmap-log2 15 --submap-max-res 2048 \
            --epochs "$EPOCHS" \
            --lr-hash 0.010 --lr-mlp 0.002 \
            --load-decoder "$DECODER" --freeze-density-only \
            "${TLS_ARGS[@]}" \
            --compile \
            --save-ckpt
    fi

    # Exp 4: High-Resolution Ray-Routed Submap (2^16/KF, warm-started)
    "$PYTHON" train_dataset.py \
        --dataset botanic_garden \
        --name "bg_${SEQ_CLEAN}_submap_2p16_hires" \
        --data-dir "$DATA_DIR" \
        --out-dir "$RES_DIR" \
        --mode ray_submap \
        --submap-spawn-dist 14.0 --submap-bound 22.0 --submap-hashmap-log2 16 --submap-max-res 2048 \
        --epochs "$EPOCHS" \
        --lr-hash 0.012 --lr-mlp 0.001 \
        "${DECODER_ARGS[@]}" \
        "${TLS_ARGS[@]}" \
        --compile \
        --save-ckpt

    BEST_CKPT="${RES_DIR}/bg_${SEQ_CLEAN}_submap_2p16_hires.pt"
fi

"$PYTHON" plot_dataset_results.py \
    --dataset botanic_garden \
    --data-dir "$DATA_DIR" \
    --results-dir "$RES_DIR" \
    --out-dir "$PLOT_DIR" \
    --prefix "botanic_garden_${SEQ_CLEAN}"

echo "======================================================================"
echo " BotanicGarden (${SEQ_CLEAN}) pipeline complete!"
echo " Results: $RES_DIR"
echo " Plots:   $PLOT_DIR"
echo " Live 3D viewer command:"
echo "   $PYTHON train_live.py --load-map $BEST_CKPT --show-train-scans"
echo "======================================================================"

if [[ "$OPEN_LIVE" -eq 1 && -f "$BEST_CKPT" ]]; then
    exec "$PYTHON" train_live.py --load-map "$BEST_CKPT" --show-train-scans
fi
