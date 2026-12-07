# Real-World Forest & Vegetated LiDAR Training Pipelines

This guide documents the end-to-end download, calibration, data preparation, training, PLiNK evaluation, zero-retrain loop-closure verification, and plotting pipelines for three real-world vegetated LiDAR datasets in LiZARD:

| Dataset | Site & Environment | Sensor(s) | Poses / Trajectory | LiZARD Rays | Prep Script | Pipeline Script |
|---|---|---|---|---|---|---|
| **Wytham Woods** *(Oxford Dense Forests, IROS 2024)* | Dense UK deciduous forest, steep hillside & heavy understory (`100×100 m` S-shape survey) | Hesai QT-64 (`64`-beam, `±52°` FoV, dual-return) | 625 poses / `694.1 m` | `25.34M` (`40.6k/scan`) | [`prepare_wytham_woods.py`](prepare_wytham_woods.py) | [`scripts/train_wytham_woods.sh`](scripts/train_wytham_woods.sh) |
| **Evo** *(Oxford Dense Forests, IROS 2024)* | Finnish coniferous & mixed forest, dense S-shape loop closures (`125×50 m`) | Hesai XT-32 (`32`-beam, `[-16°, +15°]` FoV, dual-return) | 1,002 poses / `1,479.9 m` | `70.82M` (`70.7k/scan`) | [`prepare_evo.py`](prepare_evo.py) | [`scripts/train_evo.sh`](scripts/train_evo.sh) |
| **BotanicGarden** *(Liu et al., RA-L 2024)* | Dense arboretum, heavy canopies, trails & woods; survey-grade Leica RTC360 GT | Velodyne VLP-16 (`360°×30°`) + Livox Avia (`70°×77°` canopy) | 7 public sequences (`1018_00`: 387 KFs / `112.8 m`) | `18.80M` (`48.6k/pose` on `1018_00`) | [`prepare_botanic_garden.py`](prepare_botanic_garden.py) | [`scripts/train_botanic_garden.sh`](scripts/train_botanic_garden.sh) |

All three datasets share:
- [`oxford_forest_utils.py`](oxford_forest_utils.py) — Google Drive downloader, dynamic PCD v0.7 reader, optical-center & ring-angle auto-calibration, dual-return exact-duplicate filtering, eroded sky-ray reconstruction, and BEV overview plotting.
- [`train_dataset.py`](train_dataset.py) — Unified zero-leakage training (`global` & `ray_submap`), `ChunkedGPURayBatcher` (< 1 GiB VRAM even on 70M+ ray scenes), PLiNK 3-sample / median evaluation, regional breakdown, Voronoi seam autopsy, optional external TLS GT comparison (`--tls-gt-cloud`), zero-retrain rigid SE(3) loop-closure stress test, and `train_live.py --load-map`-compatible checkpoint export (`lizard_learned_map_v1`).
- [`plot_dataset_results.py`](plot_dataset_results.py) — Generalized dark-theme publication plots (leaderboard & memory Pareto, held-out BEV reconstruction + 3D error heatmap, convergence + loop-closure + seam autopsy, and real-ray continuous CDFs `C(s)`).

---

## 1. Quickstart: One-Command Pipelines

Each dataset has a standalone end-to-end shell script supporting `--download`, `--skip-prepare`, `--quick` (fast 1–2 epoch verification), and `--live` (launch the interactive 3D browser viewer on the trained checkpoint):

```bash
# 1. Wytham Woods (Oxford Dense Forests, Hesai QT-64)
./scripts/train_wytham_woods.sh --download          # full benchmark suite (Global + Submap 2^15/2^16/Frozen + plots)
./scripts/train_wytham_woods.sh --quick             # fast 2-epoch verification + loop-closure test + plots

# 2. Evo, Finland (Oxford Dense Forests, Hesai XT-32)
./scripts/train_evo.sh --download                   # full benchmark suite
./scripts/train_evo.sh --quick                      # fast 1-epoch verification + loop-closure test + plots
./scripts/train_evo.sh --pose-stride 2              # optional lightweight 501-pose subset

# 3. BotanicGarden (Velodyne VLP-16 + Livox Avia dual-LiDAR, Leica RTC360 GT poses)
./scripts/train_botanic_garden.sh --seq 1018_00 --download   # default 115 m sequence (1.38 GB bag)
./scripts/train_botanic_garden.sh --seq 1018_13 --download   # 201 m sequence (2.08 GB bag)
./scripts/train_botanic_garden.sh --sensor-mode vlp16        # VLP-16 only (or livox / both)
./scripts/train_botanic_garden.sh --tls-gt /path/to/tls.pcd  # also evaluate against Leica TLS prior map

# 4. Run all three datasets sequentially (e.g., overnight):
./scripts/train_all_forest_datasets.sh --download
```

---

## 2. Dataset-Specific Physical & Calibration Details

### A. Wytham Woods (`prepare_wytham_woods.py`)
- **Source:** Official Oxford Robotics Institute Google Drive (`Single_session_SLAM/wytham`: `individual_clouds.zip` ~652 MB, `slam_poses.csv`, `slam_pose_graph.g2o`, `sensors_frn019.yaml`).
- **Optical Center & Rings:** Empirically verified `lidar_in_base = [0.0, 0.0, 0.124] m` in VILENS-SLAM base frame (5.6× sharper elevation histogram peaks), recovering all **64** Hesai QT-64 rings (`[-52.53°, +52.07°]`, native `W = 600` azimuth bins at `0.60°`).
- **Dual-Return Foliage Preservation:** Hesai QT-64 dual-return firmware emits identical first==last echoes on solid trunks/ground (`dr < 5 cm`). Deduplicating exact same-cell duplicates removes **15.18M redundant points (`38.6%`)** while preserving **4.61M genuine multi-echo foliage pairs (`dr >= 5 cm`)** that directly supervise LiZARD's volumetric return CDF.
- **Sky Rays & Horizon:** `s_min = 0.5 m`, `s_max = 45.0 m`, 3-bin periodic azimuth erosion with operator-body exclusion (`el >= +5°` or `el >= -5° & |az| <= 140°`).
- **Regional Breakdown:** Automatic terrain-elevation tertiles (`lower_valley_understory`, `mid_slope_woodland`, `upper_ridge_canopy`).

### B. Evo, Finland (`prepare_evo.py`)
- **Source:** Official Oxford Robotics Institute Google Drive (`Single_session_SLAM/evo`: `individual_clouds.zip` ~1.36 GB, `slam_poses.csv`, `slam_pose_graph.g2o`, `sensors_frn015.yaml`).
- **Optical Center & Rings:** Multi-scan calibrated `lidar_in_base = [0.020, -0.010, 0.118] m` (also supports `--auto-calib-extrinsic`), recovering all **32** Hesai XT-32 rings (`[-15.92°, +15.03°]`, native `W = 2000` azimuth bins at `0.18°`).
- **Dual-Return Foliage Preservation:** Deduplicating exact same-cell duplicates removes **45.32M redundant points (`39.4%`)** while preserving **13.79M genuine multi-echo coniferous canopy pairs**.
- **Sky Rays & Horizon:** `s_min = 0.5 m`, `s_max = 50.0 m`, sky occupancy on `--sky-az-bins 1000` (`0.36°` bins, 3-bin erosion) with XT-32-tailored mask (`el >= +3°` or `el >= -2° & |az| <= 140°`).
- **Regional Breakdown:** Automatic N–S corridor tertiles (`south_deep_conifer`, `central_zigzag_loops`, `north_forest_entry`).

### C. BotanicGarden (`prepare_botanic_garden.py`)
- **Source:** SJTU Open Data (`https://scidata.sjtu.edu.cn/records/kfjy8-ex881`) direct HTTP downloads with on-the-fly gzip (`curl --compressed`) for `GT_pose_qnew.zip`, `calib_params.zip`, and `<seq>_LIO.bag` across all 7 official benchmark sequences (`1018_00`, `1018_13`, `1005_00`, `1005_01`, `1005_07`, `1006_01`, `1008_03`).
- **Pure-Python ROS1 Bag Parsing:** Reads `/velodyne_points` (`sensor_msgs/PointCloud2`) and `/livox/lidar` (`livox_ros_driver/CustomMsg`) directly via `rosbags` + packed NumPy binary parsing (no ROS installation needed).
- **Exact Per-Point Motion Undistortion:** Fits a continuous SE(3) spline (`TrajectorySE3`: linear translation + `scipy.spatial.transform.Slerp`) to the 10 Hz Leica-registered `/gt_poses` (or `--gt-tum` TUM trajectory), evaluating each Velodyne point's `time` offset and each Livox point's `offset_time` (ns) so every ray carries its exact firing-time world origin `ray_o(t_i)` and direction `ray_d(t_i)`.
- **Dual-LiDAR Sensor Fusion (`--sensor-mode both`):** Fuses 360°×30° Velodyne VLP-16 scans with dense 70°×77° Livox Avia canopy returns via the official `T_vlp16_livox` extrinsic from `calib/extrinsics/calib_chain.yaml`, keeping each sensor's true 3D optical center (`o_vlp16` vs. `o_livox`) and filtering Livox dust/noise tags (`(tag & 0x0F) == 0`).
- **Spatial Keyframing:** Filters stationary duplicate frames via `--min-move-dist 0.25` m / `--min-rot-deg 8.0`° (configurable to `0` for all 10 Hz sweeps) so held-out novel poses are strictly distinct viewpoints.

---

## 3. Standalone Training, Evaluation & Live 3D Viewing

You can invoke `train_dataset.py` directly for custom sweeps or ablations:

```bash
# Train a warm-started loop-closable Ray-Routed Submap on Wytham Woods:
python train_dataset.py --dataset wytham --name wytham_submap_2p15 \
  --mode ray_submap --epochs 6 --load-decoder pretrained_decoder.pt \
  --compile --loop-closure-test --save-ckpt

# Train a high-res 2^16 submap on Evo:
python train_dataset.py --dataset evo --name evo_submap_2p16 \
  --mode ray_submap --submap-hashmap-log2 16 --lr-hash 0.012 \
  --epochs 4 --load-decoder pretrained_decoder.pt --compile --save-ckpt

# Train on BotanicGarden (with optional external Leica TLS prior map evaluation):
python train_dataset.py --dataset botanic_garden --name bg_1018_00_submap \
  --mode ray_submap --epochs 6 --load-decoder pretrained_decoder.pt \
  --tls-gt-cloud /path/to/leica_tls.pcd --compile --loop-closure-test --save-ckpt

# Inspect ANY trained checkpoint interactively in LiZARD's 3D browser viewer:
python train_live.py --load-map benchmark_wytham_woods/results/wytham_submap_2p15_quick.pt --show-train-scans
```

---

## 4. End-to-End Verification Results (GTX 1650 Max-Q, 4 GB VRAM)

Quick verification runs (`--quick`, zero-leakage `20%` held-out novel poses, `K_eval = 128`):

| Dataset & Run | Mode | KFs | Hash (fp16) | Speed | Comp (cm ↓) | Acc (cm ↓) | C-l1 (cm ↓) | F@10 (↑) | F@20 (↑) | Loop Closure (0 grads) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **Wytham Woods** (2 ep, 125 test poses) | Global `2^19` | — | 25.2 MB | 112.2k/s | 20.49 | 29.03 | 24.76 | 46.79% | 68.77% | N/A |
| **Wytham Woods** (2 ep, 125 test poses) | **Ray-Submap `2^15`** | 23 | 36.2 MB | 85.9k/s | **19.13** | **28.89** | **24.01** | **47.32%** | **69.69%** | `23.19 -> 44.47 -> 23.19 cm` (`2.76 ms`) |
| **Evo** (1 ep, 200 test poses) | Global `2^19` | — | 25.2 MB | 132.9k/s | 16.08 | 21.70 | 18.89 | 51.80% | 74.23% | N/A |
| **Evo** (1 ep, 200 test poses) | **Ray-Submap `2^15`** | 21 | 33.0 MB | 88.3k/s | **15.19** | 24.56 | 19.87 | **52.13%** | 74.14% | `19.42 -> 38.28 -> 19.42 cm` (`2.44 ms`) |
| **BotanicGarden `1018_00`** (2 ep, 77 test poses) | Global `2^19` | — | 25.2 MB | 124.8k/s | **9.34** | **15.30** | **12.32** | **67.97%** | **85.58%** | N/A |
| **BotanicGarden `1018_00`** (2 ep, 77 test poses) | **Ray-Submap `2^15`** | 7 | **11.0 MB** | **146.1k/s** | 9.41 | 16.85 | 13.13 | 67.72% | 85.20% | `12.94 -> 36.43 -> 12.94 cm` (`0.90 ms`) |
