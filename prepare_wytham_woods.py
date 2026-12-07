#!/usr/bin/env python3
"""
prepare_wytham_woods.py
=======================
Downloads (optional `--download`) and converts the Oxford Dense Forests
**Wytham Woods** sequence (Oh et al., IROS 2024; Hesai QT-64 ±52° FoV,
100×100 m dense deciduous forest with hills & heavy understory, 625 VILENS-SLAM
loop-closed poses) into a LiZARD-compatible `training_scans.npz` and
`scene_config.json`.

Usage:
  # Auto-download from Oxford Robotics Institute Google Drive and prepare:
  python prepare_wytham_woods.py --download

  # Or prepare from already-downloaded raw directory:
  python prepare_wytham_woods.py --raw-dir data_wytham_woods/raw --out-dir data_wytham_woods
"""

from __future__ import annotations

import argparse
from pathlib import Path

from oxford_forest_utils import (
    convert_oxford_forest_sequence,
    download_oxford_forest_sequence,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Prepare Oxford Dense Forests — Wytham Woods (Hesai QT-64) for LiZARD."
    )
    parser.add_argument(
        "--raw-dir",
        type=str,
        default="data_wytham_woods/raw",
        help="Directory containing slam_poses.csv and individual_clouds/ (default: data_wytham_woods/raw)",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default="data_wytham_woods",
        help="Output directory for training_scans.npz & scene_config.json (default: data_wytham_woods)",
    )
    parser.add_argument(
        "--download",
        action="store_true",
        help="Download Wytham Woods slam_poses.csv + individual_clouds.zip (~652 MB) from ORI Google Drive.",
    )
    parser.add_argument(
        "--force-download",
        action="store_true",
        help="Re-download and re-extract raw files even if already present.",
    )
    parser.add_argument("--s-min", type=float, default=0.5, help="Minimum valid LiDAR range in meters (default: 0.5)")
    parser.add_argument("--s-max", type=float, default=45.0, help="Maximum ray horizon s_max in meters (default: 45.0)")
    parser.add_argument("--az-bins", type=int, default=600, help="Native Hesai QT-64 azimuth grid width (default: 600)")
    parser.add_argument(
        "--sky-az-bins",
        type=int,
        default=600,
        help="Azimuth grid width used for eroded open-sky ray reconstruction (default: 600)",
    )
    parser.add_argument(
        "--lidar-offset",
        type=float,
        nargs=3,
        default=[0.0, 0.0, 0.124],
        metavar=("DX", "DY", "DZ"),
        help="Base->LiDAR optical center in meters (default: 0.0 0.0 0.124, empirically verified on QT-64)",
    )
    parser.add_argument(
        "--auto-calib-extrinsic",
        action="store_true",
        help="Empirically refine lidar_in_base via 64-ring elevation histogram peak sharpness.",
    )
    parser.add_argument(
        "--keep-exact-duplicates",
        action="store_true",
        help="Disable dual-return exact solid-surface duplicate filtering (keeps raw Hesai first==last pairs).",
    )
    parser.add_argument(
        "--dedup-tol",
        type=float,
        default=0.05,
        help="Range tolerance (m) within same (ring, az) bin to treat dual returns as exact solid duplicates (default: 0.05)",
    )
    parser.add_argument("--pose-stride", type=int, default=1, help="Keep every N-th pose (default: 1 = all 625 poses)")
    parser.add_argument("--max-poses", type=int, default=None, help="Optional cap on number of scans to convert")
    parser.add_argument("--hit-subsample", type=int, default=1, help="Keep 1 in N hit rays (default: 1)")
    parser.add_argument("--sky-subsample", type=int, default=1, help="Keep 1 in N eroded sky rays (default: 1)")
    parser.add_argument("--no-overview-plot", action="store_true", help="Skip saving overview_map.png")
    args = parser.parse_args()

    raw_dir = Path(args.raw_dir)
    if args.download or args.force_download:
        download_oxford_forest_sequence("wytham", raw_dir=raw_dir, force=bool(args.force_download))

    convert_oxford_forest_sequence(
        seq_name="Wytham Woods (Oxford Dense Forests)",
        scene_type="oxford_forest_wytham_woods",
        sensor_name="Hesai QT-64",
        num_rings=64,
        raw_dir=raw_dir,
        out_dir=Path(args.out_dir),
        lidar_in_base=tuple(float(v) for v in args.lidar_offset),
        auto_calib_extrinsic=bool(args.auto_calib_extrinsic),
        az_bins=int(args.az_bins),
        sky_az_bins=int(args.sky_az_bins),
        s_min=float(args.s_min),
        s_max=float(args.s_max),
        sky_el_always_deg=5.0,
        sky_el_front_deg=-5.0,
        sky_front_az_deg=140.0,
        dedup_dual_return=not bool(args.keep_exact_duplicates),
        dedup_tol_m=float(args.dedup_tol),
        pose_stride=int(args.pose_stride),
        max_poses=args.max_poses,
        hit_subsample=int(args.hit_subsample),
        sky_subsample=int(args.sky_subsample),
        min_ring_spacing_deg=1.1,
        el_min_search=-53.5,
        el_max_search=53.5,
        # Wytham Woods has ~10.6 m vertical hill relief: split into valley / mid-slope / upper ridge
        region_axis="z",
        region_specs=[
            ("lower_valley_understory", "Lower elevation valley & dense deciduous understory"),
            ("mid_slope_woodland", "Mid-slope mixed deciduous woodland"),
            ("upper_ridge_canopy", "Upper ridge & hillside canopy"),
        ],
        save_overview=not bool(args.no_overview_plot),
    )


if __name__ == "__main__":
    main()
