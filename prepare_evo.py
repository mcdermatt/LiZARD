#!/usr/bin/env python3
"""
prepare_evo.py
==============
Downloads (optional `--download`) and converts the Oxford Dense Forests
**Evo (Finland)** sequence (Oh et al., IROS 2024; Hesai XT-32 [-16°, +15°] FoV,
125×50 m coniferous & mixed broad-leaf forest with dense S-shape loop closures,
1,002 VILENS-SLAM poses) into a LiZARD-compatible `training_scans.npz` and
`scene_config.json`.

Key Evo / Hesai XT-32 details:
  1. Native Hesai XT-32 azimuth resolution is 0.18° (2,000 bins/ring) in dual-return
     mode (~114k raw pts/scan). Deduplicating exact single-echo duplicates (dr < 5 cm)
     removes ~40% redundant solid copies while keeping ~11.6k genuine multi-echo
     coniferous canopy returns per scan!
  2. Sky ray reconstruction defaults to `--sky-az-bins 1000` (0.36° bins with 3-bin
     erosion = 1.08° clean opening) to match XT-32's narrower vertical FoV cleanly.
  3. Default `--s-max 50.0` m reflects Evo's taller, slightly more open coniferous
     stands (p95 return range ~46 m).

Usage:
  # Auto-download from Oxford Robotics Institute Google Drive and prepare:
  python prepare_evo.py --download

  # Or prepare from already-downloaded raw directory:
  python prepare_evo.py --raw-dir data_evo/raw --out-dir data_evo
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
        description="Prepare Oxford Dense Forests — Evo (Hesai XT-32) for LiZARD."
    )
    parser.add_argument(
        "--raw-dir",
        type=str,
        default="data_evo/raw",
        help="Directory containing slam_poses.csv and individual_clouds/ (default: data_evo/raw)",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default="data_evo",
        help="Output directory for training_scans.npz & scene_config.json (default: data_evo)",
    )
    parser.add_argument(
        "--download",
        action="store_true",
        help="Download Evo slam_poses.csv + individual_clouds.zip (~1.36 GB) from ORI Google Drive.",
    )
    parser.add_argument(
        "--force-download",
        action="store_true",
        help="Re-download and re-extract raw files even if already present.",
    )
    parser.add_argument("--s-min", type=float, default=0.5, help="Minimum valid LiDAR range in meters (default: 0.5)")
    parser.add_argument("--s-max", type=float, default=50.0, help="Maximum ray horizon s_max in meters (default: 50.0)")
    parser.add_argument(
        "--az-bins",
        type=int,
        default=2000,
        help="Native Hesai XT-32 azimuth grid width for dual-return dedup (default: 2000 = 0.18 deg)",
    )
    parser.add_argument(
        "--sky-az-bins",
        type=int,
        default=1000,
        help="Azimuth grid width for eroded open-sky ray reconstruction (default: 1000 = 0.36 deg)",
    )
    parser.add_argument(
        "--lidar-offset",
        type=float,
        nargs=3,
        default=[0.020, -0.010, 0.118],
        metavar=("DX", "DY", "DZ"),
        help="Base->LiDAR optical center in meters (default: 0.020 -0.010 0.118, multi-scan calibrated on Evo XT-32)",
    )
    parser.add_argument(
        "--auto-calib-extrinsic",
        action="store_true",
        help="Empirically refine lidar_in_base via 32-ring elevation histogram peak sharpness.",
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
        help="Range tolerance (m) within same (ring, az) bin to treat dual returns as exact duplicates (default: 0.05)",
    )
    parser.add_argument(
        "--pose-stride",
        type=int,
        default=1,
        help="Keep every N-th pose (default: 1 = all 1,002 poses; use 2 for lightweight ~501-pose subset)",
    )
    parser.add_argument("--max-poses", type=int, default=None, help="Optional cap on number of scans to convert")
    parser.add_argument("--hit-subsample", type=int, default=1, help="Keep 1 in N hit rays (default: 1)")
    parser.add_argument("--sky-subsample", type=int, default=1, help="Keep 1 in N eroded sky rays (default: 1)")
    parser.add_argument("--no-overview-plot", action="store_true", help="Skip saving overview_map.png")
    args = parser.parse_args()

    raw_dir = Path(args.raw_dir)
    if args.download or args.force_download:
        download_oxford_forest_sequence("evo", raw_dir=raw_dir, force=bool(args.force_download))

    convert_oxford_forest_sequence(
        seq_name="Evo (Oxford Dense Forests, Finland)",
        scene_type="oxford_forest_evo",
        sensor_name="Hesai XT-32",
        num_rings=32,
        raw_dir=raw_dir,
        out_dir=Path(args.out_dir),
        lidar_in_base=tuple(float(v) for v in args.lidar_offset),
        auto_calib_extrinsic=bool(args.auto_calib_extrinsic),
        az_bins=int(args.az_bins),
        sky_az_bins=int(args.sky_az_bins),
        s_min=float(args.s_min),
        s_max=float(args.s_max),
        # XT-32 vertical FoV is [-16°, +15°]: rays >= +3° or front >= -2° avoid ground & operator body
        sky_el_always_deg=3.0,
        sky_el_front_deg=-2.0,
        sky_front_az_deg=140.0,
        dedup_dual_return=not bool(args.keep_exact_duplicates),
        dedup_tol_m=float(args.dedup_tol),
        pose_stride=int(args.pose_stride),
        max_poses=args.max_poses,
        hit_subsample=int(args.hit_subsample),
        sky_subsample=int(args.sky_subsample),
        min_ring_spacing_deg=0.75,
        el_min_search=-18.0,
        el_max_search=18.0,
        # Evo spans ~190m along Y (south deep forest -> central zigzag -> north entry)
        region_axis="y",
        region_specs=[
            ("south_deep_conifer", "Southern deep coniferous stand"),
            ("central_zigzag_loops", "Central S-shape zigzag loop-closure zone"),
            ("north_forest_entry", "Northern forest entry & mixed stand"),
        ],
        save_overview=not bool(args.no_overview_plot),
    )


if __name__ == "__main__":
    main()
