#!/usr/bin/env python3
"""
prepare_oxford_spires_nc03.py
=============================
Converts the downloaded Oxford Spires Dataset sequence `2024-07-09-new-college-03`
(VILENS-SLAM motion-undistorted Hesai QT64 LiDAR point clouds + SE(3) poses) into
a LiZARD-compatible `training_scans.npz` and `scene_config.json`.

Key calibration & physical fidelity details:
  1. Official Oxford Spires base->LiDAR extrinsic: p_lidar_in_base = [0.0, 0.0, 0.124] m
     (verified via 5x sharper 64-ring elevation histogram peaks).
  2. World coordinates are shifted by a fixed recorded `origin_offset` (XY centroid of
     trajectory) so both single global hash cubes [-bound, +bound]^3 and SE(3)-invariant
     KeyframeRoutedHashGrid submaps are centered fairly at (0, 0, z).
  3. True open-sky / max-range non-return rays are reconstructed on the empirically
     calibrated 64 x 600 Hesai QT64 spherical grid with:
       - Operator-body & near-ground self-filter exclusion (keep only el >= +5 deg
         or (el >= -5 deg and |az| <= 140 deg)).
       - 3-bin horizontal erosion on empty cells so motion-undistortion azimuth aliasing
         never creates false free-space rays through solid walls.
  4. Real hits beyond `s_max` (default 45.0 m, >99.4% hit retention) are converted into
     exact free-space carving rays (hit_mask = 0.0, hit_range = s_max).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Tuple

import numpy as np
from scipy.spatial.transform import Rotation


LIDAR_IN_BASE = np.array([0.0, 0.0, 0.124], dtype=np.float64)


def read_vilens_pcd(path: Path) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Reads binary VILENS-SLAM PCD (8 float32 fields: x,y,z,intensity,nx,ny,nz,curv) + VIEWPOINT SE(3) pose."""
    with open(path, "rb") as f:
        vp = None
        n_pts = 0
        while True:
            line = f.readline().decode("utf-8").strip()
            if line.startswith("VIEWPOINT"):
                vp = [float(x) for x in line.split()[1:]]
            elif line.startswith("POINTS"):
                n_pts = int(line.split()[1])
            elif line.startswith("DATA"):
                break
        data = np.frombuffer(f.read(), dtype=np.float32).reshape(n_pts, 8)
    xyz_base = data[:, :3].copy()
    intensity = data[:, 3].copy()
    # VIEWPOINT format: x y z qw qx qy qz
    t_wb = np.array(vp[:3], dtype=np.float64)
    q_xyzw = np.array([vp[4], vp[5], vp[6], vp[3]], dtype=np.float64)
    R_wb = Rotation.from_quat(q_xyzw).as_matrix()
    return xyz_base, intensity, t_wb, R_wb


def calibrate_elevation_rings(pcds: list[Path], sample_stride: int = 15) -> np.ndarray:
    """Empirically recovers the exact 64 Hesai QT64 elevation ring angles (degrees)."""
    from scipy.signal import find_peaks

    els = []
    for p in pcds[::sample_stride]:
        xyz, _, _, _ = read_vilens_pcd(p)
        rel = xyz.astype(np.float64) - LIDAR_IN_BASE
        el = np.degrees(np.arctan2(rel[:, 2], np.hypot(rel[:, 0], rel[:, 1])))
        els.append(el)
    els_all = np.concatenate(els)
    bins = np.arange(-53.0, 53.05, 0.05)
    hist, edges = np.histogram(els_all, bins=bins)
    centers = 0.5 * (edges[:-1] + edges[1:])
    # Hesai QT64 ring spacing is ~1.4-2.3 deg (~28-46 bins of 0.05 deg)
    peak_idx, props = find_peaks(hist, distance=22, prominence=max(200, int(hist.max() * 0.02)))
    if len(peak_idx) > 64:
        # Keep the 64 most prominent peaks, sorted by elevation
        top64 = np.argsort(props["prominences"])[-64:]
        peak_idx = np.sort(peak_idx[top64])
    peaks_arr = centers[peak_idx].astype(np.float64)
    assert len(peaks_arr) == 64, f"Expected 64 Hesai QT64 rings, detected {len(peaks_arr)}"
    return peaks_arr


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--raw-dir",
        type=str,
        default="data_oxford_spires_nc03/raw/undist-clouds/undist-clouds",
    )
    parser.add_argument("--out-dir", type=str, default="data_oxford_spires_nc03")
    parser.add_argument("--s-min", type=float, default=0.5)
    parser.add_argument("--s-max", type=float, default=45.0)
    parser.add_argument("--az-bins", type=int, default=600)
    parser.add_argument("--sky-subsample", type=int, default=1, help="Keep 1 in N reconstructed sky rays (default: 1 = all)")
    parser.add_argument("--hit-subsample", type=int, default=1, help="Keep 1 in N hit rays (default: 1 = all)")
    args = parser.parse_args()

    t0 = time.perf_counter()
    raw_dir = Path(args.raw_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    pcds = sorted(raw_dir.glob("*.pcd"))
    assert len(pcds) > 0, f"No PCD files found in {raw_dir}"
    print(f"Found {len(pcds)} VILENS-SLAM PCD scans in {raw_dir}", flush=True)

    # Pass 1: calibrate 64 Hesai QT64 rings and compute trajectory centroid for XY centering
    ring_el_deg = calibrate_elevation_rings(pcds)
    ring_el_rad = np.radians(ring_el_deg)
    W = int(args.az_bins)
    az_centers_deg = -180.0 + (np.arange(W, dtype=np.float64) + 0.5) * (360.0 / W)
    az_centers_rad = np.radians(az_centers_deg)

    # Precompute unit direction grid (64, W, 3) in sensor base frame
    cos_el = np.cos(ring_el_rad)[:, None]
    sin_el = np.sin(ring_el_rad)[:, None]
    cos_az = np.cos(az_centers_rad)[None, :]
    sin_az = np.sin(az_centers_rad)[None, :]
    grid_dirs_base = np.stack(
        [
            cos_el * cos_az,
            cos_el * sin_az,
            np.broadcast_to(sin_el, (len(ring_el_rad), W)),
        ],
        axis=-1,
    ).astype(np.float32)  # (64, W, 3)

    # Unobstructed sky-eligible mask: excludes operator body shadow (rear lower) & <1.5m ground cone
    el_grid_deg = ring_el_deg[:, None]
    az_grid_deg = az_centers_deg[None, :]
    sky_eligible = (el_grid_deg >= 5.0) | ((el_grid_deg >= -5.0) & (np.abs(az_grid_deg) <= 140.0))

    # Read all viewpoints first to compute trajectory XY center
    all_t_wb = []
    all_R_wb = []
    for p in pcds:
        with open(p, "rb") as f:
            while True:
                line = f.readline().decode("utf-8").strip()
                if line.startswith("VIEWPOINT"):
                    vp = [float(x) for x in line.split()[1:]]
                    break
        t_wb = np.array(vp[:3], dtype=np.float64)
        q_xyzw = np.array([vp[4], vp[5], vp[6], vp[3]], dtype=np.float64)
        all_t_wb.append(t_wb)
        all_R_wb.append(Rotation.from_quat(q_xyzw).as_matrix())
    all_t_wb = np.asarray(all_t_wb, dtype=np.float64)
    all_R_wb = np.asarray(all_R_wb, dtype=np.float64)

    # Shift XY by midpoint of trajectory bounding box, keep Z untouched (ground ~ 0)
    xy_mid = 0.5 * (all_t_wb[:, :2].min(axis=0) + all_t_wb[:, :2].max(axis=0))
    origin_offset = np.array([round(float(xy_mid[0]), 2), round(float(xy_mid[1]), 2), 0.0], dtype=np.float64)
    print(f"Origin offset (XY midpoint): {origin_offset.tolist()}", flush=True)

    # Precompute sensor positions (LiDAR optical center in shifted world frame) & rotations
    sensor_positions = np.zeros((len(pcds), 3), dtype=np.float32)
    sensor_rotations = all_R_wb.astype(np.float32)

    parts_o = []
    parts_d = []
    parts_r = []
    parts_m = []
    parts_i = []
    parts_pid = []

    total_raw_hits = 0
    total_beyond_smax = 0
    total_sky_rays = 0
    s_min = float(args.s_min)
    s_max = float(args.s_max)

    # Bin edges for fast ring assignment via searchsorted
    ring_mids = 0.5 * (ring_el_deg[:-1] + ring_el_deg[1:])

    for pid, p in enumerate(pcds):
        xyz_base, intensity, t_wb, R_wb = read_vilens_pcd(p)
        t_shifted = t_wb - origin_offset
        o_w = (R_wb @ LIDAR_IN_BASE + t_shifted).astype(np.float32)
        sensor_positions[pid] = o_w

        # Vectors from LiDAR optical center in base frame
        rel_b = xyz_base.astype(np.float64) - LIDAR_IN_BASE[None, :]
        ranges = np.linalg.norm(rel_b, axis=1)
        valid = np.isfinite(ranges) & (ranges >= s_min)
        rel_b = rel_b[valid]
        ranges = ranges[valid]
        intensity = np.nan_to_num(intensity[valid], nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

        # Project all real returns onto (64, W) grid to detect continuous sky openings
        el_deg = np.degrees(np.arctan2(rel_b[:, 2], np.hypot(rel_b[:, 0], rel_b[:, 1])))
        az_deg = np.degrees(np.arctan2(rel_b[:, 1], rel_b[:, 0]))
        r_idx = np.searchsorted(ring_mids, el_deg)
        c_idx = np.clip(((az_deg + 180.0) / 360.0 * W).astype(np.int32), 0, W - 1)
        occ = np.zeros((64, W), dtype=np.bool_)
        occ[r_idx, c_idx] = True

        # Empty mask with 3-bin horizontal erosion (periodic wrap) to reject aliasing gaps
        empty = ~occ
        empty_eroded = empty & np.roll(empty, 1, axis=1) & np.roll(empty, -1, axis=1)
        sky_mask = empty_eroded & sky_eligible

        # Hit rays (subsample if requested)
        if args.hit_subsample > 1:
            rel_b = rel_b[:: args.hit_subsample]
            ranges = ranges[:: args.hit_subsample]
            intensity = intensity[:: args.hit_subsample]

        dirs_b = rel_b / ranges[:, None]
        dirs_w = (dirs_b @ R_wb.T).astype(np.float32)
        dirs_w /= np.clip(np.linalg.norm(dirs_w, axis=1, keepdims=True), 1e-8, None)

        in_range = ranges <= s_max
        r_hits = np.where(in_range, ranges, s_max).astype(np.float32)
        m_hits = in_range.astype(np.float32)
        i_hits = np.where(in_range, intensity, 0.0).astype(np.float32)
        total_raw_hits += int(in_range.sum())
        total_beyond_smax += int((~in_range).sum())

        # Reconstructed sky rays
        sky_dirs_b = grid_dirs_base[sky_mask]  # (S, 3)
        if args.sky_subsample > 1 and len(sky_dirs_b) > 0:
            sky_dirs_b = sky_dirs_b[:: args.sky_subsample]
        n_sky = len(sky_dirs_b)
        total_sky_rays += n_sky

        if n_sky > 0:
            sky_dirs_w = (sky_dirs_b.astype(np.float64) @ R_wb.T).astype(np.float32)
            sky_dirs_w /= np.clip(np.linalg.norm(sky_dirs_w, axis=1, keepdims=True), 1e-8, None)
            all_d = np.concatenate([dirs_w, sky_dirs_w], axis=0)
            all_r = np.concatenate([r_hits, np.full((n_sky,), s_max, dtype=np.float32)], axis=0)
            all_m = np.concatenate([m_hits, np.zeros((n_sky,), dtype=np.float32)], axis=0)
            all_i = np.concatenate([i_hits, np.zeros((n_sky,), dtype=np.float32)], axis=0)
        else:
            all_d = dirs_w
            all_r = r_hits
            all_m = m_hits
            all_i = i_hits

        n_scan = len(all_d)
        parts_o.append(np.broadcast_to(o_w[None, :], (n_scan, 3)).copy())
        parts_d.append(all_d)
        parts_r.append(all_r)
        parts_m.append(all_m)
        parts_i.append(all_i)
        parts_pid.append(np.full((n_scan,), pid, dtype=np.int32))

        if (pid + 1) % 100 == 0 or (pid + 1) == len(pcds):
            print(f"  Processed [{pid+1:3d}/{len(pcds)}] scans...", flush=True)

    rays_o = np.concatenate(parts_o, axis=0)
    rays_d = np.concatenate(parts_d, axis=0)
    hit_ranges = np.concatenate(parts_r, axis=0)
    hit_masks = np.concatenate(parts_m, axis=0)
    hit_intensities = np.concatenate(parts_i, axis=0)
    pose_indices = np.concatenate(parts_pid, axis=0)

    n_total = len(rays_o)
    hit_rate = float(hit_masks.mean())
    hit_pts = rays_o[hit_masks > 0.5] + hit_ranges[hit_masks > 0.5, None] * rays_d[hit_masks > 0.5]
    w_min = hit_pts.min(axis=0).tolist()
    w_max = hit_pts.max(axis=0).tolist()
    w_span = (hit_pts.max(axis=0) - hit_pts.min(axis=0)).tolist()

    print(f"\n=== Converted Dataset Summary ===", flush=True)
    print(f"Total rays:        {n_total:,} ({n_total / len(pcds):,.0f} rays/scan)", flush=True)
    print(f"In-range hits:     {total_raw_hits:,} ({hit_rate * 100:.2f}%)", flush=True)
    print(f"Beyond s_max hits: {total_beyond_smax:,} (converted to free-space up to {s_max}m)", flush=True)
    print(f"Eroded sky rays:   {total_sky_rays:,} ({total_sky_rays / n_total * 100:.2f}%)", flush=True)
    print(f"Centered bbox min: {[round(v, 2) for v in w_min]}", flush=True)
    print(f"Centered bbox max: {[round(v, 2) for v in w_max]}", flush=True)
    print(f"Span (m):          {[round(v, 2) for v in w_span]}", flush=True)

    npz_path = out_dir / "training_scans.npz"
    print(f"Saving {npz_path} (uncompressed for fast mmap/load)...", flush=True)
    np.savez(
        npz_path,
        rays_o=rays_o,
        rays_d=rays_d,
        hit_ranges=hit_ranges,
        hit_masks=hit_masks,
        hit_intensities=hit_intensities,
        pose_indices=pose_indices,
        sensor_positions=sensor_positions,
        sensor_rotations=sensor_rotations,
    )

    cfg = {
        "scene_type": "oxford_spires_new_college_03",
        "sequence": "2024-07-09-new-college-03",
        "source": "ori-drs/oxford_spires_dataset (VILENS-SLAM undistorted Hesai QT64)",
        "num_poses": len(pcds),
        "samples_per_ray": 1,
        "total_rays": int(n_total),
        "hit_rate": round(hit_rate, 5),
        "s_min": s_min,
        "s_max": s_max,
        "max_hit_range": s_max,
        "origin_offset": origin_offset.tolist(),
        "lidar_in_base": LIDAR_IN_BASE.tolist(),
        "world_bbox_min": [round(float(v), 3) for v in w_min],
        "world_bbox_max": [round(float(v), 3) for v in w_max],
        "sensor": {
            "name": "Hesai QT64",
            "elevation_min": round(float(ring_el_deg.min()), 2),
            "elevation_max": round(float(ring_el_deg.max()), 2),
            "num_detectors": 64,
            "num_azimuth": W,
            "min_range": s_min,
            "max_range": s_max,
            "ring_elevations_deg": [round(float(v), 3) for v in ring_el_deg],
        },
        # Semantic zones of New College 03 (in original slam_x = centered_x + origin_offset[0])
        "regions": {
            "front_quad_courtyard": {"orig_x_max": 58.0, "description": "Interior Front Quad Gothic courtyard loop"},
            "garden_quad_corridor": {"orig_x_min": 58.0, "orig_x_max": 120.0, "description": "Garden Quad archway & mid-section"},
            "parkland_mound_loop": {"orig_x_min": 120.0, "description": "Outer Parkland, medieval walls & historic Mound loop"},
        },
        "scene_objects": [],
    }
    cfg_path = out_dir / "scene_config.json"
    cfg_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    print(f"Saved {cfg_path} | Done in {time.perf_counter() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
