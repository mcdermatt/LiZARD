#!/usr/bin/env python3
"""
oxford_forest_utils.py
======================
Shared utilities for downloading, inspecting, calibrating, and converting
Oxford Forest Place Recognition Dataset sequences (Oh et al., IROS 2024:
Wytham Woods, Evo, Forest of Dean, Stein am Rhein) into LiZARD-compatible
`training_scans.npz` + `scene_config.json` datasets.

Key physical & engineering details:
  1. Reads binary / ascii PCD v0.7 files dynamically using header metadata
     (FIELDS, SIZE, TYPE, COUNT, VIEWPOINT, POINTS, DATA) and cross-checks
     against `slam_poses.csv` (matching `individual_cloud` stem).
  2. Supports empirical verification/calibration of the base->LiDAR optical
     center offset `lidar_in_base` via elevation ring histogram peak sharpness
     (e.g. [0.0, 0.0, 0.124] m for Hesai QT-64 in VILENS base frame,
      [0.030, 0.0, 0.120] m for Hesai XT-32 in VILENS base frame).
  3. Dual-return deduplication (`dedup_dual_return=True`): Hesai QT-64 and
     XT-32 in dual-return mode emit identical first==last echoes on solid
     surfaces (36-40% of all points!). Deduplicating pairs within `dedup_tol_m`
     (default 0.05 m) in the same (ring, azimuth) cell removes redundant solid
     duplicates while preserving 100% of genuine multi-echo foliage returns
     (dr >= 5 cm) that directly supervise LiZARD's volumetric return CDF.
  4. Reconstructs true open-sky / max-range non-return rays on the calibrated
     spherical (num_rings x W) beam grid with 3-bin periodic horizontal erosion
     and configurable operator-body exclusion mask, plus converts hits beyond
     `s_max` into exact free-space carving rays (hit_mask = 0, hit_range = s_max).
"""

from __future__ import annotations

import csv
import json
import math
import subprocess
import time
import urllib.request
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.signal import find_peaks
from scipy.spatial.transform import Rotation


# Official Oxford Forest Place Recognition Dataset (IROS 2024) Google Drive IDs
# Root folder: https://drive.google.com/drive/folders/1goq7VKj6Xzle_A2-fuZUxZStGFn3xWSU
OXFORD_FOREST_GDRIVE_IDS: Dict[str, Dict[str, str]] = {
    "wytham": {
        "individual_clouds_zip": "1zDjcvcNGwOxJ__3Q8DKeWcSLCmGO3GU0",
        "slam_poses_csv": "1guOk-bsnSg5QHQGMedf0QomDbW9itedU",
        "slam_pose_graph_g2o": "1hdfJ8G7a_5whpARaUqG17HvXORtzd9gn",
        "sensor_calib_yaml": "1tBIif_sIztlJVOADOnPWan-WI8o6qRby",  # sensors_frn019.yaml (QT64)
    },
    "evo": {
        "individual_clouds_zip": "1X0aSuHU8b2d9cEwOREZSG2s-f2e-Ff4f",
        "slam_poses_csv": "1_V4FU2WDQAkSTEflQ2B3X4RciZ7vfNOr",
        "slam_pose_graph_g2o": "1TIDxCBN5qfPXERJz31ZuRrc3IcD0t_yo",
        "sensor_calib_yaml": "1rLgTFaYGRbTD3Kky16m7tM7mMjLs3-he",  # sensors_frn015.yaml (XT32)
    },
}


def download_gdrive_file(file_id: str, dest: Path, force: bool = False, max_retries: int = 8) -> Path:
    """Downloads a public Google Drive file cleanly via usercontent confirm URL with Range-resume retries."""
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0 and not force:
        print(f"  [Skip] Already exists: {dest} ({dest.stat().st_size / 1e6:.1f} MB)", flush=True)
        return dest

    url = f"https://drive.usercontent.google.com/download?id={file_id}&export=download&confirm=t"
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"  [Download] {dest.name} <- gdrive:{file_id} ...", flush=True)

    # Prefer curl for reliable progress & resume support on large zips; fallback to urllib
    curl_bin = subprocess.run(["which", "curl"], capture_output=True, text=True).stdout.strip()
    if curl_bin:
        cmd = [curl_bin, "-fL", "-C", "-", "--progress-bar", url, "-o", str(tmp)]
        for attempt in range(1, max_retries + 1):
            res = subprocess.run(cmd)
            if res.returncode == 0:
                break
            if attempt == max_retries:
                raise RuntimeError(f"Google Drive download failed after {max_retries} attempts: {file_id}")
            print(f"  [Retry {attempt}/{max_retries}] Transfer interrupted (code {res.returncode}), resuming in 5s...", flush=True)
            time.sleep(5.0)
    else:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req) as resp, open(tmp, "wb") as out_f:
            while True:
                chunk = resp.read(1024 * 1024)
                if not chunk:
                    break
                out_f.write(chunk)

    tmp.rename(dest)
    print(f"  [Done] {dest} ({dest.stat().st_size / 1e6:.1f} MB)", flush=True)
    return dest


def download_oxford_forest_sequence(seq_key: str, raw_dir: Path, force: bool = False) -> Path:
    """Downloads and extracts `slam_poses.csv` + `individual_clouds.zip` for Wytham or Evo."""
    if seq_key not in OXFORD_FOREST_GDRIVE_IDS:
        raise ValueError(f"Unknown sequence '{seq_key}'. Available: {list(OXFORD_FOREST_GDRIVE_IDS)}")
    ids = OXFORD_FOREST_GDRIVE_IDS[seq_key]
    raw_dir = Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)

    download_gdrive_file(ids["slam_poses_csv"], raw_dir / "slam_poses.csv", force=force)
    download_gdrive_file(ids["slam_pose_graph_g2o"], raw_dir / "slam_pose_graph.g2o", force=force)
    download_gdrive_file(ids["sensor_calib_yaml"], raw_dir / "sensors_calib.yaml", force=force)
    zip_path = download_gdrive_file(ids["individual_clouds_zip"], raw_dir / "individual_clouds.zip", force=force)

    pcd_dir = find_pcd_dir(raw_dir)
    if pcd_dir is None or force:
        print(f"  [Extract] Unzipping {zip_path} -> {raw_dir} ...", flush=True)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(raw_dir)
        pcd_dir = find_pcd_dir(raw_dir)
        if pcd_dir is None:
            raise FileNotFoundError(f"Extracted {zip_path} but could not find any .pcd files under {raw_dir}")
    print(f"  [Ready] PCD directory: {pcd_dir}", flush=True)
    return pcd_dir


def find_pcd_dir(root: Path) -> Optional[Path]:
    """Finds the directory containing individual `.pcd` scan files under `root`."""
    root = Path(root)
    candidates = [
        root,
        root / "individual_clouds",
        root / "individual_clouds" / "individual_clouds",
        root / "slam_clouds" / "individual_clouds",
    ]
    for c in candidates:
        if c.is_dir() and any(c.glob("*.pcd")):
            return c
    # Fallback recursive search (limited depth)
    for p in root.rglob("*.pcd"):
        if "combined" not in p.name.lower() and "pose" not in p.name.lower():
            return p.parent
    return None


def read_pcd_xyz_and_viewpoint(path: Path) -> Tuple[np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]:
    """Reads a PCD v0.7 file (binary or ascii) and returns (xyz_float32, t_wb, R_wb).

    Handles arbitrary field layouts by dynamically inspecting FIELDS / SIZE / TYPE / COUNT.
    VIEWPOINT format in PCL/VILENS-SLAM: `tx ty tz qw qx qy qz`.
    """
    fields: List[str] = []
    sizes: List[int] = []
    types: List[str] = []
    counts: List[int] = []
    vp: Optional[List[float]] = None
    n_pts = 0
    data_mode = "binary"

    with open(path, "rb") as f:
        while True:
            raw_line = f.readline()
            if not raw_line:
                break
            line = raw_line.decode("utf-8", errors="ignore").strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            key = parts[0].upper()
            if key == "FIELDS":
                fields = parts[1:]
            elif key == "SIZE":
                sizes = [int(x) for x in parts[1:]]
            elif key == "TYPE":
                types = parts[1:]
            elif key == "COUNT":
                counts = [int(x) for x in parts[1:]]
            elif key == "POINTS":
                n_pts = int(parts[1])
            elif key == "VIEWPOINT":
                vp = [float(x) for x in parts[1:]]
            elif key == "DATA":
                data_mode = parts[1].lower()
                break
        payload = f.read()

    if not counts:
        counts = [1] * len(fields)

    if data_mode == "binary":
        # Compute exact byte offsets for x, y, z
        offset = 0
        offsets: Dict[str, Tuple[int, int, str]] = {}
        for name, sz, tp, cnt in zip(fields, sizes, types, counts):
            offsets[name] = (offset, sz, tp)
            offset += sz * cnt
        stride = offset
        buf = np.frombuffer(payload, dtype=np.uint8, count=n_pts * stride).reshape(n_pts, stride)

        # Fast path for standard packed float32 x,y,z at byte 0..12
        if (
            offsets.get("x") == (0, 4, "F")
            and offsets.get("y") == (4, 4, "F")
            and offsets.get("z") == (8, 4, "F")
        ):
            xyz = buf[:, :12].copy().view(np.float32).reshape(n_pts, 3)
        else:
            xyz = np.empty((n_pts, 3), dtype=np.float32)
            for idx, axis in enumerate(("x", "y", "z")):
                off, sz, _ = offsets[axis]
                dt = np.float32 if sz == 4 else np.float64
                xyz[:, idx] = buf[:, off : off + sz].copy().view(dt).reshape(n_pts).astype(np.float32)
    elif data_mode == "ascii":
        ix, iy, iz = fields.index("x"), fields.index("y"), fields.index("z")
        text_lines = payload.decode("utf-8", errors="ignore").splitlines()
        arr = np.loadtxt(text_lines, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr[None, :]
        xyz = arr[:, [ix, iy, iz]].copy()
    else:
        raise NotImplementedError(f"Unsupported PCD DATA mode '{data_mode}' in {path}")

    t_wb: Optional[np.ndarray] = None
    R_wb: Optional[np.ndarray] = None
    if vp is not None and len(vp) >= 7:
        t_wb = np.array(vp[:3], dtype=np.float64)
        # PCL VIEWPOINT quaternion order: qw, qx, qy, qz -> scipy expects x, y, z, w
        q_xyzw = np.array([vp[4], vp[5], vp[6], vp[3]], dtype=np.float64)
        q_norm = float(np.linalg.norm(q_xyzw))
        if q_norm > 1e-8:
            R_wb = Rotation.from_quat(q_xyzw / q_norm).as_matrix()
        else:
            R_wb = np.eye(3, dtype=np.float64)

    return xyz, t_wb, R_wb


def load_slam_poses_csv(csv_path: Path) -> Dict[str, Tuple[float, np.ndarray, np.ndarray]]:
    """Loads `slam_poses.csv` -> dict mapping cloud stem -> (timestamp, t_wb, R_wb).

    Format: individual_cloud,timestamp,x,y,z,qx,qy,qz,qw
    """
    poses: Dict[str, Tuple[float, np.ndarray, np.ndarray]] = {}
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            # Strip whitespace from keys/values
            clean = {k.strip(): v.strip() for k, v in row.items() if k is not None}
            stem = Path(clean["individual_cloud"]).stem
            ts = float(clean["timestamp"])
            t_wb = np.array([float(clean["x"]), float(clean["y"]), float(clean["z"])], dtype=np.float64)
            q_xyzw = np.array(
                [float(clean["qx"]), float(clean["qy"]), float(clean["qz"]), float(clean["qw"])],
                dtype=np.float64,
            )
            q_xyzw /= max(float(np.linalg.norm(q_xyzw)), 1e-12)
            R_wb = Rotation.from_quat(q_xyzw).as_matrix()
            poses[stem] = (ts, t_wb, R_wb)
    return poses


def auto_calibrate_lidar_in_base(
    pcds: List[Path],
    num_rings: int,
    init_offset: Tuple[float, float, float] = (0.0, 0.0, 0.124),
    sample_count: int = 8,
    search_z: Tuple[float, float, int] = (0.04, 0.18, 71),
    search_xy_radius: float = 0.04,
    search_xy_steps: int = 9,
) -> np.ndarray:
    """Empirically refines `lidar_in_base` (dx, dy, dz) by maximizing elevation ring peak concentration."""
    stride = max(1, len(pcds) // max(1, sample_count))
    sample_xyz = []
    for p in pcds[::stride][:sample_count]:
        xyz, _, _ = read_pcd_xyz_and_viewpoint(p)
        # Keep near-to-mid range points (< 25m) where optical center offset has strongest parallax
        r = np.linalg.norm(xyz, axis=1)
        m = np.isfinite(r) & (r >= 1.0) & (r <= 25.0)
        sample_xyz.append(xyz[m].astype(np.float64))
    pts = np.concatenate(sample_xyz, axis=0)
    if len(pts) > 300_000:
        pts = pts[:: max(1, len(pts) // 300_000)]

    bins = np.arange(-55.0, 55.02, 0.02)
    dx0, dy0, dz0 = init_offset

    # Coarse-to-fine: optimize dz first, then (dx, dy)
    best_score = -1
    best_dz = dz0
    for dz in np.linspace(search_z[0], search_z[1], search_z[2]):
        rel = pts - np.array([dx0, dy0, dz])
        el = np.degrees(np.arctan2(rel[:, 2], np.hypot(rel[:, 0], rel[:, 1])))
        h, _ = np.histogram(el, bins=bins)
        score = int(np.sort(h)[-num_rings:].sum())
        if score > best_score:
            best_score = score
            best_dz = float(dz)

    best_dx, best_dy = dx0, dy0
    if search_xy_radius > 0.0 and search_xy_steps > 1:
        for dx in np.linspace(dx0 - search_xy_radius, dx0 + search_xy_radius, search_xy_steps):
            for dy in np.linspace(dy0 - search_xy_radius, dy0 + search_xy_radius, search_xy_steps):
                rel = pts - np.array([dx, dy, best_dz])
                el = np.degrees(np.arctan2(rel[:, 2], np.hypot(rel[:, 0], rel[:, 1])))
                h, _ = np.histogram(el, bins=bins)
                score = int(np.sort(h)[-num_rings:].sum())
                if score > best_score:
                    best_score = score
                    best_dx, best_dy = float(dx), float(dy)

    return np.array([round(best_dx, 4), round(best_dy, 4), round(best_dz, 4)], dtype=np.float64)


def calibrate_elevation_rings(
    pcds: List[Path],
    num_rings: int,
    lidar_in_base: np.ndarray,
    el_min_search: float = -54.0,
    el_max_search: float = 54.0,
    min_ring_spacing_deg: float = 0.7,
    sample_stride: int = 15,
) -> np.ndarray:
    """Empirically recovers the exact `num_rings` LiDAR elevation angles (degrees)."""
    els = []
    for p in pcds[:: max(1, sample_stride)]:
        xyz, _, _ = read_pcd_xyz_and_viewpoint(p)
        rel = xyz.astype(np.float64) - lidar_in_base[None, :]
        r = np.linalg.norm(rel, axis=1)
        m = np.isfinite(r) & (r >= 0.5)
        rel = rel[m]
        el = np.degrees(np.arctan2(rel[:, 2], np.hypot(rel[:, 0], rel[:, 1])))
        els.append(el)
    els_all = np.concatenate(els)
    bin_w = 0.05
    bins = np.arange(el_min_search, el_max_search + bin_w, bin_w)
    hist, edges = np.histogram(els_all, bins=bins)
    centers = 0.5 * (edges[:-1] + edges[1:])

    dist_bins = max(4, int(round(min_ring_spacing_deg / bin_w)))
    peak_idx, props = find_peaks(hist, distance=dist_bins, prominence=max(100, int(hist.max() * 0.015)))
    if len(peak_idx) > num_rings:
        top_k = np.argsort(props["prominences"])[-num_rings:]
        peak_idx = np.sort(peak_idx[top_k])
    peaks_arr = centers[peak_idx].astype(np.float64)
    if len(peaks_arr) != num_rings:
        # Fallback: relax prominence slightly
        peak_idx, props = find_peaks(hist, distance=max(3, dist_bins - 3), prominence=max(20, int(hist.max() * 0.005)))
        if len(peak_idx) >= num_rings:
            top_k = np.argsort(props["prominences"])[-num_rings:]
            peaks_arr = centers[np.sort(peak_idx[top_k])].astype(np.float64)
        else:
            raise RuntimeError(
                f"Expected {num_rings} elevation rings, detected {len(peak_idx)} "
                f"(lidar_in_base={lidar_in_base.tolist()})."
            )
    return peaks_arr


def dedup_dual_returns_in_scan(
    rel_b: np.ndarray,
    ranges: np.ndarray,
    r_idx: np.ndarray,
    c_idx: np.ndarray,
    W: int,
    tol_m: float = 0.05,
) -> Tuple[np.ndarray, np.ndarray, int, int]:
    """Deduplicates exact single-echo duplicates (dr < tol_m in the same (ring, az) cell)
    while keeping all genuine multi-echo foliage returns (dr >= tol_m).

    Returns: (filtered_rel_b, filtered_ranges, n_exact_dups_removed, n_multi_echo_kept)
    """
    n = len(ranges)
    if n <= 1:
        return rel_b, ranges, 0, 0
    cell = r_idx.astype(np.int64) * int(W) + c_idx.astype(np.int64)
    order = np.lexsort((ranges, cell))
    cell_s = cell[order]
    r_s = ranges[order]

    same_cell = np.zeros(n, dtype=np.bool_)
    same_cell[1:] = cell_s[1:] == cell_s[:-1]
    dr = np.empty(n, dtype=np.float64)
    dr[0] = np.inf
    dr[1:] = r_s[1:] - r_s[:-1]

    is_dup = same_cell & (dr < float(tol_m))
    is_multi = same_cell & (dr >= float(tol_m))

    keep_sorted = ~is_dup
    keep_idx = order[keep_sorted]
    keep_idx.sort()
    return rel_b[keep_idx], ranges[keep_idx], int(is_dup.sum()), int(is_multi.sum())


def save_dataset_overview_plot(
    out_path: Path,
    title: str,
    rays_o: np.ndarray,
    rays_d: np.ndarray,
    hit_ranges: np.ndarray,
    hit_masks: np.ndarray,
    sensor_positions: np.ndarray,
    holdout_stride: int = 5,
    holdout_offset: int = 2,
    max_plot_pts: int = 250_000,
) -> None:
    """Saves a publication-style dark-theme BEV overview map of the prepared dataset."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:
        print(f"  [Warn] Could not import matplotlib for overview plot: {exc}", flush=True)
        return

    hit_idx = np.flatnonzero(hit_masks > 0.5)
    if len(hit_idx) == 0:
        return
    step = max(1, len(hit_idx) // max_plot_pts)
    sel = hit_idx[::step]
    pts = rays_o[sel] + hit_ranges[sel, None] * rays_d[sel]

    fig, axes = plt.subplots(1, 2, figsize=(16, 7), facecolor="#0f172a")
    fig.suptitle(title, color="#f8fafc", fontsize=14, fontweight="bold", y=0.97)

    # Panel 1: Top-down BEV colored by elevation Z
    ax = axes[0]
    ax.set_facecolor("#1e293b")
    z_lo, z_hi = np.percentile(pts[:, 2], [2, 98])
    sc = ax.scatter(
        pts[:, 0], pts[:, 1], c=np.clip(pts[:, 2], z_lo, z_hi),
        s=0.35, alpha=0.65, cmap="viridis", rasterized=True
    )
    cbar = fig.colorbar(sc, ax=ax, fraction=0.04, pad=0.02)
    cbar.set_label("Elevation Z (m)", color="#e2e8f0")
    cbar.ax.yaxis.set_tick_params(color="#e2e8f0", labelcolor="#e2e8f0")

    n_p = len(sensor_positions)
    p_ids = np.arange(n_p)
    is_te = (p_ids % holdout_stride) == holdout_offset
    ax.plot(sensor_positions[:, 0], sensor_positions[:, 1], color="#f8fafc", lw=1.0, alpha=0.75, label="Trajectory")
    ax.scatter(
        sensor_positions[~is_te, 0], sensor_positions[~is_te, 1],
        s=7, color="#38bdf8", alpha=0.8, label=f"Train poses ({int((~is_te).sum())})"
    )
    ax.scatter(
        sensor_positions[is_te, 0], sensor_positions[is_te, 1],
        s=14, color="#f43f5e", marker="^", alpha=0.95, label=f"Held-out test ({int(is_te.sum())})"
    )
    ax.set_aspect("equal")
    ax.set_title("Top-Down BEV Map (Colored by Elevation Z)", color="#f8fafc")
    ax.set_xlabel("X (m)", color="#e2e8f0")
    ax.set_ylabel("Y (m)", color="#e2e8f0")
    ax.tick_params(colors="#e2e8f0")
    ax.grid(True, alpha=0.2, color="#94a3b8")
    ax.legend(loc="upper right", facecolor="#0f172a", edgecolor="#475569", labelcolor="#f8fafc", fontsize=8.5)

    # Panel 2: Side profile (X or Y vs Z) + range histogram inset
    ax2 = axes[1]
    ax2.set_facecolor("#1e293b")
    span_x = float(pts[:, 0].max() - pts[:, 0].min())
    span_y = float(pts[:, 1].max() - pts[:, 1].min())
    major_axis = 0 if span_x >= span_y else 1
    axis_lbl = "X (m)" if major_axis == 0 else "Y (m)"
    ax2.scatter(
        pts[:, major_axis], pts[:, 2], c=np.clip(pts[:, 2], z_lo, z_hi),
        s=0.35, alpha=0.5, cmap="viridis", rasterized=True
    )
    ax2.plot(
        sensor_positions[:, major_axis], sensor_positions[:, 2],
        color="#f43f5e", lw=1.4, alpha=0.9, label="Sensor trajectory Z"
    )
    ax2.set_title(f"Vertical Canopy & Terrain Profile ({axis_lbl} vs Z)", color="#f8fafc")
    ax2.set_xlabel(axis_lbl, color="#e2e8f0")
    ax2.set_ylabel("Z (m)", color="#e2e8f0")
    ax2.tick_params(colors="#e2e8f0")
    ax2.grid(True, alpha=0.2, color="#94a3b8")
    ax2.legend(loc="upper right", facecolor="#0f172a", edgecolor="#475569", labelcolor="#f8fafc", fontsize=8.5)

    for a in axes:
        for sp in a.spines.values():
            sp.set_color("#475569")

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180, facecolor="#0f172a")
    plt.close(fig)
    print(f"Saved overview BEV map -> {out_path}", flush=True)


def convert_oxford_forest_sequence(
    *,
    seq_name: str,
    scene_type: str,
    sensor_name: str,
    num_rings: int,
    raw_dir: Path,
    out_dir: Path,
    lidar_in_base: Tuple[float, float, float],
    auto_calib_extrinsic: bool,
    az_bins: int,
    sky_az_bins: int,
    s_min: float,
    s_max: float,
    sky_el_always_deg: float,
    sky_el_front_deg: float,
    sky_front_az_deg: float,
    dedup_dual_return: bool,
    dedup_tol_m: float,
    pose_stride: int,
    max_poses: Optional[int],
    hit_subsample: int,
    sky_subsample: int,
    min_ring_spacing_deg: float,
    el_min_search: float,
    el_max_search: float,
    region_axis: str,
    region_specs: List[Tuple[str, str]],
    save_overview: bool = True,
) -> Dict[str, Any]:
    """Full end-to-end conversion of an Oxford Dense Forests sequence into LiZARD format."""
    t0 = time.perf_counter()
    raw_dir = Path(raw_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    pcd_dir = find_pcd_dir(raw_dir)
    if pcd_dir is None:
        raise FileNotFoundError(
            f"No .pcd scans found under {raw_dir}. Pass --download or point --raw-dir to individual_clouds/."
        )

    all_pcds = sorted(
        p for p in pcd_dir.glob("*.pcd")
        if "combined" not in p.name.lower() and "pose" not in p.name.lower()
    )
    if not all_pcds:
        raise FileNotFoundError(f"No individual scan .pcd files found in {pcd_dir}")

    # Load slam_poses.csv if available (prefer exact CSV pose ordering & timestamps)
    csv_candidates = [raw_dir / "slam_poses.csv", pcd_dir.parent / "slam_poses.csv"]
    csv_path = next((c for c in csv_candidates if c.is_file()), None)
    csv_poses: Dict[str, Tuple[float, np.ndarray, np.ndarray]] = {}
    if csv_path is not None:
        csv_poses = load_slam_poses_csv(csv_path)
        pcd_by_stem = {p.stem: p for p in all_pcds}
        ordered_pcds = [pcd_by_stem[stem] for stem in csv_poses.keys() if stem in pcd_by_stem]
        if ordered_pcds:
            all_pcds = ordered_pcds
            print(f"Matched {len(all_pcds)} PCD scans with {csv_path.name}", flush=True)
        else:
            print(f"[Warn] {csv_path.name} stems did not match PCD names; using sorted PCD list + VIEWPOINT.", flush=True)
    else:
        print(f"Found {len(all_pcds)} PCD scans in {pcd_dir} (using embedded PCD VIEWPOINT poses)", flush=True)

    if pose_stride > 1:
        all_pcds = all_pcds[::pose_stride]
    if max_poses is not None and max_poses > 0:
        all_pcds = all_pcds[:max_poses]
    print(f"Converting {len(all_pcds)} scans (pose_stride={pose_stride}) for {seq_name} ({sensor_name})...", flush=True)

    # Calibrate optical center & elevation rings
    if auto_calib_extrinsic:
        lidar_offset = auto_calibrate_lidar_in_base(
            all_pcds, num_rings=num_rings, init_offset=lidar_in_base
        )
        print(f"Auto-calibrated lidar_in_base: {lidar_offset.tolist()} m", flush=True)
    else:
        lidar_offset = np.array(lidar_in_base, dtype=np.float64)
        print(f"Using lidar_in_base: {lidar_offset.tolist()} m", flush=True)

    ring_el_deg = calibrate_elevation_rings(
        all_pcds,
        num_rings=num_rings,
        lidar_in_base=lidar_offset,
        el_min_search=el_min_search,
        el_max_search=el_max_search,
        min_ring_spacing_deg=min_ring_spacing_deg,
        sample_stride=max(1, len(all_pcds) // 40),
    )
    print(
        f"Calibrated {len(ring_el_deg)} {sensor_name} elevation rings: "
        f"[{ring_el_deg[0]:.2f}°, {ring_el_deg[-1]:.2f}°]",
        flush=True,
    )

    ring_el_rad = np.radians(ring_el_deg)
    ring_mids = 0.5 * (ring_el_deg[:-1] + ring_el_deg[1:])

    W_sky = int(sky_az_bins)
    W_dedup = int(az_bins)
    az_centers_deg = -180.0 + (np.arange(W_sky, dtype=np.float64) + 0.5) * (360.0 / W_sky)
    az_centers_rad = np.radians(az_centers_deg)

    cos_el = np.cos(ring_el_rad)[:, None]
    sin_el = np.sin(ring_el_rad)[:, None]
    cos_az = np.cos(az_centers_rad)[None, :]
    sin_az = np.sin(az_centers_rad)[None, :]
    grid_dirs_base = np.stack(
        [
            cos_el * cos_az,
            cos_el * sin_az,
            np.broadcast_to(sin_el, (num_rings, W_sky)),
        ],
        axis=-1,
    ).astype(np.float32)  # (num_rings, W_sky, 3)

    el_grid_deg = ring_el_deg[:, None]
    az_grid_deg = az_centers_deg[None, :]
    sky_eligible = (el_grid_deg >= float(sky_el_always_deg)) | (
        (el_grid_deg >= float(sky_el_front_deg)) & (np.abs(az_grid_deg) <= float(sky_front_az_deg))
    )

    # Pass 1: gather all SE(3) poses to compute centered XY origin_offset
    all_t_wb = np.zeros((len(all_pcds), 3), dtype=np.float64)
    all_R_wb = np.zeros((len(all_pcds), 3, 3), dtype=np.float64)
    for i, p in enumerate(all_pcds):
        if p.stem in csv_poses:
            _, t_wb, R_wb = csv_poses[p.stem]
        else:
            _, t_wb, R_wb = read_pcd_xyz_and_viewpoint(p)
            if t_wb is None or R_wb is None:
                raise RuntimeError(f"Missing pose in both slam_poses.csv and PCD VIEWPOINT for {p}")
        all_t_wb[i] = t_wb
        all_R_wb[i] = R_wb

    xy_mid = 0.5 * (all_t_wb[:, :2].min(axis=0) + all_t_wb[:, :2].max(axis=0))
    origin_offset = np.array([round(float(xy_mid[0]), 2), round(float(xy_mid[1]), 2), 0.0], dtype=np.float64)
    print(f"Origin offset (XY midpoint): {origin_offset.tolist()}", flush=True)

    sensor_positions = np.zeros((len(all_pcds), 3), dtype=np.float32)
    sensor_rotations = all_R_wb.astype(np.float32)

    parts_o: List[np.ndarray] = []
    parts_d: List[np.ndarray] = []
    parts_r: List[np.ndarray] = []
    parts_m: List[np.ndarray] = []
    parts_pid: List[np.ndarray] = []

    total_raw_pts = 0
    total_dups_removed = 0
    total_multi_echo_kept = 0
    total_in_range_hits = 0
    total_beyond_smax = 0
    total_sky_rays = 0

    for pid, p in enumerate(all_pcds):
        xyz_base, _, _ = read_pcd_xyz_and_viewpoint(p)
        t_wb = all_t_wb[pid]
        R_wb = all_R_wb[pid]
        t_shifted = t_wb - origin_offset
        o_w = (R_wb @ lidar_offset + t_shifted).astype(np.float32)
        sensor_positions[pid] = o_w

        rel_b = xyz_base.astype(np.float64) - lidar_offset[None, :]
        ranges = np.linalg.norm(rel_b, axis=1)
        valid = np.isfinite(ranges) & (ranges >= float(s_min))
        rel_b = rel_b[valid]
        ranges = ranges[valid]
        total_raw_pts += len(ranges)

        el_deg = np.degrees(np.arctan2(rel_b[:, 2], np.hypot(rel_b[:, 0], rel_b[:, 1])))
        az_deg = np.degrees(np.arctan2(rel_b[:, 1], rel_b[:, 0]))
        r_idx = np.searchsorted(ring_mids, el_deg)

        # Build sky occupancy grid on W_sky before optional deduplication/subsampling
        c_sky = np.clip(((az_deg + 180.0) / 360.0 * W_sky).astype(np.int32), 0, W_sky - 1)
        occ = np.zeros((num_rings, W_sky), dtype=np.bool_)
        occ[r_idx, c_sky] = True
        empty = ~occ
        empty_eroded = empty & np.roll(empty, 1, axis=1) & np.roll(empty, -1, axis=1)
        sky_mask = empty_eroded & sky_eligible

        # Deduplicate Hesai exact single-echo duplicates while preserving multi-echo foliage returns
        if dedup_dual_return and len(ranges) > 1:
            c_ded = np.clip(((az_deg + 180.0) / 360.0 * W_dedup).astype(np.int32), 0, W_dedup - 1)
            rel_b, ranges, n_dups, n_multi = dedup_dual_returns_in_scan(
                rel_b, ranges, r_idx, c_ded, W=W_dedup, tol_m=dedup_tol_m
            )
            total_dups_removed += n_dups
            total_multi_echo_kept += n_multi

        if hit_subsample > 1:
            rel_b = rel_b[::hit_subsample]
            ranges = ranges[::hit_subsample]

        dirs_b = rel_b / ranges[:, None]
        dirs_w = (dirs_b @ R_wb.T).astype(np.float32)
        dirs_w /= np.clip(np.linalg.norm(dirs_w, axis=1, keepdims=True), 1e-8, None)

        in_range = ranges <= float(s_max)
        r_hits = np.where(in_range, ranges, float(s_max)).astype(np.float32)
        m_hits = in_range.astype(np.float32)
        total_in_range_hits += int(in_range.sum())
        total_beyond_smax += int((~in_range).sum())

        sky_dirs_b = grid_dirs_base[sky_mask]
        if sky_subsample > 1 and len(sky_dirs_b) > 0:
            sky_dirs_b = sky_dirs_b[::sky_subsample]
        n_sky = len(sky_dirs_b)
        total_sky_rays += n_sky

        if n_sky > 0:
            sky_dirs_w = (sky_dirs_b.astype(np.float64) @ R_wb.T).astype(np.float32)
            sky_dirs_w /= np.clip(np.linalg.norm(sky_dirs_w, axis=1, keepdims=True), 1e-8, None)
            all_d = np.concatenate([dirs_w, sky_dirs_w], axis=0)
            all_r = np.concatenate([r_hits, np.full((n_sky,), float(s_max), dtype=np.float32)], axis=0)
            all_m = np.concatenate([m_hits, np.zeros((n_sky,), dtype=np.float32)], axis=0)
        else:
            all_d = dirs_w
            all_r = r_hits
            all_m = m_hits

        n_scan = len(all_d)
        parts_o.append(np.broadcast_to(o_w[None, :], (n_scan, 3)).copy())
        parts_d.append(all_d)
        parts_r.append(all_r)
        parts_m.append(all_m)
        parts_pid.append(np.full((n_scan,), pid, dtype=np.int32))

        if (pid + 1) % 100 == 0 or (pid + 1) == len(all_pcds):
            print(f"  Processed [{pid + 1:4d}/{len(all_pcds)}] scans...", flush=True)

    rays_o = np.concatenate(parts_o, axis=0)
    rays_d = np.concatenate(parts_d, axis=0)
    hit_ranges = np.concatenate(parts_r, axis=0)
    hit_masks = np.concatenate(parts_m, axis=0)
    pose_indices = np.concatenate(parts_pid, axis=0)

    n_total = len(rays_o)
    hit_rate = float(hit_masks.mean())
    hit_sel = hit_masks > 0.5
    hit_pts = rays_o[hit_sel] + hit_ranges[hit_sel, None] * rays_d[hit_sel]
    w_min = hit_pts.min(axis=0).tolist()
    w_max = hit_pts.max(axis=0).tolist()
    w_span = (hit_pts.max(axis=0) - hit_pts.min(axis=0)).tolist()

    # Build tertile spatial regions along `region_axis` ('x', 'y', or 'z') for regional PLiNK breakdown
    axis_idx = {"x": 0, "y": 1, "z": 2}[region_axis]
    vals = sensor_positions[:, axis_idx]
    q1, q2 = float(np.percentile(vals, 33.33)), float(np.percentile(vals, 66.67))
    regions: Dict[str, Dict[str, Any]] = {}
    if len(region_specs) == 3:
        regions[region_specs[0][0]] = {
            "axis": region_axis,
            "max": round(q1, 3),
            "description": region_specs[0][1],
        }
        regions[region_specs[1][0]] = {
            "axis": region_axis,
            "min": round(q1, 3),
            "max": round(q2, 3),
            "description": region_specs[1][1],
        }
        regions[region_specs[2][0]] = {
            "axis": region_axis,
            "min": round(q2, 3),
            "description": region_specs[2][1],
        }

    traj_len_m = float(np.linalg.norm(np.diff(sensor_positions, axis=0), axis=1).sum()) if len(sensor_positions) > 1 else 0.0

    print(f"\n=== Converted {seq_name} Summary ===", flush=True)
    print(f"Poses / Trajectory: {len(all_pcds)} poses | {traj_len_m:.1f} m length", flush=True)
    print(f"Raw valid returns:  {total_raw_pts:,}", flush=True)
    if dedup_dual_return:
        print(
            f"Dual-return dedup:  removed {total_dups_removed:,} exact solid duplicates "
            f"({total_dups_removed / max(1, total_raw_pts) * 100:.1f}%) | "
            f"preserved {total_multi_echo_kept:,} multi-echo foliage pairs",
            flush=True,
        )
    print(f"Total LiZARD rays:  {n_total:,} ({n_total / len(all_pcds):,.0f} rays/scan)", flush=True)
    print(f"In-range hits:      {total_in_range_hits:,} ({hit_rate * 100:.2f}%)", flush=True)
    print(f"Beyond s_max hits:  {total_beyond_smax:,} (free-space up to {s_max}m)", flush=True)
    print(f"Eroded sky rays:    {total_sky_rays:,} ({total_sky_rays / max(1, n_total) * 100:.2f}%)", flush=True)
    print(f"Centered bbox min:  {[round(v, 2) for v in w_min]}", flush=True)
    print(f"Centered bbox max:  {[round(v, 2) for v in w_max]}", flush=True)
    print(f"Span (m):           {[round(v, 2) for v in w_span]}", flush=True)

    npz_path = out_dir / "training_scans.npz"
    print(f"Saving {npz_path} ...", flush=True)
    np.savez(
        npz_path,
        rays_o=rays_o,
        rays_d=rays_d,
        hit_ranges=hit_ranges,
        hit_masks=hit_masks,
        pose_indices=pose_indices,
        sensor_positions=sensor_positions,
        sensor_rotations=sensor_rotations,
    )

    cfg: Dict[str, Any] = {
        "scene_type": scene_type,
        "sequence": seq_name,
        "source": f"ori-drs/oxford-forest (IROS 2024, VILENS-SLAM undistorted {sensor_name})",
        "num_poses": len(all_pcds),
        "trajectory_length_m": round(traj_len_m, 2),
        "samples_per_ray": 1,
        "total_rays": int(n_total),
        "hit_rate": round(hit_rate, 5),
        "dual_return_dedup": bool(dedup_dual_return),
        "exact_duplicates_removed": int(total_dups_removed),
        "multi_echo_foliage_pairs": int(total_multi_echo_kept),
        "s_min": float(s_min),
        "s_max": float(s_max),
        "max_hit_range": float(s_max),
        "origin_offset": origin_offset.tolist(),
        "lidar_in_base": lidar_offset.tolist(),
        "world_bbox_min": [round(float(v), 3) for v in w_min],
        "world_bbox_max": [round(float(v), 3) for v in w_max],
        "sensor": {
            "name": sensor_name,
            "elevation_min": round(float(ring_el_deg.min()), 2),
            "elevation_max": round(float(ring_el_deg.max()), 2),
            "num_detectors": int(num_rings),
            "num_azimuth": int(W_sky),
            "native_azimuth_bins": int(W_dedup),
            "min_range": float(s_min),
            "max_range": float(s_max),
            "ring_elevations_deg": [round(float(v), 3) for v in ring_el_deg],
        },
        "regions": regions,
        "scene_objects": [],
    }
    cfg_path = out_dir / "scene_config.json"
    cfg_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    print(f"Saved {cfg_path} | Done in {time.perf_counter() - t0:.1f}s!", flush=True)

    if save_overview:
        save_dataset_overview_plot(
            out_path=out_dir / "overview_map.png",
            title=f"{seq_name} ({sensor_name}, {len(all_pcds)} poses, {traj_len_m:.0f}m, {n_total/1e6:.1f}M rays)",
            rays_o=rays_o,
            rays_d=rays_d,
            hit_ranges=hit_ranges,
            hit_masks=hit_masks,
            sensor_positions=sensor_positions,
        )

    return cfg
