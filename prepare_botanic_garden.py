#!/usr/bin/env python3
"""
prepare_botanic_garden.py
=========================
Downloads (optional `--download`) and converts **BotanicGarden** dataset sequences
(Liu et al., IEEE RA-L 2024; Velodyne VLP-16 + Livox Avia dual-LiDAR + cm-accurate
Leica RTC360 TLS-registered 6-DoF GT poses) into LiZARD-compatible
`training_scans.npz` + `scene_config.json`.

Key physical & engineering details:
  1. Pure-Python ROS1 bag reading via `rosbags` (no ROS runtime required) for
     both `/velodyne_points` (`sensor_msgs/PointCloud2`) and `/livox/lidar`
     (`livox_ros_driver/CustomMsg`), plus `/gt_poses` (`gt_<seq>_qnew.bag` or
     TUM `.txt` ground-truth trajectory).
  2. Exact per-point SE(3) motion undistortion via continuous SLERP + linear
     interpolation of the 10 Hz Leica-registered GT trajectory (`T_world_vlp16(t)`),
     giving each LiDAR beam its exact firing-time optical center `ray_o(t_i)`
     and world hit point `p_w(t_i)` with zero turn-skew blur.
  3. Dual-LiDAR fusion (`--sensor-mode both | vlp16 | livox`): transforms Livox
     Avia returns using the official `T_vlp16_livox` extrinsic from
     `calib/extrinsics/calib_chain.yaml` while preserving each sensor's true
     3D optical center (`o_vlp16` vs. `o_livox`).
  4. Reconstructs true open-sky / max-range non-return rays on the calibrated
     16-ring Velodyne VLP-16 spherical grid (3-bin horizontal erosion + chassis
     exclusion) and optionally inside Livox Avia's forward 70°×77° canopy FoV.
  5. Spatial keyframing (`--min-move-dist`, `--min-rot-deg`) removes stationary
     robot duplicate frames at start/stop so held-out novel poses are genuinely
     distinct viewpoints.

Usage:
  # Auto-download sequence 1018_00 (~1.38 GB LIO bag + 2.4 MB GT poses) and prepare:
  python prepare_botanic_garden.py --seq 1018_00 --download

  # Prepare from already-downloaded files (VLP-16 + Livox Avia fused):
  python prepare_botanic_garden.py --seq 1018_00 --raw-dir data_botanic_garden/raw --out-dir data_botanic_garden

  # Available SJTU direct-download sequences:
  #   1018_00 (1.38 GB, 115 m)  | 1018_13 (2.08 GB, 201 m)
  #   1005_01 (5.03 GB, 480 m)  | 1005_07 (5.81 GB, 591 m)
  #   1005_00 (6.30 GB, 602 m)  | 1008_03 (6.76 GB, 750 m)
  #   1006_01 (7.99 GB, 766 m)
"""

from __future__ import annotations

import argparse
import json
import math
import re
import struct
import subprocess
import time
import urllib.request
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from oxford_forest_utils import save_dataset_overview_plot


# SJTU Open Data record (InvenioRDM): https://scidata.sjtu.edu.cn/records/kfjy8-ex881
SJTU_BASE_URL = "https://scidata.sjtu.edu.cn/api/records/kfjy8-ex881/files"
BOTANIC_GARDEN_SEQUENCES = (
    "1018_00",
    "1018_13",
    "1005_00",
    "1005_01",
    "1005_07",
    "1006_01",
    "1008_03",
)

# Official `T_vlp16_livox` (Livox Avia in Velodyne VLP-16 frame) from
# robot-pesg/BotanicGarden/calib/extrinsics/calib_chain.yaml
DEFAULT_T_VLP16_LIVOX = np.array(
    [
        [0.999720933555628, -0.021115535897662, -0.010640937263403, 0.078892984525472],
        [0.021249959531846, 0.999693558510151, 0.012715737127740, -0.006616171231626],
        [0.010369166083027, -0.012938412074152, 0.999862897778174, -0.176409152221505],
        [0.0, 0.0, 0.0, 1.0],
    ],
    dtype=np.float64,
)

# Standard Velodyne VLP-16 elevation ring angles (degrees, -15° to +15° in 2° steps)
VLP16_RING_ELEVATIONS_DEG = np.array(
    [-15.0, -13.0, -11.0, -9.0, -7.0, -5.0, -3.0, -1.0, 1.0, 3.0, 5.0, 7.0, 9.0, 11.0, 13.0, 15.0],
    dtype=np.float64,
)

# Packed binary layout of `livox_ros_driver/CustomPoint`:
# uint32 offset_time, float32 x, float32 y, float32 z, uint8 reflectivity, uint8 tag, uint8 line
LIVOX_POINT_DTYPE = np.dtype(
    [
        ("offset_time", "<u4"),
        ("x", "<f4"),
        ("y", "<f4"),
        ("z", "<f4"),
        ("reflectivity", "u1"),
        ("tag", "u1"),
        ("line", "u1"),
    ]
)

# ROS1 PointField datatype mapping -> numpy dtype
_PF_DTYPES = {
    1: np.int8,
    2: np.uint8,
    3: np.int16,
    4: np.uint16,
    5: np.int32,
    6: np.uint32,
    7: np.float32,
    8: np.float64,
}


def download_http_file(url: str, dest: Path, force: bool = False, max_retries: int = 5) -> Path:
    """Downloads a direct HTTP file with curl retries (automatically falls back when server lacks Range support)."""
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0 and not force:
        print(f"  [Skip] Already exists: {dest} ({dest.stat().st_size / 1e6:.1f} MB)", flush=True)
        return dest

    tmp = dest.with_suffix(dest.suffix + ".part")
    if force and tmp.exists():
        tmp.unlink()
    print(f"  [Download] {dest.name} <- {url} ...", flush=True)
    curl_bin = subprocess.run(["which", "curl"], capture_output=True, text=True).stdout.strip()
    if curl_bin:
        use_resume = True
        for attempt in range(1, max_retries + 1):
            cmd = [curl_bin, "-fL", "--compressed", "--keepalive-time", "30", "--progress-bar"]
            if use_resume and tmp.exists() and tmp.stat().st_size > 0:
                cmd.extend(["-C", "-"])
            cmd.extend([url, "-o", str(tmp)])
            res = subprocess.run(cmd)
            if res.returncode == 0:
                break
            if res.returncode == 33:
                # Server does not support HTTP byte ranges -> restart cleanly without -C -
                use_resume = False
                if tmp.exists():
                    tmp.unlink()
                print("  [Retry] Server does not support Range resume; restarting clean transfer...", flush=True)
                continue
            if attempt == max_retries:
                raise RuntimeError(f"Download failed after {max_retries} attempts: {url}")
            print(f"  [Retry {attempt}/{max_retries}] Transfer interrupted (code {res.returncode}), retrying in 5s...", flush=True)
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


def download_botanic_garden_sequence(seq: str, raw_dir: Path, force: bool = False) -> Tuple[Path, Path, Path]:
    """Downloads `GT_pose_qnew.zip`, `calib_params.zip`, and `<seq>_LIO.bag` from SJTU Open Data."""
    seq = seq.replace("-", "_")
    if seq not in BOTANIC_GARDEN_SEQUENCES:
        raise ValueError(
            f"Sequence '{seq}' not in SJTU direct-download list {BOTANIC_GARDEN_SEQUENCES}. "
            "Pass --bag and --gt-bag / --gt-tum directly for other sequences."
        )
    raw_dir = Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)

    gt_zip = download_http_file(f"{SJTU_BASE_URL}/GT_pose_qnew.zip/content", raw_dir / "GT_pose_qnew.zip", force=force)
    calib_zip = download_http_file(f"{SJTU_BASE_URL}/calib_params.zip/content", raw_dir / "calib_params.zip", force=force)
    lio_bag = download_http_file(f"{SJTU_BASE_URL}/{seq}_LIO.bag/content", raw_dir / f"{seq}_LIO.bag", force=force)

    gt_bag = raw_dir / "GT_pose_qnew" / f"gt_{seq}_qnew.bag"
    if not gt_bag.exists() or force:
        with zipfile.ZipFile(gt_zip, "r") as zf:
            zf.extractall(raw_dir)

    calib_yaml = raw_dir / "calib" / "extrinsics" / "calib_chain.yaml"
    if not calib_yaml.exists() or force:
        with zipfile.ZipFile(calib_zip, "r") as zf:
            zf.extractall(raw_dir / "calib")

    return lio_bag, gt_bag, calib_yaml


def load_t_vlp16_livox(calib_yaml: Optional[Path]) -> np.ndarray:
    """Loads `T_vlp16_livox` from `calib_chain.yaml` (falls back to official constant)."""
    if calib_yaml is None or not Path(calib_yaml).is_file():
        return DEFAULT_T_VLP16_LIVOX.copy()
    txt = Path(calib_yaml).read_text(encoding="utf-8", errors="ignore")
    m = re.search(r"T_vlp16_livox\s*:.*?data\s*:\s*\[([^\]]+)\]", txt, re.S)
    if not m:
        return DEFAULT_T_VLP16_LIVOX.copy()
    nums = [float(x) for x in m.group(1).replace("\n", " ").split(",") if x.strip()]
    if len(nums) != 16:
        return DEFAULT_T_VLP16_LIVOX.copy()
    return np.asarray(nums, dtype=np.float64).reshape(4, 4)


class TrajectorySE3:
    """Continuous SE(3) trajectory with vectorized linear translation + SLERP rotation."""

    def __init__(self, timestamps: np.ndarray, positions: np.ndarray, quats_xyzw: np.ndarray):
        order = np.argsort(timestamps)
        t = timestamps[order].astype(np.float64)
        p = positions[order].astype(np.float64)
        q = quats_xyzw[order].astype(np.float64)
        # Drop invalid / zero-norm quaternions and non-finite poses (can appear in GT bags)
        q_norm = np.linalg.norm(q, axis=1)
        valid = np.isfinite(t) & np.isfinite(p).all(axis=1) & np.isfinite(q).all(axis=1) & (q_norm > 1e-6)
        t, p, q, q_norm = t[valid], p[valid], q[valid], q_norm[valid]
        # Ensure strictly increasing timestamps for scipy Slerp
        keep = np.ones(len(t), dtype=np.bool_)
        keep[1:] = np.diff(t) > 1e-7
        self.t = t[keep]
        self.p = p[keep]
        q = q[keep] / q_norm[keep, None]
        self.rots = Rotation.from_quat(q)
        self.slerp = Slerp(self.t, self.rots)
        self.t_min = float(self.t[0])
        self.t_max = float(self.t[-1])

    def in_bounds(self, ts: float, margin: float = 0.0) -> bool:
        return (self.t_min + margin) <= ts <= (self.t_max - margin)

    def query_single(self, ts: float) -> Tuple[np.ndarray, np.ndarray]:
        tc = float(np.clip(ts, self.t_min, self.t_max))
        pos = np.array([np.interp(tc, self.t, self.p[:, j]) for j in range(3)], dtype=np.float64)
        R = self.slerp([tc]).as_matrix()[0]
        return pos, R

    def query_batch(self, ts: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Vectorized SE(3) interpolation for N timestamps -> (pos (N,3), R (N,3,3))."""
        tc = np.clip(ts.astype(np.float64), self.t_min, self.t_max)
        pos = np.column_stack([np.interp(tc, self.t, self.p[:, j]) for j in range(3)])
        R = self.slerp(tc).as_matrix()
        return pos, R


def load_gt_trajectory(gt_bag: Optional[Path] = None, gt_tum: Optional[Path] = None) -> TrajectorySE3:
    """Loads BotanicGarden GT poses (VLP-16 frame) from `gt_*_qnew.bag` or TUM `.txt`."""
    if gt_tum is not None and Path(gt_tum).is_file():
        ts_list, p_list, q_list = [], [], []
        with open(gt_tum, "r", encoding="utf-8") as f:
            for line in f:
                s = line.strip()
                if not s or s.startswith("#"):
                    continue
                parts = s.split()
                if len(parts) < 8:
                    continue
                ts_list.append(float(parts[0]))
                p_list.append([float(parts[1]), float(parts[2]), float(parts[3])])
                q_list.append([float(parts[4]), float(parts[5]), float(parts[6]), float(parts[7])])
        print(f"Loaded {len(ts_list)} GT poses from TUM file {gt_tum}", flush=True)
        return TrajectorySE3(np.asarray(ts_list), np.asarray(p_list), np.asarray(q_list))

    if gt_bag is None or not Path(gt_bag).is_file():
        raise FileNotFoundError(f"GT pose bag not found: {gt_bag}")

    from rosbags.rosbag1 import Reader
    from rosbags.typesys import Stores, get_typestore

    typestore = get_typestore(Stores.ROS1_NOETIC)
    ts_list, p_list, q_list = [], [], []
    with Reader(Path(gt_bag)) as reader:
        for conn, _bag_ts, raw in reader.messages():
            if "PoseStamped" not in conn.msgtype:
                continue
            msg = typestore.deserialize_ros1(raw, conn.msgtype)
            stamp = float(msg.header.stamp.sec) + float(msg.header.stamp.nanosec) * 1e-9
            pos = msg.pose.position
            ori = msg.pose.orientation
            ts_list.append(stamp)
            p_list.append([float(pos.x), float(pos.y), float(pos.z)])
            q_list.append([float(ori.x), float(ori.y), float(ori.z), float(ori.w)])

    if not ts_list:
        raise RuntimeError(f"No PoseStamped messages found in {gt_bag}")
    print(f"Loaded {len(ts_list)} GT poses from {gt_bag} (t=[{min(ts_list):.2f}, {max(ts_list):.2f}])", flush=True)
    return TrajectorySE3(np.asarray(ts_list), np.asarray(p_list), np.asarray(q_list))


def parse_velodyne_pointcloud2(msg: Any) -> Tuple[np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]:
    """Fast NumPy parser for `/velodyne_points` (`sensor_msgs/PointCloud2`).

    Returns: (xyz (N,3) float64, ring (N,) int32 or None, rel_time_s (N,) float64 or None)
    """
    n_pts = int(msg.width) * int(msg.height)
    if n_pts == 0:
        return np.zeros((0, 3), dtype=np.float64), None, None

    step = int(msg.point_step)
    buf = np.frombuffer(msg.data, dtype=np.uint8, count=n_pts * step).reshape(n_pts, step)
    fmap = {f.name: (int(f.offset), int(f.datatype)) for f in msg.fields}

    def _read_field(name: str) -> Optional[np.ndarray]:
        if name not in fmap:
            return None
        off, dt_code = fmap[name]
        dt = np.dtype(_PF_DTYPES[dt_code]).newbyteorder(">" if msg.is_bigendian else "<")
        return buf[:, off : off + dt.itemsize].copy().view(dt).reshape(n_pts)

    x = _read_field("x").astype(np.float64)
    y = _read_field("y").astype(np.float64)
    z = _read_field("z").astype(np.float64)
    xyz = np.column_stack([x, y, z])

    ring_raw = _read_field("ring")
    ring = ring_raw.astype(np.int32) if ring_raw is not None else None

    time_raw = _read_field("time")
    if time_raw is None:
        time_raw = _read_field("timestamp")
    rel_t = time_raw.astype(np.float64) if time_raw is not None else None
    return xyz, ring, rel_t


def parse_livox_custom_msg_fast(raw: bytes) -> Tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    """Zero-overhead binary parser for ROS1 `livox_ros_driver/CustomMsg`.

    Layout:
      Header: uint32 seq, uint32 sec, uint32 nsec, uint32 frame_id_len, char[frame_id_len]
      uint64 timebase (ns)
      uint32 point_num
      uint8 lidar_id
      uint8[3] rsvd
      uint32 points_len
      CustomPoint[points_len] (19 bytes each)

    Returns: (header_stamp_s, xyz (N,3) float64, offset_time_s (N,) float64, tag (N,) uint8)
    """
    _seq, sec, nsec, frame_len = struct.unpack_from("<IIII", raw, 0)
    pos = 16 + frame_len
    timebase_ns, point_num = struct.unpack_from("<QI", raw, pos)
    pos += 12 + 4  # lidar_id (1) + rsvd (3)
    arr_len = struct.unpack_from("<I", raw, pos)[0]
    pos += 4
    n = min(int(point_num), int(arr_len))
    header_stamp = float(sec) + float(nsec) * 1e-9
    if n == 0:
        return header_stamp, np.zeros((0, 3), dtype=np.float64), np.zeros((0,), dtype=np.float64), np.zeros((0,), dtype=np.uint8)

    pts = np.frombuffer(raw, dtype=LIVOX_POINT_DTYPE, count=n, offset=pos)
    xyz = np.column_stack([pts["x"], pts["y"], pts["z"]]).astype(np.float64)
    offset_s = pts["offset_time"].astype(np.float64) * 1e-9
    # If timebase_ns is valid Unix ns, use it as base; else fallback to header_stamp
    base_s = float(timebase_ns) * 1e-9 if timebase_ns > 1_000_000_000_000_000_000 else header_stamp
    return base_s, xyz, offset_s, pts["tag"].copy()


def _select_spatial_keyframes(
    stamps: List[float],
    traj: TrajectorySE3,
    min_move_dist: float,
    min_rot_deg: float,
    scan_stride: int,
    max_poses: Optional[int],
) -> List[int]:
    """Selects spatially distinct scan indices from 10 Hz stream (removes stationary duplicates)."""
    selected: List[int] = []
    last_p: Optional[np.ndarray] = None
    last_R: Optional[np.ndarray] = None

    for idx in range(0, len(stamps), max(1, scan_stride)):
        ts = stamps[idx]
        if not traj.in_bounds(ts, margin=0.05):
            continue
        p, R = traj.query_single(ts)
        if last_p is None:
            keep = True
        elif min_move_dist <= 0.0 and min_rot_deg <= 0.0:
            keep = True
        else:
            dp = float(np.linalg.norm(p - last_p))
            cos_ang = float(np.clip(0.5 * (np.trace(last_R.T @ R) - 1.0), -1.0, 1.0))
            ang_deg = math.degrees(math.acos(cos_ang))
            keep = (dp >= min_move_dist) or (ang_deg >= min_rot_deg)
        if keep:
            selected.append(idx)
            last_p = p
            last_R = R
            if max_poses is not None and max_poses > 0 and len(selected) >= max_poses:
                break
    return selected


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Prepare BotanicGarden (Velodyne VLP-16 + Livox Avia + Leica GT poses) for LiZARD."
    )
    parser.add_argument(
        "--seq",
        type=str,
        default="1018_00",
        help="BotanicGarden sequence name (default: 1018_00; e.g. 1018_00, 1018_13, 1005_00, 1005_01, 1005_07, 1006_01, 1008_03)",
    )
    parser.add_argument(
        "--raw-dir",
        type=str,
        default="data_botanic_garden/raw",
        help="Directory for downloaded/local bags & calibration (default: data_botanic_garden/raw)",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default="data_botanic_garden",
        help="Output directory for training_scans.npz & scene_config.json (default: data_botanic_garden)",
    )
    parser.add_argument("--bag", type=str, default=None, help="Explicit path to *_LIO.bag or *_VLIO.bag")
    parser.add_argument("--gt-bag", type=str, default=None, help="Explicit path to gt_*_qnew.bag")
    parser.add_argument("--gt-tum", type=str, default=None, help="Optional TUM-format GT pose .txt file")
    parser.add_argument("--calib-yaml", type=str, default=None, help="Optional path to calib_chain.yaml")
    parser.add_argument(
        "--download",
        action="store_true",
        help="Download <seq>_LIO.bag + GT_pose_qnew.zip + calib_params.zip from SJTU Open Data.",
    )
    parser.add_argument("--force-download", action="store_true", help="Re-download even if files already exist.")

    # Sensor & ray processing options
    parser.add_argument(
        "--sensor-mode",
        type=str,
        choices=["both", "vlp16", "livox"],
        default="both",
        help="LiDAR sensors to fuse: 'both' (VLP-16 360° + Livox Avia canopy, default), 'vlp16', or 'livox'",
    )
    parser.add_argument("--s-min", type=float, default=0.8, help="Minimum valid LiDAR range in meters (default: 0.8)")
    parser.add_argument("--s-max", type=float, default=45.0, help="Maximum ray horizon s_max in meters (default: 45.0)")
    parser.add_argument(
        "--vlp-az-bins",
        type=int,
        default=900,
        help="VLP-16 azimuth grid bins for eroded open-sky ray reconstruction (default: 900 = 0.4 deg)",
    )
    parser.add_argument(
        "--livox-sky",
        action="store_true",
        help="Also reconstruct conservative open-sky rays inside Livox Avia's forward canopy FoV.",
    )
    parser.add_argument(
        "--no-undistort",
        action="store_true",
        help="Disable per-point motion undistortion (uses single scan-header pose per sweep).",
    )
    parser.add_argument(
        "--min-move-dist",
        type=float,
        default=0.25,
        help="Minimum translation (m) between kept keyframe scans to skip stationary frames (default: 0.25; 0=all)",
    )
    parser.add_argument(
        "--min-rot-deg",
        type=float,
        default=8.0,
        help="Minimum rotation (deg) between kept keyframe scans (default: 8.0; 0=all)",
    )
    parser.add_argument("--scan-stride", type=int, default=1, help="Pre-stride 10 Hz scans before keyframing (default: 1)")
    parser.add_argument("--max-poses", type=int, default=None, help="Optional cap on number of output poses")
    parser.add_argument("--hit-subsample", type=int, default=1, help="Keep 1 in N hit rays (default: 1)")
    parser.add_argument("--sky-subsample", type=int, default=1, help="Keep 1 in N sky rays (default: 1)")
    parser.add_argument(
        "--livox-max-sync-dt",
        type=float,
        default=0.06,
        help="Max timestamp difference (s) to pair a Livox scan with a VLP-16 pose (default: 0.06)",
    )
    parser.add_argument("--no-overview-plot", action="store_true", help="Skip saving overview_map.png")
    args = parser.parse_args()

    t0 = time.perf_counter()
    seq = args.seq.replace("-", "_")
    raw_dir = Path(args.raw_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.download or args.force_download:
        bag_dl, gt_dl, calib_dl = download_botanic_garden_sequence(seq, raw_dir, force=bool(args.force_download))
        bag_path = Path(args.bag) if args.bag else bag_dl
        gt_bag_path = Path(args.gt_bag) if args.gt_bag else gt_dl
        calib_path = Path(args.calib_yaml) if args.calib_yaml else calib_dl
    else:
        bag_path = Path(args.bag) if args.bag else (raw_dir / f"{seq}_LIO.bag")
        if not bag_path.exists():
            alt = raw_dir / f"{seq}_VLIO.bag"
            if alt.exists():
                bag_path = alt
        gt_bag_path = Path(args.gt_bag) if args.gt_bag else (raw_dir / "GT_pose_qnew" / f"gt_{seq}_qnew.bag")
        calib_path = Path(args.calib_yaml) if args.calib_yaml else (raw_dir / "calib" / "extrinsics" / "calib_chain.yaml")

    if not bag_path.is_file():
        raise FileNotFoundError(
            f"ROS bag not found at {bag_path}. Pass --download to fetch from SJTU Open Data, or --bag <path>."
        )

    T_vlp_liv = load_t_vlp16_livox(calib_path if calib_path.is_file() else None)
    R_vlp_liv = T_vlp_liv[:3, :3]
    t_vlp_liv = T_vlp_liv[:3, 3]
    print(f"Using T_vlp16_livox translation: {t_vlp_liv.round(4).tolist()} m", flush=True)

    traj = load_gt_trajectory(
        gt_bag=gt_bag_path if args.gt_tum is None else None,
        gt_tum=Path(args.gt_tum) if args.gt_tum else None,
    )

    from rosbags.rosbag1 import Reader
    from rosbags.typesys import Stores, get_typestore

    typestore = get_typestore(Stores.ROS1_NOETIC)

    # Pass 1: index VLP-16 and Livox timestamps in the bag
    print(f"Scanning ROS bag {bag_path} ({bag_path.stat().st_size / 1e6:.1f} MB)...", flush=True)
    vlp_stamps: List[float] = []
    liv_stamps: List[float] = []
    vlp_topic = None
    liv_topic = None

    with Reader(bag_path) as reader:
        for conn in reader.connections:
            print(f"  Topic: {conn.topic:28s} | {conn.msgtype:34s} | {conn.msgcount:6d} msgs", flush=True)
            if "velodyne" in conn.topic.lower() and "PointCloud2" in conn.msgtype:
                vlp_topic = conn.topic
            elif "livox" in conn.topic.lower() and "CustomMsg" in conn.msgtype:
                liv_topic = conn.topic

        if args.sensor_mode in ("both", "vlp16") and vlp_topic is None:
            raise RuntimeError(f"Could not find Velodyne PointCloud2 topic in {bag_path}")
        if args.sensor_mode in ("both", "livox") and liv_topic is None:
            raise RuntimeError(f"Could not find Livox CustomMsg topic in {bag_path}")

        target_conns = [c for c in reader.connections if c.topic in (vlp_topic, liv_topic)]
        for conn, bag_ts, raw in reader.messages(connections=target_conns):
            if conn.topic == vlp_topic:
                # Header is at byte 0: seq(4), sec(4), nsec(4)
                _seq, sec, nsec = struct.unpack_from("<III", raw, 0)
                vlp_stamps.append(float(sec) + float(nsec) * 1e-9)
            elif conn.topic == liv_topic:
                _seq, sec, nsec = struct.unpack_from("<III", raw, 0)
                liv_stamps.append(float(sec) + float(nsec) * 1e-9)

    # Choose primary scan stream for spatial keyframing
    if args.sensor_mode in ("both", "vlp16"):
        primary_stamps = vlp_stamps
    else:
        primary_stamps = liv_stamps

    keep_primary = _select_spatial_keyframes(
        primary_stamps,
        traj=traj,
        min_move_dist=float(args.min_move_dist),
        min_rot_deg=float(args.min_rot_deg),
        scan_stride=int(args.scan_stride),
        max_poses=args.max_poses,
    )
    if not keep_primary:
        raise RuntimeError("Zero scans overlapped with GT trajectory timestamps!")

    keep_primary_set = set(keep_primary)
    primary_idx_to_pid = {idx: pid for pid, idx in enumerate(keep_primary)}
    n_poses = len(keep_primary)
    print(
        f"Selected {n_poses} spatially distinct keyframe poses (out of {len(primary_stamps)} raw 10 Hz sweeps; "
        f"min_move={args.min_move_dist}m, min_rot={args.min_rot_deg}°)",
        flush=True,
    )

    # Match Livox scan index -> pid (nearest in time within livox_max_sync_dt)
    liv_idx_to_pid: Dict[int, int] = {}
    if args.sensor_mode == "livox":
        liv_idx_to_pid = primary_idx_to_pid
    elif args.sensor_mode == "both" and liv_stamps:
        liv_arr = np.asarray(liv_stamps, dtype=np.float64)
        for p_idx, pid in primary_idx_to_pid.items():
            t_ref = vlp_stamps[p_idx]
            j = int(np.argmin(np.abs(liv_arr - t_ref)))
            if abs(float(liv_arr[j]) - t_ref) <= float(args.livox_max_sync_dt):
                liv_idx_to_pid[j] = pid
        print(f"Time-paired {len(liv_idx_to_pid)}/{n_poses} Livox Avia scans to VLP-16 keyframes", flush=True)

    # Precompute all keyframe poses & XY centering offset
    all_t_wb = np.zeros((n_poses, 3), dtype=np.float64)
    all_R_wb = np.zeros((n_poses, 3, 3), dtype=np.float64)
    for pid, p_idx in enumerate(keep_primary):
        p_w, R_w = traj.query_single(primary_stamps[p_idx])
        all_t_wb[pid] = p_w
        all_R_wb[pid] = R_w

    xy_mid = 0.5 * (all_t_wb[:, :2].min(axis=0) + all_t_wb[:, :2].max(axis=0))
    origin_offset = np.array([round(float(xy_mid[0]), 2), round(float(xy_mid[1]), 2), 0.0], dtype=np.float64)
    print(f"Origin offset (XY midpoint): {origin_offset.tolist()}", flush=True)

    sensor_positions = (all_t_wb - origin_offset[None, :]).astype(np.float32)
    sensor_rotations = all_R_wb.astype(np.float32)

    # Precompute VLP-16 spherical sky grid
    W_vlp = int(args.vlp_az_bins)
    ring_el_deg = VLP16_RING_ELEVATIONS_DEG
    ring_el_rad = np.radians(ring_el_deg)
    ring_mids = 0.5 * (ring_el_deg[:-1] + ring_el_deg[1:])
    az_centers_deg = -180.0 + (np.arange(W_vlp, dtype=np.float64) + 0.5) * (360.0 / W_vlp)
    az_centers_rad = np.radians(az_centers_deg)
    grid_dirs_vlp = np.stack(
        [
            np.cos(ring_el_rad)[:, None] * np.cos(az_centers_rad)[None, :],
            np.cos(ring_el_rad)[:, None] * np.sin(az_centers_rad)[None, :],
            np.broadcast_to(np.sin(ring_el_rad)[:, None], (16, W_vlp)),
        ],
        axis=-1,
    ).astype(np.float32)
    # Exclude robot chassis & downward ground hits for VLP-16 sky reconstruction
    vlp_sky_eligible = (ring_el_deg[:, None] >= 1.0) | (
        (ring_el_deg[:, None] >= -3.0) & (np.abs(az_centers_deg[None, :]) <= 135.0)
    )

    # Optional Livox Avia forward-canopy sky grid (azimuth [-32°, +32°], elevation [-10°, +34°], 1.5° cells)
    liv_az_edges = np.linspace(-32.0, 32.0, 44)
    liv_el_edges = np.linspace(-10.0, 34.0, 30)
    liv_az_c = 0.5 * (liv_az_edges[:-1] + liv_az_edges[1:])
    liv_el_c = 0.5 * (liv_el_edges[:-1] + liv_el_edges[1:])
    liv_dirs_local = np.stack(
        [
            np.cos(np.radians(liv_el_c))[:, None] * np.cos(np.radians(liv_az_c))[None, :],
            np.cos(np.radians(liv_el_c))[:, None] * np.sin(np.radians(liv_az_c))[None, :],
            np.broadcast_to(np.sin(np.radians(liv_el_c))[:, None], (len(liv_el_c), len(liv_az_c))),
        ],
        axis=-1,
    ).astype(np.float64)
    liv_sky_eligible = liv_el_c[:, None] >= 4.0

    # Per-pose buffers so rays stay cleanly grouped by pose_idx (enables O(1) slice eval!)
    per_pose_o: List[List[np.ndarray]] = [[] for _ in range(n_poses)]
    per_pose_d: List[List[np.ndarray]] = [[] for _ in range(n_poses)]
    per_pose_r: List[List[np.ndarray]] = [[] for _ in range(n_poses)]
    per_pose_m: List[List[np.ndarray]] = [[] for _ in range(n_poses)]

    s_min = float(args.s_min)
    s_max = float(args.s_max)
    undistort = not bool(args.no_undistort)

    stats = {
        "vlp_hits": 0,
        "vlp_beyond": 0,
        "vlp_sky": 0,
        "livox_hits": 0,
        "livox_beyond": 0,
        "livox_sky": 0,
    }

    # Pass 2: stream bag and extract selected VLP-16 & Livox scans
    vlp_i = 0
    liv_i = 0
    processed_vlp = 0
    processed_liv = 0

    with Reader(bag_path) as reader:
        target_conns = [c for c in reader.connections if c.topic in (vlp_topic, liv_topic)]
        for conn, _bag_ts, raw in reader.messages(connections=target_conns):
            if conn.topic == vlp_topic:
                cur_idx = vlp_i
                vlp_i += 1
                if args.sensor_mode not in ("both", "vlp16") or cur_idx not in primary_idx_to_pid:
                    continue
                pid = primary_idx_to_pid[cur_idx]
                msg = typestore.deserialize_ros1(raw, conn.msgtype)
                scan_stamp = float(msg.header.stamp.sec) + float(msg.header.stamp.nanosec) * 1e-9
                xyz_s, ring, rel_t = parse_velodyne_pointcloud2(msg)

                ranges = np.linalg.norm(xyz_s, axis=1)
                valid = np.isfinite(xyz_s).all(axis=1) & (ranges >= s_min)
                xyz_s = xyz_s[valid]
                ranges = ranges[valid]
                if ring is not None:
                    ring = ring[valid]
                if rel_t is not None:
                    rel_t = rel_t[valid]
                if len(xyz_s) == 0:
                    continue

                # Sky reconstruction in sensor frame before subsampling
                el_deg = np.degrees(np.arctan2(xyz_s[:, 2], np.hypot(xyz_s[:, 0], xyz_s[:, 1])))
                az_deg = np.degrees(np.arctan2(xyz_s[:, 1], xyz_s[:, 0]))
                r_idx = np.clip(ring, 0, 15) if (ring is not None and ring.max() < 16 and ring.min() >= 0) else np.searchsorted(ring_mids, el_deg)
                c_idx = np.clip(((az_deg + 180.0) / 360.0 * W_vlp).astype(np.int32), 0, W_vlp - 1)
                occ = np.zeros((16, W_vlp), dtype=np.bool_)
                occ[r_idx, c_idx] = True
                empty = ~occ
                empty_eroded = empty & np.roll(empty, 1, axis=1) & np.roll(empty, -1, axis=1)
                sky_mask = empty_eroded & vlp_sky_eligible

                if args.hit_subsample > 1:
                    xyz_s = xyz_s[:: args.hit_subsample]
                    ranges = ranges[:: args.hit_subsample]
                    if rel_t is not None:
                        rel_t = rel_t[:: args.hit_subsample]

                # Per-point motion undistortion using exact firing time
                if undistort and rel_t is not None and np.ptp(rel_t) > 1e-4 and np.ptp(rel_t) < 0.5:
                    # Handle either relative offset (0..0.1s or -0.1..0s) or absolute timestamp
                    pt_stamps = rel_t if float(np.median(rel_t)) > 1e8 else (scan_stamp + rel_t)
                    o_pts, R_pts = traj.query_batch(pt_stamps)
                    o_pts = (o_pts - origin_offset[None, :]).astype(np.float32)
                    dirs_s = xyz_s / ranges[:, None]
                    dirs_w = np.einsum("nij,nj->ni", R_pts, dirs_s).astype(np.float32)
                    dirs_w /= np.clip(np.linalg.norm(dirs_w, axis=1, keepdims=True), 1e-8, None)
                else:
                    o_c = sensor_positions[pid]
                    R_c = all_R_wb[pid]
                    o_pts = np.broadcast_to(o_c[None, :], (len(xyz_s), 3)).copy()
                    dirs_s = xyz_s / ranges[:, None]
                    dirs_w = (dirs_s @ R_c.T).astype(np.float32)
                    dirs_w /= np.clip(np.linalg.norm(dirs_w, axis=1, keepdims=True), 1e-8, None)

                in_range = ranges <= s_max
                r_hits = np.where(in_range, ranges, s_max).astype(np.float32)
                m_hits = in_range.astype(np.float32)
                stats["vlp_hits"] += int(in_range.sum())
                stats["vlp_beyond"] += int((~in_range).sum())

                per_pose_o[pid].append(o_pts)
                per_pose_d[pid].append(dirs_w)
                per_pose_r[pid].append(r_hits)
                per_pose_m[pid].append(m_hits)

                # Sky rays at scan-center pose
                sky_dirs_s = grid_dirs_vlp[sky_mask]
                if args.sky_subsample > 1 and len(sky_dirs_s) > 0:
                    sky_dirs_s = sky_dirs_s[:: args.sky_subsample]
                n_sky = len(sky_dirs_s)
                if n_sky > 0:
                    stats["vlp_sky"] += n_sky
                    R_c = all_R_wb[pid]
                    o_c = sensor_positions[pid]
                    sky_w = (sky_dirs_s.astype(np.float64) @ R_c.T).astype(np.float32)
                    sky_w /= np.clip(np.linalg.norm(sky_w, axis=1, keepdims=True), 1e-8, None)
                    per_pose_o[pid].append(np.broadcast_to(o_c[None, :], (n_sky, 3)).copy())
                    per_pose_d[pid].append(sky_w)
                    per_pose_r[pid].append(np.full((n_sky,), s_max, dtype=np.float32))
                    per_pose_m[pid].append(np.zeros((n_sky,), dtype=np.float32))

                processed_vlp += 1
                if processed_vlp % 100 == 0 or processed_vlp == n_poses:
                    print(f"  [VLP-16] Processed [{processed_vlp:4d}/{n_poses}] keyframes...", flush=True)

            elif conn.topic == liv_topic:
                cur_idx = liv_i
                liv_i += 1
                if args.sensor_mode not in ("both", "livox") or cur_idx not in liv_idx_to_pid:
                    continue
                pid = liv_idx_to_pid[cur_idx]
                base_s, xyz_l, offset_s, tag = parse_livox_custom_msg_fast(raw)

                ranges = np.linalg.norm(xyz_l, axis=1)
                # Filter invalid / dust-noise Livox returns (low 4 bits of tag == 0 -> clean return)
                clean_tag = (tag & 0x0F) == 0
                valid = np.isfinite(xyz_l).all(axis=1) & (ranges >= s_min) & (xyz_l[:, 0] > 0.1) & clean_tag
                xyz_l = xyz_l[valid]
                ranges = ranges[valid]
                offset_s = offset_s[valid]
                if len(xyz_l) == 0:
                    continue

                # Optional conservative canopy sky rays inside Livox Avia forward FoV
                if args.livox_sky:
                    el_l = np.degrees(np.arctan2(xyz_l[:, 2], np.hypot(xyz_l[:, 0], xyz_l[:, 1])))
                    az_l = np.degrees(np.arctan2(xyz_l[:, 1], xyz_l[:, 0]))
                    ei = np.searchsorted(liv_el_edges, el_l) - 1
                    ai = np.searchsorted(liv_az_edges, az_l) - 1
                    in_fov = (ei >= 0) & (ei < len(liv_el_c)) & (ai >= 0) & (ai < len(liv_az_c))
                    occ_l = np.zeros((len(liv_el_c), len(liv_az_c)), dtype=np.bool_)
                    occ_l[ei[in_fov], ai[in_fov]] = True
                    # 3x3 erosion for conservative open-sky gaps
                    emp = ~occ_l
                    emp_er = emp.copy()
                    emp_er[1:-1, 1:-1] = (
                        emp[1:-1, 1:-1] & emp[:-2, 1:-1] & emp[2:, 1:-1]
                        & emp[1:-1, :-2] & emp[1:-1, 2:]
                    )
                    emp_er[[0, -1], :] = False
                    emp_er[:, [0, -1]] = False
                    l_sky_mask = emp_er & liv_sky_eligible
                    l_sky_dirs = liv_dirs_local[l_sky_mask]
                    if args.sky_subsample > 1 and len(l_sky_dirs) > 0:
                        l_sky_dirs = l_sky_dirs[:: args.sky_subsample]
                    n_lsky = len(l_sky_dirs)
                    if n_lsky > 0:
                        stats["livox_sky"] += n_lsky
                        p_ref, R_ref = traj.query_single(base_s)
                        o_liv = ((R_ref @ t_vlp_liv) + p_ref - origin_offset).astype(np.float32)
                        R_w_liv = R_ref @ R_vlp_liv
                        sky_w = (l_sky_dirs @ R_w_liv.T).astype(np.float32)
                        sky_w /= np.clip(np.linalg.norm(sky_w, axis=1, keepdims=True), 1e-8, None)
                        per_pose_o[pid].append(np.broadcast_to(o_liv[None, :], (n_lsky, 3)).copy())
                        per_pose_d[pid].append(sky_w)
                        per_pose_r[pid].append(np.full((n_lsky,), s_max, dtype=np.float32))
                        per_pose_m[pid].append(np.zeros((n_lsky,), dtype=np.float32))

                if args.hit_subsample > 1:
                    xyz_l = xyz_l[:: args.hit_subsample]
                    ranges = ranges[:: args.hit_subsample]
                    offset_s = offset_s[:: args.hit_subsample]

                dirs_l = xyz_l / ranges[:, None]
                dirs_vlp = dirs_l @ R_vlp_liv.T  # Livox rays rotated into VLP-16 frame

                if undistort and len(offset_s) > 0 and np.ptp(offset_s) > 1e-4 and np.ptp(offset_s) < 0.5:
                    pt_stamps = base_s + offset_s
                    p_vlp_w, R_vlp_w = traj.query_batch(pt_stamps)
                    # Exact Livox optical center in world frame at each point's firing instant
                    o_liv_w = (p_vlp_w + np.einsum("nij,j->ni", R_vlp_w, t_vlp_liv) - origin_offset[None, :]).astype(np.float32)
                    dirs_w = np.einsum("nij,nj->ni", R_vlp_w, dirs_vlp).astype(np.float32)
                    dirs_w /= np.clip(np.linalg.norm(dirs_w, axis=1, keepdims=True), 1e-8, None)
                else:
                    p_ref, R_ref = traj.query_single(base_s)
                    o_liv = ((R_ref @ t_vlp_liv) + p_ref - origin_offset).astype(np.float32)
                    o_liv_w = np.broadcast_to(o_liv[None, :], (len(xyz_l), 3)).copy()
                    dirs_w = (dirs_vlp @ R_ref.T).astype(np.float32)
                    dirs_w /= np.clip(np.linalg.norm(dirs_w, axis=1, keepdims=True), 1e-8, None)

                in_range = ranges <= s_max
                r_hits = np.where(in_range, ranges, s_max).astype(np.float32)
                m_hits = in_range.astype(np.float32)
                stats["livox_hits"] += int(in_range.sum())
                stats["livox_beyond"] += int((~in_range).sum())

                per_pose_o[pid].append(o_liv_w)
                per_pose_d[pid].append(dirs_w)
                per_pose_r[pid].append(r_hits)
                per_pose_m[pid].append(m_hits)
                processed_liv += 1

    # Assemble flat arrays strictly ordered by pose_idx
    parts_o, parts_d, parts_r, parts_m, parts_pid = [], [], [], [], []
    valid_poses: List[int] = []
    for pid in range(n_poses):
        if not per_pose_o[pid]:
            continue
        new_pid = len(valid_poses)
        valid_poses.append(pid)
        po = np.concatenate(per_pose_o[pid], axis=0)
        pd = np.concatenate(per_pose_d[pid], axis=0)
        pr = np.concatenate(per_pose_r[pid], axis=0)
        pm = np.concatenate(per_pose_m[pid], axis=0)
        parts_o.append(po)
        parts_d.append(pd)
        parts_r.append(pr)
        parts_m.append(pm)
        parts_pid.append(np.full((len(po),), new_pid, dtype=np.int32))

    sensor_positions = sensor_positions[valid_poses]
    sensor_rotations = sensor_rotations[valid_poses]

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
    traj_len_m = float(np.linalg.norm(np.diff(sensor_positions, axis=0), axis=1).sum()) if len(sensor_positions) > 1 else 0.0

    # Define 3 balanced spatial regions along major horizontal trajectory axis
    major_axis = "x" if (float(np.ptp(sensor_positions[:, 0])) >= float(np.ptp(sensor_positions[:, 1]))) else "y"
    ax_idx = 0 if major_axis == "x" else 1
    q1, q2 = float(np.percentile(sensor_positions[:, ax_idx], 33.33)), float(np.percentile(sensor_positions[:, ax_idx], 66.67))
    regions = {
        "zone_1_arboretum_west": {"axis": major_axis, "max": round(q1, 3), "description": "BotanicGarden zone 1 (lower tertile)"},
        "zone_2_central_canopy": {"axis": major_axis, "min": round(q1, 3), "max": round(q2, 3), "description": "BotanicGarden zone 2 (central trail & canopy)"},
        "zone_3_woods_east": {"axis": major_axis, "min": round(q2, 3), "description": "BotanicGarden zone 3 (upper tertile)"},
    }

    print(f"\n=== Converted BotanicGarden ({seq}, sensor_mode={args.sensor_mode}) Summary ===", flush=True)
    print(f"Poses / Trajectory: {len(sensor_positions)} poses | {traj_len_m:.1f} m length", flush=True)
    print(f"Total LiZARD rays:  {n_total:,} ({n_total / max(1, len(sensor_positions)):,.0f} rays/pose)", flush=True)
    print(
        f"VLP-16 rays:        hits={stats['vlp_hits']:,}, beyond={stats['vlp_beyond']:,}, sky={stats['vlp_sky']:,}",
        flush=True,
    )
    print(
        f"Livox Avia rays:    hits={stats['livox_hits']:,}, beyond={stats['livox_beyond']:,}, sky={stats['livox_sky']:,}",
        flush=True,
    )
    print(f"Overall hit rate:   {hit_rate * 100:.2f}%", flush=True)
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

    if args.sensor_mode == "both":
        s_name = "Velodyne VLP-16 + Livox Avia (Dual-LiDAR)"
        el_min, el_max, n_det = -15.0, 38.0, 32
    elif args.sensor_mode == "vlp16":
        s_name = "Velodyne VLP-16"
        el_min, el_max, n_det = -15.0, 15.0, 16
    else:
        s_name = "Livox Avia"
        el_min, el_max, n_det = -38.6, 38.6, 32

    cfg = {
        "scene_type": f"botanic_garden_{seq}",
        "sequence": seq,
        "sensor_mode": args.sensor_mode,
        "motion_undistorted": bool(undistort),
        "source": "robot-pesg/BotanicGarden (RA-L 2024, Leica RTC360 TLS-registered GT poses)",
        "num_poses": int(len(sensor_positions)),
        "trajectory_length_m": round(traj_len_m, 2),
        "samples_per_ray": 1,
        "total_rays": int(n_total),
        "hit_rate": round(hit_rate, 5),
        "sensor_ray_counts": stats,
        "s_min": s_min,
        "s_max": s_max,
        "max_hit_range": s_max,
        "origin_offset": origin_offset.tolist(),
        "T_vlp16_livox": T_vlp_liv.tolist(),
        "world_bbox_min": [round(float(v), 3) for v in w_min],
        "world_bbox_max": [round(float(v), 3) for v in w_max],
        "sensor": {
            "name": s_name,
            "elevation_min": el_min,
            "elevation_max": el_max,
            "num_detectors": n_det,
            "num_azimuth": W_vlp,
            "min_range": s_min,
            "max_range": s_max,
            "vlp16_ring_elevations_deg": VLP16_RING_ELEVATIONS_DEG.tolist(),
        },
        "regions": regions,
        "scene_objects": [],
    }
    cfg_path = out_dir / "scene_config.json"
    cfg_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    print(f"Saved {cfg_path} | Done in {time.perf_counter() - t0:.1f}s!", flush=True)

    if not args.no_overview_plot:
        save_dataset_overview_plot(
            out_path=out_dir / "overview_map.png",
            title=f"BotanicGarden {seq} ({s_name}, {len(sensor_positions)} poses, {traj_len_m:.0f}m, {n_total/1e6:.1f}M rays)",
            rays_o=rays_o,
            rays_d=rays_d,
            hit_ranges=hit_ranges,
            hit_masks=hit_masks,
            sensor_positions=sensor_positions,
        )


if __name__ == "__main__":
    main()
