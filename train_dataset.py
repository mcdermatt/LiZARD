#!/usr/bin/env python3
"""
train_dataset.py
================
Unified, zero-leakage training, PLiNK evaluation, Voronoi seam autopsy,
optional TLS reference evaluation, and zero-retrain rigid SE(3) loop-closure
verification engine for real-world LiDAR datasets in LiZARD:
  - Wytham Woods   (--dataset wytham)
  - Evo            (--dataset evo)
  - BotanicGarden  (--dataset botanic_garden)
  - Oxford Spires  (--dataset nc03)
  - Custom dataset (--dataset custom --data-dir <dir>)

Key features:
  1. Uses `ChunkedGPURayBatcher` to stream 2M-ray uniformly shuffled super-chunks
     from CPU RAM to GPU VRAM (< 1 GiB VRAM even on 50M+ ray forest datasets).
  2. Strict zero-leakage pose split (`pose_idx % holdout_stride == holdout_offset`):
     `CoarseUDFGrid` and `KeyframeRoutedHashGrid` anchors are built strictly from
     training poses.
  3. Supports both `--mode global` (single isotropic `HashSCKNetwork`) and
     `--mode ray_submap` (`KeyframeRoutedHashGrid` with shared, warm-started,
     density-frozen, or fully-frozen SE(3)-invariant MLP decoder).
  4. Saves checkpoints in `lizard_learned_map_v1` format so trained models can be
     loaded directly by BOTH `plot_dataset_results.py` AND `train_live.py --load-map`.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from eval_plink import (
    _invert_cdf_batch,
    format_plink_summary,
    plink_cloud_metrics,
    split_dataset_by_poses,
)
from hash_sck_model import (
    HashSCKNetwork,
    KeyframeRoutedHashGrid,
    compute_3d_curvature_loss,
    compute_hash_sck_loss,
)
from sck_model import exact_continuous_cdf_loss
from submap_sck import make_se3


LEARNED_MAP_FORMAT = "lizard_learned_map_v1"

DATASET_PRESETS: Dict[str, Dict[str, Any]] = {
    "wytham": {
        "label": "Wytham Woods (Oxford Dense Forests, Hesai QT-64)",
        "data_dir": "data_wytham_woods",
        "out_dir": "benchmark_wytham_woods/results",
        "s_min": 0.5,
        "s_max": 45.0,
        "epochs": 6,
        "udf_res": 512,
        "udf_band_radius": 0.45,
        "submap_spawn_dist": 18.0,
        "submap_bound": 22.0,
        "submap_hashmap_log2": 15,
        "submap_max_res": 2048,
        "lr_hash": 0.015,
        "lr_mlp": 0.001,
    },
    "evo": {
        "label": "Evo (Oxford Dense Forests, Hesai XT-32)",
        "data_dir": "data_evo",
        "out_dir": "benchmark_evo/results",
        "s_min": 0.5,
        "s_max": 50.0,
        "epochs": 4,
        "udf_res": 576,
        "udf_band_radius": 0.50,
        "submap_spawn_dist": 18.0,
        "submap_bound": 28.0,
        "submap_hashmap_log2": 15,
        "submap_max_res": 2048,
        "lr_hash": 0.015,
        "lr_mlp": 0.001,
    },
    "botanic_garden": {
        "label": "BotanicGarden (VLP-16 + Livox Avia, Leica TLS GT)",
        "data_dir": "data_botanic_garden",
        "out_dir": "benchmark_botanic_garden/results",
        "s_min": 0.8,
        "s_max": 45.0,
        "epochs": 6,
        "udf_res": 512,
        "udf_band_radius": 0.45,
        "submap_spawn_dist": 14.0,
        "submap_bound": 22.0,
        "submap_hashmap_log2": 15,
        "submap_max_res": 2048,
        "lr_hash": 0.015,
        "lr_mlp": 0.001,
    },
    "nc03": {
        "label": "Oxford Spires New College 03 (Hesai QT-64)",
        "data_dir": "data_oxford_spires_nc03",
        "out_dir": "benchmark_nc03/results",
        "s_min": 0.5,
        "s_max": 45.0,
        "epochs": 4,
        "udf_res": 640,
        "udf_band_radius": 0.50,
        "submap_spawn_dist": 18.0,
        "submap_bound": 22.0,
        "submap_hashmap_log2": 15,
        "submap_max_res": 2048,
        "lr_hash": 0.015,
        "lr_mlp": 0.001,
    },
    "custom": {
        "label": "Custom LiZARD Dataset",
        "data_dir": "data",
        "out_dir": "benchmark_custom/results",
        "s_min": 0.5,
        "s_max": 45.0,
        "epochs": 6,
        "udf_res": 512,
        "udf_band_radius": 0.45,
        "submap_spawn_dist": 18.0,
        "submap_bound": 22.0,
        "submap_hashmap_log2": 15,
        "submap_max_res": 2048,
        "lr_hash": 0.015,
        "lr_mlp": 0.001,
    },
}


class ChunkedGPURayBatcher:
    """Memory-efficient full-epoch shuffled batcher for large real-world LiDAR datasets.

    Keeps full ray arrays in CPU RAM and streams uniformly shuffled super-chunks
    (default 2M rays = ~64 MB) to GPU VRAM with zero per-batch allocation overhead.
    """

    def __init__(
        self,
        rays_o: np.ndarray,
        rays_d: np.ndarray,
        hit_ranges: np.ndarray,
        hit_masks: np.ndarray,
        batch_size: int = 4096,
        chunk_rays: int = 2_097_152,
        shuffle: bool = True,
        drop_last: bool = True,
        device: torch.device = torch.device("cuda"),
        seed: int = 42,
    ):
        self.rays_o = np.ascontiguousarray(rays_o, dtype=np.float32)
        self.rays_d = np.ascontiguousarray(rays_d, dtype=np.float32)
        self.hit_ranges = np.ascontiguousarray(hit_ranges, dtype=np.float32)
        self.hit_masks = np.ascontiguousarray(hit_masks, dtype=np.float32)
        self.N = int(len(self.rays_o))
        self.batch_size = int(batch_size)
        self.chunk_rays = max(self.batch_size, (int(chunk_rays) // self.batch_size) * self.batch_size)
        self.shuffle = bool(shuffle)
        self.drop_last = bool(drop_last) and (self.N >= self.batch_size)
        self.device = device
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        if self.drop_last:
            return self.N // self.batch_size
        return (self.N + self.batch_size - 1) // self.batch_size

    def __iter__(self):
        perm = self.rng.permutation(self.N) if self.shuffle else None
        limit = (self.N // self.batch_size) * self.batch_size if self.drop_last else self.N
        for c0 in range(0, limit, self.chunk_rays):
            c1 = min(c0 + self.chunk_rays, limit)
            if perm is not None:
                idx = perm[c0:c1]
                co = torch.from_numpy(self.rays_o[idx]).to(self.device, non_blocking=True)
                cd = torch.from_numpy(self.rays_d[idx]).to(self.device, non_blocking=True)
                cr = torch.from_numpy(self.hit_ranges[idx]).to(self.device, non_blocking=True)
                cm = torch.from_numpy(self.hit_masks[idx]).to(self.device, non_blocking=True)
            else:
                co = torch.from_numpy(self.rays_o[c0:c1]).to(self.device, non_blocking=True)
                cd = torch.from_numpy(self.rays_d[c0:c1]).to(self.device, non_blocking=True)
                cr = torch.from_numpy(self.hit_ranges[c0:c1]).to(self.device, non_blocking=True)
                cm = torch.from_numpy(self.hit_masks[c0:c1]).to(self.device, non_blocking=True)

            n_c = co.shape[0]
            sub_lim = (n_c // self.batch_size) * self.batch_size if self.drop_last else n_c
            for b0 in range(0, sub_lim, self.batch_size):
                b1 = min(b0 + self.batch_size, sub_lim)
                yield {
                    "ray_o": co[b0:b1],
                    "ray_d": cd[b0:b1],
                    "hit_range": cr[b0:b1],
                    "hit_mask": cm[b0:b1],
                }
            del co, cd, cr, cm


def compute_tight_bbox_chunked(
    rays_o: np.ndarray,
    rays_d: np.ndarray,
    hit_ranges: np.ndarray,
    hit_masks: np.ndarray,
    pad: float = 0.5,
) -> Tuple[Tuple[float, float, float], Tuple[float, float, float]]:
    lo = np.array([np.inf, np.inf, np.inf], dtype=np.float64)
    hi = np.array([-np.inf, -np.inf, -np.inf], dtype=np.float64)
    N = len(rays_o)
    for s0 in range(0, N, 2_000_000):
        s1 = min(s0 + 2_000_000, N)
        m = hit_masks[s0:s1] > 0.5
        ro_s = rays_o[s0:s1]
        lo = np.minimum(lo, ro_s.min(axis=0))
        hi = np.maximum(hi, ro_s.max(axis=0))
        if m.any():
            pts = ro_s[m] + hit_ranges[s0:s1][m, None] * rays_d[s0:s1][m]
            lo = np.minimum(lo, pts.min(axis=0))
            hi = np.maximum(hi, pts.max(axis=0))
    lo = lo - pad
    hi = hi + pad
    return (float(lo[0]), float(lo[1]), float(lo[2])), (float(hi[0]), float(hi[1]), float(hi[2]))


def classify_pose_region(
    pos_centered: np.ndarray,
    origin_offset: np.ndarray,
    regions_cfg: Dict[str, Any],
) -> Optional[str]:
    """Classifies a pose into a named spatial region defined in `scene_config.json['regions']`.

    Supports both:
      - Axis band rules: `{"axis": "x"|"y"|"z", "min": ..., "max": ...}` (centered coords)
      - Legacy Oxford Spires rules: `{"orig_x_min": ..., "orig_x_max": ...}` (unshifted X)
    """
    if not regions_cfg:
        return None
    axis_map = {"x": 0, "y": 1, "z": 2}
    for reg_name, spec in regions_cfg.items():
        if not isinstance(spec, dict):
            continue
        if "axis" in spec:
            ax = axis_map[str(spec["axis"]).lower()]
            val = float(pos_centered[ax])
            lo = float(spec.get("min", -1e18))
            hi = float(spec.get("max", 1e18))
            if lo <= val < hi:
                return reg_name
        elif "orig_x_min" in spec or "orig_x_max" in spec:
            val = float(pos_centered[0] + origin_offset[0])
            lo = float(spec.get("orig_x_min", -1e18))
            hi = float(spec.get("orig_x_max", 1e18))
            if lo <= val < hi:
                return reg_name
    # Boundary tie-breaker (val == max) -> last region
    return next(reversed(regions_cfg.keys()))


def spawn_keyframes_from_train_poses(
    sensor_positions: np.ndarray,
    train_pose_ids: List[int],
    spawn_dist: float,
) -> List[torch.Tensor]:
    """Spawns axis-aligned SE(3) keyframe anchors strictly from training poses."""
    kfs: List[torch.Tensor] = []
    kf_centers: List[np.ndarray] = []
    for pid in train_pose_ids:
        pos = sensor_positions[pid].astype(np.float32)
        if not kf_centers or min(float(np.linalg.norm(pos - prev)) for prev in kf_centers) >= float(spawn_dist):
            kf_centers.append(pos)
            kfs.append(make_se3(t=torch.from_numpy(pos)))
    return kfs


def load_external_tls_cloud(path: Path, origin_offset: np.ndarray) -> np.ndarray:
    """Loads an external TLS ground-truth cloud (.pcd, .ply ASCII/binary, or .npy/.npz) shifted into scene frame."""
    path = Path(path)
    ext = path.suffix.lower()
    if ext == ".npy":
        pts = np.load(path)[:, :3].astype(np.float32)
    elif ext == ".npz":
        d = np.load(path)
        k = "points" if "points" in d else list(d.keys())[0]
        pts = d[k][:, :3].astype(np.float32)
    elif ext == ".pcd":
        from oxford_forest_utils import read_pcd_xyz_and_viewpoint
        pts, _, _ = read_pcd_xyz_and_viewpoint(path)
    else:
        raise ValueError(f"Unsupported TLS cloud format '{ext}'. Supported: .pcd, .npy, .npz")
    return (pts.astype(np.float64) - origin_offset[None, :]).astype(np.float32)


@torch.no_grad()
def evaluate_dataset_detailed(
    model: torch.nn.Module,
    split: Dict[str, Any],
    device: torch.device,
    non_return_threshold: float = 0.5,
    use_ray_drop_mask: bool = True,
    n_stochastic_samples: int = 3,
    batch_size: int = 4096,
    seed: int = 1234,
    eval_split: str = "test",
    pose_subset: Optional[List[int]] = None,
    eval_knots: Optional[int] = 128,
    analyze_seams: bool = False,
    tls_pts: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Detailed PLiNK evaluation with dynamic regional breakdown, latency, seam autopsy, and optional TLS eval."""
    eval_model = getattr(model, "_orig_mod", model)
    was_training = eval_model.training
    orig_knots = eval_model.num_knots
    if eval_knots is not None and getattr(eval_model, "knot_mode", None) == "udf":
        eval_model.num_knots = int(eval_knots)
    eval_model.eval()
    s_max = float(eval_model.s_max)

    data = split[eval_split]
    poses = pose_subset if pose_subset is not None else data["poses"]
    scene_cfg = split["scene_cfg"]
    origin_offset = np.asarray(scene_cfg.get("origin_offset", [0.0, 0.0, 0.0]), dtype=np.float64)
    regions_cfg = scene_cfg.get("regions", {})
    sensor_positions = split["sensor_positions"]

    gen = torch.Generator(device=device)
    gen.manual_seed(seed)

    rows_3s: List[Dict[str, float]] = []
    rows_med: List[Dict[str, float]] = []
    region_rows_3s: Dict[str, List[Dict[str, float]]] = {k: [] for k in regions_cfg.keys()}
    region_rows_med: Dict[str, List[Dict[str, float]]] = {k: [] for k in regions_cfg.keys()}

    sum_l2 = 0.0
    sum_l1 = 0.0
    n_hit_rays = 0
    sum_sky_cmax = 0.0
    n_sky_rays = 0
    sum_bce = 0.0
    correct_drop = 0
    n_total_rays = 0
    abs_med_errs: List[np.ndarray] = []

    has_kf_grid = isinstance(eval_model.hash_grid, KeyframeRoutedHashGrid)
    kf_centers_gpu = eval_model.hash_grid.kf_centers.to(device) if (has_kf_grid and analyze_seams) else None
    seam_errs: List[np.ndarray] = []
    mid_errs: List[np.ndarray] = []
    interior_errs: List[np.ndarray] = []
    all_pred_med_for_tls: List[np.ndarray] = []

    # Pre-index contiguous pose slices for O(1) lookup
    pid_arr = data["pose_indices"]
    pose_slices: Dict[int, Tuple[int, int]] = {}
    if len(pid_arr) > 0:
        changes = np.flatnonzero(np.diff(pid_arr) != 0) + 1
        starts = np.concatenate([[0], changes])
        ends = np.concatenate([changes, [len(pid_arr)]])
        for st, en in zip(starts, ends):
            p_val = int(pid_arr[st])
            if p_val not in pose_slices:
                pose_slices[p_val] = (int(st), int(en))
            else:
                # Non-contiguous fallback marker
                pose_slices[p_val] = (-1, -1)

    t0 = time.perf_counter()
    infer_times_ms: List[float] = []

    for pid in poses:
        sl = pose_slices.get(pid, (-1, -1))
        if sl[0] >= 0:
            st, en = sl
            ro_all = data["rays_o"][st:en]
            rd_all = data["rays_d"][st:en]
            hr_all = data["hit_ranges"][st:en]
            hm_all = data["hit_masks"][st:en]
        else:
            sel = pid_arr == pid
            ro_all = data["rays_o"][sel]
            rd_all = data["rays_d"][sel]
            hr_all = data["hit_ranges"][sel]
            hm_all = data["hit_masks"][sel]

        n_unique = len(ro_all)
        if n_unique == 0:
            continue
        ro_u = torch.from_numpy(ro_all).to(device)
        rd_u = torch.from_numpy(rd_all).to(device)

        if device.type == "cuda":
            torch.cuda.synchronize()
        t_inf0 = time.perf_counter()

        s_list, c_list, ph_list = [], [], []
        for i in range(0, n_unique, batch_size):
            j = min(i + batch_size, n_unique)
            sk, ck, _, ph = eval_model(ro_u[i:j], rd_u[i:j])
            s_list.append(sk.float())
            c_list.append(ck.float())
            ph_list.append(ph.float().view(-1))
        s_knots = torch.cat(s_list, dim=0)
        c_knots = torch.cat(c_list, dim=0)
        p_hit = torch.cat(ph_list, dim=0)

        if device.type == "cuda":
            torch.cuda.synchronize()
        infer_times_ms.append((time.perf_counter() - t_inf0) * 1000.0)

        s_ext = F.pad(s_knots, (1, 0), value=0.0)
        c_ext = F.pad(c_knots, (1, 0), value=0.0)
        c_max = c_ext[:, -1]

        hr_t = torch.from_numpy(hr_all).to(device)
        hm_t = torch.from_numpy(hm_all).to(device)
        is_hit = hm_t > 0.5
        is_sky = ~is_hit

        l1_ray, l2_ray = exact_continuous_cdf_loss(s_knots, c_knots, hr_t, s_max=s_max, compute_l1=True)
        if is_hit.any():
            sum_l2 += float(l2_ray[is_hit].sum().item())
            sum_l1 += float(l1_ray[is_hit].sum().item())
            n_hit_rays += int(is_hit.sum().item())
        if is_sky.any():
            sum_sky_cmax += float(c_max[is_sky].sum().item())
            n_sky_rays += int(is_sky.sum().item())

        bce = F.binary_cross_entropy(p_hit.clamp(1e-6, 1.0 - 1e-6), hm_t, reduction="sum")
        sum_bce += float(bce.item())
        pred_hit = (1.0 - p_hit) <= non_return_threshold
        correct_drop += int((pred_hit == is_hit).sum().item())
        n_total_rays += n_unique

        ray_ok = pred_hit if use_ray_drop_mask else torch.ones_like(p_hit, dtype=torch.bool)

        u_rand = torch.rand((n_unique, n_stochastic_samples), device=device, generator=gen)
        r_stoch = _invert_cdf_batch(s_ext, c_ext, u_rand)
        valid_stoch = ray_ok.unsqueeze(1) & (u_rand <= c_max.unsqueeze(1))
        pts_stoch = (ro_u.unsqueeze(1) + r_stoch.unsqueeze(-1) * rd_u.unsqueeze(1))[valid_stoch].cpu().numpy()

        u_med = torch.full((n_unique, 1), 0.5, device=device)
        r_med = _invert_cdf_batch(s_ext, c_ext, u_med).squeeze(-1)
        valid_med = ray_ok & (c_max >= 0.5)
        pts_med = (ro_u[valid_med] + r_med[valid_med].unsqueeze(-1) * rd_u[valid_med]).cpu().numpy()
        if tls_pts is not None and len(pts_med) > 0:
            all_pred_med_for_tls.append(pts_med[::4])

        m0 = hm_all > 0.5
        r_med_np = r_med.cpu().numpy()
        valid_med_np = valid_med.cpu().numpy()
        both_m0 = m0 & valid_med_np
        if both_m0.any():
            err_m = np.abs(r_med_np[both_m0] - hr_all[both_m0])
            abs_med_errs.append(err_m)

            if kf_centers_gpu is not None and kf_centers_gpu.shape[0] >= 2:
                gt_pts_both = ro_u[both_m0] + hr_t[both_m0].unsqueeze(-1) * rd_u[both_m0]
                d_kf = torch.cdist(gt_pts_both, kf_centers_gpu)
                top2 = torch.topk(d_kf, k=2, dim=-1, largest=False).values
                gap = (top2[:, 1] - top2[:, 0]).cpu().numpy()
                m_seam = gap < 1.0
                m_mid = (gap >= 1.0) & (gap < 2.5)
                m_int = gap >= 2.5
                if m_seam.any():
                    seam_errs.append(err_m[m_seam])
                if m_mid.any():
                    mid_errs.append(err_m[m_mid])
                if m_int.any():
                    interior_errs.append(err_m[m_int])

        gt0 = ro_all[m0] + hr_all[m0, None] * rd_all[m0]
        m3 = plink_cloud_metrics(gt0, pts_stoch)
        mm = plink_cloud_metrics(gt0, pts_med)
        rows_3s.append(m3)
        rows_med.append(mm)

        reg = classify_pose_region(sensor_positions[pid], origin_offset, regions_cfg)
        if reg is not None and reg in region_rows_3s:
            region_rows_3s[reg].append(m3)
            region_rows_med[reg].append(mm)

    eval_model.num_knots = orig_knots
    if was_training:
        eval_model.train()

    def _agg(rows: List[Dict[str, float]]) -> Dict[str, float]:
        if not rows:
            return {}
        keys = set()
        for r in rows:
            keys.update(r.keys())
        out_d: Dict[str, float] = {}
        for k in sorted(keys):
            vals = [r.get(k, float("nan")) for r in rows]
            finite = [v for v in vals if math.isfinite(v)]
            out_d[k] = float(np.mean(finite)) if finite else float("nan")
        return out_d

    mean_l2 = sum_l2 / max(1, n_hit_rays)
    mean_l1 = sum_l1 / max(1, n_hit_rays)
    all_med_err = np.concatenate(abs_med_errs) if abs_med_errs else np.array([float("nan")])

    res: Dict[str, Any] = {
        "eval_split": eval_split,
        "num_poses": len(poses),
        "eval_knots": eval_knots or orig_knots,
        "eval_time_s": round(time.perf_counter() - t0, 2),
        "mean_scan_infer_ms": round(float(np.mean(infer_times_ms)), 2) if infer_times_ms else 0.0,
        "non_return_threshold": non_return_threshold,
        "use_ray_drop_mask": use_ray_drop_mask,
        "plink_3sample": _agg(rows_3s),
        "plink_median": _agg(rows_med),
        "by_region_3sample": {
            reg: {"num_poses": len(rlist), **_agg(rlist)}
            for reg, rlist in region_rows_3s.items()
            if rlist
        },
        "by_region_median": {
            reg: {"num_poses": len(rlist), **_agg(rlist)}
            for reg, rlist in region_rows_med.items()
            if rlist
        },
        "ray_losses": {
            "crps_L_C_m": mean_l2,
            "root_crps_cm": math.sqrt(max(mean_l2, 0.0)) * 100.0,
            "wasserstein1_cm": mean_l1 * 100.0,
            "raydrop_bce": sum_bce / max(1, n_total_rays),
            "raydrop_acc_pct": 100.0 * correct_drop / max(1, n_total_rays),
            "sky_cmax_leak": sum_sky_cmax / max(1, n_sky_rays),
            "med_range_mae_cm": float(np.nanmean(all_med_err) * 100.0),
            "med_range_p50_cm": float(np.nanmedian(all_med_err) * 100.0),
            "med_range_p90_cm": float(np.nanpercentile(all_med_err, 90) * 100.0),
        },
    }

    if analyze_seams and seam_errs and interior_errs:
        se = np.concatenate(seam_errs)
        me = np.concatenate(mid_errs) if mid_errs else np.array([float("nan")])
        ie = np.concatenate(interior_errs)
        res["seam_analysis"] = {
            "seam_lt1m_count": int(len(se)),
            "seam_lt1m_mae_cm": round(float(se.mean() * 100.0), 2),
            "seam_lt1m_p50_cm": round(float(np.median(se) * 100.0), 2),
            "mid_1_to_2.5m_count": int(len(me)),
            "mid_1_to_2.5m_mae_cm": round(float(np.nanmean(me) * 100.0), 2),
            "mid_1_to_2.5m_p50_cm": round(float(np.nanmedian(me) * 100.0), 2),
            "interior_ge2.5m_count": int(len(ie)),
            "interior_ge2.5m_mae_cm": round(float(ie.mean() * 100.0), 2),
            "interior_ge2.5m_p50_cm": round(float(np.median(ie) * 100.0), 2),
        }

    if tls_pts is not None and all_pred_med_for_tls:
        pred_merged = np.concatenate(all_pred_med_for_tls, axis=0)
        # Crop TLS reference to predicted cloud AABB (+2m margin) for fair global comparison
        p_lo = pred_merged.min(axis=0) - 2.0
        p_hi = pred_merged.max(axis=0) + 2.0
        in_box = np.all((tls_pts >= p_lo) & (tls_pts <= p_hi), axis=1)
        tls_crop = tls_pts[in_box]
        if len(tls_crop) > 500_000:
            tls_crop = tls_crop[:: max(1, len(tls_crop) // 500_000)]
        if len(tls_crop) > 0:
            res["tls_gt_comparison"] = plink_cloud_metrics(tls_crop, pred_merged)

    return res


@torch.no_grad()
def run_loop_closure_stress_test(
    model: HashSCKNetwork,
    split: Dict[str, Any],
    device: torch.device,
    eval_knots: int = 128,
    max_trans_drift_m: float = 1.5,
    max_yaw_drift_deg: float = 3.0,
) -> Dict[str, Any]:
    """Tests zero-retrain rigid SE(3) loop closure on a trained KeyframeRoutedHashGrid."""
    assert isinstance(model.hash_grid, KeyframeRoutedHashGrid)
    kf_grid = model.hash_grid
    K = kf_grid.num_keyframes
    orig_poses = [kf_grid.T_world_from_kf[k].detach().clone() for k in range(K)]

    te_poses = split["test"]["poses"]
    stride = max(1, len(te_poses) // 25)
    val_poses = te_poses[::stride][:25]

    base_res = evaluate_dataset_detailed(
        model, split, device, eval_split="test", pose_subset=val_poses, eval_knots=eval_knots
    )

    for k in range(K):
        frac = 1.0 if K == 1 else (float(k) / float(K - 1))
        ang = math.radians(max_yaw_drift_deg * frac)
        c, s = math.cos(ang), math.sin(ang)
        R_drift = torch.tensor([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=torch.float32, device=device)
        t_drift = torch.tensor(
            [max_trans_drift_m * frac, -0.6 * max_trans_drift_m * math.sin(math.pi * frac), 0.15 * frac],
            dtype=torch.float32,
            device=device,
        )
        T_old = orig_poses[k].to(device)
        T_drifted = T_old.clone()
        T_drifted[:3, :3] = R_drift @ T_old[:3, :3]
        T_drifted[:3, 3] = T_old[:3, 3] + t_drift
        kf_grid.update_keyframe_pose(k, T_drifted)

    drifted_res = evaluate_dataset_detailed(
        model, split, device, eval_split="test", pose_subset=val_poses, eval_knots=eval_knots
    )

    if device.type == "cuda":
        torch.cuda.synchronize()
    t_lc0 = time.perf_counter()
    for k in range(K):
        kf_grid.update_keyframe_pose(k, orig_poses[k])
    if device.type == "cuda":
        torch.cuda.synchronize()
    lc_update_ms = (time.perf_counter() - t_lc0) * 1000.0

    restored_res = evaluate_dataset_detailed(
        model, split, device, eval_split="test", pose_subset=val_poses, eval_knots=eval_knots
    )

    def _pick(r: Dict[str, Any]) -> Dict[str, float]:
        p3 = r["plink_3sample"]
        rl = r["ray_losses"]
        return {
            "comp_cm": round(p3["completion_cm"], 3),
            "acc_cm": round(p3["accuracy_cm"], 3),
            "c_l1_cm": round(p3["chamfer_l1_cm"], 3),
            "f10_pct": round(p3["fscore_10cm"], 3),
            "f20_pct": round(p3["fscore_20cm"], 3),
            "med_p50_cm": round(rl["med_range_p50_cm"], 3),
        }

    return {
        "num_keyframes": K,
        "num_eval_poses": len(val_poses),
        "max_trans_drift_m": max_trans_drift_m,
        "max_yaw_drift_deg": max_yaw_drift_deg,
        "pose_update_time_ms": round(lc_update_ms, 4),
        "baseline": _pick(base_res),
        "with_drift": _pick(drifted_res),
        "after_zero_retrain_closure": _pick(restored_res),
    }


def build_lizard_checkpoint_payload(
    orig_model: HashSCKNetwork,
    args: argparse.Namespace,
    bbox_min: Tuple[float, float, float],
    bbox_max: Tuple[float, float, float],
    scene_bound: float,
    epoch_logs: List[Dict[str, Any]],
    global_step: int,
) -> Dict[str, Any]:
    """Builds a checkpoint loadable by BOTH `plot_dataset_results.py` AND `train_live.py --load-map`."""
    is_sub = isinstance(orig_model.hash_grid, KeyframeRoutedHashGrid)
    live_mode = "ray-submap" if is_sub else "hash"
    model_cfg: Dict[str, Any] = {
        "num_knots": int(orig_model.num_knots),
        "s_min": float(orig_model.s_min),
        "s_max": float(orig_model.s_max),
        "hidden_dim": int(orig_model.cdf_out.in_features),
        "cdf_mlp_layers": int(sum(1 for m in orig_model.cdf_mlp if isinstance(m, torch.nn.Linear))),
        "num_rounds": int(orig_model.num_rounds),
        "max_displacement": float(orig_model.max_displacement),
        "cdf_mode": str(orig_model.cdf_mode),
        "density_act": str(orig_model.density_act),
        "local_cdf": bool(orig_model.local_cdf),
        "use_viewdir": bool(orig_model.use_viewdir),
        "use_coords_in_cdf": bool(orig_model.use_coords_in_cdf),
        "n_levels": int(orig_model.hash_grid.n_levels),
        "n_features": int(orig_model.hash_grid.n_features),
        "knot_mode": str(orig_model.knot_mode),
        "udf_active_frac": float(orig_model.udf_active_frac),
        "separate_shift_grid": bool(orig_model.separate_shift_grid),
        "coarse_to_fine": bool(orig_model.coarse_to_fine),
        "ctf_start_levels": int(orig_model.ctf_start_levels),
        "ctf_end_frac": float(orig_model.ctf_end_frac),
        "lambda_curv": float(orig_model.lambda_curv),
        "curv_samples": int(orig_model.curv_samples),
        "lambda_hash_l2": float(orig_model.lambda_hash_l2),
        "reg_every": int(orig_model.reg_every),
    }
    submap_grid_cfg: Optional[Dict[str, Any]] = None
    if is_sub:
        g0 = orig_model.hash_grid.grids[0]
        model_cfg["log2_hashmap_size"] = 12
        model_cfg["base_resolution"] = int(g0.base_resolution)
        model_cfg["max_resolution"] = int(g0.max_resolution)
        model_cfg["scene_bound"] = float(orig_model.hash_grid.bound)
        submap_grid_cfg = {
            "kf_poses": orig_model.hash_grid.T_world_from_kf.detach().cpu(),
            "n_levels": int(orig_model.hash_grid.n_levels),
            "n_features": int(orig_model.hash_grid.n_features),
            "log2_hashmap_size": int(g0.log2_hashmap_size),
            "base_resolution": int(g0.base_resolution),
            "max_resolution": int(g0.max_resolution),
            "local_bound": float(orig_model.hash_grid.bound),
            "blend_width": float(orig_model.hash_grid.blend_width),
        }
    else:
        model_cfg["log2_hashmap_size"] = int(orig_model.hash_grid.log2_hashmap_size)
        model_cfg["base_resolution"] = int(orig_model.hash_grid.base_resolution)
        model_cfg["max_resolution"] = int(orig_model.hash_grid.max_resolution)
        model_cfg["scene_bound"] = float(orig_model.hash_grid.bound)

    if orig_model.udf_grid is not None:
        ug = orig_model.udf_grid
        model_cfg["udf_bbox_min"] = [float(v) for v in ug.bbox_min]
        model_cfg["udf_bbox_max"] = [float(v) for v in ug.bbox_max]
        model_cfg["udf_grid_res"] = int(max(ug.nx, ug.ny, ug.nz))
        model_cfg["udf_band_radius"] = float(ug.band_radius)
        model_cfg["udf_max_bands"] = int(ug.max_bands)
        model_cfg["udf_min_hits"] = int(ug.min_hits)

    sd = orig_model.state_dict()
    payload: Dict[str, Any] = {
        # train_live.py --load-map compatibility keys
        "format": LEARNED_MAP_FORMAT,
        "saved_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "mode": live_mode,
        "data_dir": str(args.data_dir),
        "s_max": float(args.s_max),
        "mesh_bbox_min": [float(v) for v in bbox_min],
        "mesh_bbox_max": [float(v) for v in bbox_max],
        "freeze_decoder": bool(args.freeze_decoder),
        "epoch_float": float(args.epochs),
        "total_epochs": int(args.epochs),
        "global_step": int(global_step),
        "last_loss": float(epoch_logs[-1]["loss"]) if epoch_logs else float("nan"),
        "loss_history": [float(e["loss"]) for e in epoch_logs],
        "model_config": model_cfg,
        "submap_grid_config": submap_grid_cfg,
        "model_state_dict": sd,
        # benchmark / plot_dataset_results.py metadata keys
        "name": args.name,
        "dataset": args.dataset,
        "train_mode": args.mode,
        "args": vars(args),
        "bbox_min": bbox_min,
        "bbox_max": bbox_max,
        "scene_bound": scene_bound,
        "state_dict": sd,
    }
    if is_sub:
        payload["kf_poses"] = orig_model.hash_grid.T_world_from_kf.detach().cpu()
    return payload


def parse_args() -> argparse.Namespace:
    # Two-stage parse so `--dataset` sets clean defaults while any explicit CLI flag overrides them
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument(
        "--dataset",
        type=str,
        choices=list(DATASET_PRESETS.keys()),
        default="wytham",
    )
    pre_args, _ = pre.parse_known_args()
    preset = DATASET_PRESETS[pre_args.dataset]

    p = argparse.ArgumentParser(
        description="Unified LiZARD training & PLiNK benchmarking pipeline for real-world LiDAR datasets."
    )
    p.add_argument(
        "--dataset",
        type=str,
        choices=list(DATASET_PRESETS.keys()),
        default=pre_args.dataset,
        help="Dataset preset: wytham, evo, botanic_garden, nc03, or custom (default: wytham)",
    )
    p.add_argument("--name", type=str, required=True, help="Experiment run name (used for JSON & .pt filenames)")
    p.add_argument("--data-dir", type=str, default=preset["data_dir"])
    p.add_argument("--out-dir", type=str, default=preset["out_dir"])
    p.add_argument("--mode", type=str, choices=["global", "ray_submap"], default="ray_submap")

    # Train/test split
    p.add_argument("--holdout-stride", type=int, default=5, help="Hold out 1 in N poses for zero-leakage test (default: 5)")
    p.add_argument("--holdout-offset", type=int, default=2, help="Offset for pose holdout (default: 2)")

    # Training budget & optimization
    p.add_argument("--epochs", type=int, default=preset["epochs"])
    p.add_argument("--batch-size", type=int, default=4096)
    p.add_argument("--chunk-rays", type=int, default=2_097_152)
    p.add_argument("--compile", action="store_true")
    p.add_argument("--seed", type=int, default=42)

    # Geometry & UDF
    p.add_argument("--s-min", type=float, default=preset["s_min"])
    p.add_argument("--s-max", type=float, default=preset["s_max"])
    p.add_argument("--num-knots", type=int, default=24)
    p.add_argument("--hit-refine-knots", type=int, default=8)
    p.add_argument("--eval-knots", type=int, default=128)
    p.add_argument("--udf-res", type=int, default=preset["udf_res"])
    p.add_argument("--udf-band-radius", type=float, default=preset["udf_band_radius"])
    p.add_argument("--udf-active-frac", type=float, default=0.90)
    p.add_argument("--udf-max-bands", type=int, default=8)

    # Model architecture
    p.add_argument("--hidden-dim", type=int, default=64)
    p.add_argument("--cdf-mlp-layers", type=int, default=1)
    p.add_argument("--n-levels", type=int, default=12)
    p.add_argument("--n-features", type=int, default=2)
    p.add_argument("--log2-hashmap-size", type=int, default=19)
    p.add_argument("--base-resolution", type=int, default=16)
    p.add_argument("--max-resolution", type=int, default=4096)
    p.add_argument("--coord-free", action="store_true")

    # Ray-routed submap options
    p.add_argument("--submap-spawn-dist", type=float, default=preset["submap_spawn_dist"])
    p.add_argument("--submap-bound", type=float, default=preset["submap_bound"])
    p.add_argument("--submap-hashmap-log2", type=int, default=preset["submap_hashmap_log2"])
    p.add_argument("--submap-max-res", type=int, default=preset["submap_max_res"])
    p.add_argument("--submap-blend", type=float, default=0.0)
    p.add_argument("--load-decoder", type=str, default=None)
    p.add_argument("--freeze-decoder", action="store_true")
    p.add_argument(
        "--freeze-density-only",
        action="store_true",
        help="Freeze cdf_mlp + cdf_out only (allow ray_drop_head to adapt to target LiDAR)",
    )
    p.add_argument("--export-decoder", type=str, default=None, help="Optional path to save trained SE(3)-invariant decoder .pt")

    # Regularization & LR (stabilized real-world LiDAR defaults)
    p.add_argument("--lr-hash", type=float, default=preset["lr_hash"])
    p.add_argument("--lr-mlp", type=float, default=preset["lr_mlp"])
    p.add_argument("--lr-warmup-steps", type=int, default=100)
    p.add_argument("--lr-min-mult", type=float, default=0.05)
    p.add_argument("--lambda-curv", type=float, default=0.008)
    p.add_argument("--curv-samples", type=int, default=2048)
    p.add_argument("--lambda-hash-l2", type=float, default=0.002)
    p.add_argument("--reg-every", type=int, default=8)
    p.add_argument("--ctf-start-levels", type=int, default=4)
    p.add_argument("--ctf-end-frac", type=float, default=0.15)
    p.add_argument("--lambda-raydrop", type=float, default=0.1)
    p.add_argument("--lambda-sky-cdf", type=float, default=0.1)

    # Validation, TLS GT comparison, loop closure & outputs
    p.add_argument("--val-every", type=int, default=1)
    p.add_argument("--val-poses", type=int, default=20)
    p.add_argument("--max-test-poses", type=int, default=None, help="Optional cap on held-out test poses (for quick smoke tests)")
    p.add_argument("--tls-gt-cloud", type=str, default=None, help="Optional external Leica TLS reference cloud (.pcd/.npy/.npz)")
    p.add_argument("--loop-closure-test", action="store_true")
    p.add_argument("--save-ckpt", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    preset_label = DATASET_PRESETS[args.dataset]["label"]

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
        torch.backends.cudnn.benchmark = True
        torch.cuda.reset_peak_memory_stats(device)

    print("\n======================================================================", flush=True)
    print(f"DATASET: {preset_label}", flush=True)
    print(f"RUN:     {args.name} | mode={args.mode} | epochs={args.epochs}", flush=True)
    print("======================================================================", flush=True)

    t_setup0 = time.perf_counter()
    split = split_dataset_by_poses(
        Path(args.data_dir),
        holdout_stride=int(args.holdout_stride),
        holdout_offset=int(args.holdout_offset),
    )
    tr = split["train"]
    te = split["test"]
    scene_cfg = split["scene_cfg"]
    # Respect scene_config.json s_max if user didn't explicitly override or if dataset s_max differs
    print(
        f"Dataset ({args.data_dir}): {len(tr['poses'])} train poses ({len(tr['rays_o']):,} rays) | "
        f"{len(te['poses'])} held-out test poses ({len(te['rays_o']):,} rays)",
        flush=True,
    )

    bbox_min, bbox_max = compute_tight_bbox_chunked(
        tr["rays_o"], tr["rays_d"], tr["hit_ranges"], tr["hit_masks"], pad=0.5
    )
    scene_bound = max(max(abs(v) for v in bbox_min), max(abs(v) for v in bbox_max))

    decoder_state: Optional[Dict[str, Any]] = None
    if args.load_decoder:
        decoder_state = torch.load(args.load_decoder, map_location="cpu", weights_only=True)
        print(f"Loaded pretrained decoder: {args.load_decoder}", flush=True)

    use_coords = False if (args.mode == "ray_submap" or args.coord_free) else True
    if decoder_state is not None and "use_coords_in_cdf" in decoder_state:
        use_coords = bool(decoder_state["use_coords_in_cdf"])

    hash_kwargs: Dict[str, Any] = dict(
        num_knots=args.num_knots,
        s_min=args.s_min,
        s_max=args.s_max,
        hidden_dim=args.hidden_dim,
        num_rounds=1,
        cdf_mode="hazard",
        density_act="exp",
        cdf_mlp_layers=args.cdf_mlp_layers,
        knot_mode="udf",
        local_cdf=True,
        use_viewdir=False,
        use_coords_in_cdf=use_coords,
        n_levels=args.n_levels,
        n_features=args.n_features,
        log2_hashmap_size=(12 if args.mode == "ray_submap" else args.log2_hashmap_size),
        base_resolution=args.base_resolution,
        max_resolution=args.max_resolution,
        scene_bound=scene_bound,
        udf_grid_res=args.udf_res,
        udf_band_radius=args.udf_band_radius,
        udf_active_frac=args.udf_active_frac,
        udf_max_bands=args.udf_max_bands,
        udf_bbox_min=bbox_min,
        udf_bbox_max=bbox_max,
        coarse_to_fine=True,
        ctf_start_levels=args.ctf_start_levels,
        ctf_end_frac=args.ctf_end_frac,
        lambda_curv=args.lambda_curv,
        curv_samples=args.curv_samples,
        lambda_hash_l2=args.lambda_hash_l2,
        reg_every=args.reg_every,
    )
    if decoder_state is not None:
        for dk in ("hidden_dim", "cdf_mlp_layers", "n_levels", "n_features", "cdf_mode", "density_act"):
            if dk in decoder_state:
                hash_kwargs[dk] = decoder_state[dk]

    model = HashSCKNetwork(**hash_kwargs)

    num_keyframes = 0
    finest_vox_cm = (2.0 * scene_bound / args.max_resolution) * 100.0
    if args.mode == "ray_submap":
        kfs = spawn_keyframes_from_train_poses(
            split["sensor_positions"], tr["poses"], spawn_dist=args.submap_spawn_dist
        )
        num_keyframes = len(kfs)
        model.hash_grid = KeyframeRoutedHashGrid(
            kf_poses=kfs,
            n_levels=model.hash_grid.n_levels,
            n_features=model.hash_grid.n_features,
            log2_hashmap_size=args.submap_hashmap_log2,
            base_resolution=args.base_resolution,
            max_resolution=args.submap_max_res,
            local_bound=args.submap_bound,
            blend_width=args.submap_blend,
        )
        finest_vox_cm = (2.0 * args.submap_bound / args.submap_max_res) * 100.0
        print(
            f"[Ray-Submap] Spawned {num_keyframes} keyframes (train-only, spawn_dist={args.submap_spawn_dist}m, "
            f"bound=±{args.submap_bound}m, 2^{args.submap_hashmap_log2}/KF, max_res={args.submap_max_res} "
            f"-> {finest_vox_cm:.2f}cm finest vox, blend={args.submap_blend}m)",
            flush=True,
        )
    else:
        print(
            f"[Global Cube] bound=±{scene_bound:.1f}m, 2^{args.log2_hashmap_size}, "
            f"max_res={args.max_resolution} -> {finest_vox_cm:.2f}cm finest vox",
            flush=True,
        )

    model = model.to(device)
    if decoder_state is not None:
        model.load_decoder_state(decoder_state, freeze=bool(args.freeze_decoder))
    elif args.freeze_decoder:
        model.freeze_decoder(True)
    if args.freeze_density_only:
        for mod in (model.cdf_mlp, model.cdf_out):
            for p_m in mod.parameters():
                p_m.requires_grad_(False)
        for p_m in model.ray_drop_head.parameters():
            p_m.requires_grad_(True)
        print("Density decoder (cdf_mlp + cdf_out) FROZEN; ray_drop_head + HashGrid(s) trainable.", flush=True)
    elif args.freeze_decoder:
        print("Decoder MLP FROZEN (training HashGrid(s) only).", flush=True)

    # Build CoarseUDFGrid strictly from training rays in chunks
    t_udf0 = time.perf_counter()
    assert model.udf_grid is not None
    model.udf_grid.clear()
    n_tr = len(tr["rays_o"])
    for s0 in range(0, n_tr, 1_000_000):
        s1 = min(s0 + 1_000_000, n_tr)
        bo = torch.from_numpy(tr["rays_o"][s0:s1]).to(device)
        bd = torch.from_numpy(tr["rays_d"][s0:s1]).to(device)
        br = torch.from_numpy(tr["hit_ranges"][s0:s1]).to(device)
        bm = torch.from_numpy(tr["hit_masks"][s0:s1]).to(device)
        model.udf_grid.update_from_batch(bo, bd, br, bm, rebuild=False)
    occ_frac = model.udf_grid.rebuild_udf()
    model.udf_grid.release_hit_counts()
    if device.type == "cuda":
        torch.cuda.synchronize()
    print(
        f"Built CoarseUDFGrid ({model.udf_grid.nx}x{model.udf_grid.ny}x{model.udf_grid.nz}, "
        f"vox={model.udf_grid.max_vox:.3f}m, br={model.udf_grid.band_radius:.2f}m, "
        f"occ={occ_frac * 100:.2f}%) in {time.perf_counter() - t_udf0:.2f}s",
        flush=True,
    )

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    param_bytes_fp32 = sum(p.numel() * p.element_size() for p in model.parameters())
    buf_bytes = sum(b.numel() * b.element_size() for b in model.buffers())
    fp32_map_mb = (param_bytes_fp32 + buf_bytes) / 1e6
    fp16_map_mb = (total_params * 2 + buf_bytes) / 1e6
    hash_fp16_mb = (sum(p.numel() for p in model.hash_grid.parameters()) * 2) / 1e6
    udf_fp16_mb = (model.udf_grid.udf_grid.numel() * model.udf_grid.udf_grid.element_size()) / 1e6
    print(
        f"Model size: {total_params / 1e6:.2f}M params ({trainable_params / 1e6:.2f}M trainable) | "
        f"fp16 total={fp16_map_mb:.1f} MB (hash={hash_fp16_mb:.1f} MB + UDF={udf_fp16_mb:.1f} MB) | "
        f"fp32 total={fp32_map_mb:.1f} MB",
        flush=True,
    )

    orig_model = model
    if args.compile:
        if args.mode == "ray_submap":
            loss_fn = torch.compile(compute_hash_sck_loss)
        else:
            model = torch.compile(model)
            loss_fn = torch.compile(compute_hash_sck_loss)
    else:
        loss_fn = compute_hash_sck_loss

    batcher = ChunkedGPURayBatcher(
        rays_o=tr["rays_o"],
        rays_d=tr["rays_d"],
        hit_ranges=tr["hit_ranges"],
        hit_masks=tr["hit_masks"],
        batch_size=args.batch_size,
        chunk_rays=args.chunk_rays,
        shuffle=True,
        drop_last=True,
        device=device,
        seed=args.seed,
    )

    param_groups = orig_model.parameter_groups(lr_mlp=args.lr_mlp, lr_hash=args.lr_hash)
    mlp_params = orig_model.trainable_mlp_parameters()
    optimizer = torch.optim.Adam(
        param_groups,
        betas=(0.9, 0.99),
        eps=1e-15,
        fused=(device.type == "cuda"),
    )
    steps_per_epoch = max(1, len(batcher))
    total_steps = max(1, args.epochs * steps_per_epoch)
    warm = max(0, int(args.lr_warmup_steps))

    def _lr_fn(st: int) -> float:
        if warm > 0 and st < warm:
            return float(st + 1) / float(warm)
        prog = min(1.0, max(0.0, float(st - warm) / max(1.0, float(total_steps - warm))))
        return args.lr_min_mult + (1.0 - args.lr_min_mult) * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_fn)

    ctf_steps = max(1.0, float(orig_model.ctf_end_frac) * total_steps)
    ctf_done = False
    orig_model.set_coarse_to_fine_progress(0.0)

    val_stride = max(1, len(te["poses"]) // max(1, args.val_poses))
    val_pose_subset = te["poses"][::val_stride][: args.val_poses]

    setup_time = time.perf_counter() - t_setup0
    if device.type == "cuda":
        torch.cuda.synchronize()
    t_train0 = time.perf_counter()

    global_step = 0
    total_rays_trained = 0
    epoch_logs: List[Dict[str, Any]] = []
    val_time_total = 0.0

    for epoch in range(args.epochs):
        if device.type == "cuda":
            torch.cuda.synchronize()
        ep_t0 = time.perf_counter()
        ep_loss_gpu = torch.zeros((), device=device, dtype=torch.float32)
        ep_batches = 0
        ep_rays = 0
        model.train()

        for batch in batcher:
            ctf_prog = min(1.0, global_step / ctf_steps)
            if not ctf_done:
                orig_model.set_coarse_to_fine_progress(ctf_prog)
                if ctf_prog >= 1.0:
                    ctf_done = True

            optimizer.zero_grad(set_to_none=True)
            ray_o = batch["ray_o"]
            ray_d = batch["ray_d"]
            hit_range = batch["hit_range"]
            hit_mask = batch["hit_mask"]

            _, _, round_outputs, p_hit = model(
                ray_o,
                ray_d,
                hit_range=hit_range,
                hit_mask=hit_mask,
                hit_refine_knots=args.hit_refine_knots,
            )
            loss = loss_fn(
                round_outputs=round_outputs,
                hit_range=hit_range,
                p_hit=p_hit,
                hit_mask=hit_mask,
                lambda_raydrop=args.lambda_raydrop,
                lambda_sky_cdf=args.lambda_sky_cdf,
                s_max=args.s_max,
                unified_crps=True,
            )

            if (global_step % orig_model.reg_every) == 0:
                reg_scale = float(orig_model.reg_every)
                if orig_model.lambda_curv > 0.0:
                    curv_eps = orig_model.curv_eps_start + ctf_prog * (
                        orig_model.curv_eps_end - orig_model.curv_eps_start
                    )
                    loss_curv = compute_3d_curvature_loss(
                        model=orig_model,
                        ray_o=ray_o,
                        ray_d=ray_d,
                        hit_range=hit_range,
                        hit_mask=hit_mask,
                        num_samples=orig_model.curv_samples,
                        eps=curv_eps,
                        s_max=args.s_max,
                    )
                    loss = loss + (reg_scale * orig_model.lambda_curv) * loss_curv
                if orig_model.lambda_hash_l2 > 0.0:
                    loss = loss + (reg_scale * orig_model.lambda_hash_l2) * orig_model.fine_hash_l2_loss()

            loss.backward()
            if mlp_params:
                torch.nn.utils.clip_grad_norm_(mlp_params, 5.0)
            optimizer.step()
            scheduler.step()

            ep_loss_gpu += loss.detach()
            ep_batches += 1
            ep_rays += ray_o.shape[0]
            total_rays_trained += ray_o.shape[0]
            global_step += 1

        if device.type == "cuda":
            torch.cuda.synchronize()
        ep_time = time.perf_counter() - ep_t0
        ep_loss = (ep_loss_gpu / max(1, ep_batches)).item()
        ep_rps = ep_rays / max(ep_time, 1e-6)
        ep_entry: Dict[str, Any] = {
            "epoch": epoch + 1,
            "rays_trained_cum": int(total_rays_trained),
            "loss": round(ep_loss, 5),
            "time_s": round(ep_time, 2),
            "rays_per_sec": round(ep_rps, 1),
        }

        if args.val_every > 0 and ((epoch + 1) % args.val_every == 0) and ((epoch + 1) < args.epochs):
            tv0 = time.perf_counter()
            val_r = evaluate_dataset_detailed(
                model=orig_model,
                split=split,
                device=device,
                eval_split="test",
                pose_subset=val_pose_subset,
                eval_knots=args.eval_knots,
                batch_size=4096,
            )
            val_time_total += time.perf_counter() - tv0
            p3v = val_r["plink_3sample"]
            rlv = val_r["ray_losses"]
            ep_entry["val_comp_cm"] = round(p3v["completion_cm"], 2)
            ep_entry["val_acc_cm"] = round(p3v["accuracy_cm"], 2)
            ep_entry["val_c_l1_cm"] = round(p3v["chamfer_l1_cm"], 2)
            ep_entry["val_f10"] = round(p3v["fscore_10cm"], 2)
            ep_entry["val_f20"] = round(p3v["fscore_20cm"], 2)
            ep_entry["val_p50_cm"] = round(rlv["med_range_p50_cm"], 2)
            print(
                f"Epoch [{epoch + 1:02d}/{args.epochs:02d}] Loss={ep_loss:.5f} | {ep_time:.1f}s ({ep_rps:,.0f} rays/s) "
                f"| Val({len(val_pose_subset)}p): C-l1={p3v['chamfer_l1_cm']:.2f}cm "
                f"(Comp={p3v['completion_cm']:.2f}, Acc={p3v['accuracy_cm']:.2f}) "
                f"F@10={p3v['fscore_10cm']:.2f}% F@20={p3v['fscore_20cm']:.2f}% p50={rlv['med_range_p50_cm']:.2f}cm",
                flush=True,
            )
        else:
            print(
                f"Epoch [{epoch + 1:02d}/{args.epochs:02d}] Loss={ep_loss:.5f} | {ep_time:.1f}s ({ep_rps:,.0f} rays/s)",
                flush=True,
            )
        epoch_logs.append(ep_entry)

    train_time = (time.perf_counter() - t_train0) - val_time_total
    steady_rps = float(np.mean([e["rays_per_sec"] for e in epoch_logs[1:]])) if len(epoch_logs) > 1 else epoch_logs[0]["rays_per_sec"]
    peak_alloc_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2) if device.type == "cuda" else 0.0
    peak_res_mb = torch.cuda.max_memory_reserved(device) / (1024 ** 2) if device.type == "cuda" else 0.0

    # Optional external TLS cloud for survey-grade ground truth evaluation (e.g. BotanicGarden Leica RTC360)
    tls_pts = None
    if args.tls_gt_cloud:
        origin_offset = np.asarray(scene_cfg.get("origin_offset", [0.0, 0.0, 0.0]), dtype=np.float64)
        tls_pts = load_external_tls_cloud(Path(args.tls_gt_cloud), origin_offset=origin_offset)
        print(f"Loaded external TLS reference cloud ({len(tls_pts):,} pts) from {args.tls_gt_cloud}", flush=True)

    eval_poses = te["poses"][: args.max_test_poses] if args.max_test_poses else te["poses"]
    print(f"\nEvaluating on {len(eval_poses)} held-out novel poses (K_eval={args.eval_knots})...", flush=True)
    plink_full = evaluate_dataset_detailed(
        model=orig_model,
        split=split,
        device=device,
        non_return_threshold=0.5,
        use_ray_drop_mask=True,
        batch_size=4096,
        eval_split="test",
        pose_subset=eval_poses,
        eval_knots=args.eval_knots,
        analyze_seams=(args.mode == "ray_submap"),
        tls_pts=tls_pts,
    )
    print(f"\n=== HELD-OUT NOVEL POSES ({args.name}, {len(eval_poses)} poses, K_eval={args.eval_knots}) ===")
    print(format_plink_summary(plink_full), flush=True)
    sensor_lbl = scene_cfg.get("sensor", {}).get("name", "LiDAR")
    print(f"[Latency]        {plink_full['mean_scan_infer_ms']:.1f} ms / {sensor_lbl} scan", flush=True)
    for reg, rdat in plink_full["by_region_3sample"].items():
        print(
            f"  Region {reg:26s} ({rdat['num_poses']:3d}p): Comp={rdat['completion_cm']:.2f}cm | "
            f"Acc={rdat['accuracy_cm']:.2f}cm | C-l1={rdat['chamfer_l1_cm']:.2f}cm | "
            f"F@10={rdat['fscore_10cm']:.2f}% | F@20={rdat['fscore_20cm']:.2f}%",
            flush=True,
        )
    if "seam_analysis" in plink_full:
        sa = plink_full["seam_analysis"]
        print(
            f"  [Voronoi Seam Autopsy] <1m seam: MAE={sa['seam_lt1m_mae_cm']:.2f}cm (p50={sa['seam_lt1m_p50_cm']:.2f}cm, n={sa['seam_lt1m_count']:,}) | "
            f"1-2.5m: MAE={sa['mid_1_to_2.5m_mae_cm']:.2f}cm (p50={sa['mid_1_to_2.5m_p50_cm']:.2f}cm) | "
            f">=2.5m interior: MAE={sa['interior_ge2.5m_mae_cm']:.2f}cm (p50={sa['interior_ge2.5m_p50_cm']:.2f}cm, n={sa['interior_ge2.5m_count']:,})",
            flush=True,
        )
    if "tls_gt_comparison" in plink_full:
        tc = plink_full["tls_gt_comparison"]
        print(
            f"  [External TLS GT] Comp={tc['completion_cm']:.2f}cm | Acc={tc['accuracy_cm']:.2f}cm | "
            f"C-l1={tc['chamfer_l1_cm']:.2f}cm | F@10={tc['fscore_10cm']:.2f}% | F@20={tc['fscore_20cm']:.2f}%",
            flush=True,
        )

    plink_cdf_only = evaluate_dataset_detailed(
        model=orig_model,
        split=split,
        device=device,
        non_return_threshold=0.5,
        use_ray_drop_mask=False,
        batch_size=4096,
        eval_split="test",
        pose_subset=eval_poses,
        eval_knots=args.eval_knots,
        analyze_seams=False,
    )
    print("\n=== HELD-OUT PURE CDF (no ray_drop gate) ===")
    print(format_plink_summary(plink_cdf_only), flush=True)

    lc_res = None
    if args.loop_closure_test and args.mode == "ray_submap":
        print("\nRunning Zero-Retrain Rigid SE(3) Loop-Closure Stress Test...", flush=True)
        lc_res = run_loop_closure_stress_test(orig_model, split, device, eval_knots=args.eval_knots)
        print(json.dumps(lc_res, indent=2), flush=True)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.export_decoder:
        dec_path = Path(args.export_decoder)
        dec_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(orig_model.decoder_state_dict(), dec_path)
        print(f"Exported SE(3)-invariant decoder -> {dec_path}", flush=True)

    if args.save_ckpt:
        ckpt_path = out_dir / f"{args.name}.pt"
        save_payload = build_lizard_checkpoint_payload(
            orig_model=orig_model,
            args=args,
            bbox_min=bbox_min,
            bbox_max=bbox_max,
            scene_bound=scene_bound,
            epoch_logs=epoch_logs,
            global_step=global_step,
        )
        torch.save(save_payload, ckpt_path)
        print(f"Saved checkpoint (train_live.py --load-map compatible) -> {ckpt_path}", flush=True)

    result = {
        "name": args.name,
        "dataset": args.dataset,
        "dataset_label": preset_label,
        "mode": args.mode,
        "args": vars(args),
        "num_keyframes": num_keyframes,
        "finest_voxel_cm": round(finest_vox_cm, 2),
        "total_params": int(total_params),
        "trainable_params": int(trainable_params),
        "fp16_map_mb": round(fp16_map_mb, 2),
        "fp32_map_mb": round(fp32_map_mb, 2),
        "hash_fp16_mb": round(hash_fp16_mb, 2),
        "udf_fp16_mb": round(udf_fp16_mb, 2),
        "setup_time_s": round(setup_time, 2),
        "train_time_s": round(train_time, 2),
        "mean_rays_per_sec": round(total_rays_trained / max(train_time, 1e-6), 1),
        "steady_rays_per_sec": round(steady_rps, 1),
        "peak_vram_alloc_mib": round(peak_alloc_mb, 1),
        "peak_vram_reserved_mib": round(peak_res_mb, 1),
        "final_train_loss": epoch_logs[-1]["loss"],
        "epoch_logs": epoch_logs,
        "plink_test": plink_full,
        "plink_test_cdf_only": plink_cdf_only,
        "loop_closure_test": lc_res,
    }

    json_path = out_dir / f"{args.name}.json"
    json_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"Saved results JSON -> {json_path}", flush=True)


if __name__ == "__main__":
    main()
