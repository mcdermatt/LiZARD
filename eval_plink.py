#!/usr/bin/env python3
"""
eval_plink.py
=============
Exact PLiNK (McDermott & Rife, arXiv:2411.01725, Section V) evaluation suite for
LiZARD HashSCKNetwork (single global model OR multi-chunk SubmapManager).

Computes on held-out novel sensor poses (zero data leakage):
  1. PLiNK Table I / II 3D Reprojection Metrics (per-scan collocated 3D NN, averaged over poses):
       - Map Completion (cm, lower is better): GT -> Pred one-way 3D NN distance
       - Map Accuracy   (cm, lower is better): Pred -> GT one-way 3D NN distance
       - L1-Chamfer C-l1 (cm, lower is better): 0.5 * (Completion + Accuracy)
       - F-Score @ 10cm (%, higher is better): Mai City threshold
       - F-Score @ 20cm (%, higher is better): Newer College threshold
     Reported for:
       - PLiNK 3-sample stochastic CDF inversion (Eq. 11, Table I "PLiNK multi")
       - Deterministic median CDF inversion (C^{-1}(0.5))
  2. PLiNK Exact Distributional / Ray Losses (Eq. 10 & Eq. 15):
       - L_C (exact continuous CRPS integral, m) and Root-CRPS (cm)
       - Wasserstein-1 / L1 CDF error (cm)
       - L_drop (ray-drop BCE) and hit/miss classification accuracy (%)
       - Ray-wise median range MAE and median abs error (cm) on hitting rays
       - Sky/non-return leakage: mean C(s_max) on non-returning rays
  3. Bayes-Optimal Oracle Floor:
       - Uses samples [1,2,3] vs sample [0] of the held-out GT scans to measure
         the irreducible stochastic error from porous multi-return foliage.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from scipy.spatial import cKDTree

from sck_model import exact_continuous_cdf_loss
from submap_sck import KeyframeChunk, invert_se3, ray_aabb_intersect, transform_rays


def split_dataset_by_poses(
    data_dir: Path,
    holdout_stride: int = 5,
    holdout_offset: int = 2,
) -> Dict[str, Any]:
    """Splits training_scans.npz into disjoint train poses and held-out novel test poses."""
    data_dir = Path(data_dir)
    npz = np.load(data_dir / "training_scans.npz", allow_pickle=True)
    rays_o = npz["rays_o"].astype(np.float32)
    rays_d = npz["rays_d"].astype(np.float32)
    hit_ranges = npz["hit_ranges"].astype(np.float32)
    hit_masks = npz["hit_masks"].astype(np.float32)
    pose_indices = npz["pose_indices"].astype(np.int32)
    sensor_positions = npz["sensor_positions"].astype(np.float32)
    sensor_rotations = npz["sensor_rotations"].astype(np.float32)

    with open(data_dir / "scene_config.json", "r", encoding="utf-8") as f:
        scene_cfg = json.load(f)

    unique_poses = np.unique(pose_indices)
    test_poses = set(int(p) for p in unique_poses if (int(p) % holdout_stride) == holdout_offset)
    train_poses = set(int(p) for p in unique_poses if int(p) not in test_poses)

    is_test = np.isin(pose_indices, list(test_poses))
    is_train = ~is_test

    return {
        "train": {
            "rays_o": rays_o[is_train],
            "rays_d": rays_d[is_train],
            "hit_ranges": hit_ranges[is_train],
            "hit_masks": hit_masks[is_train],
            "pose_indices": pose_indices[is_train],
            "poses": sorted(train_poses),
        },
        "test": {
            "rays_o": rays_o[is_test],
            "rays_d": rays_d[is_test],
            "hit_ranges": hit_ranges[is_test],
            "hit_masks": hit_masks[is_test],
            "pose_indices": pose_indices[is_test],
            "poses": sorted(test_poses),
        },
        "sensor_positions": sensor_positions,
        "sensor_rotations": sensor_rotations,
        "scene_cfg": scene_cfg,
        "samples_per_ray": int(scene_cfg.get("samples_per_ray", 4)),
    }


def plink_cloud_metrics(
    gt_pts: np.ndarray,
    pred_pts: np.ndarray,
    thresholds_m: Tuple[float, ...] = (0.10, 0.20),
) -> Dict[str, float]:
    """Exact PLiNK Section V metrics between a GT scan and a synthetic scan (in cm / %)."""
    if len(gt_pts) == 0 or len(pred_pts) == 0:
        out = {
            "completion_cm": float("nan"),
            "accuracy_cm": float("nan"),
            "chamfer_l1_cm": float("nan"),
            "n_gt": float(len(gt_pts)),
            "n_pred": float(len(pred_pts)),
        }
        for tau in thresholds_m:
            tag = f"fscore_{int(round(tau * 100))}cm"
            out[tag] = 0.0
        return out

    tree_pred = cKDTree(pred_pts)
    d_gt_to_pred, _ = tree_pred.query(gt_pts, k=1, workers=-1)

    tree_gt = cKDTree(gt_pts)
    d_pred_to_gt, _ = tree_gt.query(pred_pts, k=1, workers=-1)

    comp_cm = float(d_gt_to_pred.mean() * 100.0)
    acc_cm = float(d_pred_to_gt.mean() * 100.0)
    c_l1_cm = 0.5 * (comp_cm + acc_cm)

    out = {
        "completion_cm": comp_cm,
        "accuracy_cm": acc_cm,
        "chamfer_l1_cm": c_l1_cm,
        "comp_median_cm": float(np.median(d_gt_to_pred) * 100.0),
        "acc_median_cm": float(np.median(d_pred_to_gt) * 100.0),
        "n_gt": float(len(gt_pts)),
        "n_pred": float(len(pred_pts)),
    }
    for tau in thresholds_m:
        recall = float((d_gt_to_pred < tau).mean())
        prec = float((d_pred_to_gt < tau).mean())
        f1 = (2.0 * prec * recall / (prec + recall)) * 100.0 if (prec + recall) > 0.0 else 0.0
        tag = int(round(tau * 100))
        out[f"precision_{tag}cm"] = prec * 100.0
        out[f"recall_{tag}cm"] = recall * 100.0
        out[f"fscore_{tag}cm"] = f1
    return out


def compute_oracle_floor(split: Dict[str, Any]) -> Dict[str, Any]:
    """Computes the Bayes-optimal PLiNK floor using held-out GT samples [1,2,3] vs [0]."""
    test = split["test"]
    spr = split["samples_per_ray"]
    per_pose_3vs1 = []
    per_pose_1vs1 = []

    for pid in test["poses"]:
        sel = test["pose_indices"] == pid
        ro = test["rays_o"][sel]
        rd = test["rays_d"][sel]
        hr = test["hit_ranges"][sel]
        hm = test["hit_masks"][sel] > 0.5
        n_unique = len(ro) // spr

        # Sample 0 as the captured GT scan
        m0 = hm[:n_unique]
        gt0 = ro[:n_unique][m0] + hr[:n_unique][m0, None] * rd[:n_unique][m0]

        # Samples 1, 2, 3 as 3 independent stochastic draws from exact GT distribution
        m123 = hm[n_unique : 4 * n_unique]
        pred3 = ro[n_unique : 4 * n_unique][m123] + hr[n_unique : 4 * n_unique][m123, None] * rd[n_unique : 4 * n_unique][m123]

        # Sample 1 alone as 1-sample stochastic draw
        m1 = hm[n_unique : 2 * n_unique]
        pred1 = ro[n_unique : 2 * n_unique][m1] + hr[n_unique : 2 * n_unique][m1, None] * rd[n_unique : 2 * n_unique][m1]

        per_pose_3vs1.append(plink_cloud_metrics(gt0, pred3))
        per_pose_1vs1.append(plink_cloud_metrics(gt0, pred1))

    def _agg(rows: List[Dict[str, float]]) -> Dict[str, float]:
        keys = rows[0].keys()
        return {k: float(np.nanmean([r[k] for r in rows])) for k in keys}

    return {
        "num_test_poses": len(test["poses"]),
        "oracle_3sample_vs_1gt": _agg(per_pose_3vs1),
        "oracle_1sample_vs_1gt": _agg(per_pose_1vs1),
    }


def _invert_cdf_batch(s_ext: torch.Tensor, c_ext: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Inverts monotonic piecewise-linear CDF (B, K+1) for targets (B, S) -> ranges (B, S)."""
    K = s_ext.shape[1] - 1
    idx = torch.searchsorted(c_ext.contiguous(), target.contiguous(), right=True).clamp(1, K)
    idx_l = idx - 1
    c0 = torch.gather(c_ext, 1, idx_l)
    c1 = torch.gather(c_ext, 1, idx)
    s0 = torch.gather(s_ext, 1, idx_l)
    s1 = torch.gather(s_ext, 1, idx)
    alpha = torch.clamp((target - c0) / torch.clamp(c1 - c0, min=1e-5), 0.0, 1.0)
    return s0 + alpha * (s1 - s0)


def _eval_cdf_batch(s_ext: torch.Tensor, c_ext: torch.Tensor, q_ranges: torch.Tensor) -> torch.Tensor:
    """Evaluates monotonic piecewise-linear CDF (B, K+1) at q_ranges (B,) -> (B,)."""
    K = s_ext.shape[1] - 1
    q = q_ranges.unsqueeze(-1).contiguous()
    idx = torch.searchsorted(s_ext.contiguous(), q, right=True).clamp(1, K)
    idx_l = idx - 1
    s0 = torch.gather(s_ext, 1, idx_l).squeeze(-1)
    s1 = torch.gather(s_ext, 1, idx).squeeze(-1)
    c0 = torch.gather(c_ext, 1, idx_l).squeeze(-1)
    c1 = torch.gather(c_ext, 1, idx).squeeze(-1)
    alpha = torch.clamp((q_ranges - s0) / torch.clamp(s1 - s0, min=1e-5), 0.0, 1.0)
    return c0 + alpha * (c1 - c0)


@torch.no_grad()
def evaluate_global_model_plink(
    model: torch.nn.Module,
    split: Dict[str, Any],
    device: torch.device,
    non_return_threshold: float = 0.5,
    use_ray_drop_mask: bool = True,
    n_stochastic_samples: int = 3,
    batch_size: int = 8192,
    seed: int = 1234,
    eval_split: str = "test",
    max_poses: Optional[int] = None,
    eval_knots: Optional[int] = None,
) -> Dict[str, Any]:
    """Evaluates a single global HashSCKNetwork with exact PLiNK paper metrics."""
    eval_model = getattr(model, "_orig_mod", model)
    was_training = eval_model.training
    orig_knots = eval_model.num_knots
    if eval_knots is not None and getattr(eval_model, "knot_mode", None) == "udf":
        eval_model.num_knots = int(eval_knots)
    eval_model.eval()
    s_max = float(eval_model.s_max)

    data = split[eval_split]
    spr = split["samples_per_ray"]
    poses = data["poses"][:max_poses] if max_poses is not None else data["poses"]

    gen = torch.Generator(device=device)
    gen.manual_seed(seed)

    rows_3s = []
    rows_med = []

    # Global ray-wise distributional accumulators (over all spr samples per pose)
    sum_l2 = 0.0
    sum_l1 = 0.0
    n_hit_rays = 0
    sum_sky_cmax = 0.0
    n_sky_rays = 0
    sum_bce = 0.0
    correct_drop = 0
    n_total_rays = 0
    abs_med_errs: List[np.ndarray] = []

    t0 = time.perf_counter()

    for pid in poses:
        sel = data["pose_indices"] == pid
        ro_all = data["rays_o"][sel]
        rd_all = data["rays_d"][sel]
        hr_all = data["hit_ranges"][sel]
        hm_all = data["hit_masks"][sel]
        n_unique = len(ro_all) // spr

        # Evaluate model ONCE on the n_unique rays for this pose
        ro_u = torch.from_numpy(ro_all[:n_unique]).to(device)
        rd_u = torch.from_numpy(rd_all[:n_unique]).to(device)

        s_list, c_list, ph_list = [], [], []
        for i in range(0, n_unique, batch_size):
            j = min(i + batch_size, n_unique)
            sk, ck, _, ph = eval_model(ro_u[i:j], rd_u[i:j])
            s_list.append(sk.float())
            c_list.append(ck.float())
            ph_list.append(ph.float().view(-1))
        s_knots = torch.cat(s_list, dim=0)  # (U, K)
        c_knots = torch.cat(c_list, dim=0)  # (U, K)
        p_hit = torch.cat(ph_list, dim=0)   # (U,)

        s_ext = F.pad(s_knots, (1, 0), value=0.0)
        c_ext = F.pad(c_knots, (1, 0), value=0.0)
        c_max = c_ext[:, -1]

        # 1. Exact PLiNK ray losses across all spr GT samples at this pose
        hr_t = torch.from_numpy(hr_all).to(device)
        hm_t = torch.from_numpy(hm_all).to(device)
        for s_idx in range(spr):
            a = s_idx * n_unique
            b = a + n_unique
            hr_s = hr_t[a:b]
            hm_s = hm_t[a:b]
            is_hit = hm_s > 0.5
            is_sky = ~is_hit

            l1_ray, l2_ray = exact_continuous_cdf_loss(
                s_knots, c_knots, hr_s, s_max=s_max, compute_l1=True
            )
            if is_hit.any():
                sum_l2 += float(l2_ray[is_hit].sum().item())
                sum_l1 += float(l1_ray[is_hit].sum().item())
                n_hit_rays += int(is_hit.sum().item())
            if is_sky.any():
                sum_sky_cmax += float(c_max[is_sky].sum().item())
                n_sky_rays += int(is_sky.sum().item())

            bce = F.binary_cross_entropy(p_hit.clamp(1e-6, 1.0 - 1e-6), hm_s, reduction="sum")
            sum_bce += float(bce.item())
            pred_hit = (1.0 - p_hit) <= non_return_threshold
            correct_drop += int((pred_hit == is_hit).sum().item())
            n_total_rays += n_unique

        # Ray-drop gating
        if use_ray_drop_mask:
            ray_ok = (1.0 - p_hit) <= non_return_threshold
        else:
            ray_ok = torch.ones_like(p_hit, dtype=torch.bool)

        # 2. PLiNK 3-sample stochastic rendering (Eq. 11)
        u_rand = torch.rand((n_unique, n_stochastic_samples), device=device, generator=gen)
        r_stoch = _invert_cdf_batch(s_ext, c_ext, u_rand)  # (U, S)
        valid_stoch = ray_ok.unsqueeze(1) & (u_rand <= c_max.unsqueeze(1))
        pts_stoch = (
            ro_u.unsqueeze(1) + r_stoch.unsqueeze(-1) * rd_u.unsqueeze(1)
        )[valid_stoch].cpu().numpy()

        # 3. Deterministic median rendering (CDF = 0.5)
        u_med = torch.full((n_unique, 1), 0.5, device=device)
        r_med = _invert_cdf_batch(s_ext, c_ext, u_med).squeeze(-1)
        valid_med = ray_ok & (c_max >= 0.5)
        pts_med = (ro_u[valid_med] + r_med[valid_med].unsqueeze(-1) * rd_u[valid_med]).cpu().numpy()

        # Ray-wise median range error against sample 0 true hits
        m0 = hm_all[:n_unique] > 0.5
        hr0 = hr_all[:n_unique]
        r_med_np = r_med.cpu().numpy()
        valid_med_np = valid_med.cpu().numpy()
        both_m0 = m0 & valid_med_np
        if both_m0.any():
            abs_med_errs.append(np.abs(r_med_np[both_m0] - hr0[both_m0]))

        # GT scan (sample 0, matching a single captured LiDAR scan at this pose)
        gt0 = ro_all[:n_unique][m0] + hr0[m0, None] * rd_all[:n_unique][m0]

        rows_3s.append(plink_cloud_metrics(gt0, pts_stoch))
        rows_med.append(plink_cloud_metrics(gt0, pts_med))

    eval_model.num_knots = orig_knots
    if was_training:
        eval_model.train()

    def _agg(rows: List[Dict[str, float]]) -> Dict[str, float]:
        keys = rows[0].keys()
        return {k: float(np.nanmean([r[k] for r in rows])) for k in keys}

    mean_l2 = sum_l2 / max(1, n_hit_rays)
    mean_l1 = sum_l1 / max(1, n_hit_rays)
    all_med_err = np.concatenate(abs_med_errs) if abs_med_errs else np.array([float("nan")])

    return {
        "eval_split": eval_split,
        "num_poses": len(poses),
        "eval_time_s": round(time.perf_counter() - t0, 2),
        "non_return_threshold": non_return_threshold,
        "use_ray_drop_mask": use_ray_drop_mask,
        "plink_3sample": _agg(rows_3s),
        "plink_median": _agg(rows_med),
        "ray_losses": {
            "crps_L_C_m": mean_l2,
            "root_crps_cm": math.sqrt(max(mean_l2, 0.0)) * 100.0,
            "wasserstein1_cm": mean_l1 * 100.0,
            "raydrop_bce": sum_bce / max(1, n_total_rays),
            "raydrop_acc_pct": 100.0 * correct_drop / max(1, n_total_rays),
            "sky_cmax_leak": sum_sky_cmax / max(1, n_sky_rays),
            "med_range_mae_cm": float(np.nanmean(all_med_err) * 100.0),
            "med_range_p50_cm": float(np.nanmedian(all_med_err) * 100.0),
        },
    }


@torch.no_grad()
def chain_submap_cdf_for_rays(
    chunks: Sequence[KeyframeChunk],
    rays_o: torch.Tensor,
    rays_d: torch.Tensor,
    n_samples: int = 3,
    non_return_threshold: float = 0.5,
    use_ray_drop_mask: bool = True,
    batch_size: int = 8192,
    generator: Optional[torch.Generator] = None,
    s_max_global: float = 30.0,
    cdf_grid_bins: int = 128,
) -> Dict[str, torch.Tensor]:
    """Chains multi-chunk Beer-Lambert survival transmittance across overlapping chunks.

    Returns both:
      - Exact stochastic samples (n_samples per ray) & deterministic median range
      - A unified monotonic global CDF sampled on `cdf_grid_bins` points over [0, s_max_global]
        (for computing exact PLiNK CRPS / Wasserstein-1 across multi-chunk rays!).
    """
    device = rays_o.device
    U = rays_o.shape[0]
    sensor_o = rays_o[0]
    max_reach = s_max_global + 2.0 * max(c.bound for c in chunks)
    ordered = sorted(
        [c for c in chunks if float(torch.linalg.norm(c.center_world - sensor_o).item()) <= max_reach],
        key=lambda c: float(torch.linalg.norm(c.center_world - sensor_o).item()),
    )
    if not ordered:
        ordered = [min(chunks, key=lambda c: float(torch.linalg.norm(c.center_world - sensor_o).item()))]

    # Use core_bound Voronoi / non-overlapping slabs OR Beer-Lambert chaining with exact segment clipping!
    # IMPORTANT: Chunks overlap (e.g. bound=10m, spawn_dist=10m). In Beer-Lambert chaining,
    # if two chunks overlap in space, evaluating the SAME spatial segment in BOTH chunks would
    # DOUBLE-COUNT the hazard! Using each ray's t_start = max(t_enter, prev_t_exit) or
    # Voronoi ownership (nearest chunk center per segment / core_bound) prevents double-counting!
    # Wait: let's follow exact render_submap_cloud_fast_gpu semantics AND compare with non-overlapping
    # core-clipped chaining!
    u_stoch = torch.rand((U, n_samples), device=device, generator=generator)
    r_stoch = torch.zeros((U, n_samples), device=device, dtype=torch.float32)
    valid_stoch = torch.zeros((U, n_samples), device=device, dtype=torch.bool)

    r_med = torch.zeros((U,), device=device, dtype=torch.float32)
    valid_med = torch.zeros((U,), device=device, dtype=torch.bool)

    transmittance = torch.ones((U,), device=device, dtype=torch.float32)
    # Track farthest distance already integrated along each ray to prevent overlapping double-counting
    t_cursor = torch.zeros((U,), device=device, dtype=torch.float32)

    # Also accumulate unified global CDF on a fine grid for CRPS / W1 evaluation
    s_grid = torch.linspace(0.05, s_max_global, cdf_grid_bins, device=device, dtype=torch.float32)
    log_T_grid = torch.zeros((U, cdf_grid_bins), device=device, dtype=torch.float32)
    p_hit_any = torch.zeros((U,), device=device, dtype=torch.float32)

    for c in ordered:
        T_k_w = invert_se3(c.T_world_from_kf)
        ro_k, rd_k = transform_rays(rays_o, rays_d, T_k_w)
        # Intersect against chunk bound
        hits_box, t_enter, t_exit = ray_aabb_intersect(ro_k, rd_k, c.bound)
        # Advance entry past already-integrated ray prefix to prevent double-counting overlapping chunks!
        t_start = torch.maximum(t_enter, t_cursor)
        seg_len = t_exit - t_start
        active_mask = hits_box & (seg_len >= c.model.s_min) & (t_start < s_max_global)
        if not active_mask.any():
            continue

        active_idx = torch.nonzero(active_mask, as_tuple=False).squeeze(-1)
        was_training = c.model.training
        c.model.eval()

        for b0 in range(0, active_idx.shape[0], batch_size):
            b_idx = active_idx[b0 : b0 + batch_size]
            ts = t_start[b_idx]
            te_raw = t_exit[b_idx]
            chord = torch.clamp(te_raw - ts, min=c.model.s_min, max=c.model.s_max)
            bo = ro_k[b_idx] + ts.unsqueeze(-1) * rd_k[b_idx]
            bd = rd_k[b_idx]

            s_knots, c_knots, _, p_hit = c.model(bo, bd)
            s_ext = F.pad(s_knots.float(), (1, 0), value=0.0)
            c_ext = F.pad(c_knots.float(), (1, 0), value=0.0)

            c_at_chord = _eval_cdf_batch(s_ext, c_ext, chord)
            c_ext = torch.minimum(c_ext, c_at_chord.unsqueeze(-1))

            ph_1d = p_hit.float().view(-1)
            p_hit_any[b_idx] = torch.maximum(p_hit_any[b_idx], ph_1d)
            if use_ray_drop_mask:
                ray_ok = (1.0 - ph_1d) <= non_return_threshold
                c_eff = torch.where(ray_ok.unsqueeze(-1), c_ext, torch.zeros_like(c_ext))
            else:
                ray_ok = torch.ones_like(ph_1d, dtype=torch.bool)
                c_eff = c_ext
            c_max_loc = c_eff[:, -1]

            T_prev = transmittance[b_idx]
            c_entry = 1.0 - T_prev
            c_global = 1.0 - T_prev.unsqueeze(-1) * (1.0 - c_eff)
            c_max_g = c_global[:, -1]

            # Median
            need_med = ~valid_med[b_idx]
            med_hit = need_med & ray_ok & (c_max_g >= 0.5) & (0.5 > c_entry)
            if med_hit.any():
                mt = torch.full((b_idx.shape[0], 1), 0.5, device=device)
                s_m = torch.clamp(_invert_cdf_batch(s_ext, c_global, mt).squeeze(-1), max=chord)
                r_med[b_idx[med_hit]] = ts[med_hit] + s_m[med_hit]
                valid_med[b_idx[med_hit]] = True

            # Stochastic samples (U, S)
            ut = u_stoch[b_idx]  # (B, S)
            need_s = ~valid_stoch[b_idx]
            hit_s = need_s & ray_ok.unsqueeze(1) & (c_max_g.unsqueeze(1) >= ut) & (ut > c_entry.unsqueeze(1))
            if hit_s.any():
                s_p = torch.clamp(_invert_cdf_batch(s_ext, c_global, ut), max=chord.unsqueeze(1))
                world_r = ts.unsqueeze(1) + s_p
                cur_r = r_stoch[b_idx]
                cur_v = valid_stoch[b_idx]
                r_stoch[b_idx] = torch.where(hit_s, world_r, cur_r)
                valid_stoch[b_idx] = cur_v | hit_s

            # Accumulate global CDF on s_grid via log survival
            # For each grid point s in [ts, ts + chord], local distance is (s - ts)
            q_loc = (s_grid.unsqueeze(0) - ts.unsqueeze(1)).clamp(min=0.0)
            q_clamped = torch.minimum(q_loc, chord.unsqueeze(1))
            # Evaluate c_eff at q_clamped (B, G)
            K = s_ext.shape[1] - 1
            idx = torch.searchsorted(s_ext.contiguous(), q_clamped.contiguous(), right=True).clamp(1, K)
            idx_l = idx - 1
            s0 = torch.gather(s_ext, 1, idx_l)
            s1 = torch.gather(s_ext, 1, idx)
            c0 = torch.gather(c_eff, 1, idx_l)
            c1 = torch.gather(c_eff, 1, idx)
            alpha = torch.clamp((q_clamped - s0) / torch.clamp(s1 - s0, min=1e-5), 0.0, 1.0)
            c_g_loc = torch.where(s_grid.unsqueeze(0) > ts.unsqueeze(1), c0 + alpha * (c1 - c0), torch.zeros_like(alpha))
            log_T_grid[b_idx] += torch.log((1.0 - c_g_loc).clamp(min=1e-6))

            transmittance[b_idx] = T_prev * torch.clamp(1.0 - c_max_loc, min=0.0, max=1.0)
            t_cursor[b_idx] = torch.maximum(t_cursor[b_idx], ts + chord)

        if was_training:
            c.model.train()

    c_grid = 1.0 - torch.exp(log_T_grid)
    return {
        "r_stoch": r_stoch,
        "valid_stoch": valid_stoch,
        "r_med": r_med,
        "valid_med": valid_med,
        "s_grid": s_grid.unsqueeze(0).expand(U, -1),
        "c_grid": c_grid,
        "p_hit": p_hit_any,
        "c_max": 1.0 - transmittance,
    }


@torch.no_grad()
def evaluate_submap_plink(
    chunks: Sequence[KeyframeChunk],
    split: Dict[str, Any],
    device: torch.device,
    non_return_threshold: float = 0.5,
    use_ray_drop_mask: bool = True,
    n_stochastic_samples: int = 3,
    batch_size: int = 8192,
    seed: int = 1234,
    eval_split: str = "test",
    max_poses: Optional[int] = None,
    s_max_global: float = 30.0,
    eval_knots: Optional[int] = None,
) -> Dict[str, Any]:
    """Evaluates a multi-chunk SubmapManager with exact PLiNK paper metrics."""
    orig_knots = [c.model.num_knots for c in chunks]
    if eval_knots is not None:
        for c in chunks:
            if getattr(c.model, "knot_mode", None) == "udf":
                c.model.num_knots = int(eval_knots)
    data = split[eval_split]
    spr = split["samples_per_ray"]
    poses = data["poses"][:max_poses] if max_poses is not None else data["poses"]

    gen = torch.Generator(device=device)
    gen.manual_seed(seed)

    rows_3s, rows_med = [], []
    sum_l2 = 0.0
    sum_l1 = 0.0
    n_hit_rays = 0
    sum_sky_cmax = 0.0
    n_sky_rays = 0
    sum_bce = 0.0
    correct_drop = 0
    n_total_rays = 0
    abs_med_errs: List[np.ndarray] = []

    t0 = time.perf_counter()
    for pid in poses:
        sel = data["pose_indices"] == pid
        ro_all = data["rays_o"][sel]
        rd_all = data["rays_d"][sel]
        hr_all = data["hit_ranges"][sel]
        hm_all = data["hit_masks"][sel]
        n_unique = len(ro_all) // spr

        ro_u = torch.from_numpy(ro_all[:n_unique]).to(device)
        rd_u = torch.from_numpy(rd_all[:n_unique]).to(device)

        res = chain_submap_cdf_for_rays(
            chunks=chunks,
            rays_o=ro_u,
            rays_d=rd_u,
            n_samples=n_stochastic_samples,
            non_return_threshold=non_return_threshold,
            use_ray_drop_mask=use_ray_drop_mask,
            batch_size=batch_size,
            generator=gen,
            s_max_global=s_max_global,
        )

        s_grid = res["s_grid"]
        c_grid = res["c_grid"]
        p_hit = res["p_hit"]
        c_max = res["c_max"]

        hr_t = torch.from_numpy(hr_all).to(device)
        hm_t = torch.from_numpy(hm_all).to(device)
        for s_idx in range(spr):
            a = s_idx * n_unique
            b = a + n_unique
            hr_s = hr_t[a:b]
            hm_s = hm_t[a:b]
            is_hit = hm_s > 0.5
            is_sky = ~is_hit

            l1_ray, l2_ray = exact_continuous_cdf_loss(
                s_grid, c_grid, hr_s, s_max=s_max_global, compute_l1=True
            )
            if is_hit.any():
                sum_l2 += float(l2_ray[is_hit].sum().item())
                sum_l1 += float(l1_ray[is_hit].sum().item())
                n_hit_rays += int(is_hit.sum().item())
            if is_sky.any():
                sum_sky_cmax += float(c_max[is_sky].sum().item())
                n_sky_rays += int(is_sky.sum().item())

            bce = F.binary_cross_entropy(p_hit.clamp(1e-6, 1.0 - 1e-6), hm_s, reduction="sum")
            sum_bce += float(bce.item())
            pred_hit = (1.0 - p_hit) <= non_return_threshold
            correct_drop += int((pred_hit == is_hit).sum().item())
            n_total_rays += n_unique

        r_stoch = res["r_stoch"]
        valid_stoch = res["valid_stoch"]
        pts_stoch = (
            ro_u.unsqueeze(1) + r_stoch.unsqueeze(-1) * rd_u.unsqueeze(1)
        )[valid_stoch].cpu().numpy()

        r_med = res["r_med"]
        valid_med = res["valid_med"]
        pts_med = (ro_u[valid_med] + r_med[valid_med].unsqueeze(-1) * rd_u[valid_med]).cpu().numpy()

        m0 = hm_all[:n_unique] > 0.5
        hr0 = hr_all[:n_unique]
        both_m0 = m0 & valid_med.cpu().numpy()
        if both_m0.any():
            abs_med_errs.append(np.abs(r_med.cpu().numpy()[both_m0] - hr0[both_m0]))

        gt0 = ro_all[:n_unique][m0] + hr0[m0, None] * rd_all[:n_unique][m0]
        rows_3s.append(plink_cloud_metrics(gt0, pts_stoch))
        rows_med.append(plink_cloud_metrics(gt0, pts_med))

    for c, ok in zip(chunks, orig_knots):
        c.model.num_knots = ok

    def _agg(rows: List[Dict[str, float]]) -> Dict[str, float]:
        keys = rows[0].keys()
        return {k: float(np.nanmean([r[k] for r in rows])) for k in keys}

    mean_l2 = sum_l2 / max(1, n_hit_rays)
    mean_l1 = sum_l1 / max(1, n_hit_rays)
    all_med_err = np.concatenate(abs_med_errs) if abs_med_errs else np.array([float("nan")])

    return {
        "eval_split": eval_split,
        "num_poses": len(poses),
        "eval_time_s": round(time.perf_counter() - t0, 2),
        "non_return_threshold": non_return_threshold,
        "use_ray_drop_mask": use_ray_drop_mask,
        "plink_3sample": _agg(rows_3s),
        "plink_median": _agg(rows_med),
        "ray_losses": {
            "crps_L_C_m": mean_l2,
            "root_crps_cm": math.sqrt(max(mean_l2, 0.0)) * 100.0,
            "wasserstein1_cm": mean_l1 * 100.0,
            "raydrop_bce": sum_bce / max(1, n_total_rays),
            "raydrop_acc_pct": 100.0 * correct_drop / max(1, n_total_rays),
            "sky_cmax_leak": sum_sky_cmax / max(1, n_sky_rays),
            "med_range_mae_cm": float(np.nanmean(all_med_err) * 100.0),
            "med_range_p50_cm": float(np.nanmedian(all_med_err) * 100.0),
        },
    }


def format_plink_summary(res: Dict[str, Any]) -> str:
    p3 = res["plink_3sample"]
    pm = res["plink_median"]
    rl = res["ray_losses"]
    return (
        f"[PLiNK 3-sample] Comp={p3['completion_cm']:.2f}cm | Acc={p3['accuracy_cm']:.2f}cm | "
        f"C-l1={p3['chamfer_l1_cm']:.2f}cm | F@10cm={p3['fscore_10cm']:.2f}% | F@20cm={p3['fscore_20cm']:.2f}%\n"
        f"[PLiNK Median]   Comp={pm['completion_cm']:.2f}cm | Acc={pm['accuracy_cm']:.2f}cm | "
        f"C-l1={pm['chamfer_l1_cm']:.2f}cm | F@10cm={pm['fscore_10cm']:.2f}% | F@20cm={pm['fscore_20cm']:.2f}%\n"
        f"[Ray Losses]     L_C(CRPS)={rl['crps_L_C_m']:.4f}m | Root-CRPS={rl['root_crps_cm']:.2f}cm | "
        f"W1={rl['wasserstein1_cm']:.2f}cm | DropBCE={rl['raydrop_bce']:.4f} ({rl['raydrop_acc_pct']:.2f}%) | "
        f"SkyLeak={rl['sky_cmax_leak']:.4f} | MedMAE={rl['med_range_mae_cm']:.2f}cm (p50={rl['med_range_p50_cm']:.2f}cm)"
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=str, default="data_forest_trail")
    parser.add_argument("--oracle", action="store_true")
    args = parser.parse_args()

    split = split_dataset_by_poses(Path(args.data_dir))
    print(
        f"Split '{args.data_dir}': {len(split['train']['poses'])} train poses ({len(split['train']['rays_o']):,} rays) | "
        f"{len(split['test']['poses'])} test poses ({len(split['test']['rays_o']):,} rays)"
    )
    if args.oracle:
        oracle = compute_oracle_floor(split)
        print(json.dumps(oracle, indent=2))
