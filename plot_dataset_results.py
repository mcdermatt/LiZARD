#!/usr/bin/env python3
"""
plot_dataset_results.py
=======================
Generalized publication-grade diagnostic & benchmark visualization suite for
LiZARD real-world LiDAR datasets (Wytham Woods, Evo, BotanicGarden, Oxford Spires).

Automatically discovers experiment `.json` and `.pt` results in `--results-dir`
and generates:
  1. `<prefix>_leaderboard_pareto.png`
       4-panel comparison: C-l1/Comp/Acc, F@10 & F@20, dynamic regional breakdown,
       and Hash Memory vs F@10 Pareto frontier.
  2. `<prefix>_full_scene_reconstruction.png`
       Held-out novel-pose top-down BEV reconstruction: Ground Truth vs Best Global
       vs Best Ray-Routed Submap (with keyframe anchors) + 3D NN error heatmap.
  3. `<prefix>_convergence_and_loop_closure.png`
       3-panel deep dive: validation convergence curves, Zero-Retrain Rigid SE(3)
       loop-closure stress test, and Voronoi seam vs. interior autopsy.
  4. `<prefix>_sample_ray_cdfs.png`
       Learned continuous return CDFs C(s) on 3 real held-out LiDAR rays:
       sharp solid surface, porous foliage/canopy, and open sky non-return.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from scipy.spatial import cKDTree

from eval_plink import _invert_cdf_batch, split_dataset_by_poses
from hash_sck_model import HashSCKNetwork, KeyframeRoutedHashGrid
from train_dataset import DATASET_PRESETS


def _style_dark_ax(ax) -> None:
    ax.set_facecolor("#1e293b")
    ax.tick_params(colors="#e2e8f0", labelsize=8.5)
    ax.xaxis.label.set_color("#e2e8f0")
    ax.yaxis.label.set_color("#e2e8f0")
    ax.title.set_color("#f8fafc")
    for sp in ax.spines.values():
        sp.set_color("#475569")
    ax.grid(True, alpha=0.22, color="#94a3b8")


def load_model_from_ckpt(ckpt_path: Path, device: torch.device, eval_knots: int = 128) -> HashSCKNetwork:
    """Loads a checkpoint saved by `train_dataset.py` or `benchmark_nc03.py`."""
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    a = ck["args"]
    raw_mode = ck.get("train_mode") or ck.get("mode", "global")
    is_sub = raw_mode in ("ray_submap", "ray-submap")

    if "model_config" in ck and ck["model_config"] is not None:
        mc = dict(ck["model_config"])
        for k in ("udf_bbox_min", "udf_bbox_max", "hash_bbox_min", "hash_bbox_max"):
            if k in mc and mc[k] is not None:
                mc[k] = tuple(float(v) for v in mc[k])
        model = HashSCKNetwork(**mc)
        if is_sub and ck.get("submap_grid_config") is not None:
            sc = ck["submap_grid_config"]
            kf_t = sc["kf_poses"]
            kf_poses = [kf_t[i].detach().float().cpu() for i in range(len(kf_t))]
            model.hash_grid = KeyframeRoutedHashGrid(
                kf_poses=kf_poses,
                n_levels=int(sc["n_levels"]),
                n_features=int(sc["n_features"]),
                log2_hashmap_size=int(sc["log2_hashmap_size"]),
                base_resolution=int(sc.get("base_resolution", 16)),
                max_resolution=int(sc["max_resolution"]),
                local_bound=float(sc["local_bound"]),
                blend_width=float(sc.get("blend_width", 0.0)),
            )
    else:
        use_coords = False if (is_sub or a.get("coord_free", False) or a.get("load_decoder")) else True
        model = HashSCKNetwork(
            num_knots=a["num_knots"],
            s_min=a["s_min"],
            s_max=a["s_max"],
            hidden_dim=a["hidden_dim"],
            num_rounds=1,
            cdf_mode="hazard",
            density_act="exp",
            cdf_mlp_layers=a["cdf_mlp_layers"],
            knot_mode="udf",
            local_cdf=True,
            use_viewdir=False,
            use_coords_in_cdf=use_coords,
            n_levels=a["n_levels"],
            n_features=a["n_features"],
            log2_hashmap_size=(12 if is_sub else a["log2_hashmap_size"]),
            base_resolution=a["base_resolution"],
            max_resolution=a["max_resolution"],
            scene_bound=ck["scene_bound"],
            udf_grid_res=a["udf_res"],
            udf_band_radius=a["udf_band_radius"],
            udf_active_frac=a["udf_active_frac"],
            udf_max_bands=a["udf_max_bands"],
            udf_bbox_min=tuple(ck["bbox_min"]),
            udf_bbox_max=tuple(ck["bbox_max"]),
        )
        if is_sub:
            kf_poses = [ck["kf_poses"][i] for i in range(len(ck["kf_poses"]))]
            model.hash_grid = KeyframeRoutedHashGrid(
                kf_poses=kf_poses,
                n_levels=a["n_levels"],
                n_features=a["n_features"],
                log2_hashmap_size=a["submap_hashmap_log2"],
                base_resolution=a["base_resolution"],
                max_resolution=a["submap_max_res"],
                local_bound=a["submap_bound"],
                blend_width=a["submap_blend"],
            )

    sd = ck.get("model_state_dict") or ck["state_dict"]
    model.load_state_dict(sd, strict=True)
    model = model.to(device)
    model.num_knots = int(eval_knots)
    model.eval()
    return model


@torch.no_grad()
def predict_pose_cloud(
    model: HashSCKNetwork,
    ro: np.ndarray,
    rd: np.ndarray,
    device: torch.device,
    n_samples: int = 3,
    batch_size: int = 4096,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Returns (pts_3sample, pts_median, s_knots_np, c_knots_np, p_hit_np)."""
    U = len(ro)
    ro_t = torch.from_numpy(ro).to(device)
    rd_t = torch.from_numpy(rd).to(device)
    s_list, c_list, ph_list = [], [], []
    for i in range(0, U, batch_size):
        j = min(i + batch_size, U)
        sk, ck, _, ph = model(ro_t[i:j], rd_t[i:j])
        s_list.append(sk.float())
        c_list.append(ck.float())
        ph_list.append(ph.float().view(-1))
    sk = torch.cat(s_list, dim=0)
    ck = torch.cat(c_list, dim=0)
    ph = torch.cat(ph_list, dim=0)

    s_ext = F.pad(sk, (1, 0), value=0.0)
    c_ext = F.pad(ck, (1, 0), value=0.0)
    cmax = c_ext[:, -1]
    ray_ok = (1.0 - ph) <= 0.5

    gen = torch.Generator(device=device)
    gen.manual_seed(seed)
    u = torch.rand((U, n_samples), device=device, generator=gen)
    rs = _invert_cdf_batch(s_ext, c_ext, u)
    val_s = ray_ok.unsqueeze(1) & (u <= cmax.unsqueeze(1))
    pts_s = (ro_t.unsqueeze(1) + rs.unsqueeze(-1) * rd_t.unsqueeze(1))[val_s].cpu().numpy()

    u_m = torch.full((U, 1), 0.5, device=device)
    rm = _invert_cdf_batch(s_ext, c_ext, u_m).squeeze(-1)
    val_m = ray_ok & (cmax >= 0.5)
    pts_m = (ro_t[val_m] + rm[val_m].unsqueeze(-1) * rd_t[val_m]).cpu().numpy()

    return pts_s, pts_m, sk.cpu().numpy(), ck.cpu().numpy(), ph.cpu().numpy()


def _short_label(d: Dict[str, Any]) -> str:
    name = d["name"]
    mode = d["mode"]
    kfs = d.get("num_keyframes", 0)
    if mode == "global":
        log2 = d["args"].get("log2_hashmap_size", "?")
        return f"{name}\n(Global 2^{log2})"
    log2 = d["args"].get("submap_hashmap_log2", "?")
    return f"{name}\n(Submap K={kfs} 2^{log2})"


def _run_color(d: Dict[str, Any], idx: int) -> str:
    if d["mode"] == "global":
        palette = ["#94a3b8", "#64748b", "#475569"]
        return palette[idx % len(palette)]
    palette = ["#22c55e", "#10b981", "#38bdf8", "#818cf8", "#34d399", "#f59e0b"]
    return palette[idx % len(palette)]


def plot_leaderboard_and_pareto(
    runs: List[Dict[str, Any]],
    title: str,
    out_path: Path,
) -> None:
    if not runs:
        return
    # Sort: global runs first, then submap runs by C-l1 descending
    runs = sorted(runs, key=lambda d: (0 if d["mode"] == "global" else 1, -d["plink_test"]["plink_3sample"]["chamfer_l1_cm"]))
    labels = [_short_label(d) for d in runs]
    cols = [_run_color(d, i) for i, d in enumerate(runs)]

    fig, axes = plt.subplots(2, 2, figsize=(16, 11), facecolor="#0f172a")
    fig.suptitle(f"{title} — Ray-Routed Submap vs. Single Global Cube", color="#f8fafc", fontsize=14, fontweight="bold", y=0.98)

    x = np.arange(len(runs))
    c_l1 = [d["plink_test"]["plink_3sample"]["chamfer_l1_cm"] for d in runs]
    comp = [d["plink_test"]["plink_3sample"]["completion_cm"] for d in runs]
    acc = [d["plink_test"]["plink_3sample"]["accuracy_cm"] for d in runs]
    f10 = [d["plink_test"]["plink_3sample"]["fscore_10cm"] for d in runs]
    f20 = [d["plink_test"]["plink_3sample"]["fscore_20cm"] for d in runs]

    # Panel 1: C-l1, Comp, Acc
    ax = axes[0, 0]
    _style_dark_ax(ax)
    w = 0.26
    ax.bar(x - w, comp, w, label="Completion (cm)", color="#38bdf8", alpha=0.88)
    ax.bar(x, acc, w, label="Accuracy (cm)", color="#f59e0b", alpha=0.88)
    bars = ax.bar(x + w, c_l1, w, label="Chamfer-L1 (cm)", color="#22c55e", alpha=0.95)
    for b, v in zip(bars, c_l1):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.3, f"{v:.1f}", ha="center", va="bottom", color="#f8fafc", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7.5, rotation=15, ha="right")
    ax.set_ylabel("Error (cm, lower is better)")
    ax.set_title("Held-Out Novel-Pose 3D Reprojection Error (PLiNK 3-Sample)")
    ax.legend(facecolor="#0f172a", edgecolor="#475569", labelcolor="#f8fafc", fontsize=8.5)

    # Panel 2: F@10cm & F@20cm
    ax = axes[0, 1]
    _style_dark_ax(ax)
    w2 = 0.36
    b1 = ax.bar(x - w2 / 2, f10, w2, label="F-Score @ 10cm (%)", color="#10b981", alpha=0.92)
    b2 = ax.bar(x + w2 / 2, f20, w2, label="F-Score @ 20cm (%)", color="#818cf8", alpha=0.88)
    for b, v in zip(b1, f10):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.6, f"{v:.1f}%", ha="center", va="bottom", color="#e2e8f0", fontsize=7.5)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7.5, rotation=15, ha="right")
    ax.set_ylabel("F-Score (%, higher is better)")
    ax.set_ylim(0, min(105.0, max(f20) + 12.0))
    ax.set_title("Held-Out F-Score @ 10 cm & 20 cm")
    ax.legend(facecolor="#0f172a", edgecolor="#475569", labelcolor="#f8fafc", fontsize=8.5)

    # Panel 3: Regional breakdown
    ax = axes[1, 0]
    _style_dark_ax(ax)
    region_names = list(runs[0]["plink_test"].get("by_region_3sample", {}).keys())
    if region_names:
        rx = np.arange(len(region_names))
        rw = 0.8 / max(1, len(runs))
        for i, d in enumerate(runs):
            br = d["plink_test"].get("by_region_3sample", {})
            vals = [br.get(rn, {}).get("chamfer_l1_cm", float("nan")) for rn in region_names]
            ax.bar(rx + (i - (len(runs) - 1) / 2.0) * rw, vals, rw, label=d["name"], color=cols[i], alpha=0.9)
        ax.set_xticks(rx)
        ax.set_xticklabels([rn.replace("_", "\n") for rn in region_names], fontsize=8.5)
        ax.set_ylabel("Chamfer-L1 (cm, lower is better)")
        ax.set_title("Spatial Regional Breakdown (Held-Out Novel Poses)")
        ax.legend(facecolor="#0f172a", edgecolor="#475569", labelcolor="#f8fafc", fontsize=7.5)
    else:
        ax.text(0.5, 0.5, "No regions defined in scene_config.json", ha="center", va="center", color="#94a3b8")

    # Panel 4: Hash Memory vs F@10cm Pareto
    ax = axes[1, 1]
    _style_dark_ax(ax)
    for d, col in zip(runs, cols):
        hmb = d["hash_fp16_mb"]
        fv = d["plink_test"]["plink_3sample"]["fscore_10cm"]
        mk = "s" if d["mode"] == "global" else "o"
        ax.scatter(hmb, fv, s=110, color=col, marker=mk, edgecolor="#f8fafc", linewidth=0.9, zorder=5)
        ax.annotate(
            d["name"],
            (hmb, fv),
            xytext=(6, 4),
            textcoords="offset points",
            color="#e2e8f0",
            fontsize=8,
        )
    ax.set_xlabel("Hash Table Memory (fp16 MB)")
    ax.set_ylabel("Held-Out F@10cm (%, higher is better)")
    ax.set_title("Accuracy vs. Hash Memory Pareto (Squares=Global, Circles=Loop-Closable Submap)")

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_path, dpi=180, facecolor="#0f172a")
    plt.close(fig)
    print(f"Saved {out_path}", flush=True)


def plot_full_scene_reconstruction(
    split: Dict[str, Any],
    global_ckpt: Optional[Path],
    submap_ckpt: Optional[Path],
    title: str,
    out_path: Path,
    device: torch.device,
    eval_knots: int = 128,
) -> None:
    if global_ckpt is None and submap_ckpt is None:
        return
    te = split["test"]
    poses = te["poses"]
    pid_arr = te["pose_indices"]
    max_poses_plot = min(len(poses), 80)
    stride = max(1, len(poses) // max_poses_plot)
    sel_poses = poses[::stride]

    m_g = load_model_from_ckpt(global_ckpt, device, eval_knots=eval_knots) if global_ckpt else None
    m_s = load_model_from_ckpt(submap_ckpt, device, eval_knots=eval_knots) if submap_ckpt else None

    gt_list, pg_list, ps_list = [], [], []
    for pid in sel_poses:
        sel = pid_arr == pid
        ro, rd, hr, hm = te["rays_o"][sel], te["rays_d"][sel], te["hit_ranges"][sel], te["hit_masks"][sel]
        m0 = hm > 0.5
        if m0.any():
            gt_list.append((ro[m0] + hr[m0, None] * rd[m0])[::6])
        if m_g is not None:
            _, pm_g, _, _, _ = predict_pose_cloud(m_g, ro, rd, device, n_samples=1)
            if len(pm_g) > 0:
                pg_list.append(pm_g[::6])
        if m_s is not None:
            _, pm_s, _, _, _ = predict_pose_cloud(m_s, ro, rd, device, n_samples=1)
            if len(pm_s) > 0:
                ps_list.append(pm_s[::6])

    gt_pts = np.concatenate(gt_list, axis=0)
    pg_pts = np.concatenate(pg_list, axis=0) if pg_list else None
    ps_pts = np.concatenate(ps_list, axis=0) if ps_list else None
    z_lo, z_hi = np.percentile(gt_pts[:, 2], [2, 98])

    fig, axes = plt.subplots(2, 2, figsize=(16, 13), facecolor="#0f172a")
    fig.suptitle(f"{title} — Held-Out Novel-Pose Reconstruction ({len(sel_poses)} poses)", color="#f8fafc", fontsize=14, fontweight="bold", y=0.98)

    # Panel 1: GT
    ax = axes[0, 0]
    _style_dark_ax(ax)
    ax.scatter(gt_pts[:, 0], gt_pts[:, 1], c=np.clip(gt_pts[:, 2], z_lo, z_hi), s=0.35, cmap="viridis", alpha=0.75, rasterized=True)
    ax.set_aspect("equal")
    ax.set_title("Ground Truth Held-Out LiDAR Scans (Colored by Z)")

    # Panel 2: Best Global
    ax = axes[0, 1]
    _style_dark_ax(ax)
    if pg_pts is not None:
        ax.scatter(pg_pts[:, 0], pg_pts[:, 1], c=np.clip(pg_pts[:, 2], z_lo, z_hi), s=0.35, cmap="viridis", alpha=0.75, rasterized=True)
        ax.set_aspect("equal")
        ax.set_title(f"Single Global Cube ({global_ckpt.stem})")
    else:
        ax.text(0.5, 0.5, "No Global checkpoint provided", ha="center", va="center", color="#94a3b8")

    # Panel 3: Best Ray-Routed Submap + keyframe anchors
    ax = axes[1, 0]
    _style_dark_ax(ax)
    if ps_pts is not None and m_s is not None:
        ax.scatter(ps_pts[:, 0], ps_pts[:, 1], c=np.clip(ps_pts[:, 2], z_lo, z_hi), s=0.35, cmap="viridis", alpha=0.75, rasterized=True)
        if isinstance(m_s.hash_grid, KeyframeRoutedHashGrid):
            kfc = m_s.hash_grid.kf_centers.detach().cpu().numpy()
            ax.scatter(kfc[:, 0], kfc[:, 1], s=48, color="#f43f5e", marker="D", edgecolor="#f8fafc", lw=0.7, zorder=6, label=f"Keyframe Anchors (K={len(kfc)})")
            ax.legend(loc="upper right", facecolor="#0f172a", edgecolor="#475569", labelcolor="#f8fafc", fontsize=8.5)
        ax.set_aspect("equal")
        ax.set_title(f"Ray-Routed Submap ({submap_ckpt.stem})")
    else:
        ax.text(0.5, 0.5, "No Submap checkpoint provided", ha="center", va="center", color="#94a3b8")

    # Panel 4: 3D NN Error heatmap (Submap or Global)
    ax = axes[1, 1]
    _style_dark_ax(ax)
    ref_pred = ps_pts if ps_pts is not None else pg_pts
    ref_lbl = submap_ckpt.stem if ps_pts is not None else (global_ckpt.stem if global_ckpt else "")
    if ref_pred is not None:
        tree = cKDTree(gt_pts)
        dists, _ = tree.query(ref_pred, k=1, workers=-1)
        sc = ax.scatter(ref_pred[:, 0], ref_pred[:, 1], c=np.clip(dists * 100.0, 0.0, 50.0), s=0.35, cmap="turbo", alpha=0.8, rasterized=True)
        cb = fig.colorbar(sc, ax=ax, fraction=0.04, pad=0.02)
        cb.set_label("3D NN Error vs GT (cm, capped at 50cm)", color="#e2e8f0")
        cb.ax.yaxis.set_tick_params(color="#e2e8f0", labelcolor="#e2e8f0")
        ax.set_aspect("equal")
        ax.set_title(f"3D Accuracy Error Heatmap\n({ref_lbl}, med={np.median(dists)*100:.1f} cm)")

    for a in axes.flat:
        a.set_xlabel("X (m)")
        a.set_ylabel("Y (m)")

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_path, dpi=180, facecolor="#0f172a")
    plt.close(fig)
    print(f"Saved {out_path}", flush=True)


def plot_convergence_and_loop_closure(
    runs: List[Dict[str, Any]],
    title: str,
    out_path: Path,
) -> None:
    if not runs:
        return
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.4), facecolor="#0f172a")
    fig.suptitle(f"{title} — Convergence, Zero-Retrain Loop Closure & Voronoi Seam Autopsy", color="#f8fafc", fontsize=13.5, fontweight="bold", y=0.98)

    # Panel 1: Epoch validation C-l1 curves
    ax = axes[0]
    _style_dark_ax(ax)
    for i, d in enumerate(runs):
        eps, vals = [], []
        for e in d.get("epoch_logs", []):
            if "val_c_l1_cm" in e:
                eps.append(e["epoch"])
                vals.append(e["val_c_l1_cm"])
        # Append final test point
        final_ep = d["epoch_logs"][-1]["epoch"] if d.get("epoch_logs") else 1
        final_cl1 = d["plink_test"]["plink_3sample"]["chamfer_l1_cm"]
        if not eps or eps[-1] != final_ep:
            eps.append(final_ep)
            vals.append(final_cl1)
        ax.plot(eps, vals, marker="o", lw=2.0, label=d["name"], color=_run_color(d, i))
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Held-Out Chamfer-L1 (cm ↓)")
    ax.set_title("Held-Out Validation Convergence")
    ax.legend(facecolor="#0f172a", edgecolor="#475569", labelcolor="#f8fafc", fontsize=7.5)

    # Panel 2: Zero-retrain loop closure stress test
    ax = axes[1]
    _style_dark_ax(ax)
    lc_run = next((d for d in runs if d.get("loop_closure_test")), None)
    if lc_run is not None:
        lc = lc_run["loop_closure_test"]
        stages = ["Baseline\n(Clean)", f"Injected Drift\n({lc['max_trans_drift_m']}m, {lc['max_yaw_drift_deg']}°)", f"After SE(3) Closure\n({lc['pose_update_time_ms']:.2f} ms, 0 grads)"]
        vals = [lc["baseline"]["c_l1_cm"], lc["with_drift"]["c_l1_cm"], lc["after_zero_retrain_closure"]["c_l1_cm"]]
        bars = ax.bar(stages, vals, color=["#38bdf8", "#f43f5e", "#22c55e"], width=0.55)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.4, f"{v:.2f} cm", ha="center", va="bottom", color="#f8fafc", fontsize=9, fontweight="bold")
        ax.set_ylabel("Chamfer-L1 (cm ↓)")
        ax.set_title(f"Zero-Retrain Rigid SE(3) Loop Closure ({lc_run['name']})")
    else:
        ax.text(0.5, 0.5, "Run with --loop-closure-test\nto populate this panel", ha="center", va="center", color="#94a3b8")
        ax.set_title("Zero-Retrain SE(3) Loop Closure")

    # Panel 3: Voronoi seam autopsy
    ax = axes[2]
    _style_dark_ax(ax)
    seam_runs = [d for d in runs if d["plink_test"].get("seam_analysis")]
    if seam_runs:
        cats = ["Seam (<1m)", "Transition (1-2.5m)", "Interior (>=2.5m)"]
        cx = np.arange(len(cats))
        w = 0.75 / len(seam_runs)
        for i, d in enumerate(seam_runs):
            sa = d["plink_test"]["seam_analysis"]
            vals = [sa["seam_lt1m_p50_cm"], sa["mid_1_to_2.5m_p50_cm"], sa["interior_ge2.5m_p50_cm"]]
            ax.bar(cx + (i - (len(seam_runs) - 1) / 2.0) * w, vals, w, label=d["name"], color=_run_color(d, i))
        ax.set_xticks(cx)
        ax.set_xticklabels(cats, fontsize=8.5)
        ax.set_ylabel("Median Range Error p50 (cm ↓)")
        ax.set_title("Voronoi Seam vs. Interior Error Autopsy")
        ax.legend(facecolor="#0f172a", edgecolor="#475569", labelcolor="#f8fafc", fontsize=7.5)
    else:
        ax.text(0.5, 0.5, "Run ray_submap mode\nto populate seam autopsy", ha="center", va="center", color="#94a3b8")
        ax.set_title("Voronoi Seam Autopsy")

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=180, facecolor="#0f172a")
    plt.close(fig)
    print(f"Saved {out_path}", flush=True)


def plot_sample_ray_cdfs(
    split: Dict[str, Any],
    global_ckpt: Optional[Path],
    submap_ckpt: Optional[Path],
    title: str,
    out_path: Path,
    device: torch.device,
    eval_knots: int = 128,
) -> None:
    if global_ckpt is None and submap_ckpt is None:
        return
    te = split["test"]
    mid_pid = te["poses"][len(te["poses"]) // 2]
    sel = te["pose_indices"] == mid_pid
    ro, rd, hr, hm = te["rays_o"][sel], te["rays_d"][sel], te["hit_ranges"][sel], te["hit_masks"][sel]

    m_g = load_model_from_ckpt(global_ckpt, device, eval_knots=eval_knots) if global_ckpt else None
    m_s = load_model_from_ckpt(submap_ckpt, device, eval_knots=eval_knots) if submap_ckpt else None
    ref_m = m_s if m_s is not None else m_g
    s_max = float(ref_m.s_max)

    sk_g = ck_g = ph_g = None
    sk_s = ck_s = ph_s = None
    if m_g is not None:
        _, _, sk_g, ck_g, ph_g = predict_pose_cloud(m_g, ro, rd, device, n_samples=1)
    if m_s is not None:
        _, _, sk_s, ck_s, ph_s = predict_pose_cloud(m_s, ro, rd, device, n_samples=1)

    sk_ref = sk_s if sk_s is not None else sk_g
    ck_ref = ck_s if ck_s is not None else ck_g

    # Auto-pick 3 illustrative real rays:
    # 1) Sharp solid return (low elevation hit with steep CDF jump near GT)
    is_hit = hm > 0.5
    is_sky = ~is_hit
    hit_idx = np.flatnonzero(is_hit & (hr >= 3.0) & (hr <= 25.0))
    sky_idx = np.flatnonzero(is_sky & (rd[:, 2] > 0.1))
    if len(sky_idx) == 0:
        sky_idx = np.flatnonzero(is_sky)

    # Measure CDF transition width (s_85 - s_15) & median range s_50 to pick illustrative rays
    def _cdf_stats(idx_arr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        widths = np.full(len(idx_arr), np.inf)
        meds = np.full(len(idx_arr), np.nan)
        for j, ri in enumerate(idx_arr):
            s_r, c_r = sk_ref[ri], ck_ref[ri]
            if c_r[-1] < 0.7:
                continue
            s15 = float(np.interp(0.15, c_r, s_r))
            s50 = float(np.interp(0.50, c_r, s_r))
            s85 = float(np.interp(0.85, c_r, s_r))
            widths[j] = s85 - s15
            meds[j] = s50
        return widths, meds

    r_solid = int(hit_idx[0]) if len(hit_idx) > 0 else 0
    r_foliage = int(hit_idx[min(1, len(hit_idx) - 1)]) if len(hit_idx) > 0 else 0
    if len(hit_idx) > 10:
        sub_idx = hit_idx[:: max(1, len(hit_idx) // 2000)]
        w_arr, med_arr = _cdf_stats(sub_idx)
        err_arr = np.abs(med_arr - hr[sub_idx])
        fin = np.isfinite(w_arr) & np.isfinite(err_arr)
        if fin.any():
            # Sharp solid surface: accurate median (|s50 - gt_r| < 0.35m) & narrow transition
            solid_m = fin & (np.abs(rd[sub_idx, 2]) < 0.25) & (err_arr < 0.35) & (hr[sub_idx] >= 4.0)
            if not solid_m.any():
                solid_m = fin & (err_arr < 0.5)
            if solid_m.any():
                sc = sub_idx[solid_m]
                r_solid = int(sc[int(np.argmin(w_arr[solid_m]))])
            else:
                r_solid = int(sub_idx[fin][int(np.argmin(w_arr[fin]))])

            # Porous foliage / canopy: broad multi-return transition bracketing GT return
            fol_m = fin & (w_arr >= 2.0) & (w_arr <= 14.0) & (err_arr < 4.0) & (rd[sub_idx, 2] > 0.05)
            if not fol_m.any():
                fol_m = fin & (w_arr >= 1.5) & (w_arr <= 15.0) & (err_arr < 5.0)
            if fol_m.any():
                fc = sub_idx[fol_m]
                r_foliage = int(fc[len(fc) // 2])
            else:
                r_foliage = int(sub_idx[fin][int(np.argmax(np.minimum(w_arr[fin], 15.0)))])

    if len(sky_idx) > 0:
        # Pick a clean upward-looking open-sky ray (prefer highest elevations & lowest C_max)
        el_q70 = float(np.percentile(rd[sky_idx, 2], 70))
        high_sky = sky_idx[rd[sky_idx, 2] >= el_q70]
        cand_sky = high_sky if len(high_sky) > 0 else sky_idx
        cmax_sky = ck_ref[cand_sky, -1]
        order_sky = np.argsort(cmax_sky)
        r_sky = int(cand_sky[order_sky[min(len(order_sky) // 20, len(order_sky) - 1)]])
    else:
        r_sky = 0

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8), facecolor="#0f172a")
    fig.suptitle(f"{title} — Learned Continuous Return CDFs C(s) on Held-Out Real Rays (Pose #{mid_pid})", color="#f8fafc", fontsize=13, fontweight="bold", y=0.98)

    cases = [
        (axes[0], "Solid Surface Return (Trunk / Ground)", r_solid, True),
        (axes[1], "Porous Foliage / Canopy Ray", r_foliage, True),
        (axes[2], "Open Sky Non-Return Ray", r_sky, False),
    ]
    for ax, ttl, ridx, is_h in cases:
        _style_dark_ax(ax)
        gt_r = float(hr[ridx])
        if sk_g is not None:
            ax.plot(sk_g[ridx], ck_g[ridx], lw=2.2, color="#94a3b8", ls="--", label=f"Global (p_hit={ph_g[ridx]:.2f})")
        if sk_s is not None:
            ax.plot(sk_s[ridx], ck_s[ridx], lw=2.4, color="#22c55e", label=f"Ray-Submap (p_hit={ph_s[ridx]:.2f})")
        if is_h:
            ax.step([0.0, gt_r, s_max], [0.0, 1.0, 1.0], where="post", color="#f43f5e", lw=1.8, alpha=0.9, label=f"GT return (r*={gt_r:.2f}m)")
            ax.set_xlim(0.0, min(s_max, max(12.0, gt_r + 10.0)))
        else:
            ax.axhline(0.0, color="#f43f5e", lw=1.8, alpha=0.9, label="GT open sky (C(s)=0)")
            ax.set_xlim(0.0, s_max)
        ax.set_ylim(-0.04, 1.08)
        ax.set_xlabel("Range s (m)")
        ax.set_ylabel("Cumulative Return CDF C(s)")
        ax.set_title(ttl)
        ax.legend(facecolor="#0f172a", edgecolor="#475569", labelcolor="#f8fafc", fontsize=8)

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out_path, dpi=180, facecolor="#0f172a")
    plt.close(fig)
    print(f"Saved {out_path}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description="Generate benchmark & diagnostic plots for any LiZARD dataset.")
    p.add_argument("--dataset", type=str, choices=list(DATASET_PRESETS.keys()), default="wytham")
    p.add_argument("--data-dir", type=str, default=None)
    p.add_argument("--results-dir", type=str, default=None)
    p.add_argument("--out-dir", type=str, default=None)
    p.add_argument("--prefix", type=str, default=None)
    p.add_argument("--global-ckpt", type=str, default=None)
    p.add_argument("--submap-ckpt", type=str, default=None)
    p.add_argument("--holdout-stride", type=int, default=5)
    p.add_argument("--holdout-offset", type=int, default=2)
    p.add_argument("--eval-knots", type=int, default=128)
    args = p.parse_args()

    preset = DATASET_PRESETS[args.dataset]
    data_dir = Path(args.data_dir or preset["data_dir"])
    res_dir = Path(args.results_dir or preset["out_dir"])
    out_dir = Path(args.out_dir or res_dir.parent / "plots")
    out_dir.mkdir(parents=True, exist_ok=True)
    prefix = args.prefix or args.dataset

    runs = []
    for jp in sorted(res_dir.glob("*.json")):
        try:
            d = json.loads(jp.read_text(encoding="utf-8"))
            if "plink_test" in d:
                runs.append(d)
        except Exception:
            continue

    print(f"Loaded {len(runs)} experiment JSON(s) from {res_dir}", flush=True)
    title = preset["label"]

    if runs:
        plot_leaderboard_and_pareto(runs, title=title, out_path=out_dir / f"{prefix}_leaderboard_pareto.png")
        plot_convergence_and_loop_closure(runs, title=title, out_path=out_dir / f"{prefix}_convergence_and_loop_closure.png")

    # Auto-pick best Global and best Ray-Submap checkpoints if not explicitly given
    global_ckpt = Path(args.global_ckpt) if args.global_ckpt else None
    submap_ckpt = Path(args.submap_ckpt) if args.submap_ckpt else None
    if global_ckpt is None:
        g_runs = [d for d in runs if d["mode"] == "global" and (res_dir / f"{d['name']}.pt").is_file()]
        if g_runs:
            best_g = min(g_runs, key=lambda d: d["plink_test"]["plink_3sample"]["chamfer_l1_cm"])
            global_ckpt = res_dir / f"{best_g['name']}.pt"
    if submap_ckpt is None:
        s_runs = [d for d in runs if d["mode"] == "ray_submap" and (res_dir / f"{d['name']}.pt").is_file()]
        if s_runs:
            best_s = min(s_runs, key=lambda d: d["plink_test"]["plink_3sample"]["chamfer_l1_cm"])
            submap_ckpt = res_dir / f"{best_s['name']}.pt"

    if (global_ckpt is not None or submap_ckpt is not None) and (data_dir / "training_scans.npz").is_file():
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        split = split_dataset_by_poses(data_dir, holdout_stride=args.holdout_stride, holdout_offset=args.holdout_offset)
        plot_full_scene_reconstruction(
            split=split,
            global_ckpt=global_ckpt,
            submap_ckpt=submap_ckpt,
            title=title,
            out_path=out_dir / f"{prefix}_full_scene_reconstruction.png",
            device=device,
            eval_knots=args.eval_knots,
        )
        plot_sample_ray_cdfs(
            split=split,
            global_ckpt=global_ckpt,
            submap_ckpt=submap_ckpt,
            title=title,
            out_path=out_dir / f"{prefix}_sample_ray_cdfs.png",
            device=device,
            eval_knots=args.eval_knots,
        )


if __name__ == "__main__":
    main()
