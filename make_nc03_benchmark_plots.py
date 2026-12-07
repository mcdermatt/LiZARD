#!/usr/bin/env python3
"""
make_nc03_benchmark_plots.py
============================
Generates publication-grade diagnostic & benchmark visualizations for LiZARD's
Oxford Spires `2024-07-09-new-college-03` submap evaluation:
  1. nc03_leaderboard_pareto.png:
       4-panel summary (C-l1/Comp/Acc, F@10 & F@20, Regional Breakdown across
       Courtyard/Garden/Mound Loop, and Hash Memory vs F@10 Pareto Frontier).
  2. nc03_full_scene_reconstruction.png:
       Full 800m New College scene top-down BEV reconstruction across all 129 held-out
       novel poses: Ground Truth vs Global 2^20 vs Ray-Routed Submap (Exp G, K=29 2^16)
       with keyframe anchors & Voronoi boundaries + full-scene 3D error heatmap.
  3. nc03_zoom_courtyard_and_mound.png:
       Zoomed held-out novel-pose BEV reprojections on (a) Interior Front Quad Courtyard
       and (b) Parkland & Historic Mound Loop: GT vs Global 2^18 vs Global 2^20 vs
       Compact Submap (K=20, 31.5 MB) vs High-Res Submap (K=29 2^16).
  4. nc03_convergence_and_loop_closure.png:
       3-panel deep dive: Epoch 1-4 validation curves, Zero-Retrain Rigid SE(3) Loop
       Closure stress test (3.56 ms exact recovery), and Voronoi seam vs interior autopsy.
  5. nc03_sample_ray_cdfs.png:
       Learned continuous return CDFs C(s) on real held-out Hesai QT64 rays
       (Gothic stone wall, porous parkland canopy, open Oxford sky).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from scipy.spatial import cKDTree

from eval_plink import _invert_cdf_batch, split_dataset_by_poses
from hash_sck_model import HashSCKNetwork, KeyframeRoutedHashGrid


RES_DIR = Path("benchmark_nc03/results")
OUT_DIR = Path("benchmark_nc03/plots")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def _style_dark_ax(ax):
    ax.set_facecolor("#1e293b")
    ax.tick_params(colors="#e2e8f0", labelsize=8.5)
    ax.xaxis.label.set_color("#e2e8f0")
    ax.yaxis.label.set_color("#e2e8f0")
    ax.title.set_color("#f8fafc")
    for sp in ax.spines.values():
        sp.set_color("#475569")
    ax.grid(True, alpha=0.22, color="#94a3b8")


def load_model_from_ckpt(ckpt_path: Path, device: torch.device) -> HashSCKNetwork:
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    a = ck["args"]
    mode = ck["mode"]
    use_coords = False if (mode == "ray_submap" or a.get("coord_free", False)) else True
    if a.get("load_decoder"):
        use_coords = False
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
        log2_hashmap_size=(12 if mode == "ray_submap" else a["log2_hashmap_size"]),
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
    if mode == "ray_submap":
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
    model.load_state_dict(ck["state_dict"], strict=True)
    model = model.to(device)
    model.num_knots = 128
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


def plot_1_leaderboard_and_pareto() -> None:
    specs = [
        ("Exp A\nGlobal 2^18", "expA_global_2p18_4ep.json", "#94a3b8"),
        ("Exp B\nGlobal 2^20", "expB_global_2p20_matched_4ep.json", "#64748b"),
        ("Exp B2\nGlobal 2^20\n(Warm Dec)", "expB2_global_2p20_warm_4ep.json", "#475569"),
        ("Exp C\nSubmap 2^15\n(3e-2 Unstab)", "expC_submap_k30_2p15_shared_4ep.json", "#f97316"),
        ("Exp D\nSubmap 2^15\n(Frozen 3e-2)", "expD_submap_k29_2p15_frozen_dec_4ep.json", "#fb923c"),
        ("Exp C2\nSubmap 2^15\n(Shared)", "expC2_submap_k29_2p15_shared_stab_4ep.json", "#38bdf8"),
        ("Exp F\nSubmap 2^15\n(Blend 2m)", "expF_submap_k29_2p15_blend2m_stab_4ep.json", "#0ea5e9"),
        ("Exp D2\nSubmap 2^15\n(Frozen Dens)", "expD2_submap_k29_2p15_frozen_dens_stab_4ep.json", "#818cf8"),
        ("Exp H\nSubmap K=20\n(31.5MB Warm)", "expH_submap_k21_2p15_compact_warm_4ep.json", "#34d399"),
        ("Exp E\nSubmap K=29\n(45.6MB Warm)", "expE_submap_k29_2p15_warmstart_stab_4ep.json", "#22c55e"),
        ("Exp G\nSubmap 2^16\n(91.2MB Warm)", "expG_submap_k29_2p16_hires_warm_4ep.json", "#10b981"),
    ]
    loaded = []
    for lbl, fn, col in specs:
        p = RES_DIR / fn
        if p.exists():
            loaded.append((lbl, json.loads(p.read_text()), col))

    labels = [x[0] for x in loaded]
    data = [x[1] for x in loaded]
    cols = [x[2] for x in loaded]
    x = np.arange(len(loaded))

    cl1 = [d["plink_test"]["plink_3sample"]["chamfer_l1_cm"] for d in data]
    comp = [d["plink_test"]["plink_3sample"]["completion_cm"] for d in data]
    acc = [d["plink_test"]["plink_3sample"]["accuracy_cm"] for d in data]
    f10 = [d["plink_test"]["plink_3sample"]["fscore_10cm"] for d in data]
    f20 = [d["plink_test"]["plink_3sample"]["fscore_20cm"] for d in data]
    hash_mb = [d["hash_fp16_mb"] for d in data]
    rps = [d["steady_rays_per_sec"] / 1000.0 for d in data]

    fig, axes = plt.subplots(2, 2, figsize=(16.5, 10.5), dpi=140)
    fig.patch.set_facecolor("#0f172a")
    for ax in axes.flat:
        _style_dark_ax(ax)

    # Panel (a): C-l1, Comp, Acc
    ax = axes[0, 0]
    ax.plot(x, cl1, "o-", color="#38bdf8", lw=2.5, ms=7, label="L1-Chamfer C-l1 (cm ↓)")
    ax.plot(x, comp, "s--", color="#4ade80", lw=1.7, ms=5.5, alpha=0.9, label="Completion (cm ↓)")
    ax.plot(x, acc, "^--", color="#fbbf24", lw=1.7, ms=5.5, alpha=0.9, label="Accuracy (cm ↓)")
    for xi, cv in zip(x, cl1):
        ax.annotate(f"{cv:.2f}", (xi, cv), xytext=(0, 7), textcoords="offset points", ha="center", color="#f8fafc", fontsize=7.5, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=28, ha="right", fontsize=7.8)
    ax.set_ylabel("Error (cm, lower is better)")
    ax.set_title("(a) PLiNK 3D Reprojection Error (129 Held-Out Novel Poses)", fontweight="bold")
    ax.set_ylim(7, 29)
    ax.legend(facecolor="#0f172a", edgecolor="#475569", labelcolor="#f8fafc", fontsize=8.5)

    # Panel (b): F@10cm & F@20cm
    ax = axes[0, 1]
    w = 0.36
    b1 = ax.bar(x - w / 2, f10, width=w, color="#a78bfa", edgecolor="#0f172a", label="F-Score @ 10cm (% ↑)")
    b2 = ax.bar(x + w / 2, f20, width=w, color="#34d399", edgecolor="#0f172a", label="F-Score @ 20cm (% ↑)")
    for bar, v in zip(b1, f10):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.5, f"{v:.1f}", ha="center", va="bottom", color="#e9d5ff", fontsize=6.8)
    for bar, v in zip(b2, f20):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.5, f"{v:.1f}", ha="center", va="bottom", color="#a7f3d0", fontsize=6.8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=28, ha="right", fontsize=7.8)
    ax.set_ylabel("F-Score (%, higher is better)")
    ax.set_title("(b) PLiNK F-Score @ 10cm & 20cm Across All Configurations", fontweight="bold")
    ax.set_ylim(50, 92)
    ax.legend(facecolor="#0f172a", edgecolor="#475569", labelcolor="#f8fafc", fontsize=8.5)

    # Panel (c): Regional Breakdown (F@10cm & C-l1 for key head-to-head models)
    ax = axes[1, 0]
    reg_models = [
        ("Global 2^18\n(12.6 MB)", "expA_global_2p18_4ep.json"),
        ("Global 2^20\n(50.3 MB)", "expB_global_2p20_matched_4ep.json"),
        ("Global 2^20 Warm\n(50.3 MB)", "expB2_global_2p20_warm_4ep.json"),
        ("Submap K=20\n(31.5 MB)", "expH_submap_k21_2p15_compact_warm_4ep.json"),
        ("Submap K=29 2^15\n(45.6 MB)", "expE_submap_k29_2p15_warmstart_stab_4ep.json"),
        ("Submap K=29 2^16\n(91.2 MB)", "expG_submap_k29_2p16_hires_warm_4ep.json"),
    ]
    reg_loaded = [(l, json.loads((RES_DIR / fn).read_text())) for l, fn in reg_models if (RES_DIR / fn).exists()]
    rx = np.arange(len(reg_loaded))
    rw = 0.25
    zones = [
        ("front_quad_courtyard", "Front Quad Courtyard (43p)", "#38bdf8"),
        ("garden_quad_corridor", "Garden Quad Corridor (20p)", "#a78bfa"),
        ("parkland_mound_loop", "Parkland & Mound Loop (66p)", "#4ade80"),
    ]
    for zi, (zkey, zlbl, zcol) in enumerate(zones):
        vals = [d["plink_test"]["by_region_3sample"][zkey]["fscore_10cm"] for _, d in reg_loaded]
        bars = ax.bar(rx + (zi - 1) * rw, vals, width=rw, color=zcol, edgecolor="#0f172a", label=zlbl)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, v + 0.6, f"{v:.1f}", ha="center", va="bottom", color="#f8fafc", fontsize=7.0)
    ax.set_xticks(rx)
    ax.set_xticklabels([l for l, _ in reg_loaded], fontsize=8.0)
    ax.set_ylabel("F-Score @ 10cm (%, higher is better)")
    ax.set_title("(c) Spatial Zone Breakdown: Courtyard vs. Garden Quad vs. Mound Loop", fontweight="bold")
    ax.set_ylim(45, 90)
    ax.legend(facecolor="#0f172a", edgecolor="#475569", labelcolor="#f8fafc", fontsize=8.0, loc="lower right")

    # Panel (d): Efficiency Pareto Frontier (fp16 Hash Memory vs F@10cm, colored by steady speed)
    ax = axes[1, 1]
    is_sub = [d["mode"] == "ray_submap" for d in data]
    sc = ax.scatter(
        hash_mb, f10, c=rps, cmap="plasma", s=160,
        edgecolors=["#22c55e" if s else "#f43f5e" for s in is_sub],
        linewidths=2.2, zorder=5,
    )
    offsets = {
        "Exp A": (8, -12),
        "Exp B": (8, -12),
        "Exp B2": (8, 4),
        "Exp C": (8, -4),
        "Exp D": (8, -10),
        "Exp C2": (8, -4),
        "Exp F": (-54, -12),
        "Exp D2": (8, 2),
        "Exp H": (-56, 6),
        "Exp E": (-54, 6),
        "Exp G": (-58, -4),
    }
    for lbl, hm, fv in zip(labels, hash_mb, f10):
        short = lbl.split("\n")[0]
        dx, dy = offsets.get(short, (6, 4))
        ax.annotate(short, (hm, fv), xytext=(dx, dy), textcoords="offset points", color="#f8fafc", fontsize=8.2, fontweight="bold")
    cbar = fig.colorbar(sc, ax=ax)
    cbar.set_label("Steady Training Speed (k rays/s)", color="#e2e8f0")
    cbar.ax.yaxis.set_tick_params(color="#e2e8f0")
    plt.setp(cbar.ax.get_yticklabels(), color="#e2e8f0")
    ax.set_xlabel("Hash Grid Footprint (MB in fp16, excl. shared 55.6 MB UDF)")
    ax.set_ylabel("Held-Out F-Score @ 10cm (% ↑)")
    ax.set_title("(d) Memory–Accuracy–Speed Pareto (Green Ring = Submap, Red = Global)", fontweight="bold")
    ax.set_xlim(5, 102)
    ax.set_ylim(56, 73)

    fig.suptitle(
        "Oxford Spires 2024-07-09-new-college-03 (800m Loop, 129 Held-Out Poses) — Ray-Routed Submap vs. Single Global Cube",
        color="#f8fafc", fontsize=14, fontweight="bold", y=0.985,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.955])
    out_p = OUT_DIR / "nc03_leaderboard_pareto.png"
    fig.savefig(out_p, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"Saved {out_p}", flush=True)


@torch.no_grad()
def plot_2_full_scene_and_3_zooms_and_5_cdfs() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    split = split_dataset_by_poses(Path("data_oxford_spires_nc03"), holdout_stride=5, holdout_offset=2)
    te = split["test"]
    origin_offset = np.asarray(split["scene_cfg"]["origin_offset"], dtype=np.float64)

    # Pre-index test pose slices
    pid_arr = te["pose_indices"]
    changes = np.flatnonzero(np.diff(pid_arr) != 0) + 1
    starts = np.concatenate([[0], changes])
    ends = np.concatenate([changes, [len(pid_arr)]])
    pose_slices = {int(pid_arr[st]): (int(st), int(en)) for st, en in zip(starts, ends)}

    # Load Exp B (Global 2^20) and Exp G (Submap K=29 2^16 Champion)
    m_glob20 = load_model_from_ckpt(RES_DIR / "expB_global_2p20_matched_4ep.pt", device)
    m_sub16 = load_model_from_ckpt(RES_DIR / "expG_submap_k29_2p16_hires_warm_4ep.pt", device)
    kf_centers = m_sub16.hash_grid.kf_centers.detach().cpu().numpy()

    # Collect subsampled merged clouds across ALL 129 held-out poses (every 2nd pose for fast crisp full-scene render)
    gt_all, pred_g20_all, pred_sub_all, err_sub_all = [], [], [], []
    for idx_p, pid in enumerate(te["poses"]):
        st, en = pose_slices[pid]
        ro = te["rays_o"][st:en]
        rd = te["rays_d"][st:en]
        hr = te["hit_ranges"][st:en]
        hm = te["hit_masks"][st:en] > 0.5
        gt_p = ro[hm] + hr[hm, None] * rd[hm]

        if idx_p % 2 == 0:
            _, pm_g, _, _, _ = predict_pose_cloud(m_glob20, ro, rd, device, n_samples=1)
            _, pm_s, _, _, _ = predict_pose_cloud(m_sub16, ro, rd, device, n_samples=1)
            # Pointwise 3D NN error of Submap median cloud against GT scan
            tree_gt = cKDTree(gt_p)
            d_s, _ = tree_gt.query(pm_s, k=1, workers=-1)
            gt_all.append(gt_p[::6])
            pred_g20_all.append(pm_g[::6])
            pred_sub_all.append(pm_s[::6])
            err_sub_all.append(d_s[::6] * 100.0)

    gt_m = np.concatenate(gt_all, axis=0)
    g20_m = np.concatenate(pred_g20_all, axis=0)
    sub_m = np.concatenate(pred_sub_all, axis=0)
    err_m = np.concatenate(err_sub_all, axis=0)

    # ---- Figure 2: Full 800m Scene Reconstruction ----
    fig, axes = plt.subplots(2, 2, figsize=(17, 11.5), dpi=140)
    fig.patch.set_facecolor("#0f172a")
    for ax in axes.flat:
        ax.set_facecolor("#0b1120")
        ax.set_aspect("equal")
        ax.tick_params(colors="#cbd5e1", labelsize=8)
        ax.title.set_color("#f8fafc")
        for sp in ax.spines.values():
            sp.set_color("#475569")
        ax.set_xlim(-126, 128)
        ax.set_ylim(-68, 75)

    axes[0, 0].scatter(gt_m[:, 0], gt_m[:, 1], c=np.clip(gt_m[:, 2], -4, 15), cmap="viridis", s=0.25, alpha=0.55)
    axes[0, 0].set_title("(a) Ground Truth Held-Out Scans (129 Novel Poses Merged, Colored by Z)", fontweight="bold")
    axes[0, 0].text(-110, 56, "Interior Front Quad\nCourtyard", color="#f8fafc", fontsize=8.5, fontweight="bold",
                    bbox=dict(facecolor="#0f172a", edgecolor="#38bdf8", alpha=0.85, boxstyle="round,pad=0.3"))
    axes[0, 0].text(-36, -34, "Garden Quad\nCorridor", color="#f8fafc", fontsize=8.5, fontweight="bold",
                    bbox=dict(facecolor="#0f172a", edgecolor="#a78bfa", alpha=0.85, boxstyle="round,pad=0.3"))
    axes[0, 0].text(32, -55, "Parkland & Historic\nMound Loop", color="#f8fafc", fontsize=8.5, fontweight="bold",
                    bbox=dict(facecolor="#0f172a", edgecolor="#4ade80", alpha=0.85, boxstyle="round,pad=0.3"))

    axes[0, 1].scatter(g20_m[:, 0], g20_m[:, 1], c=np.clip(g20_m[:, 2], -4, 15), cmap="viridis", s=0.25, alpha=0.55)
    axes[0, 1].set_title("(b) Single Global Cube 2^20 (Exp B: C-l1=18.10cm, F@10=64.92%, 50.3MB)", fontweight="bold")

    axes[1, 0].scatter(sub_m[:, 0], sub_m[:, 1], c=np.clip(sub_m[:, 2], -4, 15), cmap="viridis", s=0.25, alpha=0.55)
    axes[1, 0].scatter(kf_centers[:, 0], kf_centers[:, 1], c="#f43f5e", s=38, marker="D", edgecolors="#f8fafc", linewidths=0.8, zorder=6, label="29 Keyframe Anchors")
    axes[1, 0].set_title("(c) Ray-Routed Submap K=29 2^16 (Exp G: C-l1=16.48cm, F@10=70.42%) + Anchors", fontweight="bold")
    axes[1, 0].legend(facecolor="#0f172a", edgecolor="#475569", labelcolor="#f8fafc", fontsize=8.5, loc="lower left")

    sc_err = axes[1, 1].scatter(sub_m[:, 0], sub_m[:, 1], c=np.clip(err_m, 0, 40), cmap="turbo", s=0.3, alpha=0.65)
    axes[1, 1].scatter(kf_centers[:, 0], kf_centers[:, 1], c="#f8fafc", s=22, marker="+", linewidths=1.0, zorder=6)
    cbar = fig.colorbar(sc_err, ax=axes[1, 1], fraction=0.035, pad=0.02)
    cbar.set_label("3D NN Error vs GT Scan (cm, clipped at 40cm)", color="#e2e8f0", fontsize=8.5)
    cbar.ax.yaxis.set_tick_params(color="#e2e8f0")
    plt.setp(cbar.ax.get_yticklabels(), color="#e2e8f0")
    axes[1, 1].set_title("(d) Submap Exp G Pointwise 3D Error Heatmap (Courtyard=8.1cm, Mound=24.1cm)", fontweight="bold")

    fig.suptitle(
        "Full 800m New College Reconstruction from Held-Out Novel Poses (Oxford Spires 2024-07-09-new-college-03)",
        color="#f8fafc", fontsize=14, fontweight="bold", y=0.985,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    out_full = OUT_DIR / "nc03_full_scene_reconstruction.png"
    fig.savefig(out_full, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"Saved {out_full}", flush=True)

    # ---- Figure 3: Zoomed Novel-Pose BEV Comparisons (Courtyard + Mound Loop) ----
    m_glob18 = load_model_from_ckpt(RES_DIR / "expA_global_2p18_4ep.pt", device)
    m_sub_compact = load_model_from_ckpt(RES_DIR / "expH_submap_k21_2p15_compact_warm_4ep.pt", device)

    # Pick 1 iconic Courtyard held-out pose (around pose 32) and 1 iconic Mound Loop pose (around pose 332)
    courtyard_pid = min([p for p in te["poses"] if 20 <= p <= 45], key=lambda p: abs(p - 32))
    mound_pid = min([p for p in te["poses"] if 310 <= p <= 360], key=lambda p: abs(p - 332))

    fig, axes = plt.subplots(2, 5, figsize=(21, 9.2), dpi=140)
    fig.patch.set_facecolor("#0f172a")

    models_zoom = [
        ("Ground Truth\n(Real Hesai QT64)", None),
        ("Global 2^18\n(Exp A, 12.6 MB)", m_glob18),
        ("Global 2^20\n(Exp B, 50.3 MB)", m_glob20),
        ("Submap K=20\n(Exp H, 31.5 MB)", m_sub_compact),
        ("Submap K=29 2^16\n(Exp G, 91.2 MB)", m_sub16),
    ]

    for row_i, (pid, zone_lbl, lim) in enumerate([
        (courtyard_pid, f"Interior Front Quad Courtyard (Novel Pose #{courtyard_pid})", 26.0),
        (mound_pid, f"Parkland & Historic Mound Loop (Novel Pose #{mound_pid})", 30.0),
    ]):
        st, en = pose_slices[pid]
        ro = te["rays_o"][st:en]
        rd = te["rays_d"][st:en]
        hr = te["hit_ranges"][st:en]
        hm = te["hit_masks"][st:en] > 0.5
        gt_p = ro[hm] + hr[hm, None] * rd[hm]
        spos = ro[0]

        for col_i, (mlbl, mdl) in enumerate(models_zoom):
            ax = axes[row_i, col_i]
            ax.set_facecolor("#0b1120")
            ax.set_xlim(spos[0] - lim, spos[0] + lim)
            ax.set_ylim(spos[1] - lim, spos[1] + lim)
            ax.set_aspect("equal")
            ax.tick_params(colors="#cbd5e1", labelsize=7.5)
            ax.title.set_color("#f8fafc")
            for sp in ax.spines.values():
                sp.set_color("#475569")

            if mdl is None:
                pts = gt_p
                title = f"{mlbl}\n({len(pts):,} pts)"
            else:
                pts_3s, _, _, _, _ = predict_pose_cloud(mdl, ro, rd, device, n_samples=3, seed=42)
                # Quick per-pose C-l1 & F@10
                tree_p = cKDTree(pts_3s); d_gp, _ = tree_p.query(gt_p, k=1, workers=-1)
                tree_g = cKDTree(gt_p); d_pg, _ = tree_g.query(pts_3s, k=1, workers=-1)
                cl1_p = 50.0 * (d_gp.mean() + d_pg.mean())
                rec = (d_gp < 0.10).mean(); prec = (d_pg < 0.10).mean()
                f10_p = (2 * prec * rec / max(prec + rec, 1e-8)) * 100.0
                pts = pts_3s[::2]
                title = f"{mlbl}\nC-l1={cl1_p:.1f}cm | F@10={f10_p:.1f}%"

            ax.scatter(pts[:, 0], pts[:, 1], c=np.clip(pts[:, 2], -4, 14), cmap="viridis", s=0.85, alpha=0.72)
            ax.plot(spos[0], spos[1], "r*", ms=9, zorder=6)
            if row_i == 0:
                ax.set_title(title, fontsize=9.0, fontweight="bold")
            else:
                ax.set_title(title.split("\n")[-1], fontsize=9.0, fontweight="bold")
            if col_i == 0:
                ax.set_ylabel(zone_lbl, color="#f8fafc", fontsize=9.5, fontweight="bold")

    fig.suptitle(
        "Held-Out Novel-Pose 3D Reprojection: Gothic Interior Courtyard (Top) & Parkland Mound Loop (Bottom)",
        color="#f8fafc", fontsize=14, fontweight="bold", y=0.985,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.945], h_pad=2.2)
    out_zoom = OUT_DIR / "nc03_zoom_courtyard_and_mound.png"
    fig.savefig(out_zoom, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"Saved {out_zoom}", flush=True)

    # ---- Figure 5: Sample Ray CDFs on Real Hesai QT64 Rays ----
    # Courtyard pose -> solid Gothic wall & open sky; Mound pose -> porous parkland foliage
    st_c, en_c = pose_slices[courtyard_pid]
    ro_c, rd_c, hr_c, hm_c = te["rays_o"][st_c:en_c], te["rays_d"][st_c:en_c], te["hit_ranges"][st_c:en_c], te["hit_masks"][st_c:en_c]
    _, _, sk_g_c, ck_g_c, ph_g_c = predict_pose_cloud(m_glob20, ro_c, rd_c, device, n_samples=1)
    _, _, sk_s_c, ck_s_c, ph_s_c = predict_pose_cloud(m_sub16, ro_c, rd_c, device, n_samples=1)

    st_m, en_m = pose_slices[mound_pid]
    ro_m, rd_m, hr_m, hm_m = te["rays_o"][st_m:en_m], te["rays_d"][st_m:en_m], te["hit_ranges"][st_m:en_m], te["hit_masks"][st_m:en_m]
    _, _, sk_g_m, ck_g_m, ph_g_m = predict_pose_cloud(m_glob20, ro_m, rd_m, device, n_samples=1)
    _, _, sk_s_m, ck_s_m, ph_s_m = predict_pose_cloud(m_sub16, ro_m, rd_m, device, n_samples=1)

    # Select representative rays:
    # 1) Solid courtyard wall (hit at 10-20m, sharp jump near hit, high c_max)
    cand_wall = np.where((hm_c > 0.5) & (hr_c > 10.0) & (hr_c < 20.0) & (rd_c[:, 2] > 0.05) & (rd_c[:, 2] < 0.25) & (ck_s_c[:, -1] > 0.95))[0]
    r_wall = int(cand_wall[len(cand_wall) // 3])

    # 2) Porous parkland foliage ray (elevated ray hitting canopy at 6-20m with gradual/multi-step CDF in Submap)
    # Find ray where CDF rises in stages (0.15 < C(hr) < 0.85 or wide 10%-90% spread)
    spreads = []
    cand_fol = np.where((hm_m > 0.5) & (hr_m > 6.0) & (hr_m < 22.0) & (rd_m[:, 2] > 0.15) & (ck_s_m[:, -1] > 0.65) & (ck_s_m[:, -1] < 0.98))[0]
    best_fol = int(cand_fol[len(cand_fol) // 2]) if len(cand_fol) > 0 else int(np.where(hm_m > 0.5)[0][0])

    # 3) Open Oxford sky ray (hm == 0, upward-looking)
    cand_sky = np.where((hm_c < 0.5) & (rd_c[:, 2] > 0.45) & (ck_s_c[:, -1] < 0.15))[0]
    r_sky = int(cand_sky[len(cand_sky) // 2]) if len(cand_sky) > 0 else int(np.where(hm_c < 0.5)[0][0])

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), dpi=140)
    fig.patch.set_facecolor("#0f172a")

    ray_specs = [
        (axes[0], "Solid Gothic Courtyard Wall Ray", sk_g_c[r_wall], ck_g_c[r_wall], ph_g_c[r_wall], sk_s_c[r_wall], ck_s_c[r_wall], ph_s_c[r_wall], hr_c[r_wall], True, 28.0),
        (axes[1], "Porous Parkland Mound Canopy Ray", sk_g_m[best_fol], ck_g_m[best_fol], ph_g_m[best_fol], sk_s_m[best_fol], ck_s_m[best_fol], ph_s_m[best_fol], hr_m[best_fol], True, 32.0),
        (axes[2], "Open Oxford Sky Non-Return Ray", sk_g_c[r_sky], ck_g_c[r_sky], ph_g_c[r_sky], sk_s_c[r_sky], ck_s_c[r_sky], ph_s_c[r_sky], 45.0, False, 45.0),
    ]
    for ax, title, skg, ckg, phg, sks, cks, phs, gt_r, is_hit, xmax in ray_specs:
        _style_dark_ax(ax)
        ax.plot(skg, ckg, "--", color="#fbbf24", lw=2.0, label=f"Global 2^20 (p_hit={phg:.2f})")
        ax.plot(sks, cks, "-", color="#38bdf8", lw=2.5, label=f"Submap 2^16 (p_hit={phs:.2f})")
        if is_hit:
            ax.axvline(gt_r, color="#4ade80", ls=":", lw=2.2, label=f"Measured GT Return ({gt_r:.2f}m)")
        else:
            ax.axhline(0.0, color="#4ade80", ls=":", lw=2.0, label="GT: Open Sky (Non-Return)")
        ax.set_xlim(0, xmax)
        ax.set_ylim(-0.04, 1.06)
        ax.set_xlabel("Range s (m)")
        ax.set_ylabel("Return Probability C(s)")
        ax.set_title(title, fontweight="bold")
        ax.legend(facecolor="#0f172a", edgecolor="#475569", labelcolor="#f8fafc", fontsize=8.2)

    fig.suptitle("Learned Continuous Return CDFs on Real Held-Out Hesai QT64 Rays (Global 2^20 vs. Submap Exp G)", color="#f8fafc", fontsize=13.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    out_cdf = OUT_DIR / "nc03_sample_ray_cdfs.png"
    fig.savefig(out_cdf, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"Saved {out_cdf}", flush=True)


def plot_4_convergence_loop_closure_seams() -> None:
    fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.4), dpi=140)
    fig.patch.set_facecolor("#0f172a")
    for ax in axes:
        _style_dark_ax(ax)

    # Panel (a): Validation F@10cm progression across Epochs 1-4 (using val(20p) at ep 1-3 & full 129p at ep 4)
    ax = axes[0]
    curve_specs = [
        ("Exp C: Submap 3e-2 (Unstab)", "expC_submap_k30_2p15_shared_4ep.json", "#f97316", "o--"),
        ("Exp B: Global 2^20", "expB_global_2p20_matched_4ep.json", "#94a3b8", "s--"),
        ("Exp C2: Submap Shared", "expC2_submap_k29_2p15_shared_stab_4ep.json", "#38bdf8", "o-"),
        ("Exp D2: Submap Frozen Dens", "expD2_submap_k29_2p15_frozen_dens_stab_4ep.json", "#818cf8", "^-"),
        ("Exp E: Submap Warm 2^15", "expE_submap_k29_2p15_warmstart_stab_4ep.json", "#4ade80", "D-"),
        ("Exp G: Submap Warm 2^16", "expG_submap_k29_2p16_hires_warm_4ep.json", "#10b981", "*-"),
    ]
    for lbl, fn, col, fmt in curve_specs:
        p = RES_DIR / fn
        if not p.exists():
            continue
        d = json.loads(p.read_text())
        eps = [1, 2, 3, 4]
        vals = [e["val_f10"] for e in d["epoch_logs"][:3]] + [d["plink_test"]["plink_3sample"]["fscore_10cm"]]
        ax.plot(eps, vals, fmt, color=col, lw=2.2, ms=6.5, label=lbl)
    ax.set_xticks([1, 2, 3, 4])
    ax.set_xticklabels(["Ep 1\n(17.4M)", "Ep 2\n(34.8M)", "Ep 3\n(52.2M)", "Ep 4 Final\n(69.6M)"])
    ax.set_ylabel("Held-Out F-Score @ 10cm (% ↑)")
    ax.set_title("(a) Convergence Curves: LR Stabilization & Warm-Start", fontweight="bold")
    ax.set_ylim(56, 73)
    ax.legend(facecolor="#0f172a", edgecolor="#475569", labelcolor="#f8fafc", fontsize=7.6, loc="lower left")

    # Panel (b): Zero-Retrain Rigid SE(3) Loop-Closure Stress Test (Exp G)
    ax = axes[1]
    dG = json.loads((RES_DIR / "expG_submap_k29_2p16_hires_warm_4ep.json").read_text())
    lc = dG["loop_closure_test"]
    stages = ["Clean Baseline\n(Pre-Drift)", "With Open-Loop Drift\n(1.5m + 3.0° Yaw)", f"After Rigid Closure\n({lc['pose_update_time_ms']:.2f} ms, 0 Retrain!)"]
    sx = np.arange(3)
    w = 0.28
    c_vals = [lc["baseline"]["c_l1_cm"], lc["with_drift"]["c_l1_cm"], lc["after_zero_retrain_closure"]["c_l1_cm"]]
    f_vals = [lc["baseline"]["f10_pct"], lc["with_drift"]["f10_pct"], lc["after_zero_retrain_closure"]["f10_pct"]]
    b_f = ax.bar(sx - w / 2, f_vals, width=w, color=["#38bdf8", "#ef4444", "#22c55e"], edgecolor="#0f172a", label="F-Score @ 10cm (% ↑)")
    b_c = ax.bar(sx + w / 2, c_vals, width=w, color=["#818cf8", "#f97316", "#10b981"], edgecolor="#0f172a", label="L1-Chamfer C-l1 (cm ↓)")
    for b, v in zip(b_f, f_vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 1.2, f"{v:.1f}%", ha="center", va="bottom", color="#f8fafc", fontsize=8.0, fontweight="bold")
    for b, v in zip(b_c, c_vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 1.2, f"{v:.1f}cm", ha="center", va="bottom", color="#e2e8f0", fontsize=8.0)
    ax.set_xticks(sx)
    ax.set_xticklabels(stages, fontsize=8.0)
    ax.set_ylabel("F@10cm (%) / C-l1 (cm)")
    ax.set_title("(b) Zero-Retrain Rigid SE(3) Loop Closure (Exp G)", fontweight="bold")
    ax.set_ylim(0, 82)
    ax.legend(facecolor="#0f172a", edgecolor="#475569", labelcolor="#f8fafc", fontsize=8.0)

    # Panel (c): Voronoi Seam vs Interior p50 Error Autopsy
    ax = axes[2]
    seam_specs = [
        ("Exp C2\nK=29 Blend=0", "expC2_submap_k29_2p15_shared_stab_4ep.json"),
        ("Exp F\nK=29 Blend=2m", "expF_submap_k29_2p15_blend2m_stab_4ep.json"),
        ("Exp E\nK=29 Warm", "expE_submap_k29_2p15_warmstart_stab_4ep.json"),
        ("Exp H\nK=20 Compact", "expH_submap_k21_2p15_compact_warm_4ep.json"),
        ("Exp G\nK=29 2^16", "expG_submap_k29_2p16_hires_warm_4ep.json"),
    ]
    slbls, s_seam, s_int = [], [], []
    for lbl, fn in seam_specs:
        d = json.loads((RES_DIR / fn).read_text())
        sa = d["plink_test"]["seam_analysis"]
        slbls.append(lbl)
        s_seam.append(sa["seam_lt1m_p50_cm"])
        s_int.append(sa["interior_ge2.5m_p50_cm"])
    bx = np.arange(len(slbls))
    bw = 0.34
    bs = ax.bar(bx - bw / 2, s_seam, width=bw, color="#f59e0b", edgecolor="#0f172a", label="< 1.0m Voronoi Seam p50 (cm ↓)")
    bi = ax.bar(bx + bw / 2, s_int, width=bw, color="#38bdf8", edgecolor="#0f172a", label=">= 2.5m Submap Interior p50 (cm ↓)")
    for b, v in zip(bs, s_seam):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.12, f"{v:.2f}", ha="center", va="bottom", color="#fde68a", fontsize=7.8)
    for b, v in zip(bi, s_int):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.12, f"{v:.2f}", ha="center", va="bottom", color="#bae6fd", fontsize=7.8)
    ax.set_xticks(bx)
    ax.set_xticklabels(slbls, fontsize=8.0)
    ax.set_ylabel("Median Range Error p50 (cm, lower is better)")
    ax.set_title("(c) Voronoi Seam vs. Interior Error Autopsy", fontweight="bold")
    ax.set_ylim(0, 7.8)
    ax.legend(facecolor="#0f172a", edgecolor="#475569", labelcolor="#f8fafc", fontsize=8.0)

    fig.suptitle(
        "Ray-Routed Submap Deep Dive: Training Stability, 3.56 ms Loop Closure, and Seam Analysis",
        color="#f8fafc", fontsize=13.5, fontweight="bold", y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    out_p = OUT_DIR / "nc03_convergence_and_loop_closure.png"
    fig.savefig(out_p, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"Saved {out_p}", flush=True)


if __name__ == "__main__":
    plot_1_leaderboard_and_pareto()
    plot_4_convergence_loop_closure_seams()
    plot_2_full_scene_and_3_zooms_and_5_cdfs()
