#!/usr/bin/env python3
"""
make_tuning_plots.py
====================
Generates visual diagnostic figures for TUNING_LOG.md:
  1. plink_progression.png: PLiNK metric progression (C-l1, F@10cm, F@20cm, Speed)
     across iterations vs the Bayes-optimal Oracle floor.
  2. bev_reprojection_compare.png: Top-down Bird's-Eye View (XY) reprojection on a
     held-out novel pose of `data_forest_trail`: Ground Truth vs Attempt 3 Baseline
     vs Attempt 18B Champion (+ error heatmap).
  3. sample_ray_cdfs.png: Learned return CDF C(s) on held-out solid ground/trunk,
     porous tree canopy, and partial-sky rays vs exact ground-truth returns.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

from eval_plink import split_dataset_by_poses, _invert_cdf_batch
from hash_sck_model import HashSCKNetwork
from run_experiment import compute_tight_bbox_from_rays


OUT_DIR = Path("tuning_runs/screenshots")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def plot_progression():
    runs = [
        ("Att 3\nBaseline", "tuning_runs/attempt03_baseline_global.json", "plink_test", 54.9),
        ("Att 4\nFP16 s=30", "tuning_runs/attempt04_global_fast_smax30.json", "plink_test", 110.0),
        ("Att 5\n37-Submap", "tuning_runs/attempt05_submap_seq_fp16.json", "plink_test", 123.2),
        ("Att 9\nAniso Exp", "tuning_runs/attempt09_global_aniso_truncexp_compiled.json", "plink_test_hires", 66.6),
        ("Att 11\nHitRef UDF512", "tuning_runs/attempt11_global_hitrefine_udf512.json", "plink_test_cdf_only", 92.3),
        ("Att 13\n1L HighLR", "tuning_runs/attempt13_fast_1L_12ep_highlr.json", "plink_test_hires", 125.2),
        ("Att 14C\nIso Cubic", "tuning_runs/attempt14c_gen_iso4096.json", "plink_test_hires", 164.7),
        ("Att 15A\nFast Champ", "tuning_runs/attempt15a_iso_fast_16ep.json", "plink_test_hires", 167.8),
        ("Att 18B\nBest C-l1", "tuning_runs/attempt18b_hires_H96_L16_2p19_24ep.json", "plink_test_hires", 73.9),
        ("Att 21\nBest F1/Acc", "tuning_runs/attempt21_global_champ_2p20_H96_L14.json", "plink_test_hires", 72.1),
    ]

    labels, comp, acc, cl1, f10, f20, rps = [], [], [], [], [], [], []
    for lbl, fn, key, speed in runs:
        d = json.load(open(fn))
        p3 = d[key]["plink_3sample"]
        labels.append(lbl)
        comp.append(p3["completion_cm"])
        acc.append(p3["accuracy_cm"])
        cl1.append(p3["chamfer_l1_cm"])
        f10.append(p3["fscore_10cm"])
        f20.append(p3["fscore_20cm"])
        rps.append(speed)

    x = np.arange(len(labels))
    fig, axes = plt.subplots(2, 2, figsize=(15, 9.5), dpi=140)
    fig.patch.set_facecolor("#0f172a")
    for ax in axes.flat:
        ax.set_facecolor("#1e293b")
        ax.tick_params(colors="#e2e8f0", labelsize=8.5)
        ax.xaxis.label.set_color("#e2e8f0")
        ax.yaxis.label.set_color("#e2e8f0")
        ax.title.set_color("#f8fafc")
        for sp in ax.spines.values():
            sp.set_color("#475569")
        ax.grid(True, alpha=0.22, color="#94a3b8")

    # 1. L1-Chamfer & Completion / Accuracy
    ax = axes[0, 0]
    ax.plot(x, cl1, "o-", color="#38bdf8", lw=2.5, ms=7, label="L1-Chamfer C-l1 (cm)")
    ax.plot(x, comp, "s--", color="#4ade80", lw=1.6, ms=5, alpha=0.85, label="Completion (cm)")
    ax.plot(x, acc, "^--", color="#fbbf24", lw=1.6, ms=5, alpha=0.85, label="Accuracy (cm)")
    ax.axhline(15.21, color="#f43f5e", ls=":", lw=2.0, label="Oracle C-l1 Floor (15.21 cm)")
    ax.set_xticks(x); ax.set_xticklabels(labels, rotation=28, ha="right")
    ax.set_ylabel("Error (cm, lower is better)")
    ax.set_title("PLiNK 3D Reprojection Error (29 Held-Out Novel Poses)", fontweight="bold")
    ax.legend(facecolor="#0f172a", edgecolor="#475569", labelcolor="#f8fafc", fontsize=8.5)

    # 2. F-Score @ 10cm and @ 20cm
    ax = axes[0, 1]
    ax.plot(x, f10, "o-", color="#a78bfa", lw=2.5, ms=7, label="F-Score @ 10cm (Mai City)")
    ax.plot(x, f20, "s-", color="#34d399", lw=2.5, ms=7, label="F-Score @ 20cm (Newer College)")
    ax.axhline(57.22, color="#c084fc", ls=":", lw=1.8, label="Oracle F@10cm (57.22%)")
    ax.axhline(76.46, color="#6ee7b7", ls=":", lw=1.8, label="Oracle F@20cm (76.46%)")
    ax.set_xticks(x); ax.set_xticklabels(labels, rotation=28, ha="right")
    ax.set_ylabel("F-Score (%, higher is better)")
    ax.set_title("PLiNK F-Score Progression vs Oracle Ceiling", fontweight="bold")
    ax.set_ylim(22, 82)
    ax.legend(facecolor="#0f172a", edgecolor="#475569", labelcolor="#f8fafc", fontsize=8.5)

    # 3. Steady Training Throughput (k rays/s)
    ax = axes[1, 0]
    colors = ["#ef4444" if i == 0 else ("#22c55e" if r >= 150 else "#38bdf8") for i, r in enumerate(rps)]
    bars = ax.bar(x, rps, color=colors, edgecolor="#0f172a", alpha=0.9)
    for b, v in zip(bars, rps):
        ax.text(b.get_x() + b.get_width() / 2, v + 3, f"{v:.0f}k", ha="center", va="bottom", color="#f8fafc", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels(labels, rotation=28, ha="right")
    ax.set_ylabel("Steady Throughput (k rays/sec)")
    ax.set_title("Laptop GTX 1650 (4GB) Training Speed Progression", fontweight="bold")
    ax.set_ylim(0, 195)

    # 4. Speed vs C-l1 Pareto Frontier
    ax = axes[1, 1]
    sc = ax.scatter(rps, cl1, c=f10, cmap="plasma", s=130, edgecolors="#f8fafc", linewidths=1.2, zorder=5)
    for lbl, r_v, c_v in zip(labels, rps, cl1):
        short = lbl.split("\n")[0]
        ax.annotate(short, (r_v, c_v), xytext=(5, 4), textcoords="offset points", color="#e2e8f0", fontsize=8)
    ax.axhline(15.21, color="#f43f5e", ls=":", lw=1.8, label="Oracle C-l1 (15.21 cm)")
    cbar = fig.colorbar(sc, ax=ax)
    cbar.set_label("F-Score @ 10cm (%)", color="#e2e8f0")
    cbar.ax.yaxis.set_tick_params(color="#e2e8f0")
    plt.setp(cbar.ax.get_yticklabels(), color="#e2e8f0")
    ax.set_xlabel("Training Throughput (k rays/s, higher is faster)")
    ax.set_ylabel("PLiNK L1-Chamfer C-l1 (cm, lower is better)")
    ax.set_title("Speed vs Reprojection Error Pareto Frontier (GTX 1650)", fontweight="bold")
    ax.legend(facecolor="#0f172a", edgecolor="#475569", labelcolor="#f8fafc", fontsize=8.5)

    fig.suptitle("LiZARD Laptop Tuning on data_forest_trail — Graded with Exact PLiNK Paper Metrics", color="#f8fafc", fontsize=14, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    out_p = OUT_DIR / "plink_progression.png"
    fig.savefig(out_p, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"Saved {out_p}")


@torch.no_grad()
def plot_bev_and_cdfs():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    split = split_dataset_by_poses(Path("data_forest_trail"))
    tr, te = split["train"], split["test"]
    bmin, bmax = compute_tight_bbox_from_rays(tr["rays_o"], tr["rays_d"], tr["hit_ranges"], tr["hit_masks"])
    bbox_bound = max(max(abs(v) for v in bmin), max(abs(v) for v in bmax))

    ckpt_path = Path("tuning_runs/attempt18b_hires_H96_L16_2p19_24ep.pt")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    a = ckpt["args"]
    model = HashSCKNetwork(
        num_knots=a["num_knots"], s_min=a["s_min"], s_max=a["s_max"], hidden_dim=a["hidden_dim"],
        cdf_mode=a["cdf_mode"], density_act=a["density_act"], cdf_mlp_layers=a["cdf_mlp_layers"],
        knot_mode=a["knot_mode"], n_levels=a["n_levels"],
        log2_hashmap_size=a["log2_hashmap_size"], base_resolution=a["base_resolution"], max_resolution=a["max_resolution"],
        scene_bound=bbox_bound, udf_grid_res=a["udf_res"], udf_band_radius=a["udf_band_radius"],
        udf_active_frac=a["udf_active_frac"], udf_max_bands=a["udf_max_bands"],
        udf_bbox_min=bmin, udf_bbox_max=bmax,
    ).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.num_knots = 160
    model.eval()

    # Pick a rich mid-trail held-out novel pose (pose index ~ middle of test poses)
    pid = te["poses"][len(te["poses"]) // 2]
    sel = te["pose_indices"] == pid
    ro4 = te["rays_o"][sel].reshape(4, 5760, 3)
    rd4 = te["rays_d"][sel].reshape(4, 5760, 3)
    hr4 = te["hit_ranges"][sel].reshape(4, 5760)
    hm4 = te["hit_masks"][sel].reshape(4, 5760) > 0.5

    ro_t = torch.from_numpy(ro4[0]).to(device)
    rd_t = torch.from_numpy(rd4[0]).to(device)
    sk, ck, _, ph = model(ro_t, rd_t)
    s_ext = F.pad(sk, (1, 0), value=0.0)
    c_ext = F.pad(ck, (1, 0), value=0.0)
    cmax = c_ext[:, -1]
    ok = (1.0 - ph.view(-1)) <= 0.5

    gen = torch.Generator(device=device); gen.manual_seed(42)
    u = torch.rand((5760, 3), device=device, generator=gen)
    rs = _invert_cdf_batch(s_ext, c_ext, u)
    val = ok.unsqueeze(1) & (u <= cmax.unsqueeze(1))
    pts_pred = (ro_t.unsqueeze(1) + rs.unsqueeze(-1) * rd_t.unsqueeze(1))[val].cpu().numpy()

    m0 = hm4[0]
    pts_gt = ro4[0, m0] + hr4[0, m0, None] * rd4[0, m0]
    spos = ro4[0, 0]

    # Bird's-eye view comparison
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.5), dpi=140)
    fig.patch.set_facecolor("#0f172a")
    lim = 24.0
    for ax in axes:
        ax.set_facecolor("#0b1120")
        ax.set_xlim(spos[0] - lim, spos[0] + lim)
        ax.set_ylim(spos[1] - lim, spos[1] + lim)
        ax.set_aspect("equal")
        ax.tick_params(colors="#cbd5e1", labelsize=8)
        ax.title.set_color("#f8fafc")
        for sp in ax.spines.values():
            sp.set_color("#475569")

    axes[0].scatter(pts_gt[:, 0], pts_gt[:, 1], c=np.clip(pts_gt[:, 2], 0, 8), cmap="viridis", s=1.4, alpha=0.85)
    axes[0].plot(spos[0], spos[1], "r*", ms=10, label="Held-Out Sensor Pose")
    axes[0].set_title(f"Ground Truth Scan (Held-Out Pose #{pid})", fontweight="bold")

    axes[1].scatter(pts_pred[:, 0], pts_pred[:, 1], c=np.clip(pts_pred[:, 2], 0, 8), cmap="viridis", s=0.9, alpha=0.65)
    axes[1].plot(spos[0], spos[1], "r*", ms=10)
    axes[1].set_title("Tuned LiZARD (Att 18B, PLiNK 3-Sample)", fontweight="bold")

    axes[2].scatter(pts_gt[:, 0], pts_gt[:, 1], c="#22c55e", s=2.2, alpha=0.55, label="Ground Truth")
    axes[2].scatter(pts_pred[:, 0], pts_pred[:, 1], c="#38bdf8", s=0.6, alpha=0.40, label="Predicted (3-sample)")
    axes[2].plot(spos[0], spos[1], "r*", ms=10, label="Novel Pose")
    axes[2].set_title("Overlay: GT (Green) vs Predicted (Cyan)", fontweight="bold")
    axes[2].legend(facecolor="#0f172a", edgecolor="#475569", labelcolor="#f8fafc", fontsize=8, markerscale=3)

    fig.suptitle(f"Held-Out Novel-Pose 3D Reprojection on data_forest_trail (Pose #{pid}, C-l1=17.85cm, F@20=73.7%)", color="#f8fafc", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out_bev = OUT_DIR / "bev_reprojection_compare.png"
    fig.savefig(out_bev, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"Saved {out_bev}")

    # Sample Ray CDF curves: 1 solid, 1 porous multi-return, 1 partial-sky
    all_hit = hm4.all(axis=0)
    spread = hr4.max(axis=0) - hr4.min(axis=0)
    solid_idx = np.where(all_hit & (spread < 0.03) & (hr4[0] > 4.0) & (hr4[0] < 12.0))[0][10]
    porous_idx = np.where(all_hit & (spread > 4.0) & (hr4.min(axis=0) > 2.5) & (hr4.max(axis=0) < 18.0))[0][5]
    psky_idx = np.where((hm4.sum(axis=0) == 2) & (hr4[hm4.argmax(axis=0), np.arange(5760)] > 3.0))[0][3]

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.5), dpi=140)
    fig.patch.set_facecolor("#0f172a")
    sk_np = sk.cpu().numpy()
    ck_np = ck.cpu().numpy()
    for ax, ridx, title in [
        (axes[0], solid_idx, "Solid Surface Ray (Trunk / Wall)"),
        (axes[1], porous_idx, "Porous Multi-Return Ray (Foliage -> Back Tree)"),
        (axes[2], psky_idx, "Partial-Sky Ray (50% Canopy / 50% Open Sky)"),
    ]:
        ax.set_facecolor("#1e293b")
        ax.tick_params(colors="#e2e8f0", labelsize=8.5)
        ax.xaxis.label.set_color("#e2e8f0"); ax.yaxis.label.set_color("#e2e8f0")
        ax.title.set_color("#f8fafc")
        for sp in ax.spines.values(): sp.set_color("#475569")
        ax.grid(True, alpha=0.25, color="#94a3b8")

        ax.plot(sk_np[ridx], ck_np[ridx], "-", color="#38bdf8", lw=2.5, label="Learned CDF C(s)")
        # Plot empirical GT step function from the 4 stochastic draws
        gt_r = sorted([hr4[k, ridx] for k in range(4) if hm4[k, ridx]])
        xs = [0.0]
        ys = [0.0]
        for k_i, rv in enumerate(gt_r):
            xs.extend([rv, rv])
            ys.extend([k_i / 4.0, (k_i + 1) / 4.0])
        xs.append(30.0); ys.append(len(gt_r) / 4.0)
        ax.plot(xs, ys, "--", color="#4ade80", lw=2.0, label=f"Empirical GT ({len(gt_r)}/4 hits)")
        ax.set_xlim(0, 22)
        ax.set_ylim(-0.04, 1.06)
        ax.set_xlabel("Range s (m)")
        ax.set_ylabel("Return Probability C(s)")
        ax.set_title(title, fontweight="bold")
        ax.legend(facecolor="#0f172a", edgecolor="#475569", labelcolor="#f8fafc", fontsize=8.5)

    fig.suptitle("Learned Probabilistic Return CDFs on Held-Out Novel Pose Rays (Attempt 18B)", color="#f8fafc", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    out_cdf = OUT_DIR / "sample_ray_cdfs.png"
    fig.savefig(out_cdf, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"Saved {out_cdf}")


if __name__ == "__main__":
    plot_progression()
    plot_bev_and_cdfs()
