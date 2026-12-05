#!/usr/bin/env python3
"""
run_experiment.py
=================
Controlled training + exact PLiNK (arXiv:2411.01725) evaluation harness for
LiZARD on `data_forest_trail` (115 train poses / 29 held-out novel poses).

Measures:
  - Peak GPU VRAM (MiB) via torch.cuda.max_memory_allocated / reserved
  - Wall-clock training time (s) and throughput (rays/sec)
  - Exact PLiNK held-out novel-pose metrics (Completion, Accuracy, C-l1, F@10cm, F@20cm)
  - Exact PLiNK distributional ray losses (L_C CRPS, Root-CRPS, W1, Ray-drop BCE, MedMAE)
  - Saves JSON results + optional checkpoint + bird's-eye diagnostic plot!
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from eval_plink import (
    evaluate_global_model_plink,
    evaluate_submap_plink,
    format_plink_summary,
    split_dataset_by_poses,
)
from hash_sck_model import (
    HashSCKNetwork,
    compute_3d_curvature_loss,
    compute_hash_sck_loss,
)
from sck_model import GPURayBatcher, vectorized_gpu_origin_slide
from submap_sck import (
    KeyframeChunk,
    SubmapConfig,
    SubmapManager,
    invert_se3,
    make_se3,
    transform_points,
)


def compute_tight_bbox_from_rays(
    rays_o: np.ndarray,
    rays_d: np.ndarray,
    hit_ranges: np.ndarray,
    hit_masks: np.ndarray,
    pad: float = 0.5,
) -> Tuple[Tuple[float, float, float], Tuple[float, float, float]]:
    m = hit_masks > 0.5
    pts = rays_o[m] + hit_ranges[m, None] * rays_d[m]
    lo = np.minimum(pts.min(axis=0), rays_o.min(axis=0)) - pad
    hi = np.maximum(pts.max(axis=0), rays_o.max(axis=0)) + pad
    return (float(lo[0]), float(lo[1]), float(lo[2])), (float(hi[0]), float(hi[1]), float(hi[2]))


def run_global_experiment(args: argparse.Namespace, split: Dict[str, Any], device: torch.device) -> Dict[str, Any]:
    tr = split["train"]
    bbox_min, bbox_max = compute_tight_bbox_from_rays(
        tr["rays_o"], tr["rays_d"], tr["hit_ranges"], tr["hit_masks"], pad=0.5
    )
    bbox_bound = max(max(abs(v) for v in bbox_min), max(abs(v) for v in bbox_max))
    s_max = float(args.s_max)
    scene_bound = float(args.scene_bound) if args.scene_bound is not None else float(bbox_bound)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize()
    t_setup0 = time.perf_counter()

    # Build model
    model_kwargs: Dict[str, Any] = dict(
        num_knots=args.num_knots,
        s_min=args.s_min,
        s_max=s_max,
        hidden_dim=args.hidden_dim,
        num_rounds=args.num_rounds,
        cdf_mode=args.cdf_mode,
        density_act=args.density_act,
        cdf_mlp_layers=args.cdf_mlp_layers,
        knot_mode=args.knot_mode,
        local_cdf=not args.joint_cdf,
        use_viewdir=args.use_viewdir,
        n_levels=args.n_levels,
        n_features=args.n_features,
        log2_hashmap_size=args.log2_hashmap_size,
        base_resolution=args.base_resolution,
        max_resolution=args.max_resolution,
        scene_bound=scene_bound,
        udf_grid_res=args.udf_res,
        udf_band_radius=args.udf_band_radius,
        udf_active_frac=args.udf_active_frac,
        udf_max_bands=args.udf_max_bands,
        udf_bbox_min=bbox_min,
        udf_bbox_max=bbox_max,
        coarse_to_fine=not args.no_coarse_to_fine,
        ctf_start_levels=args.ctf_start_levels,
        ctf_end_frac=args.ctf_end_frac,
        lambda_curv=args.lambda_curv,
        curv_samples=args.curv_samples,
        lambda_hash_l2=args.lambda_hash_l2,
        reg_every=args.reg_every,
        perp_jitter=args.perp_jitter,
    )
    if args.anisotropic_hash:
        model_kwargs["hash_bbox_min"] = bbox_min
        model_kwargs["hash_bbox_max"] = bbox_max

    model = HashSCKNetwork(**model_kwargs).to(device)

    batcher = GPURayBatcher(
        rays_o=tr["rays_o"],
        rays_d=tr["rays_d"],
        hit_ranges=tr["hit_ranges"],
        hit_masks=tr["hit_masks"],
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=True,
        device=device,
    )

    if model.knot_mode == "udf" and model.udf_grid is not None:
        occ_frac = model.udf_grid.build_from_rays(
            batcher.rays_o, batcher.rays_d, batcher.hit_ranges, batcher.hit_masks
        )
        print(f"Built CoarseUDFGrid: {occ_frac*100:.2f}% occupied voxels", flush=True)

    orig_model = model
    if args.compile:
        model = torch.compile(model)
        loss_fn = torch.compile(compute_hash_sck_loss)
        curv_fn = compute_3d_curvature_loss
    else:
        loss_fn = compute_hash_sck_loss
        curv_fn = compute_3d_curvature_loss

    fused_ok = device.type == "cuda"
    param_groups = orig_model.parameter_groups(
        lr_mlp=args.lr_mlp,
        lr_hash=args.lr_hash,
        lr_shift_hash=args.lr_shift_hash,
    )
    mlp_params = param_groups[-1]["params"]
    optimizer = torch.optim.Adam(
        param_groups,
        betas=(args.adam_beta1, args.adam_beta2),
        eps=1e-15,
        fused=fused_ok,
    )
    steps_per_epoch = max(1, len(batcher))
    total_steps = max(1, args.epochs * steps_per_epoch)
    if args.lr_schedule == "cosine_step":
        warm = max(0, int(args.lr_warmup_steps))
        def _lr_fn(st: int) -> float:
            if warm > 0 and st < warm:
                return float(st + 1) / float(warm)
            prog = min(1.0, max(0.0, float(st - warm) / max(1.0, float(total_steps - warm))))
            return args.lr_min_mult + (1.0 - args.lr_min_mult) * 0.5 * (1.0 + math.cos(math.pi * prog))
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_fn)
        step_sched_per_batch = True
    else:
        t_max = max(1, args.epochs)
        scheduler = torch.optim.lr_scheduler.LambdaLR(
            optimizer,
            lr_lambda=lambda ep: args.lr_min_mult + (1.0 - args.lr_min_mult) * 0.5 * (1.0 + math.cos(math.pi * min(1.0, ep / t_max))),
        )
        step_sched_per_batch = False

    amp_dtype = None
    use_scaler = False
    if args.precision == "bf16" and device.type == "cuda":
        amp_dtype = torch.bfloat16
    elif args.precision == "fp16" and device.type == "cuda":
        amp_dtype = torch.float16
        use_scaler = True
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    use_ctf = orig_model.coarse_to_fine
    ctf_steps = max(1.0, float(orig_model.ctf_end_frac) * total_steps)
    ctf_done = False
    if use_ctf:
        orig_model.set_coarse_to_fine_progress(0.0)
    else:
        orig_model.hash_grid.set_active_levels(orig_model.hash_grid.n_levels)

    setup_time = time.perf_counter() - t_setup0
    if device.type == "cuda":
        torch.cuda.synchronize()
    t_train0 = time.perf_counter()

    global_step = 0
    total_rays_trained = 0
    epoch_logs = []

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
            if use_ctf and not ctf_done:
                orig_model.set_coarse_to_fine_progress(ctf_prog)
                if ctf_prog >= 1.0:
                    ctf_done = True

            optimizer.zero_grad(set_to_none=True)
            ray_o = batch["ray_o"]
            ray_d = batch["ray_d"]
            hit_range = batch["hit_range"]
            hit_mask = batch["hit_mask"]

            if args.origin_slide:
                ray_o, hit_range, _ = vectorized_gpu_origin_slide(
                    ray_o=ray_o, ray_d=ray_d, hit_ranges=hit_range, hit_masks=hit_mask
                )

            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(amp_dtype is not None)):
                if args.hit_refine_knots > 0:
                    _, _, round_outputs, p_hit = model(
                        ray_o, ray_d,
                        hit_range=hit_range, hit_mask=hit_mask,
                        hit_refine_knots=args.hit_refine_knots,
                    )
                else:
                    _, _, round_outputs, p_hit = model(ray_o, ray_d)

            loss = loss_fn(
                round_outputs=round_outputs,
                hit_range=hit_range,
                p_hit=p_hit,
                hit_mask=hit_mask,
                lambda_raydrop=args.lambda_raydrop,
                lambda_sky_cdf=args.lambda_sky_cdf,
                s_max=s_max,
                unified_crps=args.unified_crps,
            )

            if (global_step % orig_model.reg_every) == 0:
                reg_scale = float(orig_model.reg_every)
                if orig_model.lambda_curv > 0.0:
                    curv_eps = orig_model.curv_eps_start + ctf_prog * (
                        orig_model.curv_eps_end - orig_model.curv_eps_start
                    )
                    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(amp_dtype is not None)):
                        loss_curv = curv_fn(
                            model=orig_model,
                            ray_o=ray_o,
                            ray_d=ray_d,
                            hit_range=hit_range,
                            hit_mask=hit_mask,
                            num_samples=orig_model.curv_samples,
                            eps=curv_eps,
                            s_max=s_max,
                        )
                    loss = loss + (reg_scale * orig_model.lambda_curv) * loss_curv
                if orig_model.lambda_hash_l2 > 0.0:
                    loss = loss + (reg_scale * orig_model.lambda_hash_l2) * orig_model.fine_hash_l2_loss()

            if use_scaler:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(mlp_params, 5.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(mlp_params, 5.0)
                optimizer.step()

            if step_sched_per_batch:
                scheduler.step()

            ep_loss_gpu += loss.detach()
            ep_batches += 1
            ep_rays += ray_o.shape[0]
            total_rays_trained += ray_o.shape[0]
            global_step += 1

        if not step_sched_per_batch:
            scheduler.step()

        if device.type == "cuda":
            torch.cuda.synchronize()
        ep_time = time.perf_counter() - ep_t0
        ep_loss = (ep_loss_gpu / max(1, ep_batches)).item()
        ep_rps = ep_rays / max(ep_time, 1e-6)
        ep_entry = {"epoch": epoch + 1, "loss": ep_loss, "time_s": round(ep_time, 3), "rays_per_sec": round(ep_rps, 1)}
        if args.eval_every > 0 and ((epoch + 1) % args.eval_every == 0) and ((epoch + 1) < args.epochs):
            val_r = evaluate_global_model_plink(
                model=orig_model, split=split, device=device,
                non_return_threshold=args.non_return_threshold,
                use_ray_drop_mask=not args.no_ray_drop_mask,
                batch_size=min(args.batch_size, 4096), eval_split="test",
                max_poses=8, eval_knots=args.eval_knots,
            )
            p3v = val_r["plink_3sample"]
            ep_entry["val_c_l1_cm"] = round(p3v["chamfer_l1_cm"], 2)
            ep_entry["val_f10"] = round(p3v["fscore_10cm"], 2)
            ep_entry["val_f20"] = round(p3v["fscore_20cm"], 2)
            print(
                f"Epoch [{epoch+1:02d}/{args.epochs:02d}] Loss={ep_loss:.5f} | {ep_time:.2f}s ({ep_rps:,.0f} rays/s) "
                f"| Val(8p): C-l1={p3v['chamfer_l1_cm']:.2f}cm F10={p3v['fscore_10cm']:.2f}% F20={p3v['fscore_20cm']:.2f}%",
                flush=True,
            )
        else:
            print(f"Epoch [{epoch+1:02d}/{args.epochs:02d}] Loss={ep_loss:.5f} | {ep_time:.2f}s ({ep_rps:,.0f} rays/s)", flush=True)
        epoch_logs.append(ep_entry)

    train_time = time.perf_counter() - t_train0
    peak_alloc_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2) if device.type == "cuda" else 0.0
    peak_res_mb = torch.cuda.max_memory_reserved(device) / (1024 ** 2) if device.type == "cuda" else 0.0

    # Evaluate exact PLiNK metrics on held-out novel poses
    plink_res = evaluate_global_model_plink(
        model=orig_model,
        split=split,
        device=device,
        non_return_threshold=args.non_return_threshold,
        use_ray_drop_mask=not args.no_ray_drop_mask,
        batch_size=min(args.batch_size, 8192),
        eval_split="test",
    )
    print(f"\n=== HELD-OUT NOVEL POSES (29 poses, K_eval={orig_model.num_knots}) ===")
    print(format_plink_summary(plink_res), flush=True)

    plink_hires = None
    if args.eval_knots is not None and args.eval_knots != orig_model.num_knots:
        plink_hires = evaluate_global_model_plink(
            model=orig_model,
            split=split,
            device=device,
            non_return_threshold=args.non_return_threshold,
            use_ray_drop_mask=not args.no_ray_drop_mask,
            batch_size=min(args.batch_size, 4096),
            eval_split="test",
            eval_knots=args.eval_knots,
        )
        print(f"\n=== HELD-OUT NOVEL POSES (29 poses, K_eval={args.eval_knots}) ===")
        print(format_plink_summary(plink_hires), flush=True)

    # Also test without ray-drop mask (pure CDF C(s_max) driven) if requested or always compare!
    plink_cdf_only = evaluate_global_model_plink(
        model=orig_model,
        split=split,
        device=device,
        non_return_threshold=0.5,
        use_ray_drop_mask=False,
        batch_size=min(args.batch_size, 4096),
        eval_split="test",
        eval_knots=args.eval_knots,
    )
    print(f"\n=== HELD-OUT (Pure CDF, no ray_drop gate, K_eval={args.eval_knots or orig_model.num_knots}) ===")
    print(format_plink_summary(plink_cdf_only), flush=True)

    if args.save_ckpt:
        p = Path(args.save_ckpt)
        p.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"state_dict": orig_model.state_dict(), "args": vars(args)}, p)

    return {
        "mode": "global",
        "args": vars(args),
        "setup_time_s": round(setup_time, 3),
        "train_time_s": round(train_time, 3),
        "mean_rays_per_sec": round(total_rays_trained / max(train_time, 1e-6), 1),
        "peak_vram_alloc_mib": round(peak_alloc_mb, 1),
        "peak_vram_reserved_mib": round(peak_res_mb, 1),
        "final_train_loss": epoch_logs[-1]["loss"] if epoch_logs else float("nan"),
        "epoch_logs": epoch_logs,
        "plink_test": plink_res,
        "plink_test_hires": plink_hires,
        "plink_test_cdf_only": plink_cdf_only,
    }


def run_submap_experiment(args: argparse.Namespace, split: Dict[str, Any], device: torch.device) -> Dict[str, Any]:
    """Memory-efficient Submap (keyframe-anchored chunks) training + exact PLiNK evaluation."""
    tr = split["train"]
    bound = float(args.submap_bound)
    core_bound = float(args.submap_core) if args.submap_core is not None else float(0.75 * bound)
    eff_s_max = float(args.s_max) if args.s_max is not None else min(2.0 * bound, 24.0)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize()
    t_setup0 = time.perf_counter()

    submap_cfg = SubmapConfig(
        bound=bound,
        core_bound=core_bound,
        s_min=args.s_min,
        s_max=eff_s_max,
        num_knots=args.num_knots,
        hidden_dim=args.hidden_dim,
        num_rounds=1,
        cdf_mode=args.cdf_mode,
        density_act=args.density_act,
        cdf_mlp_layers=args.cdf_mlp_layers,
        knot_mode=args.knot_mode,
        local_cdf=not args.joint_cdf,
        use_viewdir=args.use_viewdir,
        udf_grid_res=args.udf_res,
        udf_active_frac=args.udf_active_frac,
        udf_band_radius=args.udf_band_radius,
        udf_max_bands=args.udf_max_bands,
        n_levels=args.n_levels,
        n_features=args.n_features,
        log2_hashmap_size=args.log2_hashmap_size,
        base_resolution=args.base_resolution,
        max_resolution=args.max_resolution,
        coarse_to_fine=not args.no_coarse_to_fine,
        ctf_start_levels=args.ctf_start_levels,
        ctf_end_frac=args.ctf_end_frac,
        lambda_curv=args.lambda_curv,
        curv_samples=args.curv_samples,
        lambda_hash_l2=args.lambda_hash_l2,
        reg_every=args.reg_every,
        lr_mlp=args.lr_mlp,
        lr_hash=args.lr_hash,
        spawn_dist=args.submap_spawn_dist,
        spawn_angle_deg=args.submap_spawn_angle,
        device=str(device),
    )

    mgr = SubmapManager(submap_cfg)

    # Spawn keyframes strictly from TRAINING poses!
    pos_all = split["sensor_positions"]
    rot_all = split["sensor_rotations"]
    for pid in tr["poses"]:
        R_mat = torch.eye(3) if args.submap_axis_aligned else torch.from_numpy(rot_all[pid]).float()
        T = make_se3(
            R=R_mat,
            t=torch.from_numpy(pos_all[pid]).float(),
            device=device,
        )
        mgr.maybe_spawn_keyframe(T)
    n_traj = len(mgr.chunks)

    # Optional perimeter ring chunks (using ONLY training hits)
    ring_count = max(0, int(args.submap_ring))
    if ring_count > 0 and mgr.chunks:
        hit_idx = np.nonzero(tr["hit_masks"] > 0.5)[0]
        if len(hit_idx) > 65536:
            hit_idx = hit_idx[np.linspace(0, len(hit_idx) - 1, 65536, dtype=np.int64)]
        probe_o = torch.from_numpy(tr["rays_o"][hit_idx]).to(device)
        probe_d = torch.from_numpy(tr["rays_d"][hit_idx]).to(device)
        probe_r = torch.from_numpy(tr["hit_ranges"][hit_idx]).to(device)
        probe_hits_w = probe_o + probe_r.unsqueeze(-1) * probe_d

        ring_step = min(float(submap_cfg.spawn_dist), 2.0 * bound)
        min_sep = 0.65 * ring_step
        base_chunks = list(mgr.chunks)
        for ring_lvl in range(1, ring_count + 1):
            offsets = [
                (dx, dy)
                for dx in range(-ring_lvl, ring_lvl + 1)
                for dy in range(-ring_lvl, ring_lvl + 1)
                if max(abs(dx), abs(dy)) == ring_lvl
            ]
            for c_parent in base_chunks:
                T_p = c_parent.T_world_from_kf
                R_p = T_p[:3, :3]
                t_p = T_p[:3, 3]
                for dx, dy in offsets:
                    local_off = torch.tensor([dx * ring_step, dy * ring_step, 0.0], device=device)
                    cand_pos = t_p + R_p @ local_off
                    if any(float(torch.linalg.norm(cand_pos - ec.center_world).item()) < min_sep for ec in mgr.chunks):
                        continue
                    T_cand = make_se3(R=R_p, t=cand_pos, device=device)
                    pts_loc = transform_points(probe_hits_w, invert_se3(T_cand))
                    n_in = int((pts_loc.abs() <= bound).all(dim=-1).sum().item())
                    if n_in >= 32:
                        mgr.maybe_spawn_keyframe(T_cand, force=True)

    # Free pre-created optimizers right away so we only keep ONE active optimizer in VRAM at a time!
    for c in mgr.chunks:
        c.optimizer = None

    print(
        f"[Submap] Spawned {len(mgr.chunks)} chunks ({n_traj} traj + {len(mgr.chunks)-n_traj} ring={ring_count}) | "
        f"bound=±{bound}m, spawn_dist={args.submap_spawn_dist}m, hashmap=2^{args.log2_hashmap_size}",
        flush=True,
    )

    # Train chunks sequentially! For each chunk: filter rays -> upload ONE chunk's batcher to GPU ->
    # build UDF -> train for `args.epochs` -> free batcher & optimizer -> keep trained chunk weights!
    amp_dtype = None
    use_scaler = False
    if args.precision == "bf16" and device.type == "cuda":
        amp_dtype = torch.bfloat16
    elif args.precision == "fp16" and device.type == "cuda":
        amp_dtype = torch.float16
        use_scaler = True

    n_total = len(tr["rays_o"])
    slice_sz = 400_000
    valid_chunks: List[KeyframeChunk] = []
    total_rays_trained = 0
    chunk_losses = []

    if device.type == "cuda":
        torch.cuda.synchronize()
    setup_time = time.perf_counter() - t_setup0
    t_train0 = time.perf_counter()

    for idx_c, c in enumerate(mgr.chunks):
        # Assign rays for THIS chunk only
        lo_parts, ld_parts, lr_parts, lm_parts = [], [], [], []
        for s0 in range(0, n_total, slice_sz):
            s1 = min(s0 + slice_sz, n_total)
            bo = torch.from_numpy(tr["rays_o"][s0:s1]).to(device)
            bd = torch.from_numpy(tr["rays_d"][s0:s1]).to(device)
            br = torch.from_numpy(tr["hit_ranges"][s0:s1]).to(device)
            bm = torch.from_numpy(tr["hit_masks"][s0:s1]).to(device)
            ok, dk, rk, mk = c.world_to_local_rays(bo, bd, br, bm)
            if ok.shape[0] > 0:
                lo_parts.append(ok.cpu().numpy())
                ld_parts.append(dk.cpu().numpy())
                lr_parts.append(rk.cpu().numpy())
                lm_parts.append(mk.cpu().numpy())
        if not lo_parts:
            continue
        co = np.concatenate(lo_parts, axis=0)
        cd = np.concatenate(ld_parts, axis=0)
        cr = np.concatenate(lr_parts, axis=0)
        cm = np.concatenate(lm_parts, axis=0)
        if len(co) < 128:
            continue

        min_batches = 16
        b_sz = min(args.batch_size, max(1024, len(co) // min_batches))
        b_sz = min(b_sz, len(co))

        batcher = GPURayBatcher(
            rays_o=co, rays_d=cd, hit_ranges=cr, hit_masks=cm,
            batch_size=b_sz, shuffle=True, drop_last=(len(co) >= b_sz), device=device,
        )
        if c.model.knot_mode == "udf" and c.model.udf_grid is not None:
            c.model.udf_grid.build_from_rays(batcher.rays_o, batcher.rays_d, batcher.hit_ranges, batcher.hit_masks)

        fused_ok = device.type == "cuda"
        pgs = c.model.parameter_groups(lr_mlp=args.lr_mlp, lr_hash=args.lr_hash)
        c_mlp_params = pgs[-1]["params"]
        opt = torch.optim.Adam(
            pgs,
            betas=(args.adam_beta1, args.adam_beta2),
            eps=1e-15,
            fused=fused_ok,
        )
        steps_per_ep = max(1, len(batcher))
        total_steps = max(1, args.epochs * steps_per_ep)
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt,
            lr_lambda=lambda st: args.lr_min_mult + (1.0 - args.lr_min_mult) * 0.5 * (1.0 + math.cos(math.pi * min(1.0, st / total_steps))),
        )
        scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

        use_ctf = c.model.coarse_to_fine
        ctf_steps = max(1.0, float(c.model.ctf_end_frac) * total_steps)
        ctf_done = False
        if use_ctf:
            c.model.set_coarse_to_fine_progress(0.0)
        else:
            c.model.hash_grid.set_active_levels(c.model.hash_grid.n_levels)

        c.model.train()
        gstep = 0
        last_loss = float("nan")
        t_c0 = time.perf_counter()

        for ep in range(args.epochs):
            ep_loss_gpu = torch.zeros((), device=device, dtype=torch.float32)
            ep_b = 0
            for batch in batcher:
                ctf_prog = min(1.0, gstep / ctf_steps)
                if use_ctf and not ctf_done:
                    c.model.set_coarse_to_fine_progress(ctf_prog)
                    if ctf_prog >= 1.0:
                        ctf_done = True

                opt.zero_grad(set_to_none=True)
                ro_b, rd_b, hr_b, hm_b = batch["ray_o"], batch["ray_d"], batch["hit_range"], batch["hit_mask"]

                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(amp_dtype is not None)):
                    if args.hit_refine_knots > 0:
                        _, _, routs, ph = c.model(
                            ro_b, rd_b,
                            hit_range=hr_b, hit_mask=hm_b,
                            hit_refine_knots=args.hit_refine_knots,
                        )
                    else:
                        _, _, routs, ph = c.model(ro_b, rd_b)

                loss = compute_hash_sck_loss(
                    round_outputs=routs,
                    hit_range=hr_b,
                    p_hit=ph,
                    hit_mask=hm_b,
                    lambda_raydrop=args.lambda_raydrop,
                    lambda_sky_cdf=args.lambda_sky_cdf,
                    s_max=c.model.s_max,
                    unified_crps=args.unified_crps,
                )
                if (gstep % c.model.reg_every) == 0:
                    reg_scale = float(c.model.reg_every)
                    if c.model.lambda_curv > 0.0:
                        curv_eps = c.model.curv_eps_start + ctf_prog * (c.model.curv_eps_end - c.model.curv_eps_start)
                        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(amp_dtype is not None)):
                            lc = compute_3d_curvature_loss(
                                model=c.model, ray_o=ro_b, ray_d=rd_b, hit_range=hr_b, hit_mask=hm_b,
                                num_samples=c.model.curv_samples, eps=curv_eps, s_max=c.model.s_max,
                            )
                        loss = loss + (reg_scale * c.model.lambda_curv) * lc
                    if c.model.lambda_hash_l2 > 0.0:
                        loss = loss + (reg_scale * c.model.lambda_hash_l2) * c.model.fine_hash_l2_loss()

                if use_scaler:
                    scaler.scale(loss).backward()
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(c_mlp_params, 5.0)
                    scaler.step(opt)
                    scaler.update()
                else:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(c_mlp_params, 5.0)
                    opt.step()
                sched.step()

                ep_loss_gpu += loss.detach()
                ep_b += 1
                total_rays_trained += ro_b.shape[0]
                gstep += 1
            last_loss = (ep_loss_gpu / max(1, ep_b)).item()

        c.model.eval()
        for p in c.model.parameters():
            p.grad = None
        del opt, sched, batcher, scaler
        valid_chunks.append(c)
        chunk_losses.append(last_loss)
        if (idx_c + 1) % 5 == 0 or (idx_c + 1) == len(mgr.chunks):
            print(
                f"  Chunk [{idx_c+1:02d}/{len(mgr.chunks):02d}] rays={len(co):,} B={b_sz} "
                f"loss={last_loss:.5f} ({time.perf_counter()-t_c0:.2f}s)",
                flush=True,
            )

    if device.type == "cuda":
        torch.cuda.synchronize()
    train_time = time.perf_counter() - t_train0
    peak_alloc_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2) if device.type == "cuda" else 0.0
    peak_res_mb = torch.cuda.max_memory_reserved(device) / (1024 ** 2) if device.type == "cuda" else 0.0

    plink_res = evaluate_submap_plink(
        chunks=valid_chunks,
        split=split,
        device=device,
        non_return_threshold=args.non_return_threshold,
        use_ray_drop_mask=not args.no_ray_drop_mask,
        batch_size=min(args.batch_size, 8192),
        eval_split="test",
        s_max_global=30.0,
        eval_knots=args.eval_knots,
    )
    print(f"\n=== SUBMAP HELD-OUT NOVEL POSES (29 poses, K_eval={args.eval_knots or args.num_knots}) ===")
    print(format_plink_summary(plink_res), flush=True)

    plink_cdf_only = evaluate_submap_plink(
        chunks=valid_chunks,
        split=split,
        device=device,
        non_return_threshold=0.5,
        use_ray_drop_mask=False,
        batch_size=min(args.batch_size, 8192),
        eval_split="test",
        s_max_global=30.0,
        eval_knots=args.eval_knots,
    )
    print("\n=== SUBMAP HELD-OUT (Pure CDF, no ray_drop gate) ===")
    print(format_plink_summary(plink_cdf_only), flush=True)

    if args.save_ckpt:
        p = Path(args.save_ckpt)
        p.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                c.chunk_id: {
                    "T_world_from_kf": c.T_world_from_kf.detach().cpu(),
                    "bound": c.bound,
                    "core_bound": c.core_bound,
                    "state_dict": c.model.state_dict(),
                }
                for c in valid_chunks
            },
            p,
        )

    return {
        "mode": "submap",
        "num_chunks": len(valid_chunks),
        "args": vars(args),
        "setup_time_s": round(setup_time, 3),
        "train_time_s": round(train_time, 3),
        "mean_rays_per_sec": round(total_rays_trained / max(train_time, 1e-6), 1),
        "peak_vram_alloc_mib": round(peak_alloc_mb, 1),
        "peak_vram_reserved_mib": round(peak_res_mb, 1),
        "mean_chunk_final_loss": float(np.mean(chunk_losses)),
        "plink_test": plink_res,
        "plink_test_cdf_only": plink_cdf_only,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", type=str, default="data_forest_trail")
    p.add_argument("--submap", action="store_true")
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=4096)
    p.add_argument("--precision", type=str, choices=["fp32", "bf16", "fp16"], default="fp32")
    p.add_argument("--compile", action="store_true")

    # Geometry & knots
    p.add_argument("--s-min", type=float, default=0.1)
    p.add_argument("--s-max", type=float, default=30.0)
    p.add_argument("--scene-bound", type=float, default=None)
    p.add_argument("--anisotropic-hash", action="store_true")
    p.add_argument("--num-knots", type=int, default=32)
    p.add_argument("--hit-refine-knots", type=int, default=0)
    p.add_argument("--num-rounds", type=int, default=1)
    p.add_argument("--hidden-dim", type=int, default=64)
    p.add_argument("--cdf-mlp-layers", type=int, default=2)
    p.add_argument("--cdf-mode", type=str, choices=["hazard", "softmax"], default="hazard")
    p.add_argument("--density-act", type=str, choices=["softplus", "exp"], default="softplus")
    p.add_argument("--unified-crps", action="store_true")
    p.add_argument("--knot-mode", type=str, choices=["udf", "shift"], default="udf")
    p.add_argument("--joint-cdf", action="store_true")
    p.add_argument("--use-viewdir", action="store_true")

    # UDF
    p.add_argument("--udf-res", type=int, default=128)
    p.add_argument("--udf-band-radius", type=float, default=None)
    p.add_argument("--udf-active-frac", type=float, default=0.75)
    p.add_argument("--udf-max-bands", type=int, default=6)

    # Hash grid
    p.add_argument("--n-levels", type=int, default=16)
    p.add_argument("--n-features", type=int, default=2)
    p.add_argument("--log2-hashmap-size", type=int, default=18)
    p.add_argument("--base-resolution", type=int, default=16)
    p.add_argument("--max-resolution", type=int, default=2048)

    # Regularization & optimizer
    p.add_argument("--lr-mlp", type=float, default=1e-3)
    p.add_argument("--lr-hash", type=float, default=1e-2)
    p.add_argument("--lr-shift-hash", type=float, default=2e-3)
    p.add_argument("--adam-beta1", type=float, default=0.9)
    p.add_argument("--adam-beta2", type=float, default=0.999)
    p.add_argument("--lr-schedule", type=str, choices=["cosine_epoch", "cosine_step"], default="cosine_epoch")
    p.add_argument("--lr-warmup-steps", type=int, default=0)
    p.add_argument("--lr-min-mult", type=float, default=0.05)
    p.add_argument("--lambda-raydrop", type=float, default=0.1)
    p.add_argument("--lambda-sky-cdf", type=float, default=0.1)
    p.add_argument("--lambda-curv", type=float, default=0.45)
    p.add_argument("--curv-samples", type=int, default=8192)
    p.add_argument("--lambda-hash-l2", type=float, default=5e-3)
    p.add_argument("--reg-every", type=int, default=1)
    p.add_argument("--perp-jitter", type=float, default=0.0)
    p.add_argument("--no-coarse-to-fine", action="store_true")
    p.add_argument("--ctf-start-levels", type=int, default=4)
    p.add_argument("--ctf-end-frac", type=float, default=0.6)
    p.add_argument("--origin-slide", action="store_true")

    # Submap params
    p.add_argument("--submap-bound", type=float, default=10.0)
    p.add_argument("--submap-core", type=float, default=None)
    p.add_argument("--submap-spawn-dist", type=float, default=10.0)
    p.add_argument("--submap-spawn-angle", type=float, default=90.0)
    p.add_argument("--submap-ring", type=int, default=1)
    p.add_argument("--submap-axis-aligned", action="store_true")

    # Eval & output
    p.add_argument("--non-return-threshold", type=float, default=0.5)
    p.add_argument("--no-ray-drop-mask", action="store_true")
    p.add_argument("--eval-knots", type=int, default=None)
    p.add_argument("--eval-every", type=int, default=0)
    p.add_argument("--out-json", type=str, default=None)
    p.add_argument("--save-ckpt", type=str, default=None)

    args = p.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
        torch.backends.cudnn.benchmark = True

    split = split_dataset_by_poses(Path(args.data_dir))
    if args.submap:
        res = run_submap_experiment(args, split, device)
    else:
        res = run_global_experiment(args, split, device)

    if args.out_json:
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        with open(out_p, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2)
        print(f"Saved results -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
