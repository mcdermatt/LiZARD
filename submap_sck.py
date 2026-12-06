"""Keyframe-Anchored Overlapping Submap Manager for HashSCKNetwork.

Implements Option A (self-contained HashSCKNetwork per keyframe chunk) with:
  1. Keyframe-relative local coordinates: every chunk stores its HashGrid3D,
     CoarseUDFGrid, and compact MLP in its own local [-bound, +bound]^3 frame,
     anchored by a mutable SE(3) pose T_world_from_kf.
  2. Overlapping chunk training & inner-core / blended evaluation: chunks overlap
     during training (e.g., 16m span spawned every 4.5m) so boundary surfaces have
     full multi-view context, while queries/meshing can use Voronoi partitioning,
     smooth cosine blending, or inner-core clipping to eliminate seam artifacts.
  3. Zero-retrain loop closures: updating keyframe poses via update_poses()
     instantly moves chunks and their cached local meshes in world space without
     retraining density/UDF or re-running Marching Cubes.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from hash_sck_model import (
    HashSCKNetwork,
    compute_3d_curvature_loss,
    compute_fine_hash_l2_loss,
    compute_hash_sck_loss,
)


# ==============================================================================
# 1. SE(3) & AABB Geometry Helpers
# ==============================================================================

def make_se3(
    R: Optional[torch.Tensor] = None,
    t: Optional[torch.Tensor] = None,
    device: Optional[torch.device] = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Constructs a (4, 4) homogeneous SE(3) matrix from rotation R (3,3) and translation t (3,)."""
    if device is None:
        if t is not None:
            device = t.device
        elif R is not None:
            device = R.device
    T = torch.eye(4, device=device, dtype=dtype)
    if R is not None:
        T[:3, :3] = R.to(device=T.device, dtype=dtype)
    if t is not None:
        T[:3, 3] = t.to(device=T.device, dtype=dtype)
    return T


def invert_se3(T: torch.Tensor) -> torch.Tensor:
    """Computes the exact inverse of a (4, 4) SE(3) rigid transform matrix."""
    R = T[:3, :3]
    t = T[:3, 3]
    R_inv = R.transpose(-1, -2)
    t_inv = -(R_inv @ t)
    T_inv = torch.eye(4, device=T.device, dtype=T.dtype)
    T_inv[:3, :3] = R_inv
    T_inv[:3, 3] = t_inv
    return T_inv


def transform_points(pts: torch.Tensor, T: torch.Tensor) -> torch.Tensor:
    """Applies a (4, 4) rigid transform T to points (..., 3)."""
    R = T[:3, :3]
    t = T[:3, 3]
    return pts @ R.transpose(-1, -2) + t


def transform_directions(dirs: torch.Tensor, T: torch.Tensor, normalize: bool = True) -> torch.Tensor:
    """Rotates direction vectors (..., 3) by T[:3, :3]."""
    R = T[:3, :3]
    out = dirs @ R.transpose(-1, -2)
    if normalize:
        out = F.normalize(out, dim=-1, eps=1e-8)
    return out


def transform_rays(
    ray_o: torch.Tensor,
    ray_d: torch.Tensor,
    T: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Transforms rays (ray_o, ray_d) by rigid transform T."""
    return transform_points(ray_o, T), transform_directions(ray_d, T, normalize=True)


def rotation_angle_deg(R_a: torch.Tensor, R_b: torch.Tensor) -> float:
    """Geodesic rotation angle in degrees between two (3, 3) rotation matrices."""
    trace = torch.trace(R_a.transpose(-1, -2) @ R_b)
    cos_theta = torch.clamp((trace - 1.0) * 0.5, -1.0, 1.0)
    return float(torch.rad2deg(torch.acos(cos_theta)).item())


def ray_aabb_intersect(
    ray_o: torch.Tensor,
    ray_d: torch.Tensor,
    bound: float,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Slab intersection of rays (N, 3) against symmetric cube [-bound, +bound]^3.

    Returns:
        hits: (N,) bool mask where ray intersects the AABB with t_exit > max(t_enter, 0).
        t_enter: (N,) entry distance along ray (clamped >= 0).
        t_exit: (N,) exit distance along ray.
    """
    inv_d = 1.0 / torch.where(ray_d.abs() > 1e-8, ray_d, torch.full_like(ray_d, 1e-8))
    t0 = (-bound - ray_o) * inv_d
    t1 = (bound - ray_o) * inv_d
    t_min = torch.minimum(t0, t1).max(dim=-1).values
    t_max = torch.maximum(t0, t1).min(dim=-1).values
    t_enter = torch.clamp(t_min, min=0.0)
    hits = (t_max > t_enter) & (t_max > 0.0)
    return hits, t_enter, t_max


# ==============================================================================
# 2. Submap Configuration & Keyframe Chunk
# ==============================================================================

@dataclass
class SubmapConfig:
    """Configuration for keyframe-anchored overlapping HashSCKNetwork chunks."""

    # Chunk spatial bounds (default: 16m cube [-8, +8]^3, 12m inner core [-6, +6]^3)
    bound: float = 8.0
    core_bound: Optional[float] = 6.0
    s_min: float = 0.01
    s_max: float = 16.0  # covers full 2*bound span across chunk

    # HashSCKNetwork architecture (Option A: self-contained per chunk)
    num_knots: int = 24
    hidden_dim: int = 64
    num_rounds: int = 1
    cdf_mode: str = "hazard"
    density_act: str = "exp"
    cdf_mlp_layers: int = 1
    knot_mode: str = "udf"
    local_cdf: bool = True
    use_viewdir: bool = False
    use_coords_in_cdf: bool = True

    # Coarse UDF (~17 cm voxels on a 16m chunk at res=96)
    udf_grid_res: int = 96
    udf_active_frac: float = 0.90
    udf_band_radius: Optional[float] = None
    udf_max_bands: int = 8
    udf_min_hits: int = 1

    # HashGrid3D (~1.56 cm finest voxel on a 16m chunk at max_res=1024)
    n_levels: int = 12
    n_features: int = 2
    log2_hashmap_size: int = 17
    base_resolution: int = 16
    max_resolution: int = 2048
    hash_backend: str = "auto"

    # Regularization & Coarse-to-fine
    coarse_to_fine: bool = True
    ctf_start_levels: int = 4
    ctf_end_frac: float = 0.15
    lambda_curv: float = 0.008
    curv_samples: int = 2048
    lambda_hash_l2: float = 2e-3
    reg_every: int = 8

    # Optimizer
    lr_mlp: float = 5e-3
    lr_hash: float = 3e-2
    weight_decay_mlp: float = 1e-6

    # Keyframe spawning & active window
    spawn_dist: float = 4.5
    spawn_angle_deg: float = 35.0
    ctf_warmup_steps: int = 200

    device: str = "cuda"


class KeyframeChunk:
    """A single keyframe-anchored local HashSCKNetwork submap (Option A)."""

    def __init__(
        self,
        chunk_id: int,
        T_world_from_kf: torch.Tensor,
        config: SubmapConfig,
    ):
        self.chunk_id = int(chunk_id)
        self.config = config
        self.device = torch.device(config.device if torch.cuda.is_available() else "cpu")
        self.T_world_from_kf = T_world_from_kf.to(device=self.device, dtype=torch.float32).clone()

        self.bound = float(config.bound)
        self.core_bound = float(config.core_bound) if config.core_bound is not None else self.bound

        self.model = HashSCKNetwork(
            num_knots=config.num_knots,
            s_min=config.s_min,
            s_max=config.s_max,
            hidden_dim=config.hidden_dim,
            num_rounds=config.num_rounds,
            cdf_mode=config.cdf_mode,
            density_act=config.density_act,
            cdf_mlp_layers=config.cdf_mlp_layers,
            local_cdf=config.local_cdf,
            use_viewdir=config.use_viewdir,
            use_coords_in_cdf=config.use_coords_in_cdf,
            n_levels=config.n_levels,
            n_features=config.n_features,
            log2_hashmap_size=config.log2_hashmap_size,
            base_resolution=config.base_resolution,
            max_resolution=config.max_resolution,
            scene_bound=self.bound,
            hash_backend=config.hash_backend,
            knot_mode=config.knot_mode,
            udf_grid_res=config.udf_grid_res,
            udf_band_radius=config.udf_band_radius,
            udf_active_frac=config.udf_active_frac,
            udf_max_bands=config.udf_max_bands,
            udf_min_hits=config.udf_min_hits,
            udf_bbox_min=(-self.bound, -self.bound, -self.bound),
            udf_bbox_max=(self.bound, self.bound, self.bound),
            coarse_to_fine=config.coarse_to_fine,
            ctf_start_levels=config.ctf_start_levels,
            ctf_end_frac=config.ctf_end_frac,
            lambda_curv=config.lambda_curv,
            curv_samples=config.curv_samples,
            lambda_hash_l2=config.lambda_hash_l2,
            reg_every=config.reg_every,
        ).to(self.device)

        self.optimizer: Optional[torch.optim.Adam] = torch.optim.Adam(
            self.model.parameter_groups(
                lr_mlp=config.lr_mlp,
                lr_hash=config.lr_hash,
                weight_decay_mlp=config.weight_decay_mlp,
            )
        )
        self.frozen: bool = False
        self.step_count: int = 0

        # Cached local-frame triangle mesh for O(1) loop-closure pose updates
        self.mesh_dirty: bool = True
        self.verts_local: Optional[np.ndarray] = None
        self.norms_local: Optional[np.ndarray] = None
        self.faces: Optional[np.ndarray] = None

    @property
    def center_world(self) -> torch.Tensor:
        """(3,) world position of this keyframe anchor."""
        return self.T_world_from_kf[:3, 3]

    def set_pose(self, T_world_from_kf: torch.Tensor) -> None:
        """Updates keyframe pose (e.g. after loop closure) with zero retraining."""
        self.T_world_from_kf = T_world_from_kf.to(device=self.device, dtype=torch.float32).clone()

    def freeze(self) -> None:
        """Freezes chunk weights and frees optimizer state to save VRAM."""
        if self.frozen:
            return
        self.frozen = True
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.optimizer = None

    def unfreeze(self) -> None:
        """Re-enables training on this chunk (e.g. if revisiting)."""
        if not self.frozen:
            return
        self.frozen = False
        for p in self.model.parameters():
            p.requires_grad_(True)
        self.optimizer = torch.optim.Adam(
            self.model.parameter_groups(
                lr_mlp=self.config.lr_mlp,
                lr_hash=self.config.lr_hash,
                weight_decay_mlp=self.config.weight_decay_mlp,
            )
        )

    def world_to_local_rays(
        self,
        ray_o_w: torch.Tensor,
        ray_d_w: torch.Tensor,
        hit_ranges: torch.Tensor,
        hit_masks: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Transforms world rays into local frame, filters to chunk AABB, and clips entry.

        Rays whose origin is outside [-bound, +bound]^3 are advanced to their AABB entry
        point t_enter (with hit_ranges adjusted by -t_enter) so s_max covers the full chord.
        """
        T_k_w = invert_se3(self.T_world_from_kf)
        o_k, d_k = transform_rays(ray_o_w, ray_d_w, T_k_w)

        intersects, t_enter, t_exit = ray_aabb_intersect(o_k, d_k, self.bound)

        # Clip ray origins to chunk entry when originating outside
        o_clipped = o_k + t_enter.unsqueeze(-1) * d_k
        r_clipped = hit_ranges - t_enter

        # Keep:
        # 1) hits that land inside this chunk's segment [s_min, min(s_max, chord)]
        # 2) sky/miss rays traversing this chunk (chord >= s_min)
        # 3) pass-through rays that hit a surface BEYOND this chunk (r_clipped > chord):
        #    inside this chunk they observed pure empty space, so convert them to
        #    free-space carving rays (hit_mask = 0.0)!
        chord = t_exit - t_enter
        is_hit = hit_masks > 0.5
        valid_hit = is_hit & (r_clipped >= self.model.s_min) & (r_clipped <= self.model.s_max) & (
            r_clipped <= (chord + 1e-3)
        )
        pass_through = is_hit & (r_clipped > (chord + 1e-3)) & (chord >= self.model.s_min)
        valid_miss = (~is_hit) & (chord >= self.model.s_min)
        keep = intersects & (valid_hit | valid_miss | pass_through)

        out_masks = torch.where(pass_through, torch.zeros_like(hit_masks), hit_masks)
        return o_clipped[keep], d_k[keep], r_clipped[keep], out_masks[keep]

    @torch.no_grad()
    def add_rays_to_udf(
        self,
        ray_o_w: torch.Tensor,
        ray_d_w: torch.Tensor,
        hit_ranges: torch.Tensor,
        hit_masks: torch.Tensor,
        rebuild: bool = True,
    ) -> int:
        """Inserts world-frame LiDAR hits into this chunk's local CoarseUDFGrid."""
        if self.model.udf_grid is None:
            return 0
        o_k, d_k, r_k, m_k = self.world_to_local_rays(ray_o_w, ray_d_w, hit_ranges, hit_masks)
        if o_k.shape[0] == 0:
            return 0
        self.model.udf_grid.update_from_batch(o_k, d_k, r_k, m_k)
        if rebuild:
            self.model.udf_grid.rebuild_udf()
        return int((m_k > 0.5).sum().item())

    def train_step(
        self,
        ray_o_w: torch.Tensor,
        ray_d_w: torch.Tensor,
        hit_ranges: torch.Tensor,
        hit_masks: torch.Tensor,
        batch_size: Optional[int] = None,
    ) -> Optional[Dict[str, float]]:
        """Runs one optimization step on world-frame rays overlapping this chunk."""
        if self.frozen or self.optimizer is None:
            return None

        o_k, d_k, r_k, m_k = self.world_to_local_rays(ray_o_w, ray_d_w, hit_ranges, hit_masks)
        n = o_k.shape[0]
        if n == 0:
            return None

        if batch_size is not None and n > batch_size:
            idx = torch.randint(0, n, (batch_size,), device=o_k.device)
            o_k = o_k[idx]
            d_k = d_k[idx]
            r_k = r_k[idx]
            m_k = m_k[idx]

        self.model.train()
        if self.model.coarse_to_fine:
            ctf_denom = max(1, int(round(self.config.ctf_warmup_steps * self.config.ctf_end_frac)))
            progress = min(1.0, float(self.step_count) / float(ctf_denom))
            self.model.set_coarse_to_fine_progress(progress)

        self.optimizer.zero_grad(set_to_none=True)
        _, _, outputs, p_hit = self.model(o_k, d_k)
        loss_cdf = compute_hash_sck_loss(
            round_outputs=outputs,
            hit_range=r_k,
            p_hit=p_hit,
            hit_mask=m_k,
            s_max=self.model.s_max,
        )
        metrics: Dict[str, float] = {"cdf": float(loss_cdf.detach().item())}

        total_loss = loss_cdf
        if (self.step_count % self.model.reg_every) == 0:
            if self.model.lambda_curv > 0.0:
                curv_eps = self.model.curv_eps_end
                if self.model.coarse_to_fine:
                    ctf_denom = max(1, int(round(self.config.ctf_warmup_steps * self.config.ctf_end_frac)))
                    p = min(1.0, float(self.step_count) / float(ctf_denom))
                    curv_eps = self.model.curv_eps_start + p * (self.model.curv_eps_end - self.model.curv_eps_start)
                loss_curv = compute_3d_curvature_loss(
                    model=self.model,
                    ray_o=o_k,
                    ray_d=d_k,
                    hit_range=r_k,
                    hit_mask=m_k,
                    num_samples=self.model.curv_samples,
                    eps=curv_eps,
                    s_max=self.model.s_max,
                )
                total_loss = total_loss + self.model.lambda_curv * loss_curv
                metrics["curv"] = float(loss_curv.detach().item())

            if self.model.lambda_hash_l2 > 0.0:
                loss_l2 = compute_fine_hash_l2_loss(self.model)
                total_loss = total_loss + self.model.lambda_hash_l2 * loss_l2

        total_loss.backward()
        self.optimizer.step()
        self.step_count += 1
        self.mesh_dirty = True

        metrics["total"] = float(total_loss.detach().item())
        metrics["num_rays"] = float(o_k.shape[0])
        return metrics

    @torch.no_grad()
    def eval_local_3d_field_world(
        self,
        pts_w: torch.Tensor,
        chunk_size: int = 65536,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Evaluates scalar solidity in (0, 1) at world points pts_w (N, 3).

        Returns:
            vals: (N,) scalar field (0 outside chunk AABB).
            in_bounds: (N,) bool mask of points inside [-bound, +bound]^3.
        """
        T_k_w = invert_se3(self.T_world_from_kf)
        pts_k = transform_points(pts_w, T_k_w)
        in_bounds = (pts_k.abs() <= self.bound).all(dim=-1)

        vals = torch.zeros((pts_w.shape[0],), device=pts_w.device, dtype=torch.float32)
        if not in_bounds.any():
            return vals, in_bounds

        was_training = self.model.training
        self.model.eval()
        pts_valid = pts_k[in_bounds]
        out_parts = []
        for start in range(0, pts_valid.shape[0], chunk_size):
            end = min(start + chunk_size, pts_valid.shape[0])
            out_parts.append(self.model.eval_local_3d_field(pts_valid[start:end]))
        vals[in_bounds] = torch.cat(out_parts, dim=0)
        if was_training:
            self.model.train()
        return vals, in_bounds

    @torch.no_grad()
    def window_weights_world(self, pts_w: torch.Tensor) -> torch.Tensor:
        """Smooth NDT/Block-NeRF cosine window weight in [0, 1] inside [-bound, +bound]^3."""
        T_k_w = invert_se3(self.T_world_from_kf)
        pts_k = transform_points(pts_w, T_k_w)
        in_bounds = (pts_k.abs() < self.bound).all(dim=-1)
        norm = torch.clamp(pts_k.abs() / self.bound, 0.0, 1.0)
        w_axis = torch.cos(0.5 * math.pi * norm) ** 2
        w = w_axis[:, 0] * w_axis[:, 1] * w_axis[:, 2]
        return torch.where(in_bounds, w, torch.zeros_like(w))


# ==============================================================================
# 3. Submap Manager (Spawning, Overlapping Training, Loop Closure, Meshing)
# ==============================================================================

class SubmapManager:
    """Manages keyframe-anchored overlapping HashSCKNetwork chunks."""

    def __init__(self, config: Optional[SubmapConfig] = None):
        self.config = config if config is not None else SubmapConfig()
        self.device = torch.device(self.config.device if torch.cuda.is_available() else "cpu")
        self.chunks: List[KeyframeChunk] = []
        self._next_chunk_id: int = 0

    def get_chunk(self, chunk_id: int) -> KeyframeChunk:
        """Looks up a chunk by its integer ID."""
        for c in self.chunks:
            if c.chunk_id == chunk_id:
                return c
        raise KeyError(f"Unknown chunk_id={chunk_id}")

    def maybe_spawn_keyframe(
        self,
        T_world_from_kf: torch.Tensor,
        force: bool = False,
    ) -> Tuple[KeyframeChunk, bool]:
        """Spawns a new keyframe chunk if pose moved/rotated past threshold from nearest keyframe.

        Returns:
            (chunk, spawned): nearest/newly-spawned KeyframeChunk and whether it was created now.
        """
        T = T_world_from_kf.to(device=self.device, dtype=torch.float32)
        if not self.chunks or force:
            chunk = KeyframeChunk(self._next_chunk_id, T, self.config)
            self._next_chunk_id += 1
            self.chunks.append(chunk)
            return chunk, True

        pos = T[:3, 3]
        R = T[:3, :3]
        best_chunk = None
        best_dist = float("inf")
        for c in self.chunks:
            d = float(torch.linalg.norm(pos - c.center_world).item())
            if d < best_dist:
                best_dist = d
                best_chunk = c

        assert best_chunk is not None
        ang = rotation_angle_deg(R, best_chunk.T_world_from_kf[:3, :3])
        if best_dist >= self.config.spawn_dist or ang >= self.config.spawn_angle_deg:
            chunk = KeyframeChunk(self._next_chunk_id, T, self.config)
            self._next_chunk_id += 1
            self.chunks.append(chunk)
            return chunk, True

        return best_chunk, False

    def find_overlapping_chunks(
        self,
        ray_o_w: torch.Tensor,
        ray_d_w: torch.Tensor,
        hit_ranges: torch.Tensor,
        hit_masks: torch.Tensor,
        include_frozen: bool = False,
    ) -> List[KeyframeChunk]:
        """Returns all chunks whose [-bound, +bound]^3 box intersects or contains hits from the scan."""
        active: List[KeyframeChunk] = []
        is_hit = hit_masks > 0.5
        hit_pts = ray_o_w[is_hit] + hit_ranges[is_hit].unsqueeze(-1) * ray_d_w[is_hit]
        # Subsample points for fast overlap test
        if hit_pts.shape[0] > 2048:
            idx = torch.linspace(0, hit_pts.shape[0] - 1, 2048, device=hit_pts.device).long()
            probe_pts = hit_pts[idx]
        else:
            probe_pts = hit_pts

        for c in self.chunks:
            if c.frozen and not include_frozen:
                continue
            T_k_w = invert_se3(c.T_world_from_kf)
            origin_k = transform_points(ray_o_w[:1], T_k_w)
            if (origin_k.abs() <= c.bound).all():
                active.append(c)
                continue
            if probe_pts.numel() > 0:
                pts_k = transform_points(probe_pts, T_k_w)
                if (pts_k.abs() <= c.bound).all(dim=-1).any():
                    active.append(c)
        return active

    def ingest_scan(
        self,
        T_world_from_sensor: torch.Tensor,
        ray_o_w: torch.Tensor,
        ray_d_w: torch.Tensor,
        hit_ranges: torch.Tensor,
        hit_masks: torch.Tensor,
        rebuild_udf: bool = True,
    ) -> Tuple[KeyframeChunk, List[KeyframeChunk]]:
        """Spawns a keyframe if needed and updates CoarseUDFGrid on all overlapping active chunks."""
        primary, _ = self.maybe_spawn_keyframe(T_world_from_sensor)
        overlapping = self.find_overlapping_chunks(ray_o_w, ray_d_w, hit_ranges, hit_masks, include_frozen=False)
        if primary not in overlapping and not primary.frozen:
            overlapping.append(primary)
        for c in overlapping:
            c.add_rays_to_udf(ray_o_w, ray_d_w, hit_ranges, hit_masks, rebuild=rebuild_udf)
        return primary, overlapping

    def train_step_on_scan(
        self,
        ray_o_w: torch.Tensor,
        ray_d_w: torch.Tensor,
        hit_ranges: torch.Tensor,
        hit_masks: torch.Tensor,
        chunks: Optional[Sequence[KeyframeChunk]] = None,
        batch_size: int = 8192,
    ) -> Dict[int, Dict[str, float]]:
        """Runs one training step on each active overlapping chunk."""
        targets = list(chunks) if chunks is not None else self.find_overlapping_chunks(
            ray_o_w, ray_d_w, hit_ranges, hit_masks, include_frozen=False
        )
        results: Dict[int, Dict[str, float]] = {}
        for c in targets:
            m = c.train_step(ray_o_w, ray_d_w, hit_ranges, hit_masks, batch_size=batch_size)
            if m is not None:
                results[c.chunk_id] = m
        return results

    def update_poses(self, pose_updates: Dict[int, torch.Tensor]) -> None:
        """Applies loop-closure SE(3) pose corrections with zero retraining or re-meshing."""
        for cid, T_new in pose_updates.items():
            self.get_chunk(cid).set_pose(T_new)

    @torch.no_grad()
    def eval_field_world(
        self,
        pts_w: torch.Tensor,
        mode: str = "blend",
        chunk_size: int = 65536,
    ) -> torch.Tensor:
        """Evaluates unified world-space scalar field across all chunks.

        Args:
            pts_w: (N, 3) world-space query points.
            mode: 'blend' (smooth cosine-weighted blending in overlap zones, like NDT)
                  or 'voronoi' (hard nearest-keyframe assignment).
        """
        if not self.chunks:
            return torch.zeros((pts_w.shape[0],), device=pts_w.device, dtype=torch.float32)

        pts_w = pts_w.to(device=self.device, dtype=torch.float32)
        n = pts_w.shape[0]

        if mode == "voronoi":
            centers = torch.stack([c.center_world for c in self.chunks], dim=0)  # (M, 3)
            dists = torch.cdist(pts_w, centers)  # (N, M)
            nearest = torch.argmin(dists, dim=-1)  # (N,)
            out = torch.zeros((n,), device=self.device, dtype=torch.float32)
            for idx, c in enumerate(self.chunks):
                mask = nearest == idx
                if mask.any():
                    vals, _ = c.eval_local_3d_field_world(pts_w[mask], chunk_size=chunk_size)
                    out[mask] = vals
            return out

        if mode == "blend":
            num = torch.zeros((n,), device=self.device, dtype=torch.float32)
            den = torch.zeros((n,), device=self.device, dtype=torch.float32)
            for c in self.chunks:
                w = c.window_weights_world(pts_w)
                active = w > 1e-5
                if not active.any():
                    continue
                vals, _ = c.eval_local_3d_field_world(pts_w[active], chunk_size=chunk_size)
                num[active] += w[active] * vals
                den[active] += w[active]
            return torch.where(den > 1e-6, num / torch.clamp(den, min=1e-6), torch.zeros_like(num))

        raise ValueError(f"Unsupported eval mode={mode!r}; expected 'blend' or 'voronoi'.")

    def extract_chunk_mesh(
        self,
        chunk: KeyframeChunk,
        grid_res: int = 160,
        iso_level: float = 0.45,
        clump_isolate: float = 0.45,
        block_size: int = 16,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Extracts and caches a local-frame triangle mesh for a single chunk's inner core."""
        from train_live import eval_hash_3d_blocks_knotflow_gpu, run_marching_cubes_blocks_vtk

        cb = chunk.core_bound
        bbox_min = (-cb, -cb, -cb)
        bbox_max = (cb, cb, cb)

        # Dummy probe rays (unused in knot_mode='udf', required by signature for shift mode)
        probe_o = torch.zeros((1, 3), device=self.device, dtype=torch.float32)
        probe_d = torch.tensor([[1.0, 0.0, 0.0]], device=self.device, dtype=torch.float32)

        res = eval_hash_3d_blocks_knotflow_gpu(
            model=chunk.model,
            bbox_min=bbox_min,
            bbox_max=bbox_max,
            probe_rays_o=probe_o,
            probe_rays_d=probe_d,
            grid_res=grid_res,
            block_size=block_size,
            device=self.device,
        )
        if res is None or not res["blocks"]:
            chunk.verts_local = np.empty((0, 3), dtype=np.float32)
            chunk.norms_local = np.empty((0, 3), dtype=np.float32)
            chunk.faces = np.empty((0, 3), dtype=np.uint32)
            chunk.mesh_dirty = False
            return chunk.verts_local, chunk.norms_local, chunk.faces

        verts, norms, faces_flat, _ = run_marching_cubes_blocks_vtk(
            blocks=res["blocks"],
            dims=res["dims"],
            origin=res["origin"],
            spacing=res["spacing"],
            block_size=res["block_size"],
            iso_level=iso_level,
            clump_isolate=clump_isolate,
        )
        faces = faces_flat.reshape(-1, 3) if faces_flat.size > 0 else np.empty((0, 3), dtype=np.uint32)
        chunk.verts_local = verts
        chunk.norms_local = norms
        chunk.faces = faces
        chunk.mesh_dirty = False
        return verts, norms, faces

    def get_world_meshes(
        self,
        refresh_dirty: bool = True,
        grid_res: int = 160,
        iso_level: float = 0.45,
    ) -> List[Tuple[int, np.ndarray, np.ndarray, np.ndarray]]:
        """Returns [(chunk_id, verts_world, norms_world, faces)] for all chunks.

        Only chunks with mesh_dirty=True are re-marched; loop closures only transform
        cached local vertices/normals by T_world_from_kf.
        """
        out: List[Tuple[int, np.ndarray, np.ndarray, np.ndarray]] = []
        for c in self.chunks:
            if c.mesh_dirty and refresh_dirty:
                self.extract_chunk_mesh(c, grid_res=grid_res, iso_level=iso_level)
            if c.verts_local is None or c.verts_local.shape[0] == 0 or c.faces is None:
                continue
            T_np = c.T_world_from_kf.detach().cpu().numpy()
            R = T_np[:3, :3]
            t = T_np[:3, 3]
            verts_w = c.verts_local @ R.T + t
            norms_w = c.norms_local @ R.T if c.norms_local is not None else np.empty((0, 3), dtype=np.float32)
            out.append((c.chunk_id, verts_w.astype(np.float32, copy=False), norms_w.astype(np.float32, copy=False), c.faces))
        return out
