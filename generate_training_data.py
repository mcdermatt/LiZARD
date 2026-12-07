#!/usr/bin/env python3
"""
generate_training_data.py
=========================
Generates synthetic multi-view LiDAR training scans for LiZARD and writes them
into a data directory (default: ./data/).

Produces:
  - <out_dir>/scans/scan_000.npz ... scan_<N-1>.npz : Individual pose scans
  - <out_dir>/training_scans.npz                    : Consolidated training tensors
  - <out_dir>/scene_config.json                     : Scene geometry & sensor intrinsics
"""

import argparse
import concurrent.futures
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
from scipy.spatial.transform import Rotation as R

from synthetic_data_generation_utils import (
    Box,
    Cylinder,
    LidarProjectionModel,
    Scene,
    Sphere,
    compute_look_at_rotation,
    generate_point_cloud,
)


def add_cabin(
    scene: Scene,
    x_front: float = 4.6,
    y_center: float = 0.0,
    wall_density: float = 100.0,
    glass_density: float = 8.5,
) -> None:
    """Adds a rustic wooden cabin facing -X with an open door, partially transparent windows,
    a pitched gable roof, chimney, and simple interior furniture.

    With glass_density=8.5 across a 0.06m pane, normal-incidence LiDAR rays return
    off the window ~40% of the time (1 - exp(-8.5 * 0.06)) and transmit ~60% of the
    time into the cabin interior, providing genuine multimodal CDF supervision.
    """
    t = 0.20
    depth = 4.0
    x_back = x_front + depth
    x_mid = x_front + 0.5 * depth
    wall_h = 2.80

    # --- Front wall (x = x_front, facing clearing) with centered open doorway + 2 windows ---
    # Doorway cutout: y in [-0.55, +0.55], z in [0.0, 2.15]
    # Front windows:  y in [+/-0.95, +/-1.85], z in [1.05, 1.95]
    scene.add_box(
        center=[x_front, y_center, 2.475],
        size=[t, 4.60, 0.65],
        density=wall_density,
        name="cabin_front_header",
    )
    for side_tag, sgn in (("L", 1.0), ("R", -1.0)):
        scene.add_box(
            center=[x_front, y_center + sgn * 0.75, 1.075],
            size=[t, 0.40, 2.15],
            density=wall_density,
            name=f"cabin_front_pillar_{side_tag}_inner",
        )
        scene.add_box(
            center=[x_front, y_center + sgn * 2.075, 1.075],
            size=[t, 0.45, 2.15],
            density=wall_density,
            name=f"cabin_front_pillar_{side_tag}_outer",
        )
        scene.add_box(
            center=[x_front, y_center + sgn * 1.40, 0.525],
            size=[t, 0.90, 1.05],
            density=wall_density,
            name=f"cabin_front_sill_{side_tag}",
        )
        scene.add_box(
            center=[x_front, y_center + sgn * 1.40, 2.05],
            size=[t, 0.90, 0.20],
            density=wall_density,
            name=f"cabin_front_lintel_{side_tag}",
        )
        scene.add_box(
            center=[x_front, y_center + sgn * 1.40, 1.50],
            size=[0.06, 0.90, 0.90],
            density=glass_density,
            name=f"cabin_window_front_{side_tag}",
        )

    # Open door hinged at (x_front - 0.05, y_center + 0.55), swung 95 deg outward
    door_w, door_h, door_t = 1.05, 2.10, 0.07
    door_yaw_deg = -95.0
    door_rad = np.deg2rad(door_yaw_deg)
    # Local +Y maps to (-sin(rad), cos(rad)); pin +0.5*door_w end to hinge
    hinge_x, hinge_y = x_front - 0.05, y_center + 0.55
    door_cx = hinge_x - 0.5 * door_w * (-np.sin(door_rad))
    door_cy = hinge_y - 0.5 * door_w * np.cos(door_rad)
    scene.add_box(
        center=[door_cx, door_cy, 0.5 * door_h],
        size=[door_t, door_w, door_h],
        rotation=[0.0, 0.0, door_yaw_deg],
        density=wall_density,
        name="cabin_door_open",
    )

    # --- Back wall (solid) ---
    scene.add_box(
        center=[x_back, y_center, 0.5 * wall_h],
        size=[t, 4.60, wall_h],
        density=wall_density,
        name="cabin_wall_back",
    )

    # --- North (+Y) & South (-Y) side walls, each with a partially transparent window ---
    for side_tag, sgn in (("north", 1.0), ("south", -1.0)):
        y_wall = y_center + sgn * 2.20
        scene.add_box(
            center=[x_front + 0.75, y_wall, 0.5 * wall_h],
            size=[1.30, t, wall_h],
            density=wall_density,
            name=f"cabin_{side_tag}_front_pillar",
        )
        scene.add_box(
            center=[x_back - 0.75, y_wall, 0.5 * wall_h],
            size=[1.30, t, wall_h],
            density=wall_density,
            name=f"cabin_{side_tag}_back_pillar",
        )
        scene.add_box(
            center=[x_mid, y_wall, 0.525],
            size=[1.20, t, 1.05],
            density=wall_density,
            name=f"cabin_{side_tag}_sill",
        )
        scene.add_box(
            center=[x_mid, y_wall, 2.375],
            size=[1.20, t, 0.85],
            density=wall_density,
            name=f"cabin_{side_tag}_header",
        )
        scene.add_box(
            center=[x_mid, y_wall, 1.50],
            size=[1.20, 0.06, 0.90],
            density=glass_density,
            name=f"cabin_window_{side_tag}",
        )

    # --- Gable attic infill panels tucked under the pitched roof ---
    for end_tag, x_end in (("front", x_front), ("back", x_back)):
        scene.add_box(
            center=[x_end, y_center, 3.01],
            size=[t, 2.40, 0.42],
            density=wall_density,
            name=f"cabin_gable_{end_tag}_lower",
        )
        scene.add_box(
            center=[x_end, y_center, 3.385],
            size=[t, 1.10, 0.33],
            density=wall_density,
            name=f"cabin_gable_{end_tag}_upper",
        )

    # --- Pitched gable roof + chimney ---
    scene.add_box(
        center=[x_mid, y_center + 1.375, 3.225],
        size=[5.10, 3.05, 0.14],
        rotation=[-24.5, 0.0, 0.0],
        density=wall_density,
        name="cabin_roof_north",
    )
    scene.add_box(
        center=[x_mid, y_center - 1.375, 3.225],
        size=[5.10, 3.05, 0.14],
        rotation=[24.5, 0.0, 0.0],
        density=wall_density,
        name="cabin_roof_south",
    )
    scene.add_box(
        center=[x_mid + 1.0, y_center + 1.15, 3.90],
        size=[0.55, 0.55, 1.40],
        density=wall_density,
        name="cabin_chimney",
    )

    # --- Interior props (visible through open door and semi-transparent windows) ---
    scene.add_box(
        center=[x_mid + 0.4, y_center, 0.78],
        size=[1.10, 1.50, 0.08],
        density=wall_density,
        name="cabin_table_top",
    )
    scene.add_cylinder(
        center=[x_mid + 0.4, y_center, 0.37],
        radius=0.14,
        height=0.74,
        density=wall_density,
        name="cabin_table_pedestal",
    )
    scene.add_box(
        center=[x_back - 0.8, y_center - 1.40, 0.45],
        size=[0.80, 0.80, 0.90],
        density=wall_density,
        name="cabin_crate",
    )


def add_tree(
    scene: Scene,
    base_xy: Tuple[float, float],
    trunk_height: float = 4.2,
    trunk_radius: float = 0.28,
    crown_radius: float = 1.45,
    num_branches: int = 3,
    foliage_density: float = 0.24,
    az_offset_deg: float = 0.0,
    lean_xy: Tuple[float, float] = (0.0, 0.0),
    name_prefix: str = "tree",
) -> None:
    """Adds a multi-part tree with cylindrical trunk, angled branches, and porous foliage spheres."""
    bx, by = float(base_xy[0]), float(base_xy[1])
    base = np.array([bx, by, 0.0], dtype=np.float64)

    trunk_axis = np.array([lean_xy[0], lean_xy[1], 1.0], dtype=np.float64)
    trunk_axis /= np.linalg.norm(trunk_axis)
    trunk_center = base + 0.5 * trunk_height * trunk_axis
    trunk_top = base + trunk_height * trunk_axis

    # Solid woody trunk
    scene.add_cylinder(
        center=trunk_center.tolist(),
        radius=trunk_radius,
        height=trunk_height,
        axis=trunk_axis.tolist(),
        density=80.0,
        name=f"{name_prefix}_trunk",
    )

    # Angled cylindrical branches + side foliage clusters
    if num_branches > 0:
        attach_fracs = np.linspace(0.42, 0.76, num_branches)
        for b_idx in range(num_branches):
            az_deg = az_offset_deg + (360.0 * b_idx / num_branches) + (18.0 if b_idx % 2 else -12.0)
            elev_deg = 24.0 + 14.0 * ((b_idx % 3) / 2.0)
            az = np.deg2rad(az_deg)
            el = np.deg2rad(elev_deg)
            b_dir = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])

            p_attach = base + (attach_fracs[b_idx] * trunk_height) * trunk_axis
            b_len = crown_radius * (0.95 - 0.12 * (b_idx / max(1, num_branches - 1)))
            b_rad = max(0.06, trunk_radius * 0.36)
            b_center = p_attach + 0.5 * b_len * b_dir
            b_tip = p_attach + b_len * b_dir

            scene.add_cylinder(
                center=b_center.tolist(),
                radius=b_rad,
                height=b_len,
                axis=b_dir.tolist(),
                density=60.0,
                name=f"{name_prefix}_branch_{b_idx + 1}",
            )
            # Porous foliage puff at the branch tip
            side_r = crown_radius * (0.56 + 0.06 * (b_idx % 2))
            foliage_center = b_tip + np.array([0.0, 0.0, 0.15])
            scene.add_sphere(
                center=foliage_center.tolist(),
                radius=side_r,
                density=foliage_density,
                name=f"{name_prefix}_foliage_side_{b_idx + 1}",
            )

    # Overlapping porous crown spheres at the top of the trunk
    crown_main_c = trunk_top + np.array([0.0, 0.0, 0.30 * crown_radius])
    scene.add_sphere(
        center=crown_main_c.tolist(),
        radius=crown_radius,
        density=foliage_density,
        name=f"{name_prefix}_crown_main",
    )
    lobe_az = np.deg2rad(az_offset_deg + 45.0)
    crown_lobe_c = trunk_top + np.array([
        0.42 * crown_radius * np.cos(lobe_az),
        0.42 * crown_radius * np.sin(lobe_az),
        0.52 * crown_radius,
    ])
    scene.add_sphere(
        center=crown_lobe_c.tolist(),
        radius=0.76 * crown_radius,
        density=foliage_density * 0.85,
        name=f"{name_prefix}_crown_upper",
    )


def add_complex_tree(
    scene: Scene,
    base_xy: Tuple[float, float],
    trunk_height: float = 6.5,
    trunk_radius: float = 0.36,
    crown_radius: float = 2.2,
    num_primary: int = 5,
    sub_branches_per_bough: int = 2,
    foliage_density: float = 0.25,
    overhang_target_xy: Optional[Tuple[float, float]] = None,
    num_overhang_boughs: int = 0,
    rng: Optional[np.random.Generator] = None,
    name_prefix: str = "ctree",
) -> None:
    """Adds a large, complex multi-level branching tree with:
      - Tapered two-segment trunk (lower buttress + slightly kinked upper leader)
      - Multiple primary boughs radiating at varied heights/angles
      - Intricate secondary sub-branches forking off each primary bough
      - Optional long sweeping overarching boughs aimed across a nearby path
      - Multi-scale porous foliage clouds draped along boughs, sub-tips, and crown
    """
    if rng is None:
        rng = np.random.default_rng(0)

    bx, by = float(base_xy[0]), float(base_xy[1])
    base = np.array([bx, by, 0.0], dtype=np.float64)

    # Slight trunk lean (bias gently toward overhang target if provided)
    lean_x = float(rng.uniform(-0.045, 0.045))
    lean_y = float(rng.uniform(-0.045, 0.045))
    if overhang_target_xy is not None and num_overhang_boughs > 0:
        to_path = np.array([overhang_target_xy[0] - bx, overhang_target_xy[1] - by], dtype=np.float64)
        tp_norm = float(np.linalg.norm(to_path))
        if tp_norm > 1e-3:
            to_path /= tp_norm
            lean_x += 0.055 * float(to_path[0])
            lean_y += 0.055 * float(to_path[1])

    lower_axis = np.array([lean_x, lean_y, 1.0], dtype=np.float64)
    lower_axis /= np.linalg.norm(lower_axis)
    h_split = trunk_height * float(rng.uniform(0.54, 0.66))
    h_upper = trunk_height - h_split
    split_pt = base + h_split * lower_axis

    # Lower main trunk
    scene.add_cylinder(
        center=(base + 0.5 * h_split * lower_axis).tolist(),
        radius=trunk_radius,
        height=h_split,
        axis=lower_axis.tolist(),
        density=85.0,
        name=f"{name_prefix}_trunk_lower",
    )

    # Upper tapered leader with subtle organic bend
    kink = np.array([rng.uniform(-0.11, 0.11), rng.uniform(-0.11, 0.11), 0.0], dtype=np.float64)
    upper_axis = lower_axis + kink
    upper_axis /= np.linalg.norm(upper_axis)
    trunk_top = split_pt + h_upper * upper_axis
    scene.add_cylinder(
        center=(split_pt + 0.5 * h_upper * upper_axis).tolist(),
        radius=max(0.08, trunk_radius * 0.72),
        height=h_upper,
        axis=upper_axis.tolist(),
        density=80.0,
        name=f"{name_prefix}_trunk_upper",
    )

    # Secondary upper fork leader on large trees for natural forked crown geometry
    if trunk_height >= 5.2:
        fork_az = float(rng.uniform(0.0, 2.0 * np.pi))
        fork_dir = np.array([
            0.34 * np.cos(fork_az),
            0.34 * np.sin(fork_az),
            0.94,
        ], dtype=np.float64)
        fork_dir /= np.linalg.norm(fork_dir)
        fork_len = h_upper * float(rng.uniform(0.68, 0.90))
        fork_tip = split_pt + fork_len * fork_dir
        scene.add_cylinder(
            center=(split_pt + 0.5 * fork_len * fork_dir).tolist(),
            radius=max(0.07, trunk_radius * 0.48),
            height=fork_len,
            axis=fork_dir.tolist(),
            density=75.0,
            name=f"{name_prefix}_trunk_fork",
        )
        scene.add_sphere(
            center=(fork_tip + np.array([0.0, 0.0, 0.22 * crown_radius])).tolist(),
            radius=0.68 * crown_radius,
            density=foliage_density * 0.92,
            name=f"{name_prefix}_crown_fork",
        )

    def trunk_point_at(frac: float) -> np.ndarray:
        z_frac = frac * trunk_height
        if z_frac <= h_split:
            return base + z_frac * lower_axis
        return split_pt + (z_frac - h_split) * upper_axis

    def add_bough_with_subbranches(
        p_attach: np.ndarray,
        b_dir: np.ndarray,
        b_len: float,
        b_rad: float,
        n_sub: int,
        b_tag: str,
        add_mid_foliage: bool = False,
    ) -> None:
        b_dir = b_dir / np.linalg.norm(b_dir)
        b_tip = p_attach + b_len * b_dir
        scene.add_cylinder(
            center=(p_attach + 0.5 * b_len * b_dir).tolist(),
            radius=b_rad,
            height=b_len,
            axis=b_dir.tolist(),
            density=65.0,
            name=f"{name_prefix}_{b_tag}",
        )

        # Horizontal azimuth of this bough for lateral sub-branch forking
        b_az = float(np.arctan2(b_dir[1], b_dir[0]))
        b_el = float(np.arcsin(np.clip(b_dir[2], -0.95, 0.95)))

        for s_i in range(n_sub):
            s_frac = float(rng.uniform(0.38, 0.80))
            s_attach = p_attach + s_frac * b_len * b_dir
            side_sgn = 1.0 if (s_i % 2 == 0) else -1.0
            s_az = b_az + side_sgn * float(np.deg2rad(rng.uniform(26.0, 56.0)))
            s_el = float(np.clip(b_el + np.deg2rad(rng.uniform(-16.0, 24.0)), np.deg2rad(-12.0), np.deg2rad(55.0)))
            s_dir = np.array([
                np.cos(s_el) * np.cos(s_az),
                np.cos(s_el) * np.sin(s_az),
                np.sin(s_el),
            ], dtype=np.float64)
            s_len = b_len * float(rng.uniform(0.38, 0.62))
            s_tip = s_attach + s_len * s_dir
            # Keep overhead branches safely above the LiDAR sensor height
            if s_tip[2] < 2.55:
                s_el = max(s_el, np.deg2rad(8.0))
                s_dir = np.array([
                    np.cos(s_el) * np.cos(s_az),
                    np.cos(s_el) * np.sin(s_az),
                    np.sin(s_el),
                ], dtype=np.float64)
                s_tip = s_attach + s_len * s_dir
            s_rad = max(0.038, b_rad * float(rng.uniform(0.45, 0.62)))
            scene.add_cylinder(
                center=(s_attach + 0.5 * s_len * s_dir).tolist(),
                radius=s_rad,
                height=s_len,
                axis=s_dir.tolist(),
                density=58.0,
                name=f"{name_prefix}_{b_tag}_sub{s_i + 1}",
            )
            # Porous foliage puff at the sub-branch tip
            sub_fol_r = crown_radius * float(rng.uniform(0.34, 0.48))
            fol_c = s_tip + np.array([0.0, 0.0, 0.14])
            if fol_c[2] - sub_fol_r < 2.15:
                fol_c[2] = 2.15 + sub_fol_r
            scene.add_sphere(
                center=fol_c.tolist(),
                radius=sub_fol_r,
                density=foliage_density * float(rng.uniform(0.85, 1.15)),
                name=f"{name_prefix}_{b_tag}_subfol{s_i + 1}",
            )

        # Foliage puff at primary bough tip (and optionally mid-bough for long overhanging limbs)
        tip_r = crown_radius * float(rng.uniform(0.46, 0.62))
        tip_c = b_tip + np.array([0.0, 0.0, 0.18])
        if tip_c[2] - tip_r < 2.15:
            tip_c[2] = 2.15 + tip_r
        scene.add_sphere(
            center=tip_c.tolist(),
            radius=tip_r,
            density=foliage_density,
            name=f"{name_prefix}_{b_tag}_fol",
        )
        if add_mid_foliage:
            mid_r = crown_radius * float(rng.uniform(0.40, 0.54))
            mid_c = p_attach + 0.58 * b_len * b_dir + np.array([0.0, 0.0, 0.25])
            if mid_c[2] - mid_r < 2.25:
                mid_c[2] = 2.25 + mid_r
            scene.add_sphere(
                center=mid_c.tolist(),
                radius=mid_r,
                density=foliage_density * 0.90,
                name=f"{name_prefix}_{b_tag}_midfol",
            )

    # 1. Explicit sweeping overhanging boughs aimed across the trail
    path_az = 0.0
    if overhang_target_xy is not None and num_overhang_boughs > 0:
        path_az = float(np.arctan2(overhang_target_xy[1] - by, overhang_target_xy[0] - bx))
        dist_to_path = float(np.hypot(overhang_target_xy[0] - bx, overhang_target_xy[1] - by))
        for oh_i in range(num_overhang_boughs):
            # Attach high enough (z >= 2.8m) to arch cleanly over the trail
            min_frac = min(0.75, max(0.44, 3.05 / max(trunk_height, 1.0)))
            attach_f = float(np.clip(min_frac + 0.14 * oh_i + rng.uniform(-0.04, 0.04), min_frac, 0.86))
            p_att = trunk_point_at(attach_f)
            az_spread = float(np.deg2rad(rng.uniform(-24.0, 24.0)))
            oh_az = path_az + az_spread
            # Gently arching upward/outward limb spanning over the path
            oh_el = float(np.deg2rad(rng.uniform(6.0, 22.0)))
            oh_dir = np.array([
                np.cos(oh_el) * np.cos(oh_az),
                np.cos(oh_el) * np.sin(oh_az),
                np.sin(oh_el),
            ], dtype=np.float64)
            # Reach well over the trail centerline!
            oh_len = float(np.clip(dist_to_path * rng.uniform(0.95, 1.35), crown_radius * 1.15, crown_radius * 2.15))
            oh_rad = max(0.075, trunk_radius * float(rng.uniform(0.34, 0.44)))
            add_bough_with_subbranches(
                p_attach=p_att,
                b_dir=oh_dir,
                b_len=oh_len,
                b_rad=oh_rad,
                n_sub=max(2, sub_branches_per_bough),
                b_tag=f"overhang_{oh_i + 1}",
                add_mid_foliage=True,
            )

    # 2. General radiating primary boughs around the rest of the tree
    az_base = float(rng.uniform(0.0, 360.0))
    if num_primary > 0:
        attach_fracs = np.linspace(0.40, 0.84, num_primary)
        for b_i in range(num_primary):
            az_deg = az_base + (360.0 * b_i / num_primary) + float(rng.uniform(-20.0, 20.0))
            el_deg = float(rng.uniform(16.0, 40.0))
            az = np.deg2rad(az_deg)
            el = np.deg2rad(el_deg)
            b_dir = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)], dtype=np.float64)
            p_att = trunk_point_at(float(attach_fracs[b_i]))
            b_len = crown_radius * float(rng.uniform(0.85, 1.30)) * (1.0 - 0.16 * (b_i / max(1, num_primary - 1)))
            b_rad = max(0.055, trunk_radius * float(rng.uniform(0.28, 0.38)))
            add_bough_with_subbranches(
                p_attach=p_att,
                b_dir=b_dir,
                b_len=b_len,
                b_rad=b_rad,
                n_sub=sub_branches_per_bough,
                b_tag=f"bough_{b_i + 1}",
                add_mid_foliage=(b_len > 2.4),
            )

    # 3. Overlapping multi-lobe porous crown spheres at the top
    crown_main_c = trunk_top + np.array([0.0, 0.0, 0.26 * crown_radius])
    scene.add_sphere(
        center=crown_main_c.tolist(),
        radius=crown_radius,
        density=foliage_density,
        name=f"{name_prefix}_crown_main",
    )
    for lobe_i in range(2):
        lobe_az = float(rng.uniform(0.0, 2.0 * np.pi))
        lobe_c = trunk_top + np.array([
            0.46 * crown_radius * np.cos(lobe_az),
            0.46 * crown_radius * np.sin(lobe_az),
            (0.45 + 0.18 * lobe_i) * crown_radius,
        ])
        scene.add_sphere(
            center=lobe_c.tolist(),
            radius=(0.78 - 0.12 * lobe_i) * crown_radius,
            density=foliage_density * (0.88 - 0.08 * lobe_i),
            name=f"{name_prefix}_crown_lobe_{lobe_i + 1}",
        )


def add_chain_link_fence(
    scene: Scene,
    waypoints_xy: List[Tuple[float, float]],
    height: float = 2.30,
    mesh_thickness: float = 0.04,
    mesh_density: float = 14.0,
    post_spacing: float = 2.1,
    post_radius: float = 0.045,
    rail_radius: float = 0.025,
    name_prefix: str = "chain_link_fence",
) -> None:
    """Adds a multi-segment chain-link fence with solid metal posts/rails and
    partially transparent wire-mesh panels.

    With mesh_density=14.0 across mesh_thickness=0.04m, normal-incidence LiDAR rays
    return off the wire mesh ~43% of the time (1 - exp(-14.0 * 0.04)) and transmit
    ~57% of the time to hit trees, shrubs, and terrain behind the fence.
    """
    if len(waypoints_xy) < 2:
        return

    post_coords: List[Tuple[float, float]] = []
    for seg_i in range(len(waypoints_xy) - 1):
        p0 = np.array(waypoints_xy[seg_i], dtype=np.float64)
        p1 = np.array(waypoints_xy[seg_i + 1], dtype=np.float64)
        delta = p1 - p0
        seg_len = float(np.linalg.norm(delta))
        if seg_len < 1e-4:
            continue
        seg_dir = delta / seg_len
        yaw_deg = float(np.rad2deg(np.arctan2(seg_dir[1], seg_dir[0])))
        mid_xy = 0.5 * (p0 + p1)

        # Partially transparent chain-link wire mesh panel (local X = along fence, Y = thickness)
        scene.add_box(
            center=[float(mid_xy[0]), float(mid_xy[1]), 0.5 * height],
            size=[seg_len, mesh_thickness, height - 0.06],
            rotation=[0.0, 0.0, yaw_deg],
            density=mesh_density,
            name=f"{name_prefix}_mesh_seg{seg_i + 1}",
        )

        # Solid horizontal top rail & lower tension rail
        rail_axis = [float(seg_dir[0]), float(seg_dir[1]), 0.0]
        scene.add_cylinder(
            center=[float(mid_xy[0]), float(mid_xy[1]), height - 0.03],
            radius=rail_radius,
            height=seg_len,
            axis=rail_axis,
            density=100.0,
            name=f"{name_prefix}_top_rail_seg{seg_i + 1}",
        )
        scene.add_cylinder(
            center=[float(mid_xy[0]), float(mid_xy[1]), 0.50 * height],
            radius=rail_radius * 0.8,
            height=seg_len,
            axis=rail_axis,
            density=100.0,
            name=f"{name_prefix}_mid_rail_seg{seg_i + 1}",
        )

        # Solid vertical fence posts spaced along segment
        n_spans = max(1, int(round(seg_len / post_spacing)))
        for k in range(n_spans + 1):
            if seg_i > 0 and k == 0:
                continue  # avoid duplicating shared corner post
            xy = p0 + (k / n_spans) * delta
            post_coords.append((float(xy[0]), float(xy[1])))

    for p_idx, (px, py) in enumerate(post_coords):
        scene.add_cylinder(
            center=[px, py, 0.5 * (height + 0.05)],
            radius=post_radius,
            height=height + 0.05,
            axis=[0.0, 0.0, 1.0],
            density=100.0,
            name=f"{name_prefix}_post_{p_idx + 1}",
        )


def build_forest_scene() -> Scene:
    """Builds a ~22m x 22m open-sky forest clearing with a rustic cabin, chain-link fence,
    dense ground shrubs, and multi-part trees.

    Features:
      - Open-sky forest floor with fallen log, boulders, and abundant porous ground shrubs.
      - Rustic cabin on the +X side with an open swung door, 4 partially transparent
        windows (glass density=8.5), pitched gable roof, chimney, and interior props.
      - Big 2-segment semi-transparent chain-link fence (~43% normal-incidence return)
        with solid steel posts/rails occluding the West & North-West trees and shrubs.
      - 12 trees surrounding the clearing with solid cylindrical trunks, angled branches,
        and low-density volumetric foliage canopies at both the top and side branches.
    """
    scene = Scene()

    # 1. Forest floor & natural ground clutter
    scene.add_box(center=[0.0, 0.0, -0.15], size=[24.0, 24.0, 0.30], density=100.0, name="ground")
    scene.add_cylinder(
        center=[-4.2, -3.6, 0.22],
        radius=0.22,
        height=3.4,
        axis=[0.82, 0.57, 0.0],
        density=80.0,
        name="fallen_log",
    )
    scene.add_sphere(center=[-2.4, 4.8, 0.28], radius=0.60, density=100.0, name="boulder_1")
    scene.add_sphere(center=[3.6, -4.6, 0.22], radius=0.45, density=100.0, name="boulder_2")

    # Abundant porous ground shrubs & understory bushes (multi-lobe & standalone)
    shrub_specs = [
        # (name, (x, y, z), radius, density)
        ("understory_bush_1",      ( 3.4,  3.3, 0.55), 0.85, 0.35),
        ("understory_bush_2",      (-4.8,  1.9, 0.60), 0.95, 0.30),
        ("ground_shrub_NW_1",      (-4.2,  3.0, 0.42), 0.72, 0.55),
        ("ground_shrub_NW_2",      (-3.6,  3.2, 0.35), 0.55, 0.45),
        ("ground_shrub_W_1",       (-4.5, -0.5, 0.48), 0.82, 0.40),
        ("ground_shrub_W_2",       (-6.4,  1.4, 0.58), 0.95, 0.35),
        ("ground_shrub_SW_1",      (-2.8, -3.7, 0.45), 0.78, 0.50),
        ("ground_shrub_SW_2",      (-3.4, -4.1, 0.38), 0.62, 0.45),
        ("ground_shrub_S_1",       (-1.5, -3.9, 0.40), 0.70, 0.60),
        ("ground_shrub_S_2",       ( 0.8, -4.2, 0.50), 0.85, 0.38),
        ("ground_shrub_SE_1",      ( 2.6, -4.1, 0.44), 0.76, 0.52),
        ("ground_shrub_SE_2",      ( 3.2, -3.6, 0.34), 0.55, 0.48),
        ("ground_shrub_N_1",       (-0.4,  4.8, 0.52), 0.88, 0.42),
        ("ground_shrub_N_2",       ( 2.4,  4.9, 0.48), 0.80, 0.50),
        ("ground_shrub_NE_1",      ( 4.4,  3.8, 0.46), 0.75, 0.45),
        ("ground_shrub_clearing_1",(-1.2,  3.3, 0.34), 0.58, 0.65),
        ("ground_shrub_clearing_2",( 1.7, -3.3, 0.36), 0.62, 0.55),
        ("ground_shrub_cabin_N",   ( 4.1,  2.7, 0.42), 0.68, 0.58),
        ("ground_shrub_cabin_S",   ( 4.1, -2.8, 0.45), 0.72, 0.52),
    ]
    for s_name, s_xyz, s_r, s_d in shrub_specs:
        scene.add_sphere(center=list(s_xyz), radius=s_r, density=s_d, name=s_name)

    # 2. Big 2-segment semi-transparent chain-link fence occluding West & North-West trees/shrubs
    #    Clear of the r=2.5m sensor orbit while sitting directly in front of tree_sapling_SW,
    #    tree_W1, tree_NW1, tree_N1, and deep forest trees behind them.
    add_chain_link_fence(
        scene,
        waypoints_xy=[(-3.2, -2.9), (-3.2, 3.6), (2.4, 4.4)],
        height=2.30,
        mesh_thickness=0.04,
        mesh_density=14.0,
        post_spacing=2.1,
        name_prefix="chain_link_fence",
    )

    # 3. Cabin on the +X side of the clearing (facing the sensor clearing)
    add_cabin(scene, x_front=4.6, y_center=0.0, wall_density=100.0, glass_density=8.5)

    # 4. Trees ringing the clearing (clear of the r=2.5m orbit and cabin front sightline)
    tree_specs = [
        # (name, (x, y), trunk_h, trunk_r, crown_r, n_branches, foliage_dens, az_off, lean)
        ("tree_sapling_SW", (-3.6, -1.6), 3.0, 0.14, 0.95, 2, 0.18,  20.0, ( 0.03, -0.02)),
        ("tree_N1",         ( 1.2,  5.4), 4.2, 0.28, 1.45, 3, 0.24,  15.0, (-0.02,  0.03)),
        ("tree_NW1",        (-3.8,  4.2), 3.8, 0.25, 1.35, 3, 0.22,  75.0, ( 0.02,  0.02)),
        ("tree_W1",         (-5.4,  0.4), 4.6, 0.34, 1.65, 4, 0.20,  10.0, (-0.03,  0.01)),
        ("tree_SW1",        (-5.0, -4.8), 4.5, 0.28, 1.50, 3, 0.28, 130.0, ( 0.02, -0.03)),
        ("tree_S1",         (-0.6, -5.0), 3.7, 0.24, 1.30, 3, 0.18, 210.0, (-0.02, -0.02)),
        ("tree_SE1",        ( 4.0, -5.6), 4.3, 0.27, 1.45, 3, 0.24, 290.0, ( 0.01, -0.02)),
        ("tree_NE1",        ( 5.6,  5.4), 4.8, 0.30, 1.55, 3, 0.22, 340.0, ( 0.02,  0.02)),
        ("tree_W_deep",     (-8.5,  3.6), 5.2, 0.32, 1.70, 3, 0.25,  45.0, (-0.02,  0.02)),
        ("tree_SW_deep",    (-8.2, -2.8), 5.0, 0.30, 1.60, 3, 0.30, 165.0, ( 0.01, -0.02)),
        ("tree_N_deep",     (-1.8,  8.6), 5.0, 0.30, 1.65, 3, 0.24, 250.0, (-0.01,  0.03)),
        ("tree_S_deep",     ( 1.8, -8.5), 4.9, 0.29, 1.60, 3, 0.26,  95.0, ( 0.02, -0.02)),
    ]
    for name, xy, th, tr, cr, nb, fd, az0, lean in tree_specs:
        add_tree(
            scene,
            base_xy=xy,
            trunk_height=th,
            trunk_radius=tr,
            crown_radius=cr,
            num_branches=nb,
            foliage_density=fd,
            az_offset_deg=az0,
            lean_xy=lean,
            name_prefix=name,
        )

    return scene


def _forest_trail_centerline_y(x: float) -> float:
    """Winding multi-harmonic trail centerline y(x) that meanders +/-5.4m through the woods
    before straightening into the cabin approach around x=46.0."""
    taper = float(np.clip((41.5 - x) / 11.0, 0.0, 1.0))
    return float(
        (4.0 * np.sin(0.088 * (x + 50.0)) + 1.65 * np.sin(0.205 * (x + 32.0))) * taper
    )


def _forest_trail_tangent_normal(x: float, dx: float = 0.25) -> Tuple[np.ndarray, np.ndarray]:
    """Returns unit 2D tangent (tx, ty) and left-hand normal (-ty, tx) along the trail at x."""
    dy = _forest_trail_centerline_y(x + dx) - _forest_trail_centerline_y(x - dx)
    t = np.array([2.0 * dx, dy], dtype=np.float64)
    t /= np.linalg.norm(t)
    n = np.array([-t[1], t[0]], dtype=np.float64)
    return t, n


def _point_to_segment_dist_2d(
    px: float,
    py: float,
    ax: float,
    ay: float,
    bx: float,
    by: float,
) -> float:
    """Euclidean 2D distance from point (px, py) to line segment (ax, ay)-(bx, by)."""
    abx, aby = bx - ax, by - ay
    ab_len_sq = abx * abx + aby * aby
    if ab_len_sq < 1e-12:
        return float(np.hypot(px - ax, py - ay))
    t = float(np.clip(((px - ax) * abx + (py - ay) * aby) / ab_len_sq, 0.0, 1.0))
    cx, cy = ax + t * abx, ay + t * aby
    return float(np.hypot(px - cx, py - cy))


def _make_trail_offset_waypoints(
    x_start: float,
    x_end: float,
    num_pts: int,
    side_sgn: float,
    offsets: List[float],
) -> List[Tuple[float, float]]:
    """Generates curved fence waypoints offset perpendicularly from the winding trail."""
    xs = np.linspace(x_start, x_end, num_pts)
    wps: List[Tuple[float, float]] = []
    for idx, xv in enumerate(xs):
        xf = float(xv)
        yc = _forest_trail_centerline_y(xf)
        _, n = _forest_trail_tangent_normal(xf)
        off = float(offsets[min(idx, len(offsets) - 1)])
        wx = xf + side_sgn * off * float(n[0])
        wy = yc + side_sgn * off * float(n[1])
        wps.append((float(np.clip(wx, -55.0, 54.0)), float(np.clip(wy, -17.0, 17.0))))
    return wps


def build_forest_trail_scene() -> Scene:
    """Builds a long, winding (~116m x 38m) deep-forest corridor scene with an S-curved
    trail leading ~95m up to a rustic cabin at the +X end.

    Designed as a scalable corridor benchmark featuring:
      - Long meandering S-curve path (swings +/-5.4m laterally) straightening into the cabin yard.
      - 8 multi-segment semi-transparent chain-link fences hugging the winding trail & cabin yard.
      - Large veteran canopy trees with intricate forked trunks, primary boughs, and secondary
        sub-branches arching directly overhead across the path.
      - Dense multi-layered trees extending 10-15m+ off both sides of the path.
      - Rich multi-tier understory from dense tall grass & ferns along the trail shoulders up
        through mid bushes to big overgrown shrubs beginning to encroach over the path edges.
    """
    scene = Scene()
    rng = np.random.default_rng(2026)

    # 1. Long forest corridor floor (116m along X, 38m along Y)
    scene.add_box(center=[0.0, 0.0, -0.15], size=[116.0, 38.0, 0.30], density=100.0, name="ground")

    # 2. Cabin at the +X end of the trail, facing -X straight down the final approach
    cabin_x_front = 46.0
    add_cabin(scene, x_front=cabin_x_front, y_center=0.0, wall_density=100.0, glass_density=8.5)

    # 3. 8 multi-segment semi-transparent chain-link fences curving alongside the trail & cabin yard
    fence_specs: List[Tuple[str, List[Tuple[float, float]], float, float]] = [
        (
            "chain_link_fence_S1",
            _make_trail_offset_waypoints(-47.5, -28.0, 5, -1.0, [3.0, 3.4, 3.2, 3.6, 3.1]),
            2.25,
            2.4,
        ),
        (
            "chain_link_fence_N1",
            _make_trail_offset_waypoints(-44.0, -23.5, 5, 1.0, [3.2, 3.7, 3.3, 3.0, 3.5]),
            2.30,
            2.4,
        ),
        (
            "chain_link_fence_S2",
            _make_trail_offset_waypoints(-22.0, -3.0, 5, -1.0, [3.1, 3.6, 3.8, 3.2, 3.4]),
            2.30,
            2.4,
        ),
        (
            "chain_link_fence_N2",
            _make_trail_offset_waypoints(-16.5, 4.5, 5, 1.0, [3.3, 2.9, 3.4, 3.7, 3.2]),
            2.35,
            2.4,
        ),
        (
            "chain_link_fence_S3",
            _make_trail_offset_waypoints(3.0, 23.0, 5, -1.0, [3.2, 3.5, 3.0, 3.6, 3.3]),
            2.25,
            2.4,
        ),
        (
            "chain_link_fence_N3",
            _make_trail_offset_waypoints(10.0, 30.5, 5, 1.0, [3.1, 3.6, 3.8, 3.3, 3.5]),
            2.30,
            2.4,
        ),
        (
            "chain_link_fence_cabin_S",
            [(30.5, _forest_trail_centerline_y(30.5) - 3.4), (37.5, -4.3), (44.8, -5.2)],
            2.15,
            2.2,
        ),
        (
            "chain_link_fence_cabin_N",
            [(33.0, _forest_trail_centerline_y(33.0) + 3.4), (39.0, 4.4), (44.8, 5.2)],
            2.15,
            2.2,
        ),
    ]
    fence_segments: List[Tuple[float, float, float, float]] = []
    for f_name, wps, f_h, f_sp in fence_specs:
        add_chain_link_fence(
            scene,
            waypoints_xy=wps,
            height=f_h,
            mesh_thickness=0.04,
            mesh_density=14.0,
            post_spacing=f_sp,
            name_prefix=f_name,
        )
        for seg_i in range(len(wps) - 1):
            fence_segments.append((wps[seg_i][0], wps[seg_i][1], wps[seg_i + 1][0], wps[seg_i + 1][1]))

    def min_fence_dist(px: float, py: float) -> float:
        return min(_point_to_segment_dist_2d(px, py, ax, ay, bx, by) for ax, ay, bx, by in fence_segments)

    def inside_cabin_clearance(px: float, py: float, margin: float = 1.4) -> bool:
        return (cabin_x_front - margin <= px <= cabin_x_front + 4.0 + margin) and (abs(py) <= 2.3 + margin)

    # Pre-sample trail centerline for fast accurate perpendicular distance checks
    trail_xs = np.linspace(-50.0, 45.5, 380)
    trail_ys = np.array([_forest_trail_centerline_y(float(xv)) for xv in trail_xs], dtype=np.float64)
    trail_pts = np.stack([trail_xs, trail_ys], axis=-1)

    def nearest_trail_point_and_dist(px: float, py: float) -> Tuple[Tuple[float, float], float]:
        d2 = (trail_pts[:, 0] - px) ** 2 + (trail_pts[:, 1] - py) ** 2
        idx = int(np.argmin(d2))
        return (float(trail_pts[idx, 0]), float(trail_pts[idx, 1])), float(np.sqrt(d2[idx]))

    # 4. Natural trail clutter: mossy fallen logs & boulders along the winding path & woods
    for l_i, lx in enumerate(np.linspace(-44.0, 39.0, 10)):
        sgn = -1.0 if (l_i % 2 == 0) else 1.0
        yc = _forest_trail_centerline_y(float(lx))
        _, n = _forest_trail_tangent_normal(float(lx))
        off = float(rng.uniform(4.2, 8.5))
        cx = float(lx + sgn * off * n[0])
        cy = float(np.clip(yc + sgn * off * n[1], -16.5, 16.5))
        if inside_cabin_clearance(cx, cy, margin=1.5):
            continue
        ang = float(rng.uniform(0.0, np.pi))
        lr = float(rng.uniform(0.18, 0.28))
        lh = float(rng.uniform(3.0, 4.8))
        scene.add_cylinder(
            center=[cx, cy, lr],
            radius=lr,
            height=lh,
            axis=[float(np.cos(ang)), float(np.sin(ang)), 0.0],
            density=80.0,
            name=f"fallen_log_{l_i + 1:02d}",
        )

    for b_i, bx in enumerate(np.linspace(-46.0, 43.0, 14)):
        sgn = 1.0 if (b_i % 2 == 0) else -1.0
        yc = _forest_trail_centerline_y(float(bx))
        _, n = _forest_trail_tangent_normal(float(bx))
        off = float(rng.uniform(2.5, 5.2))
        cx = float(bx + sgn * off * n[0])
        cy = float(np.clip(yc + sgn * off * n[1], -16.5, 16.5))
        if inside_cabin_clearance(cx, cy, margin=1.0):
            continue
        _, d_trail = nearest_trail_point_and_dist(cx, cy)
        if d_trail < 2.2:
            continue
        br = float(rng.uniform(0.40, 0.72))
        scene.add_sphere(
            center=[cx, cy, 0.45 * br],
            radius=br,
            density=100.0,
            name=f"boulder_{b_i + 1:02d}",
        )

    # 5. Trees: giant overhanging veterans, complex trailside trees, and far-extending deep woods
    placed_trunks: List[Tuple[float, float, float]] = []
    tree_idx = 0

    def can_place_trunk(tx: float, ty: float, trunk_r: float, min_trail_dist: float = 2.75) -> bool:
        if abs(tx) > 55.8 or abs(ty) > 17.4:
            return False
        if inside_cabin_clearance(tx, ty, margin=1.6):
            return False
        _, d_trail = nearest_trail_point_and_dist(tx, ty)
        if tx < cabin_x_front - 0.5 and d_trail < min_trail_dist:
            return False
        if min_fence_dist(tx, ty) < max(0.70, trunk_r + 0.40):
            return False
        for ox, oy, orad in placed_trunks:
            if np.hypot(tx - ox, ty - oy) < max(2.2, 2.2 * (trunk_r + orad) + 1.4):
                return False
        return True

    # 5a. Giant veteran trees flanking the winding path with massive intricate branches arching OVER the path
    for g_i, base_x in enumerate(np.linspace(-46.0, 39.0, 15)):
        sgn = 1.0 if (g_i % 2 == 0) else -1.0
        tx0 = float(base_x + rng.uniform(-1.2, 1.2))
        yc = _forest_trail_centerline_y(tx0)
        _, n = _forest_trail_tangent_normal(tx0)
        off = float(rng.uniform(3.9, 5.8))
        if tx0 > 37.0:
            off += 1.3
        tx = float(tx0 + sgn * off * n[0])
        ty = float(yc + sgn * off * n[1])
        trunk_r = float(rng.uniform(0.44, 0.66))
        if min_fence_dist(tx, ty) < trunk_r + 0.55:
            tx += float(sgn * 1.15 * n[0])
            ty += float(sgn * 1.15 * n[1])
        if not can_place_trunk(tx, ty, trunk_r, min_trail_dist=3.3):
            continue
        nearest_xy, _ = nearest_trail_point_and_dist(tx, ty)
        tree_idx += 1
        placed_trunks.append((tx, ty, trunk_r))
        add_complex_tree(
            scene,
            base_xy=(tx, ty),
            trunk_height=float(rng.uniform(7.4, 10.6)),
            trunk_radius=trunk_r,
            crown_radius=float(rng.uniform(2.45, 3.45)),
            num_primary=int(rng.choice([5, 6])),
            sub_branches_per_bough=2,
            foliage_density=float(rng.uniform(0.20, 0.30)),
            overhang_target_xy=nearest_xy,
            num_overhang_boughs=int(rng.choice([2, 3])),
            rng=rng,
            name_prefix=f"giant_tree_{tree_idx:03d}",
        )

    # 5b. Medium & large complex trailside trees (both sides, intricate branches, some overhanging)
    for step_i, base_x in enumerate(np.linspace(-50.0, 42.0, 22)):
        for side_tag, sgn in (("N", 1.0), ("S", -1.0)):
            tx0 = float(base_x + (1.1 if side_tag == "S" else 0.0) + rng.uniform(-0.9, 0.9))
            yc = _forest_trail_centerline_y(tx0)
            _, n = _forest_trail_tangent_normal(tx0)
            off = float(rng.uniform(3.1, 6.4))
            if tx0 > 37.0:
                off += 1.4
            tx = float(tx0 + sgn * off * n[0])
            ty = float(yc + sgn * off * n[1])
            trunk_r = float(rng.uniform(0.24, 0.40))
            if min_fence_dist(tx, ty) < trunk_r + 0.50:
                tx += float(sgn * 1.05 * n[0])
                ty += float(sgn * 1.05 * n[1])
            if not can_place_trunk(tx, ty, trunk_r, min_trail_dist=2.85):
                continue
            nearest_xy, d_trail = nearest_trail_point_and_dist(tx, ty)
            tree_idx += 1
            placed_trunks.append((tx, ty, trunk_r))
            if (step_i + (0 if side_tag == "N" else 1)) % 4 == 0:
                # Slender mid-story sapling near the trail
                add_tree(
                    scene,
                    base_xy=(tx, ty),
                    trunk_height=float(rng.uniform(3.1, 4.2)),
                    trunk_radius=float(rng.uniform(0.13, 0.20)),
                    crown_radius=float(rng.uniform(1.05, 1.40)),
                    num_branches=3,
                    foliage_density=float(rng.uniform(0.22, 0.30)),
                    az_offset_deg=float(rng.uniform(0.0, 360.0)),
                    lean_xy=(float(rng.uniform(-0.04, 0.04)), float(rng.uniform(-0.04, 0.04))),
                    name_prefix=f"sapling_{side_tag}_{tree_idx:03d}",
                )
            else:
                add_complex_tree(
                    scene,
                    base_xy=(tx, ty),
                    trunk_height=float(rng.uniform(4.8, 7.6)),
                    trunk_radius=trunk_r,
                    crown_radius=float(rng.uniform(1.65, 2.40)),
                    num_primary=int(rng.choice([3, 4, 5])),
                    sub_branches_per_bough=int(rng.choice([1, 2])),
                    foliage_density=float(rng.uniform(0.20, 0.30)),
                    overhang_target_xy=nearest_xy if d_trail < 5.2 else None,
                    num_overhang_boughs=1 if (d_trail < 5.2 and rng.random() < 0.65) else 0,
                    rng=rng,
                    name_prefix=f"trail_tree_{side_tag}_{tree_idx:03d}",
                )

    # 5c. Deep forest trees extending FAR off both sides of the path (out to |y| ~ 17m)
    for band_idx, (off_lo, off_hi, n_x) in enumerate(((7.0, 11.5, 20), (11.8, 17.5, 18))):
        for base_x in np.linspace(-53.0, 52.0, n_x):
            for side_tag, sgn in (("N", 1.0), ("S", -1.0)):
                tx0 = float(base_x + (1.4 if side_tag == "N" else 0.0) + rng.uniform(-1.3, 1.3))
                yc = _forest_trail_centerline_y(float(np.clip(tx0, -50.0, 45.5)))
                lat = float(rng.uniform(off_lo, off_hi))
                ty = float(yc + sgn * lat)
                tx = tx0
                if abs(ty) > 17.2:
                    # Also populate the opposite wide side of a curve so woods stay full edge-to-edge
                    ty = float(np.clip(sgn * rng.uniform(11.0, 17.0), -17.2, 17.2))
                trunk_r = float(rng.uniform(0.26, 0.48))
                if not can_place_trunk(tx, ty, trunk_r, min_trail_dist=5.5):
                    continue
                tree_idx += 1
                placed_trunks.append((tx, ty, trunk_r))
                if band_idx == 0 and rng.random() < 0.45:
                    add_complex_tree(
                        scene,
                        base_xy=(tx, ty),
                        trunk_height=float(rng.uniform(5.8, 9.2)),
                        trunk_radius=trunk_r,
                        crown_radius=float(rng.uniform(1.85, 2.75)),
                        num_primary=int(rng.choice([3, 4])),
                        sub_branches_per_bough=1,
                        foliage_density=float(rng.uniform(0.22, 0.32)),
                        rng=rng,
                        name_prefix=f"midwood_tree_{side_tag}_{tree_idx:03d}",
                    )
                else:
                    add_tree(
                        scene,
                        base_xy=(tx, ty),
                        trunk_height=float(rng.uniform(5.2, 8.8)),
                        trunk_radius=trunk_r,
                        crown_radius=float(rng.uniform(1.65, 2.50)),
                        num_branches=int(rng.choice([3, 4])),
                        foliage_density=float(rng.uniform(0.22, 0.32)),
                        az_offset_deg=float(rng.uniform(0.0, 360.0)),
                        lean_xy=(float(rng.uniform(-0.03, 0.03)), float(rng.uniform(-0.03, 0.03))),
                        name_prefix=f"deep_tree_{side_tag}_{tree_idx:03d}",
                    )

    # 5d. Cabin rear backdrop & trailhead endcap trees
    endcap_trees = [
        (51.5, -2.5, 6.8, 0.36, 2.10, 4, 2, "cabin_back"),
        (51.8,  2.4, 7.2, 0.38, 2.20, 4, 2, "cabin_back"),
        (51.2, -6.2, 6.0, 0.33, 1.85, 4, 1, "cabin_back"),
        (51.2,  6.1, 6.4, 0.34, 1.95, 4, 1, "cabin_back"),
        (54.2, -0.2, 8.2, 0.44, 2.55, 5, 1, "cabin_back"),
        (-53.5, -2.8, 6.5, 0.35, 2.00, 4, 1, "entry"),
        (-53.5,  3.1, 7.0, 0.37, 2.15, 4, 1, "entry"),
    ]
    for tx, ty, th, tr, cr, np_b, nsub, tag in endcap_trees:
        if can_place_trunk(tx, ty, tr, min_trail_dist=2.5):
            tree_idx += 1
            placed_trunks.append((tx, ty, tr))
            add_complex_tree(
                scene,
                base_xy=(tx, ty),
                trunk_height=th,
                trunk_radius=tr,
                crown_radius=cr,
                num_primary=np_b,
                sub_branches_per_bough=nsub,
                foliage_density=0.25,
                rng=rng,
                name_prefix=f"endcap_{tag}_{tree_idx:03d}",
            )

    # 6. Dense multi-tier understory: tall grass -> medium bushes -> big overgrown shrubs
    #    (with tall grass & big shrubs actively creeping onto / leaning over the path edges!)
    foliage_idx = 0

    def add_understory_lobe(
        sx: float,
        sy: float,
        sz: float,
        sr: float,
        density: float,
        tag: str,
        min_trail_edge_dist: float,
    ) -> None:
        nonlocal foliage_idx
        if abs(sx) > 56.5 or abs(sy) > 17.8:
            return
        if inside_cabin_clearance(sx, sy, margin=0.35):
            return
        _, d_trail = nearest_trail_point_and_dist(sx, sy)
        # Allow low tall-grass below sensor height (sz + sr < 0.85) or high overhanging foliage
        # (sz - sr > 2.10) to encroach closer to/over the path, while keeping sensor tunnel clear!
        sensor_band = (sz - sr < 2.05) and (sz + sr > 0.82)
        if sx < cabin_x_front - 0.5:
            if sensor_band and (d_trail - sr < 0.78):
                return
            if not sensor_band and d_trail < min_trail_edge_dist:
                return
        foliage_idx += 1
        scene.add_sphere(
            center=[float(sx), float(sy), float(sz)],
            radius=float(sr),
            density=float(density),
            name=f"{tag}_{foliage_idx:04d}",
        )

    # 6a. Dense "tall grass" & fern tufts creeping right onto both shoulders of the trail
    for base_x in np.linspace(-49.0, 44.5, 62):
        yc = _forest_trail_centerline_y(float(base_x))
        _, n = _forest_trail_tangent_normal(float(base_x))
        for side_tag, sgn in (("N", 1.0), ("S", -1.0)):
            # Place 1-2 grass/fern tufts per side per step along the path edge & slightly wider
            for tuft_i in range(2):
                gx0 = float(base_x + rng.uniform(-0.75, 0.75))
                off = float(rng.uniform(0.95, 2.35) if tuft_i == 0 else rng.uniform(2.3, 5.2))
                if gx0 > 41.0 and tuft_i == 0:
                    off += 1.0  # Keep cabin doorstep clear
                gx = float(gx0 + sgn * off * n[0])
                gy = float(yc + sgn * off * n[1])
                gr = float(rng.uniform(0.34, 0.62))
                gz = float(rng.uniform(0.14, 0.30))
                gd = float(rng.uniform(0.55, 1.05))
                add_understory_lobe(gx, gy, gz, gr, gd, f"tall_grass_{side_tag}", min_trail_edge_dist=0.75)

    # 6b. Medium bushes & brambles densely packing trail margins, fence lines & mid-woods
    for base_x in np.linspace(-50.0, 44.0, 42):
        yc = _forest_trail_centerline_y(float(base_x))
        _, n = _forest_trail_tangent_normal(float(base_x))
        for side_tag, sgn in (("N", 1.0), ("S", -1.0)):
            bx0 = float(base_x + rng.uniform(-1.0, 1.0))
            off = float(rng.uniform(2.15, 7.8))
            if bx0 > 40.0:
                off = max(off, 3.2)
            cx = float(bx0 + sgn * off * n[0])
            cy = float(yc + sgn * off * n[1])
            base_r = float(rng.uniform(0.58, 1.05))
            base_z = float(rng.uniform(0.42, 0.82))
            dens = float(rng.uniform(0.34, 0.64))
            n_lobes = int(rng.choice([2, 2, 3]))
            for lobe_i in range(n_lobes):
                if lobe_i == 0:
                    sx, sy, sr, sz = cx, cy, base_r, base_z
                else:
                    ang = float(rng.uniform(0.0, 2.0 * np.pi))
                    dist = float(rng.uniform(0.45, 0.78) * base_r)
                    sx = cx + dist * np.cos(ang)
                    sy = cy + dist * np.sin(ang)
                    sr = base_r * float(rng.uniform(0.65, 0.88))
                    sz = max(0.32, base_z * float(rng.uniform(0.75, 1.08)))
                add_understory_lobe(
                    sx, sy, sz, sr, dens * float(rng.uniform(0.88, 1.12)),
                    f"shrub_med_{side_tag}", min_trail_edge_dist=1.4,
                )

    # 6c. Big overgrown shrubs & encroaching thickets (some starting to lean/cover over the path!)
    for e_i, base_x in enumerate(np.linspace(-46.5, 38.0, 24)):
        sgn = 1.0 if (e_i % 2 == 0) else -1.0
        side_tag = "N" if sgn > 0 else "S"
        ex0 = float(base_x + rng.uniform(-1.1, 1.1))
        yc = _forest_trail_centerline_y(ex0)
        _, n = _forest_trail_tangent_normal(ex0)
        # Main big shrub mass sits just off the trail shoulder
        off = float(rng.uniform(2.55, 3.65))
        cx = float(ex0 + sgn * off * n[0])
        cy = float(yc + sgn * off * n[1])
        big_r = float(rng.uniform(1.05, 1.55))
        big_z = float(rng.uniform(0.92, 1.38))
        dens = float(rng.uniform(0.24, 0.42))
        add_understory_lobe(cx, cy, big_z, big_r, dens, f"big_shrub_{side_tag}", min_trail_edge_dist=1.4)

        # Lower shoulder lobe creeping into the trail margin
        low_off = max(1.35, off - 0.85 * big_r)
        add_understory_lobe(
            ex0 + sgn * low_off * float(n[0]),
            yc + sgn * low_off * float(n[1]),
            float(rng.uniform(0.28, 0.44)),
            float(rng.uniform(0.45, 0.65)),
            dens * 1.25,
            f"big_shrub_creep_{side_tag}",
            min_trail_edge_dist=0.95,
        )
        # Upper arching canopy lobe reaching OVER the path edge (above sensor head height!)
        arch_off = float(rng.uniform(0.55, 1.65))
        arch_r = float(rng.uniform(0.75, 1.15))
        arch_z = float(max(2.15 + arch_r, big_z + 0.72 * big_r))
        add_understory_lobe(
            ex0 + sgn * arch_off * float(n[0]),
            yc + sgn * arch_off * float(n[1]),
            arch_z,
            arch_r,
            dens * 0.90,
            f"big_shrub_arch_{side_tag}",
            min_trail_edge_dist=0.30,
        )

    # 6d. Deep-forest big thickets & understory extending far from the path (out to |y| ~ 16.5m)
    for base_x in np.linspace(-52.0, 50.0, 26):
        for side_tag, sgn in (("N", 1.0), ("S", -1.0)):
            cx = float(base_x + rng.uniform(-1.5, 1.5))
            yc = _forest_trail_centerline_y(float(np.clip(cx, -50.0, 45.5)))
            lat = float(rng.uniform(6.5, 15.8))
            cy = float(yc + sgn * lat)
            if abs(cy) > 16.8:
                cy = float(sgn * rng.uniform(9.5, 16.5))
            big_r = float(rng.uniform(0.95, 1.65))
            big_z = float(rng.uniform(0.72, 1.35))
            dens = float(rng.uniform(0.22, 0.42))
            for lobe_i in range(2):
                ang = float(rng.uniform(0.0, 2.0 * np.pi))
                dist = 0.0 if lobe_i == 0 else float(rng.uniform(0.5, 0.85) * big_r)
                add_understory_lobe(
                    cx + dist * np.cos(ang),
                    cy + dist * np.sin(ang),
                    big_z * (1.0 if lobe_i == 0 else float(rng.uniform(0.75, 1.05))),
                    big_r * (1.0 if lobe_i == 0 else float(rng.uniform(0.65, 0.85))),
                    dens,
                    f"deep_thicket_{side_tag}",
                    min_trail_edge_dist=4.5,
                )

    # 6e. Shrubs hugging the cabin foundation & walls
    cabin_shrubs = [
        (cabin_x_front - 0.55,  2.80, 0.72, 0.46, 0.55),
        (cabin_x_front - 0.55, -2.85, 0.76, 0.48, 0.52),
        (cabin_x_front + 2.00,  3.20, 0.82, 0.52, 0.48),
        (cabin_x_front + 2.00, -3.20, 0.80, 0.50, 0.50),
        (cabin_x_front + 4.50,  1.95, 0.85, 0.56, 0.45),
        (cabin_x_front + 4.50, -2.00, 0.80, 0.52, 0.48),
    ]
    for sx, sy, sr, sz, sd in cabin_shrubs:
        add_understory_lobe(sx, sy, sz, sr, sd, "shrub_cabin", min_trail_edge_dist=2.0)

    return scene


def build_default_room_scene() -> Scene:
    """Builds the legacy 10m x 10m x 3m enclosed room with 4 pillars and 6 porous spheres."""
    scene = Scene()
    wall_density = 100.0  # Solid boundaries (near-surface returns)

    # Floor & 4 Walls (10m x 10m x 3m interior)
    scene.add_box(center=[0.0, 0.0, -0.1], size=[10.4, 10.4, 0.2], density=wall_density, name="floor")
    scene.add_box(center=[0.0, 5.1, 1.5],  size=[10.4, 0.2, 3.0],  density=wall_density, name="wall_north")
    scene.add_box(center=[0.0, -5.1, 1.5], size=[10.4, 0.2, 3.0],  density=wall_density, name="wall_south")
    scene.add_box(center=[5.1, 0.0, 1.5],  size=[0.2, 10.4, 3.0],  density=wall_density, name="wall_east")
    scene.add_box(center=[-5.1, 0.0, 1.5], size=[0.2, 10.4, 3.0],  density=wall_density, name="wall_west")

    # 4 Cylinders (Pillars) with density = 1.0
    cyl_density = 1.0
    scene.add_cylinder(center=[2.5, 2.5, 1.5],   radius=0.4, height=3.0, density=cyl_density, name="pillar_NE")
    scene.add_cylinder(center=[-2.5, 2.5, 1.5],  radius=0.4, height=3.0, density=cyl_density, name="pillar_NW")
    scene.add_cylinder(center=[2.5, -2.5, 1.5],  radius=0.4, height=3.0, density=cyl_density, name="pillar_SE")
    scene.add_cylinder(center=[-2.5, -2.5, 1.5], radius=0.4, height=3.0, density=cyl_density, name="pillar_SW")

    # 6 Low-Density Spheres (Porous foliage / clutter with volumetric penetration)
    scene.add_sphere(center=[2.0, 0.0, 1.0],   radius=0.8,  density=0.15, name="sphere_1")
    scene.add_sphere(center=[-2.0, 0.5, 1.2],  radius=0.9,  density=0.10, name="sphere_2")
    scene.add_sphere(center=[0.0, 3.0, 1.5],   radius=1.1,  density=0.08, name="sphere_3")
    scene.add_sphere(center=[0.0, -2.8, 1.0],  radius=0.7,  density=0.20, name="sphere_4")
    scene.add_sphere(center=[3.2, -1.8, 1.3],  radius=1.0,  density=0.12, name="sphere_5")
    scene.add_sphere(center=[-3.0, -2.0, 1.4], radius=0.85, density=0.18, name="sphere_6")

    return scene


def generate_orbit_poses(
    num_poses: int = 48,
    radius: float = 1.5,
    height: float = 1.4,
    target: Tuple[float, float, float] = (0.0, 0.0, 1.2),
    height_variation: float = 0.45,
    max_pitch_deg: float = 6.0,
    max_roll_deg: float = 6.0,
    seed: Optional[int] = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Generates sensor poses in a circular ring facing the target point, with
    optional Z-height variation and slight local pitch/roll perturbations so
    vertical LiDAR scan rings interleave cleanly across viewpoints.
    """
    rng = np.random.default_rng(seed)
    angles = np.linspace(0.0, 2.0 * np.pi, num_poses, endpoint=False)
    positions: List[np.ndarray] = []
    rotations: List[np.ndarray] = []

    for theta in angles:
        # Smooth multi-cycle vertical wave + slight jitter so every azimuth sees varied heights
        if height_variation > 0.0:
            dz = height_variation * (0.65 * np.sin(3.0 * theta) + 0.35 * rng.uniform(-1.0, 1.0))
        else:
            dz = 0.0
        z = max(0.35, float(height + dz))

        pos = np.array([radius * np.cos(theta), radius * np.sin(theta), z], dtype=np.float64)
        rot = compute_look_at_rotation(eye=pos, target=list(target))

        # Apply slight local sensor-frame roll (about +X) & pitch (about +Y) perturbations
        if max_roll_deg > 0.0 or max_pitch_deg > 0.0:
            roll_deg = rng.uniform(-max_roll_deg, max_roll_deg) if max_roll_deg > 0.0 else 0.0
            pitch_deg = rng.uniform(-max_pitch_deg, max_pitch_deg) if max_pitch_deg > 0.0 else 0.0
            rot = rot @ R.from_euler("xy", [roll_deg, pitch_deg], degrees=True).as_matrix()

        positions.append(pos)
        rotations.append(rot)

    return np.array(positions), np.array(rotations)


def generate_path_poses(
    num_poses: int = 144,
    x_start: float = -48.5,
    x_end: float = 43.2,
    height: float = 1.4,
    height_variation: float = 0.38,
    lateral_sway: float = 0.38,
    sway_cycles: float = 6.5,
    max_pitch_deg: float = 6.0,
    max_roll_deg: float = 6.0,
    seed: Optional[int] = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Generates sensor poses sampled at equal arc-length intervals along the full
    winding ~100m forest trail leading up to the cabin, with gentle normal-aligned
    lateral sway (for cross-track parallax around posts/trunks), Z-height variation,
    and slight pitch/roll perturbations so vertical LiDAR scan rings interleave cleanly.
    """
    rng = np.random.default_rng(seed)

    # Dense polyline for equal arc-length resampling along the curved S-path
    dense_x = np.linspace(x_start, x_end, 4000)
    dense_y = np.array([_forest_trail_centerline_y(float(xv)) for xv in dense_x], dtype=np.float64)
    seg_ds = np.hypot(np.diff(dense_x), np.diff(dense_y))
    cum_s = np.concatenate([[0.0], np.cumsum(seg_ds)])
    total_len = float(cum_s[-1])

    target_s = np.linspace(0.0, total_len, num_poses)
    positions: List[np.ndarray] = []
    rotations: List[np.ndarray] = []

    for idx, arc_s in enumerate(target_s):
        frac = float(arc_s / max(total_len, 1e-6))
        xc = float(np.interp(arc_s, cum_s, dense_x))
        yc = float(np.interp(arc_s, cum_s, dense_y))
        _, n = _forest_trail_tangent_normal(xc)

        # Taper lateral sway near the cabin doorway so the sensor arrives centered
        sway_env = float(np.clip((1.0 - frac) / 0.10, 0.20, 1.0))
        sway = float(lateral_sway * sway_env * np.sin(2.0 * np.pi * sway_cycles * frac))
        x = xc + sway * float(n[0])
        y = yc + sway * float(n[1])

        if height_variation > 0.0:
            dz = height_variation * (
                0.65 * np.sin(2.0 * np.pi * 8.0 * frac) + 0.35 * rng.uniform(-1.0, 1.0)
            )
        else:
            dz = 0.0
        z = max(0.35, float(height + dz))

        pos = np.array([x, y, z], dtype=np.float64)
        # Look forward ~3.5m along the trail arc toward the cabin
        look_s = min(arc_s + 3.5, total_len)
        x_look = float(np.interp(look_s, cum_s, dense_x))
        y_look = float(np.interp(look_s, cum_s, dense_y))
        if abs(x_look - x) + abs(y_look - y) < 0.25:
            x_look, y_look = 46.0, 0.0
        rot = compute_look_at_rotation(eye=pos, target=[x_look, y_look, height])

        if max_roll_deg > 0.0 or max_pitch_deg > 0.0:
            roll_deg = rng.uniform(-max_roll_deg, max_roll_deg) if max_roll_deg > 0.0 else 0.0
            pitch_deg = rng.uniform(-max_pitch_deg, max_pitch_deg) if max_pitch_deg > 0.0 else 0.0
            rot = rot @ R.from_euler("xy", [roll_deg, pitch_deg], degrees=True).as_matrix()

        positions.append(pos)
        rotations.append(rot)

    return np.array(positions), np.array(rotations)


def serialize_scene(scene: Scene) -> List[Dict[str, Any]]:
    """Serializes Scene primitives into JSON-compatible dicts."""
    items: List[Dict[str, Any]] = []
    for obj in scene.objects:
        if isinstance(obj, Box):
            items.append({
                "type": "box",
                "name": obj.name,
                "center": obj.center.tolist(),
                "size": obj.size.tolist(),
                "density": obj.density,
                "rotation": obj.rotation.tolist(),
            })
        elif isinstance(obj, Cylinder):
            items.append({
                "type": "cylinder",
                "name": obj.name,
                "center": obj.center.tolist(),
                "radius": obj.radius,
                "height": obj.height,
                "axis": obj.axis.tolist(),
                "has_caps": obj.has_caps,
                "density": obj.density,
            })
        elif isinstance(obj, Sphere):
            items.append({
                "type": "sphere",
                "name": obj.name,
                "center": obj.center.tolist(),
                "radius": obj.radius,
                "density": obj.density,
            })
        elif hasattr(obj, "to_dict"):
            items.append(obj.to_dict())
    return items


def load_scene_from_config(config_path: Path) -> Tuple[Scene, LidarProjectionModel, Dict[str, Any]]:
    """Reconstructs Scene and LidarProjectionModel from scene_config.json."""
    cfg = json.loads(Path(config_path).read_text(encoding="utf-8"))

    scene = Scene()
    ext_prims = None
    for item in cfg.get("scene_objects", []):
        kind = item["type"]
        if kind == "box":
            scene.add_box(
                center=item["center"],
                size=item["size"],
                density=item["density"],
                rotation=item.get("rotation"),
                name=item.get("name"),
            )
        elif kind == "cylinder":
            scene.add_cylinder(
                center=item["center"],
                radius=item["radius"],
                height=item["height"],
                density=item["density"],
                axis=item.get("axis", [0.0, 0.0, 1.0]),
                has_caps=item.get("has_caps", True),
                name=item.get("name"),
            )
        elif kind == "sphere":
            scene.add_sphere(
                center=item["center"],
                radius=item["radius"],
                density=item["density"],
                name=item.get("name"),
            )
        elif kind in ("cone", "ellipsoid", "wedge", "mesh"):
            if ext_prims is None:
                from assets.primitives import Cone, Ellipsoid, TriangleMesh, Wedge
                ext_prims = (Cone, Ellipsoid, Wedge, TriangleMesh)
            ConeCls, EllipsoidCls, WedgeCls, MeshCls = ext_prims
            if kind == "cone":
                scene.add_object(
                    ConeCls(
                        center=item["center"],
                        radius_bottom=item["radius_bottom"],
                        radius_top=item.get("radius_top", 0.0),
                        height=item["height"],
                        density=item["density"],
                        axis=item.get("axis", [0.0, 0.0, 1.0]),
                        has_caps=item.get("has_caps", True),
                        name=item.get("name"),
                    )
                )
            elif kind == "ellipsoid":
                scene.add_object(
                    EllipsoidCls(
                        center=item["center"],
                        radii=item["radii"],
                        density=item["density"],
                        rotation=item.get("rotation"),
                        name=item.get("name"),
                    )
                )
            elif kind == "wedge":
                scene.add_object(
                    WedgeCls(
                        center=item["center"],
                        size=item["size"],
                        density=item["density"],
                        rotation=item.get("rotation"),
                        profile=item.get("profile", "gable"),
                        name=item.get("name"),
                    )
                )
            elif kind == "mesh":
                scene.add_object(
                    MeshCls(
                        mesh_path=item["mesh_path"],
                        center=item["center"],
                        scale=item.get("scale", 1.0),
                        rotation=item.get("rotation"),
                        density=item["density"],
                        shell_thickness=item.get("shell_thickness", 0.0),
                        name=item.get("name"),
                    )
                )

    s_cfg = cfg["sensor"]
    sensor = LidarProjectionModel(
        elevation_min=s_cfg["elevation_min"],
        elevation_max=s_cfg["elevation_max"],
        num_detectors=s_cfg["num_detectors"],
        num_azimuth=s_cfg["num_azimuth"],
        azimuth_min=s_cfg.get("azimuth_min", -180.0),
        azimuth_max=s_cfg.get("azimuth_max", 180.0),
        min_range=s_cfg.get("min_range", cfg.get("s_min", 0.05)),
        max_range=s_cfg.get("max_range", cfg.get("s_max", cfg.get("max_hit_range", 30.0))),
    )
    return scene, sensor, cfg


def build_scene(scene_type: str = "forest") -> Scene:
    """Factory for supported synthetic scenes ('forest', 'forest_trail', or 'room')."""
    if scene_type == "forest":
        return build_forest_scene()
    if scene_type == "forest_trail":
        return build_forest_trail_scene()
    if scene_type == "room":
        return build_default_room_scene()
    raise ValueError(
        f"Unknown scene_type '{scene_type}'. Expected 'forest', 'forest_trail', or 'room'."
    )


_WORKER_SCENE: Optional[Scene] = None
_WORKER_SENSOR: Optional[LidarProjectionModel] = None


def _init_pose_worker(scene: Scene, sensor: LidarProjectionModel) -> None:
    global _WORKER_SCENE, _WORKER_SENSOR
    _WORKER_SCENE = scene
    _WORKER_SENSOR = sensor


def _trace_pose_worker(
    task: Tuple[int, np.ndarray, np.ndarray, int, int, Optional[str]]
) -> Tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    i, pos, rot, samples_per_ray, pose_seed, scan_path = task
    assert _WORKER_SCENE is not None and _WORKER_SENSOR is not None
    pc = generate_point_cloud(
        sensor=_WORKER_SENSOR,
        scene=_WORKER_SCENE,
        sensor_position=pos,
        sensor_rotation=rot,
        method="sample",
        return_placement="volume",
        return_misses=True,
        samples_per_ray=samples_per_ray,
        random_seed=pose_seed,
    )
    rays_o = pc.rays_o.astype(np.float32)
    rays_d = pc.ray_directions.astype(np.float32)
    hit_ranges = pc.ranges.astype(np.float32)
    hit_masks = (pc.probabilities > 0.0).astype(np.float32)
    if scan_path is not None:
        np.savez_compressed(
            scan_path,
            rays_o=rays_o,
            rays_d=rays_d,
            hit_ranges=hit_ranges,
            hit_masks=hit_masks,
            sensor_position=pos.astype(np.float32),
            sensor_rotation=rot.astype(np.float32),
        )
    return i, rays_o, rays_d, hit_ranges, hit_masks


def generate_dataset(
    out_dir: Optional[Union[str, Path]] = None,
    scene_type: str = "forest",
    num_poses: Optional[int] = None,
    samples_per_ray: int = 4,
    orbit_radius: Optional[float] = None,
    orbit_height: float = 1.4,
    height_variation: float = 0.45,
    max_pitch_deg: float = 6.0,
    max_roll_deg: float = 6.0,
    num_detectors: int = 32,
    num_azimuth: int = 180,
    elev_min: float = -25.0,
    elev_max: float = 15.0,
    max_range: float = 30.0,
    seed: int = 42,
    workers: Optional[int] = None,
    save: bool = True,
) -> Dict[str, Any]:
    """Generates multi-view synthetic LiDAR scans, optionally saving them to disk."""
    samples_per_ray = int(samples_per_ray)
    if samples_per_ray < 1:
        raise ValueError(f"samples_per_ray must be >= 1, got {samples_per_ray}.")

    if out_dir is None:
        out_dir = "data_forest_trail" if scene_type == "forest_trail" else "data"
    if num_poses is None:
        num_poses = 144 if scene_type == "forest_trail" else 48
    if workers is None:
        workers = min(8, os.cpu_count() or 1)
    workers = max(1, min(int(workers), int(num_poses)))

    out_path = Path(out_dir)
    scans_dir = out_path / "scans"
    if save:
        scans_dir.mkdir(parents=True, exist_ok=True)
        for old_scan in scans_dir.glob("scan_*.npz"):
            old_scan.unlink()

    scene = build_scene(scene_type)
    sensor = LidarProjectionModel(
        elevation_min=elev_min,
        elevation_max=elev_max,
        num_detectors=num_detectors,
        num_azimuth=num_azimuth,
        max_range=max_range,
    )

    if scene_type == "forest_trail":
        trajectory_type = "path"
        positions, rotations = generate_path_poses(
            num_poses=num_poses,
            height=orbit_height,
            height_variation=height_variation,
            max_pitch_deg=max_pitch_deg,
            max_roll_deg=max_roll_deg,
            seed=seed,
        )
        arc_len = float(np.sum(np.linalg.norm(np.diff(positions[:, :2], axis=0), axis=1)))
        traj_desc = (
            f"path x=[{positions[0, 0]:.1f}m -> {positions[-1, 0]:.1f}m], len~{arc_len:.1f}m"
        )
    else:
        trajectory_type = "orbit"
        if orbit_radius is None:
            orbit_radius = 2.5 if scene_type == "forest" else 0.5
        positions, rotations = generate_orbit_poses(
            num_poses=num_poses,
            radius=orbit_radius,
            height=orbit_height,
            height_variation=height_variation,
            max_pitch_deg=max_pitch_deg,
            max_roll_deg=max_roll_deg,
            seed=seed,
        )
        traj_desc = f"orbit_r={orbit_radius:.2f}m"

    dest_msg = f" -> {out_path.resolve()}" if save else " (in-memory)"
    print(
        f"Generating {num_poses} poses x {samples_per_ray} sample(s)/ray of '{scene_type}' scene "
        f"({len(scene)} primitives, {sensor.total_rays:,} rays/scan, {traj_desc}, "
        f"z={orbit_height:.2f}+/-{height_variation:.2f}m, "
        f"pitch/roll=+/-{max_pitch_deg:.1f}/{max_roll_deg:.1f}deg, workers={workers}){dest_msg}"
    )

    tasks = [
        (
            i,
            positions[i],
            rotations[i],
            samples_per_ray,
            seed + i,
            str(scans_dir / f"scan_{i:03d}.npz") if save else None,
        )
        for i in range(num_poses)
    ]

    if workers > 1:
        with concurrent.futures.ProcessPoolExecutor(
            max_workers=workers,
            initializer=_init_pose_worker,
            initargs=(scene, sensor),
        ) as ex:
            pose_results = list(ex.map(_trace_pose_worker, tasks))
    else:
        _init_pose_worker(scene, sensor)
        pose_results = [_trace_pose_worker(t) for t in tasks]

    pose_results.sort(key=lambda item: item[0])
    all_rays_o = [r[1] for r in pose_results]
    all_rays_d = [r[2] for r in pose_results]
    all_hit_ranges = [r[3] for r in pose_results]
    all_hit_masks = [r[4] for r in pose_results]
    all_pose_indices = [np.full(len(r[1]), r[0], dtype=np.int32) for r in pose_results]

    rays_o_cat = np.concatenate(all_rays_o, axis=0)
    rays_d_cat = np.concatenate(all_rays_d, axis=0)
    hit_ranges_cat = np.concatenate(all_hit_ranges, axis=0)
    hit_masks_cat = np.concatenate(all_hit_masks, axis=0)
    pose_idx_cat = np.concatenate(all_pose_indices, axis=0)
    positions_f32 = positions.astype(np.float32)
    rotations_f32 = rotations.astype(np.float32)

    valid_hits = hit_masks_cat > 0.0
    max_hit = float(hit_ranges_cat[valid_hits].max()) if np.any(valid_hits) else 0.0

    config = {
        "scene_type": scene_type,
        "trajectory_type": trajectory_type,
        "num_poses": num_poses,
        "samples_per_ray": samples_per_ray,
        "orbit_radius": orbit_radius,
        "orbit_height": orbit_height,
        "height_variation": height_variation,
        "max_pitch_deg": max_pitch_deg,
        "max_roll_deg": max_roll_deg,
        "path_x_range": [float(positions[0, 0]), float(positions[-1, 0])] if trajectory_type == "path" else None,
        "total_rays": int(len(rays_o_cat)),
        "hit_rate": float(valid_hits.mean()),
        "max_hit_range": max_hit,
        "seed": seed,
        "sensor": {
            "elevation_min": sensor.elevation_min_deg,
            "elevation_max": sensor.elevation_max_deg,
            "num_detectors": sensor.num_detectors,
            "num_azimuth": sensor.num_azimuth,
            "azimuth_min": sensor.azimuth_min_deg,
            "azimuth_max": sensor.azimuth_max_deg,
            "min_range": sensor.min_range,
            "max_range": sensor.max_range,
        },
        "scene_objects": serialize_scene(scene),
    }

    if save:
        consolidated_path = out_path / "training_scans.npz"
        np.savez(
            consolidated_path,
            rays_o=rays_o_cat,
            rays_d=rays_d_cat,
            hit_ranges=hit_ranges_cat,
            hit_masks=hit_masks_cat,
            pose_indices=pose_idx_cat,
            sensor_positions=positions_f32,
            sensor_rotations=rotations_f32,
        )
        config_path = out_path / "scene_config.json"
        config_path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")

        print(
            f"Done! Saved {len(rays_o_cat):,} rays ({valid_hits.mean() * 100:.1f}% hits, "
            f"max hit range {max_hit:.2f}m)\n"
            f"  - Per-pose scans: {scans_dir} ({num_poses} files)\n"
            f"  - Consolidated:   {consolidated_path}\n"
            f"  - Scene config:   {config_path}"
        )
    else:
        print(
            f"Done! Generated {len(rays_o_cat):,} rays ({valid_hits.mean() * 100:.1f}% hits, "
            f"max hit range {max_hit:.2f}m)"
        )

    return {
        "scene": scene,
        "sensor": sensor,
        "rays_o": rays_o_cat,
        "rays_d": rays_d_cat,
        "hit_ranges": hit_ranges_cat,
        "hit_masks": hit_masks_cat,
        "pose_indices": pose_idx_cat,
        "positions": positions_f32,
        "rotations": rotations_f32,
        "config": config,
    }


def load_training_dataset(data_dir: Union[str, Path] = "data") -> Dict[str, Any]:
    """Loads consolidated scans, poses, Scene, and LidarProjectionModel from data_dir."""
    data_path = Path(data_dir)
    consolidated_path = data_path / "training_scans.npz"
    config_path = data_path / "scene_config.json"

    if not consolidated_path.exists():
        raise FileNotFoundError(
            f"Missing '{consolidated_path}'. Run generate_training_data.py first."
        )

    with np.load(consolidated_path) as data:
        rays_o = data["rays_o"].astype(np.float32)
        rays_d = data["rays_d"].astype(np.float32)
        hit_ranges = data["hit_ranges"].astype(np.float32)
        hit_masks = data["hit_masks"].astype(np.float32)
        pose_indices = data["pose_indices"].astype(np.int32) if "pose_indices" in data else None
        positions = data["sensor_positions"].astype(np.float32) if "sensor_positions" in data else None
        rotations = data["sensor_rotations"].astype(np.float32) if "sensor_rotations" in data else None

    if config_path.exists():
        scene, sensor, config = load_scene_from_config(config_path)
    else:
        scene = build_forest_scene()
        sensor = LidarProjectionModel(
            elevation_min=-25.0,
            elevation_max=15.0,
            num_detectors=32,
            num_azimuth=180,
            max_range=30.0,
        )
        config = {}

    return {
        "scene": scene,
        "sensor": sensor,
        "rays_o": rays_o,
        "rays_d": rays_d,
        "hit_ranges": hit_ranges,
        "hit_masks": hit_masks,
        "pose_indices": pose_indices,
        "positions": positions,
        "rotations": rotations,
        "config": config,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate synthetic multi-view LiDAR training scans into ./data/ (or ./data_forest_trail/)"
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default=None,
        help="Output directory for training scans (default: 'data' for forest/room, 'data_forest_trail' for forest_trail)",
    )
    parser.add_argument(
        "--scene",
        type=str,
        choices=["forest", "forest_trail", "room"],
        default="forest",
        help="Synthetic scene preset: 'forest' (clearing + cabin), 'forest_trail' (long narrow corridor path to cabin), or 'room' (legacy 10x10m box) (default: forest)",
    )
    parser.add_argument(
        "--num-poses",
        type=int,
        default=None,
        help="Number of sensor poses (default: 144 for forest_trail, 48 for forest/room)",
    )
    parser.add_argument(
        "--samples-per-ray",
        type=int,
        default=4,
        help="Number of independent stochastic return samples drawn per ray at each pose (default: 4)",
    )
    parser.add_argument(
        "--orbit-radius",
        type=float,
        default=None,
        help="Sensor orbit radius in meters (default: 2.5 for forest, 0.5 for room)",
    )
    parser.add_argument("--orbit-height", type=float, default=1.4, help="Base sensor height Z in meters (default: 1.4)")
    parser.add_argument("--height-variation", type=float, default=0.45, help="Max +/- Z height variation around orbit height in meters (default: 0.45)")
    parser.add_argument("--max-pitch", type=float, default=6.0, help="Max +/- random sensor pitch perturbation in degrees (default: 6.0)")
    parser.add_argument("--max-roll", type=float, default=6.0, help="Max +/- random sensor roll perturbation in degrees (default: 6.0)")
    parser.add_argument("--num-detectors", type=int, default=32, help="Vertical LiDAR channels (default: 32)")
    parser.add_argument("--num-azimuth", type=int, default=180, help="Azimuthal rays per rotation (default: 180)")
    parser.add_argument("--elev-min", type=float, default=-25.0, help="Minimum elevation angle in degrees (default: -25.0)")
    parser.add_argument("--elev-max", type=float, default=15.0, help="Maximum elevation angle in degrees (default: 15.0)")
    parser.add_argument("--max-range", type=float, default=30.0, help="Sensor max range in meters (default: 30.0)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for stochastic volumetric sampling (default: 42)")
    parser.add_argument(
        "--workers",
        type=int,
        default=None,
        help="Parallel CPU worker processes for pose raycasting (default: min(8, cpu_count))",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    generate_dataset(
        out_dir=args.out_dir,
        scene_type=args.scene,
        num_poses=args.num_poses,
        samples_per_ray=args.samples_per_ray,
        orbit_radius=args.orbit_radius,
        orbit_height=args.orbit_height,
        height_variation=args.height_variation,
        max_pitch_deg=args.max_pitch,
        max_roll_deg=args.max_roll,
        num_detectors=args.num_detectors,
        num_azimuth=args.num_azimuth,
        elev_min=args.elev_min,
        elev_max=args.elev_max,
        max_range=args.max_range,
        seed=args.seed,
        workers=args.workers,
        save=True,
    )


if __name__ == "__main__":
    main()
