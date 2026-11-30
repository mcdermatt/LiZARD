#!/usr/bin/env python3
"""
generate_pleasant_park_data.py
==============================
Generates a 1:1 scale synthetic multi-view LiDAR dataset of **Pleasant Park**
from Fortnite (Chapter 1 OG layout, 1 building tile = 5.12 m) and writes it in
the standard LiZARD dataset format (compatible with `train_live.py`,
`load_training_dataset`, and `HashSCKNetwork`).

Produces:
  - <out_dir>/scans/scan_000.npz ... scan_<N-1>.npz : Individual pose scans
  - <out_dir>/training_scans.npz                    : Consolidated training tensors
  - <out_dir>/scene_config.json                     : Full scene geometry & intrinsics
  - <out_dir>/pleasant_park_map.png                 : Top-down 1:1 blueprint & trajectory map

Scene highlights (1:1 metric scale, ~190m x 210m total footprint):
  - All 9 iconic perimeter structures with recessed semi-transparent glass windows
    (density=8.5 -> ~40% return / ~60% transmission into furnished rooms), sills,
    mullions, open doorways, pitched gable roofs (`Wedge`), chimneys & porches:
      1. NW Brick House (with west garage)
      2. N-Center Small House (with signature 3-pane front bay window & picket fence)
      3. NE Blue House (inside NE loop, with garage & red fire hydrant)
      4. E Pass 'N' Gas Station (canopy, 4 `gas_pump.obj`, glass storefront, dumpster)
      5. E Basement House (stone corner chimney, STOP sign, fenced rear garden)
      6. SE Modern House (inside SE loop, panoramic glass, cantilevered balcony)
      7. SW White House (repaired Broken House, backyard doghouse)
      8. W-Center Big Blue House (multi-gable dormer, south garage)
      9. W-North Double-Colored House (split roof, backyard doghouse)
  - Central Park & 2x2 tile Gazebo (`gazebo_roof.obj`), brick walkways, trimmed
    boxwood hedges, playground swing set, benches, picnic tables, North 5-space
    parking lot, and the iconic Reboot Van (`reboot_van_body.obj` + glass).
  - North-South Soccer Field (6x10.5 tiles) with 2 netted goals (`density=12.0`),
    4 multi-tier bleachers, West concession booth, 4 tall floodlights, chain-link
    backstops, soccer ball, and South 1x1 Storage/Bathroom shed.
  - 16 detailed `.obj` vehicles (sedans, pickup trucks, SUVs, Reboot Van) with
    semi-transparent cabin glass and interior seats.
  - Conical Fortnite pine trees (`Cone`), broadleaf shade trees (`Ellipsoid`),
    multi-lobe shrubs, trimmed hedges, wooden picket fences, mailboxes, hydrants,
    street lamps, and outer woodland ring.
"""

import argparse
import concurrent.futures
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from scipy.spatial.transform import Rotation as R

from assets import (
    TILE,
    Cone,
    Ellipsoid,
    TriangleMesh,
    Wedge,
    add_basement_house,
    add_big_blue_house,
    add_blue_house,
    add_brick_house,
    add_broadleaf_tree,
    add_chain_link_fence,
    add_doghouse,
    add_double_colored_house,
    add_dumpster,
    add_fire_hydrant,
    add_gas_station,
    add_gazebo,
    add_hedge_segment,
    add_mailbox,
    add_modern_house,
    add_park_bench,
    add_parking_wheel_stop,
    add_picket_fence,
    add_pickup_truck,
    add_picnic_table,
    add_pine_tree,
    add_reboot_van,
    add_sedan,
    add_shrub,
    add_small_house,
    add_soccer_field,
    add_stop_sign,
    add_street_lamp,
    add_suv,
    add_swing_set,
    add_trash_can,
    add_white_house,
)
from assets.build_meshes import MESH_DIR, build_all_meshes
from generate_training_data import serialize_scene
from synthetic_data_generation_utils import (
    Box,
    Cylinder,
    LidarProjectionModel,
    Scene,
    Sphere,
    compute_look_at_rotation,
    generate_point_cloud,
)


# ==============================================================================
# 1. 1:1 Pleasant Park Scene Builder
# ==============================================================================

# Rectangular exclusion zones (xmin, xmax, ymin, ymax) used to keep procedural
# trees & shrubs cleanly out of roads, houses, driveways, and the soccer pitch.
_CLEAR_ZONES: List[Tuple[float, float, float, float]] = [
    # Main roads (with sidewalk margins)
    (-65.0,  75.0,  46.0,  58.0),  # North Street
    (-35.0, -23.0, -61.0,  58.0),  # West Street + SW turnaround
    ( 23.0,  35.0, -68.0,  81.0),  # East Street + NE loop west leg
    (-50.0, -28.0, -35.5, -25.5),  # West cul-de-sac stub
    # NE sub-loop roads
    ( 24.0,  71.5,  72.5,  82.5),  # NE loop north leg
    ( 60.5,  71.5,  46.0,  82.5),  # NE loop east leg
    # SE sub-loop roads
    ( 24.0,  71.5, -35.5, -25.5),  # SE loop north leg
    ( 60.5,  71.5, -67.0, -25.5),  # SE loop east leg
    ( 24.0,  71.5, -67.0, -57.0),  # SE loop south leg
    # Central Park walkways, Gazebo plaza, North parking lot & Soccer Field
    (-11.5,  11.5,  11.5,  34.5),  # Gazebo plaza
    (-25.0,  25.0,  20.0,  26.0),  # E-W park walkway
    ( -3.5,   3.5,   3.5,  47.5),  # N-S park walkway
    (-22.0,  22.5,  38.0,  47.5),  # North park parking lot + Reboot Van
    (-23.0,  23.0, -54.0,   7.5),  # Soccer field + bleachers + backstops
    (-11.0,  -2.0, -61.5, -52.5),  # South Storage Shed
    # All 9 perimeter buildings + driveways
    (-61.0, -34.0,  59.0,  76.5),  # NW Brick House + garage + driveway
    (-14.5,   1.5,  59.5,  75.0),  # N-Center Small House
    ( 36.5,  58.5,  58.0,  73.5),  # NE Blue House + garage + driveway
    ( 34.0,  57.0,  11.5,  31.5),  # Pass 'N' Gas Station + canopy + rear yard
    ( 35.5,  58.0, -22.5,  -1.5),  # E Basement House + garage
    ( 36.5,  59.5, -56.5, -36.5),  # SE Modern House + driveway
    (-56.5, -36.5, -54.5, -36.5),  # SW White House
    (-60.5, -36.5, -24.5,  -2.0),  # W-Center Big Blue House + south garage
    (-57.5, -36.5,  12.5,  34.0),  # W-North Double-Colored House
]


def _in_clear_zone(x: float, y: float, pad: float = 0.0) -> bool:
    for x0, x1, y0, y1 in _CLEAR_ZONES:
        if (x0 - pad) <= x <= (x1 + pad) and (y0 - pad) <= y <= (y1 + pad):
            return True
    return False


def _add_roads_and_sidewalks(scene: Scene) -> None:
    """Adds ground terrain slab, raised concrete sidewalks, gazebo brick plaza,
    and paved park walkways so LiDAR captures true street curbs and elevation steps.
    """
    # 1. Master suburban ground plane (200m x 220m, top surface at Z = 0.0)
    scene.add_box(center=[4.0, 4.0, -0.25], size=[200.0, 220.0, 0.50], density=100.0, name="ground_terrain")

    # 2. Raised concrete sidewalks & curbs (Z = 0.0 .. 0.15m) framing the central block
    sw_h = 0.15
    # Central park north curb (broken at parking lot) & west/east curbs
    scene.add_box(center=[-23.8, -4.0, 0.5 * sw_h], size=[2.0, 102.0, sw_h], density=100.0, name="sidewalk_central_W")
    scene.add_box(center=[ 23.8, -4.0, 0.5 * sw_h], size=[2.0, 102.0, sw_h], density=100.0, name="sidewalk_central_E")
    scene.add_box(center=[  0.0, 46.8, 0.5 * sw_h], size=[49.6,  2.0, sw_h], density=100.0, name="sidewalk_central_N")
    # Outer street sidewalks (West houses, North houses, East Gas/Basement)
    scene.add_box(center=[-34.2,  8.0, 0.5 * sw_h], size=[2.0,  78.0, sw_h], density=100.0, name="sidewalk_outer_W_N")
    scene.add_box(center=[-34.2, -45.5, 0.5 * sw_h], size=[2.0, 22.0, sw_h], density=100.0, name="sidewalk_outer_W_S")
    scene.add_box(center=[ 34.2,  8.0, 0.5 * sw_h], size=[2.0,  78.0, sw_h], density=100.0, name="sidewalk_outer_E")
    scene.add_box(center=[-18.0, 57.2, 0.5 * sw_h], size=[86.0,  2.0, sw_h], density=100.0, name="sidewalk_outer_N")
    # Brick plaza around Gazebo & cross walkways (slightly raised 0.06m stone paving)
    scene.add_box(center=[0.0, 23.0, 0.03], size=[18.0, 18.0, 0.06], density=100.0, name="gazebo_brick_plaza")
    scene.add_box(center=[0.0, 23.0, 0.025], size=[47.0, 3.6, 0.05], density=100.0, name="park_walkway_EW")
    scene.add_box(center=[0.0, 24.5, 0.025], size=[3.6, 39.0, 0.05], density=100.0, name="park_walkway_NS")


def _add_central_park_features(scene: Scene, rng: np.random.Generator) -> None:
    """Populates the northern half of the central block: Gazebo, manicured hedges,
    trees, shrubs, benches, picnic tables, swing set, North parking lot & Reboot Van.
    """
    # 1. Iconic 2x2 tile Central Gazebo
    add_gazebo(scene, center_xy=(0.0, 23.0))

    # 2. Manicured Pleasant Park boxwood hedges bordering the park lawn & Gazebo plaza
    hedge_segments = [
        # Outer park lawn perimeter (broken at N/S/E/W walkways & parking lot)
        ((-21.5, 38.5), (-21.5, 25.8)),   # West-North border
        ((-21.5, 20.2), (-21.5,  8.0)),   # West-South border
        (( 21.5, 38.5), ( 21.5, 25.8)),   # East-North border
        (( 21.5, 20.2), ( 21.5,  8.0)),   # East-South border
        ((-21.5,  8.0), ( -2.8,  8.0)),   # South-West border (facing soccer field)
        ((  2.8,  8.0), ( 21.5,  8.0)),   # South-East border (facing soccer field)
        ((-21.5, 38.5), ( -3.0, 38.5)),   # North-West border (behind parking lot)
        ((  3.0, 38.5), ( 11.5, 38.5)),   # North-East border (leaving Reboot Van plaza open)
        # Inner Gazebo brick plaza L-shaped corner hedges
        ((-9.2, 32.0), (-2.6, 32.0)), ((-9.2, 32.0), (-9.2, 25.6)),
        (( 2.6, 32.0), ( 9.2, 32.0)), (( 9.2, 32.0), ( 9.2, 25.6)),
        ((-9.2, 14.0), (-2.6, 14.0)), ((-9.2, 14.0), (-9.2, 20.4)),
        (( 2.6, 14.0), ( 9.2, 14.0)), (( 9.2, 14.0), ( 9.2, 20.4)),
    ]
    for h_i, (p0, p1) in enumerate(hedge_segments):
        add_hedge_segment(scene, p0, p1, width=0.88, height=1.22, density=0.80,
                          name_prefix=f"park_hedge_{h_i + 1:02d}")

    # 3. Park quadrant broadleaf shade trees & ornamental corner shrubs
    park_trees = [
        # (xy, trunk_h, trunk_r, crown_r, kind)
        ((-16.2, 34.5), 4.4, 0.30, 2.7, "broadleaf"),
        ((-15.0, 28.0), 4.8, 0.32, 2.9, "broadleaf"),
        (( 15.8, 34.2), 4.6, 0.30, 2.8, "broadleaf"),
        (( 16.5, 28.2), 7.8, 0.24, 2.1, "pine"),
        ((-15.5, 16.5), 5.0, 0.34, 3.0, "broadleaf"),
        ((-17.5, 11.2), 8.2, 0.25, 2.2, "pine"),
        (( 15.2, 16.2), 4.7, 0.32, 2.8, "broadleaf"),
        (( 17.8, 11.4), 4.2, 0.28, 2.4, "broadleaf"),
    ]
    for t_i, (xy, th, tr, cr, kind) in enumerate(park_trees):
        if kind == "pine":
            add_pine_tree(scene, xy, height=th, base_radius=cr, trunk_radius=tr,
                          rng=rng, name_prefix=f"park_pine_{t_i + 1:02d}")
        else:
            add_broadleaf_tree(scene, xy, trunk_height=th, trunk_radius=tr, crown_radius=cr,
                               num_branches=4, rng=rng, name_prefix=f"park_tree_{t_i + 1:02d}")

    # Park shrubs tucked near trees & plaza corners
    park_shrubs = [
        (-19.5, 36.2, 0.95, 1.05), (-11.0, 35.8, 0.80, 0.90),
        ( 10.8, 35.8, 0.85, 0.95), ( 19.6, 35.5, 0.90, 1.00),
        (-19.6, 10.2, 0.95, 1.05), (-11.0, 10.0, 0.85, 0.90),
        ( 11.0, 10.0, 0.85, 0.95), ( 19.6, 10.2, 0.90, 1.00),
        ( -5.2, 35.5, 0.72, 0.82), (  5.2, 11.2, 0.78, 0.88),
    ]
    for s_i, (sx, sy, sr, sh) in enumerate(park_shrubs):
        add_shrub(scene, (sx, sy), radius=sr, height=sh, density=0.55, rng=rng,
                  name_prefix=f"park_shrub_{s_i + 1:02d}")

    # 4. Park benches, picnic tables, trash cans & playground swing set
    benches = [
        ((-6.4, 29.8), -45.0), (( 6.4, 29.8), -135.0),
        ((-6.4, 16.2),  45.0), (( 6.4, 16.2),  135.0),
        ((-12.5, 25.4), -90.0), ((12.5, 20.6),  90.0),
    ]
    for b_i, (bxy, byaw) in enumerate(benches):
        add_park_bench(scene, bxy, yaw_deg=byaw, base_z=0.06, name_prefix=f"park_bench_{b_i + 1}")

    add_picnic_table(scene, (13.2, 12.2), yaw_deg=0.0, name_prefix="park_picnic_SE")
    add_picnic_table(scene, (-12.8, 12.5), yaw_deg=90.0, name_prefix="park_picnic_SW")
    add_swing_set(scene, (-13.5, 32.8), yaw_deg=25.0, name_prefix="park_swings_NW")

    for tc_i, tc_xy in enumerate([(-2.8, 33.0), (2.8, 13.0), (-22.5, 25.2), (22.5, 20.8)]):
        add_trash_can(scene, tc_xy, base_z=0.06, name=f"park_trash_{tc_i + 1}")

    # 5. North 5-space parking lot wheel stops + Reboot Van at NE plaza corner
    for ws_i, ws_x in enumerate((-15.0, -11.5, -8.0, -4.5, 5.5)):
        add_parking_wheel_stop(scene, (ws_x, 40.3), yaw_deg=90.0, base_z=0.0, name=f"north_lot_stop_{ws_i + 1}")

    # Iconic Reboot Van parked at NE corner of central park plaza
    add_reboot_van(scene, center_xy=(16.2, 42.6), yaw_deg=180.0, base_z=0.0, name_prefix="reboot_van_NE")


def _add_all_houses_and_yards(scene: Scene, rng: np.random.Generator) -> None:
    """Places all 9 authentic Chapter 1 Pleasant Park houses/buildings plus their
    picket fences, mailboxes, hydrants, doghouses, yard shrubs, and yard trees.
    """
    # --- 1. NW Brick House (facing South toward North Street) ---
    add_brick_house(scene, center_xy=(-44.0, 68.0), yaw_deg=-90.0)
    add_picket_fence(scene, [(-35.8, 59.5), (-35.8, 76.0), (-58.5, 76.0), (-58.5, 63.0)],
                     name_prefix="picket_brick_NW")
    add_mailbox(scene, (-38.5, 57.5), yaw_deg=180.0, name="mailbox_brick_NW")

    # --- 2. N-Center Small House (facing South, with signature bay window & picket fence!) ---
    add_small_house(scene, center_xy=(-6.5, 67.8), yaw_deg=-90.0)
    add_picket_fence(scene, [(-13.8, 59.2), (-8.6, 59.2)], name_prefix="picket_small_N_frontW")
    add_picket_fence(scene, [(-5.4, 59.2), ( 0.8, 59.2), (0.8, 74.8), (-13.8, 74.8), (-13.8, 59.2)],
                     name_prefix="picket_small_N_wrap")
    add_mailbox(scene, (-3.2, 57.5), yaw_deg=180.0, name="mailbox_small_N")
    # Pine trees flanking Small House (directly matching official Pleasant Park screenshot!)
    add_pine_tree(scene, (-12.5, 61.5), height=6.4, base_radius=1.75, trunk_radius=0.20, rng=rng, name_prefix="small_house_pine_W")
    add_pine_tree(scene, ( -1.4, 62.0), height=5.8, base_radius=1.60, trunk_radius=0.18, rng=rng, name_prefix="small_house_pine_E")
    add_pine_tree(scene, ( -0.8, 71.5), height=8.2, base_radius=2.15, trunk_radius=0.24, rng=rng, name_prefix="small_house_pine_NE")
    add_shrub(scene, (-9.8, 61.6), radius=0.68, height=0.75, density=0.65, rng=rng, name_prefix="small_house_bay_shrub")

    # --- 3. NE Blue House (inside NE road loop, facing South) ---
    add_blue_house(scene, center_xy=(47.8, 66.2), yaw_deg=-90.0)
    add_picket_fence(scene, [(55.8, 59.2), (58.2, 59.2), (58.2, 72.2), (38.0, 72.2), (38.0, 62.5)],
                     name_prefix="picket_blue_NE")
    add_fire_hydrant(scene, (36.8, 57.2), yaw_deg=-90.0, base_z=0.15, name="fire_hydrant_blue_NE")
    add_mailbox(scene, (51.5, 57.5), yaw_deg=180.0, name="mailbox_blue_NE")

    # --- 4. East Pass 'N' Gas Station (facing West toward East Street) ---
    add_gas_station(scene, center_xy=(45.5, 21.5), yaw_deg=180.0)
    add_dumpster(scene, (54.2, 27.5), yaw_deg=0.0, name="gas_station_dumpster")
    add_chain_link_fence(scene, [(53.0, 14.0), (57.0, 14.0), (57.0, 29.8), (53.0, 29.8)],
                         height=2.30, name_prefix="gas_station_fence")
    add_trash_can(scene, (40.5, 13.8), name="gas_station_trash")

    # --- 5. East Basement House (facing West, with corner STOP sign & rear garden plot) ---
    add_basement_house(scene, center_xy=(46.5, -11.5), yaw_deg=180.0)
    add_stop_sign(scene, (34.0, 2.6), face_yaw_deg=180.0, base_z=0.15, name_prefix="stop_sign_basement_E")
    add_mailbox(scene, (34.4, -7.2), yaw_deg=90.0, name="mailbox_basement_E")
    # Fenced backyard garden behind Basement House
    add_picket_fence(scene, [(52.5, -19.5), (62.0, -19.5), (62.0, -4.0), (52.5, -4.0)],
                     name_prefix="picket_basement_garden_E")
    for g_i, (gx, gy) in enumerate([(55.5, -15.5), (58.5, -15.5), (55.5, -11.5), (58.5, -11.5), (55.5, -7.5), (58.5, -7.5)]):
        add_shrub(scene, (gx, gy), radius=0.65, height=0.62, density=0.68, rng=rng, name_prefix=f"garden_crop_E_{g_i + 1}")

    # --- 6. SE Modern House (inside SE loop, facing West) ---
    add_modern_house(scene, center_xy=(48.0, -46.5), yaw_deg=180.0)
    add_hedge_segment(scene, (38.0, -55.2), (57.5, -55.2), width=0.80, height=1.35, name_prefix="modern_hedge_S")
    add_hedge_segment(scene, (57.5, -55.2), (57.5, -37.5), width=0.80, height=1.35, name_prefix="modern_hedge_E")
    add_hedge_segment(scene, (38.0, -37.5), (57.5, -37.5), width=0.80, height=1.35, name_prefix="modern_hedge_N")
    add_mailbox(scene, (35.0, -42.0), yaw_deg=90.0, name="mailbox_modern_SE")

    # --- 7. SW White House (repaired Broken House, facing East) ---
    add_white_house(scene, center_xy=(-46.5, -45.5), yaw_deg=0.0)
    add_picket_fence(scene, [(-40.2, -53.8), (-58.0, -53.8), (-58.0, -37.2), (-40.2, -37.2)],
                     name_prefix="picket_white_SW")
    add_doghouse(scene, (-55.0, -48.0), yaw_deg=15.0, name="doghouse_white_SW")
    add_mailbox(scene, (-34.4, -41.2), yaw_deg=-90.0, name="mailbox_white_SW")

    # --- 8. W-Center Big Blue House (facing East, with south garage) ---
    add_big_blue_house(scene, center_xy=(-47.5, -11.5), yaw_deg=0.0)
    add_picket_fence(scene, [(-41.0, -1.8), (-59.5, -1.8), (-59.5, -24.5), (-52.0, -24.5)],
                     name_prefix="picket_big_blue_W")
    add_mailbox(scene, (-34.4, -6.5), yaw_deg=-90.0, name="mailbox_big_blue_W")

    # --- 9. W-North Double-Colored House (facing East, with backyard doghouse!) ---
    add_double_colored_house(scene, center_xy=(-46.5, 22.5), yaw_deg=0.0)
    add_picket_fence(scene, [(-40.5, 13.8), (-58.5, 13.8), (-58.5, 33.2), (-49.0, 33.2)],
                     name_prefix="picket_double_WN")
    add_doghouse(scene, (-55.5, 20.5), yaw_deg=-20.0, name="doghouse_double_WN")
    add_mailbox(scene, (-34.4, 27.5), yaw_deg=-90.0, name="mailbox_double_WN")
    add_fire_hydrant(scene, (-33.8, 45.8), yaw_deg=0.0, base_z=0.15, name="fire_hydrant_NW")

    # --- Foundation shrubs hugging house windows & porches across the neighborhood ---
    foundation_shrubs = [
        # Brick House NW
        (-40.2, 61.6), (-47.8, 61.6), (-36.0, 65.0), (-36.0, 71.0),
        # Blue House NE
        (43.2, 60.2), (52.5, 60.2), (55.4, 65.5),
        # Basement House E
        (40.2, -7.2), (40.2, -15.8), (45.0, -3.5),
        # Modern House SE
        (40.5, -40.2), (40.5, -52.8),
        # White House SW
        (-40.2, -41.0), (-40.2, -49.8), (-46.5, -39.2),
        # Big Blue House W
        (-40.6, -5.8), (-40.6, -17.2), (-46.5, -2.6),
        # Double-Colored House WN
        (-40.2, 17.8), (-40.2, 27.2), (-46.5, 14.8),
        # South Shed
        (-9.6, -56.9), (-3.4, -56.9),
    ]
    for fs_i, (fx, fy) in enumerate(foundation_shrubs):
        add_shrub(
            scene, (fx, fy),
            radius=float(rng.uniform(0.62, 0.92)),
            height=float(rng.uniform(0.70, 1.05)),
            density=float(rng.uniform(0.50, 0.72)),
            rng=rng,
            name_prefix=f"house_shrub_{fs_i + 1:02d}",
        )


def _add_vehicles(scene: Scene) -> None:
    """Places 16 iconic Pleasant Park vehicles (.obj body + semi-transparent glass +
    4 wheels + cabin interior) along driveways, parking lots, gas station, and streets,
    keeping the driving lane clear for the LiDAR sensor tour.
    """
    # North Park 5-space parking lot (head-in facing South toward park)
    add_sedan(scene,       (-15.0, 43.2), yaw_deg=-90.0, name_prefix="sedan_north_lot_1")
    add_suv(scene,         ( -8.0, 43.2), yaw_deg=-90.0, name_prefix="suv_north_lot_2")
    add_sedan(scene,       (  5.5, 43.2), yaw_deg=-90.0, name_prefix="sedan_north_lot_3")

    # Driveways & house fronts
    add_pickup_truck(scene, (-54.2, 59.5), yaw_deg=-90.0, name_prefix="pickup_brick_NW")
    add_sedan(scene,        ( 38.8, 59.5), yaw_deg=-90.0, name_prefix="sedan_blue_NE")
    add_sedan(scene,        ( 43.3, 21.5), yaw_deg= 90.0, name_prefix="sedan_gas_pump")
    add_pickup_truck(scene, ( 38.0, 23.0), yaw_deg=-90.0, name_prefix="pickup_gas_outer")
    add_pickup_truck(scene, ( 37.8, -19.5), yaw_deg=180.0, name_prefix="pickup_basement_E")
    add_suv(scene,          ( 39.2, -46.5), yaw_deg=180.0, name_prefix="suv_modern_SE")
    add_pickup_truck(scene, (-38.2, -21.5), yaw_deg=  0.0, name_prefix="pickup_big_blue_W")
    add_sedan(scene,        (-38.2,  31.2), yaw_deg=  0.0, name_prefix="sedan_double_WN")

    # Curbside / street-shoulder & SW turnaround parked vehicles (parked neatly at curbs)
    add_sedan(scene,        (-20.5, 55.2), yaw_deg=  0.0, name_prefix="sedan_north_st")
    add_suv(scene,          ( 16.5, 55.2), yaw_deg=180.0, name_prefix="suv_north_st")
    add_sedan(scene,        (-44.5, -28.0), yaw_deg=180.0, name_prefix="sedan_west_stub")
    add_suv(scene,          (-25.8, -54.0), yaw_deg= 90.0, name_prefix="suv_sw_lot")
    add_sedan(scene,        (-32.4, -52.5), yaw_deg=-90.0, name_prefix="sedan_sw_lot")
    add_sedan(scene,        ( 32.4, -22.5), yaw_deg= 90.0, name_prefix="sedan_east_st")


def _add_street_lamps(scene: Scene) -> None:
    """Places suburban street lamps along Pleasant Park's sidewalks."""
    lamps = [
        # North Street
        ((-23.5, 47.2),  90.0), (( -6.0, 47.2),  90.0), (( 12.0, 47.2),  90.0),
        ((-36.0, 56.8), -90.0), (( 22.0, 56.8), -90.0), (( 48.0, 56.8), -90.0),
        # West Street
        ((-23.8, 34.0), 180.0), ((-23.8,  8.0), 180.0), ((-23.8, -18.0), 180.0), ((-23.8, -42.0), 180.0),
        ((-34.2, -2.0),   0.0), ((-34.2, -36.0),  0.0),
        # East Street
        (( 23.8, 34.0),   0.0), (( 23.8,  8.0),   0.0), (( 23.8, -18.0),   0.0), (( 23.8, -42.0),   0.0),
        (( 34.2, 34.0), 180.0), (( 34.2, -24.0), 180.0),
        # NE & SE sub-loops
        (( 48.0, 73.2),  90.0), (( 60.8, 66.0),   0.0),
        (( 48.0, -35.8), 90.0), (( 60.8, -46.5),  0.0), (( 48.0, -57.2), -90.0),
    ]
    for i, (xy, yaw) in enumerate(lamps):
        add_street_lamp(scene, xy, arm_yaw_deg=yaw, base_z=0.15, name_prefix=f"street_lamp_{i + 1:02d}")


def _add_suburban_and_perimeter_foliage(scene: Scene, rng: np.random.Generator) -> None:
    """Adds residential yard trees, iconic Pleasant Park sidewalk trees, and the
    dense surrounding Fortnite pine/broadleaf woodland ring & understory shrubs.
    """
    placed_trunks: List[Tuple[float, float]] = []

    def can_place(x: float, y: float, min_sep: float = 4.6, pad: float = 1.6) -> bool:
        if abs(x) > 94.0 or y > 106.0 or y < -96.0:
            return False
        if _in_clear_zone(x, y, pad=pad):
            return False
        for ox, oy in placed_trunks:
            if np.hypot(x - ox, y - oy) < min_sep:
                return False
        return True

    tree_id = 0

    # 1. Hand-placed signature yard & neighborhood shade trees
    yard_trees = [
        # Behind & between North houses
        (-26.5, 65.0, "broadleaf", 4.8, 2.8), (-22.0, 72.5, "pine",      8.8, 2.2),
        ( 10.5, 65.0, "broadleaf", 5.0, 3.0), ( 17.5, 71.0, "pine",      9.4, 2.3),
        ( 17.0, 62.5, "broadleaf", 4.4, 2.5), (-56.0, 78.5, "pine",      9.2, 2.3),
        (-38.0, 80.5, "pine",      8.6, 2.1), ( -6.5, 80.5, "pine",      9.6, 2.4),
        # Between West houses
        (-45.5, 40.5, "broadleaf", 5.0, 2.9), (-56.5, 40.0, "pine",      8.5, 2.2),
        (-46.5,  5.0, "broadleaf", 4.6, 2.7), (-57.0,  5.5, "pine",      9.0, 2.3),
        (-56.5, -28.0,"broadleaf", 4.8, 2.8), (-56.0, -56.5,"pine",      8.8, 2.2),
        # Around East houses & Gas Station
        ( 46.5, 38.5, "broadleaf", 4.6, 2.7), ( 56.5, 37.5, "pine",      9.2, 2.3),
        ( 59.5,  5.5, "broadleaf", 4.8, 2.8), ( 45.0,  5.8, "broadleaf", 4.2, 2.4),
        ( 65.5, -11.5,"pine",      9.0, 2.2), ( 63.0, -20.5,"broadleaf", 4.8, 2.7),
        # South of Soccer Field (around South Storage Shed)
        (-16.5, -59.0,"broadleaf", 4.8, 2.8), (  7.5, -58.5,"broadleaf", 5.0, 3.0),
        ( 16.5, -60.0,"pine",      8.8, 2.2), (  0.5, -65.5,"pine",      9.5, 2.4),
        (-13.5, -67.0,"pine",      8.5, 2.1),
    ]
    for tx, ty, kind, h_val, r_val in yard_trees:
        if not can_place(tx, ty, min_sep=3.8, pad=0.8):
            continue
        tree_id += 1
        placed_trunks.append((tx, ty))
        if kind == "pine":
            add_pine_tree(scene, (tx, ty), height=h_val, base_radius=r_val, trunk_radius=0.25,
                          rng=rng, name_prefix=f"yard_pine_{tree_id:03d}")
        else:
            add_broadleaf_tree(scene, (tx, ty), trunk_height=h_val, trunk_radius=0.30, crown_radius=r_val,
                               num_branches=4, rng=rng, name_prefix=f"yard_tree_{tree_id:03d}")

    # 2. Outer Pleasant Park woodland perimeter ring (classic Fortnite pine & broadleaf forest edge)
    ring_candidates: List[Tuple[float, float]] = []
    # North edge ridge
    for x in np.linspace(-82.0, 86.0, 22):
        for y in (84.0, 92.5):
            ring_candidates.append((float(x + rng.uniform(-2.0, 2.0)), float(y + rng.uniform(-2.0, 2.0))))
    # South edge woodland
    for x in np.linspace(-80.0, 84.0, 20):
        for y in (-72.0, -82.0):
            ring_candidates.append((float(x + rng.uniform(-2.2, 2.2)), float(y + rng.uniform(-2.2, 2.2))))
    # West edge woodland
    for y in np.linspace(-65.0, 80.0, 18):
        for x in (-67.0, -77.5):
            ring_candidates.append((float(x + rng.uniform(-2.2, 2.2)), float(y + rng.uniform(-2.2, 2.2))))
    # East edge woodland
    for y in np.linspace(-65.0, 80.0, 18):
        for x in (76.0, 85.5):
            ring_candidates.append((float(x + rng.uniform(-2.2, 2.2)), float(y + rng.uniform(-2.2, 2.2))))

    for tx, ty in ring_candidates:
        if not can_place(tx, ty, min_sep=5.8, pad=2.0):
            continue
        tree_id += 1
        placed_trunks.append((tx, ty))
        if rng.random() < 0.62:
            add_pine_tree(
                scene, (tx, ty),
                height=float(rng.uniform(7.5, 11.8)),
                base_radius=float(rng.uniform(1.95, 2.85)),
                trunk_radius=float(rng.uniform(0.22, 0.34)),
                num_tiers=int(rng.choice([4, 5])),
                foliage_density=float(rng.uniform(0.30, 0.42)),
                rng=rng,
                name_prefix=f"rim_pine_{tree_id:03d}",
            )
        else:
            add_broadleaf_tree(
                scene, (tx, ty),
                trunk_height=float(rng.uniform(4.4, 6.4)),
                trunk_radius=float(rng.uniform(0.28, 0.42)),
                crown_radius=float(rng.uniform(2.3, 3.3)),
                num_branches=int(rng.choice([3, 4])),
                foliage_density=float(rng.uniform(0.22, 0.32)),
                rng=rng,
                name_prefix=f"rim_tree_{tree_id:03d}",
            )

    # 3. Scattered natural yard & perimeter bushes/shrubs (classic Fortnite round bushes!)
    shrub_id = 0
    for _ in range(95):
        sx = float(rng.uniform(-80.0, 84.0))
        sy = float(rng.uniform(-76.0, 92.0))
        if _in_clear_zone(sx, sy, pad=1.2):
            continue
        shrub_id += 1
        add_shrub(
            scene, (sx, sy),
            radius=float(rng.uniform(0.70, 1.30)),
            height=float(rng.uniform(0.80, 1.35)),
            density=float(rng.uniform(0.42, 0.68)),
            num_lobes=int(rng.choice([2, 3])),
            rng=rng,
            name_prefix=f"suburban_shrub_{shrub_id:03d}",
        )


def build_pleasant_park_scene(seed: int = 2026) -> Scene:
    """Builds the complete 1:1 scale replica of Fortnite's Pleasant Park (Chapter 1 OG)."""
    # Ensure all .obj mesh assets exist in assets/meshes/
    if not (MESH_DIR / "sedan_body.obj").is_file() or not (MESH_DIR / "gazebo_roof.obj").is_file():
        build_all_meshes()

    scene = Scene()
    rng = np.random.default_rng(seed)

    # 1. Ground terrain, raised sidewalks, Gazebo brick plaza & walkways
    _add_roads_and_sidewalks(scene)

    # 2. Central Park: Gazebo, hedges, shade trees, benches, swing set, parking & Reboot Van
    _add_central_park_features(scene, rng)

    # 3. Central South Soccer Field: netted goals, soccer ball, 4 bleachers, booth, floodlights, shed
    add_soccer_field(scene, center_xy=(0.0, -23.0))

    # 4. All 9 iconic perimeter houses & Pass 'N' Gas Station + yards, fences, props
    _add_all_houses_and_yards(scene, rng)

    # 5. All 16 parked vehicles (sedans, pickups, SUVs) along lots, driveways & curbs
    _add_vehicles(scene)

    # 6. Suburban street lamps
    _add_street_lamps(scene)

    # 7. Yard trees, perimeter pine/broadleaf woodland ring & scattered bushes
    _add_suburban_and_perimeter_foliage(scene, rng)

    return scene


# ==============================================================================
# 2. Multi-Loop Collision-Free LiDAR Tour Trajectory
# ==============================================================================

def _get_tour_waypoints(trajectory: str = "full_tour") -> List[Tuple[float, float]]:
    """Returns 2D (x, y) waypoints tracing Pleasant Park's real street lanes,
    NE & SE sub-loops, Gazebo brick walkways, and Soccer Field without colliding
    with any parked vehicles, buildings, fences, or trees.
    """
    street_loop = [
        (-29.0,  52.0),  # NW intersection
        ( 29.0,  52.0),  # NE intersection (passing North parking & Small House)
        ( 29.0,  77.0),  # NE loop north-west corner
        ( 65.5,  77.0),  # NE loop north-east corner (behind Blue House)
        ( 65.5,  52.0),  # NE loop south-east corner
        ( 29.0,  52.0),  # Back onto East Street
        ( 29.0,  21.5),  # Passing Pass 'N' Gas Station
        ( 29.0, -11.5),  # Passing Basement House & STOP sign
        ( 29.0, -30.5),  # SE loop north entry
        ( 65.5, -30.5),  # SE loop north-east corner (north of Modern House)
        ( 65.5, -61.5),  # SE loop south-east corner
        ( 29.0, -61.5),  # SE loop south-west corner
        ( 29.0, -30.5),  # Back onto East Street
        ( 29.0,  23.0),  # Approach East park walkway
    ]
    park_and_soccer = [
        ( 23.0,  23.0),  # East park walkway entry
        ( 12.2,  23.0),  # East edge of Gazebo plaza
        ( 12.2,  35.0),  # NE Gazebo corner (near Reboot Van!)
        (  0.0,  35.0),  # North Gazebo walkway
        (-12.2,  35.0),  # NW Gazebo corner (near swing set)
        (-12.2,  11.0),  # SW Gazebo corner
        (  0.0,  11.0),  # South Gazebo walkway
        (  5.6,   8.2),  # Skirt East of North Soccer Goal (clear of net & backstop)
        (  5.6,   2.5),  # Enter Soccer Field cleanly beside North Goal
        (  8.5,  -4.0),  # East side of Soccer Field (scanning East bleachers & North goal)
        (  8.5, -42.0),  # South-East pitch (scanning South goal)
        ( -8.5, -42.0),  # South-West pitch
        ( -8.5,  -4.0),  # North-West pitch (scanning West bleachers & concession booth)
        (  0.0, -23.0),  # Center circle (passing soccer ball)
        ( -5.6, -45.0),  # Approach South exit West of South Soccer Goal
        ( -5.6, -53.2),  # Exit Soccer Field cleanly beside South Goal
        (-13.5, -54.5),  # Pass South Storage Shed
        (-29.0, -56.0),  # Arrive at SW turnaround
    ]
    west_street_return = [
        (-29.0, -45.5),  # Pass SW White House
        (-29.0, -31.5),  # West cul-de-sac entrance
        (-39.5, -31.5),  # Dip into West cul-de-sac stub (clear of parked sedan at y=-28)
        (-29.0, -31.5),  # Back onto West Street
        (-29.0, -11.5),  # Pass W-Center Big Blue House
        (-29.0,  22.5),  # Pass W-North Double-Colored House
        (-29.0,  52.0),  # Return to NW intersection
    ]

    if trajectory == "street_loop":
        return street_loop + [(-29.0, 52.0)] + west_street_return
    if trajectory == "park_and_soccer":
        return park_and_soccer
    if trajectory == "full_tour":
        return street_loop + park_and_soccer + west_street_return
    raise ValueError(f"Unknown trajectory '{trajectory}'. Choose 'full_tour', 'street_loop', or 'park_and_soccer'.")


def generate_pleasant_park_poses(
    num_poses: int = 220,
    trajectory: str = "full_tour",
    height: float = 1.65,
    height_variation: float = 0.35,
    max_pitch_deg: float = 5.0,
    max_roll_deg: float = 4.0,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Samples `num_poses` sensor poses at equal arc-length intervals along the
    Pleasant Park tour polyline, with gentle vertical wave & roll/pitch jitter
    so vertical LiDAR rings interleave cleanly across houses, windows & foliage.
    """
    rng = np.random.default_rng(seed)
    wps = np.asarray(_get_tour_waypoints(trajectory), dtype=np.float64)

    # Subdivide polyline densely for smooth equal arc-length resampling
    seg_vecs = np.diff(wps, axis=0)
    seg_lens = np.linalg.norm(seg_vecs, axis=1)
    cum_s = np.concatenate([[0.0], np.cumsum(seg_lens)])
    total_len = float(cum_s[-1])

    target_s = np.linspace(0.0, total_len, num_poses, endpoint=False)
    xs = np.interp(target_s, cum_s, wps[:, 0])
    ys = np.interp(target_s, cum_s, wps[:, 1])

    positions: List[np.ndarray] = []
    rotations: List[np.ndarray] = []

    for idx, arc_s in enumerate(target_s):
        frac = float(arc_s / max(total_len, 1e-6))
        x = float(xs[idx])
        y = float(ys[idx])

        # Gentle vertical wave (1.3m to 2.0m) so beams sample both under-eave windows & road curbs
        if height_variation > 0.0:
            dz = height_variation * (0.65 * np.sin(2.0 * np.pi * 12.0 * frac) + 0.35 * rng.uniform(-1.0, 1.0))
        else:
            dz = 0.0
        z = max(0.80, float(height + dz))
        pos = np.array([x, y, z], dtype=np.float64)

        # Look ahead 4.0m along the tour path
        look_s = (arc_s + 4.0) % total_len
        x_look = float(np.interp(look_s, cum_s, wps[:, 0]))
        y_look = float(np.interp(look_s, cum_s, wps[:, 1]))
        if np.hypot(x_look - x, y_look - y) < 0.25:
            x_look = x + 1.0
        rot = compute_look_at_rotation(eye=pos, target=[x_look, y_look, height])

        if max_roll_deg > 0.0 or max_pitch_deg > 0.0:
            roll_deg = rng.uniform(-max_roll_deg, max_roll_deg) if max_roll_deg > 0.0 else 0.0
            pitch_deg = rng.uniform(-max_pitch_deg, max_pitch_deg) if max_pitch_deg > 0.0 else 0.0
            rot = rot @ R.from_euler("xy", [roll_deg, pitch_deg], degrees=True).as_matrix()

        positions.append(pos)
        rotations.append(rot)

    return np.array(positions), np.array(rotations), total_len


# ==============================================================================
# 3. Diagnostic Top-Down Map Renderer
# ==============================================================================

def save_topdown_map_png(
    scene: Scene,
    positions: np.ndarray,
    out_path: Path,
) -> None:
    """Renders a crisp top-down 1:1 blueprint PNG of Pleasant Park showing every
    house, window, vehicle, tree, shrub, hedge, Gazebo, Soccer Field, and the
    LiDAR sensor trajectory.
    """
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.patches import Circle, Polygon, Rectangle
    except ImportError:
        return

    fig, ax = plt.subplots(figsize=(11, 12), dpi=160)
    ax.set_facecolor("#243b24")

    # Draw roads subtly beneath objects for visual orientation
    road_rects = [
        (-64, 47.8, 138, 8.4),      # North St
        (-33.2, -59.5, 8.4, 115.7), # West St
        ( 24.8, -66.0, 8.4, 146.0), # East St + NE west leg
        (-48.0, -34.7, 19.0, 8.4),  # West cul-de-sac
        ( 24.8,  72.8, 45.0, 8.4),  # NE loop north
        ( 61.3,  47.8,  8.4, 33.4), # NE loop east
        ( 24.8, -34.7, 45.0, 8.4),  # SE loop north
        ( 61.3, -65.7,  8.4, 39.4), # SE loop east
        ( 24.8, -65.7, 45.0, 8.4),  # SE loop south
        (-20.0,  39.5, 39.5, 8.5),  # North park parking lot
    ]
    for rx, ry, rw, rh in road_rects:
        ax.add_patch(Rectangle((rx, ry), rw, rh, facecolor="#3a3f47", edgecolor="none", zorder=1))

    # Soccer pitch turf highlight
    ax.add_patch(Rectangle((-15.36, -49.88), 30.72, 53.76, facecolor="#2e7d32", edgecolor="#e2e8f0", linewidth=1.2, zorder=1.5))
    ax.plot([-15.36, 15.36], [-23.0, -23.0], color="#e2e8f0", lw=1.0, zorder=1.6)
    ax.add_patch(Circle((0.0, -23.0), 4.8, facecolor="none", edgecolor="#e2e8f0", lw=1.0, zorder=1.6))

    # Plot scene objects by semantic category
    for obj in scene.objects:
        name = (obj.name or "").lower()
        if "ground_terrain" in name:
            continue
        if isinstance(obj, Box):
            if "sidewalk" in name or "plaza" in name or "walkway" in name:
                col, alpha, zord = "#94a3b8", 0.45, 2.0
            elif "window" in name or "glass" in name:
                col, alpha, zord = "#38bdf8", 0.90, 6.0
            elif "hedge" in name or "shrub" in name or "bush" in name:
                col, alpha, zord = "#16a34a", 0.80, 4.0
            elif "roof" in name or "canopy" in name:
                col, alpha, zord = "#b45309", 0.55, 5.0
            elif "fence" in name or "picket" in name:
                col, alpha, zord = "#cbd5e1", 0.70, 4.5
            else:
                col, alpha, zord = "#64748b", 0.65, 3.5
            hx, hy = 0.5 * obj.size[0], 0.5 * obj.size[1]
            corners = np.array([[-hx, -hy, 0], [hx, -hy, 0], [hx, hy, 0], [-hx, hy, 0]], dtype=np.float64)
            cw = corners @ obj.rotation.T + obj.center[None, :]
            ax.add_patch(Polygon(cw[:, :2], closed=True, facecolor=col, edgecolor="none", alpha=alpha, zorder=zord))
        elif isinstance(obj, Cone):
            if "pine_foliage" in name:
                ax.add_patch(Circle(obj.center[:2], obj.radius_bottom, facecolor="#15803d", edgecolor="#052e16", lw=0.3, alpha=0.45, zorder=5.2))
        elif isinstance(obj, Ellipsoid):
            if "crown" in name or "foliage" in name:
                r = 0.5 * (obj.radii[0] + obj.radii[1])
                ax.add_patch(Circle(obj.center[:2], r, facecolor="#22c55e", edgecolor="#14532d", lw=0.3, alpha=0.38, zorder=5.3))
            elif "bush" in name or "shrub" in name:
                r = 0.5 * (obj.radii[0] + obj.radii[1])
                ax.add_patch(Circle(obj.center[:2], r, facecolor="#4ade80", edgecolor="none", alpha=0.55, zorder=4.2))
        elif isinstance(obj, TriangleMesh):
            if "window" in name or "glass" in name:
                continue
            if "reboot_van" in name:
                col, zord = "#3b82f6", 7.0
            elif any(v in name for v in ("sedan", "pickup", "suv")):
                col, zord = "#ef4444", 7.0
            elif "gazebo_roof" in name:
                col, zord = "#d97706", 6.5
            else:
                col, zord = "#facc15", 6.8
            mn, mx = obj.world_aabb_min, obj.world_aabb_max
            ax.add_patch(Rectangle((mn[0], mn[1]), mx[0] - mn[0], mx[1] - mn[1], facecolor=col, edgecolor="#111827", lw=0.6, alpha=0.9, zorder=zord))

    # Plot LiDAR tour trajectory & poses
    ax.plot(positions[:, 0], positions[:, 1], color="#facc15", lw=1.8, alpha=0.9, label=f"LiDAR Tour ({len(positions)} poses)", zorder=8.0)
    ax.scatter(positions[::5, 0], positions[::5, 1], s=10, color="#fef08a", edgecolors="#713f12", lw=0.4, zorder=8.5)

    # Landmark annotations
    labels = [
        (-44.0, 68.0, "Brick House\n(NW)"),
        ( -6.5, 67.8, "Small House\n(Bay Window)"),
        ( 47.8, 66.2, "Blue House\n(NE Loop)"),
        ( 45.5, 21.5, "Pass 'N' Gas"),
        ( 46.5,-11.5, "Basement\nHouse"),
        ( 48.0,-46.5, "Modern House\n(SE Loop)"),
        (-46.5,-45.5, "White House\n(SW)"),
        (-47.5,-11.5, "Big Blue\nHouse"),
        (-46.5, 22.5, "Double-Colored\nHouse"),
        (  0.0, 23.0, "GAZEBO"),
        ( 16.2, 46.0, "Reboot Van"),
        (  0.0,-23.0, "SOCCER FIELD"),
        ( -6.5,-56.9, "Shed"),
    ]
    for lx, ly, txt in labels:
        ax.text(lx, ly, txt, color="white", fontsize=7.5, fontweight="bold", ha="center", va="center",
                bbox=dict(boxstyle="round,pad=0.2", facecolor="#0f172a", alpha=0.72, edgecolor="none"), zorder=9.5)

    ax.set_xlim(-92, 95)
    ax.set_ylim(-88, 98)
    ax.set_aspect("equal")
    ax.set_xlabel("East X (meters)", color="#0f172a")
    ax.set_ylabel("North Y (meters)", color="#0f172a")
    ax.set_title("Fortnite Pleasant Park — 1:1 Scale LiDAR Scene Blueprint (1 Tile = 5.12m)", fontsize=12, fontweight="bold")
    ax.legend(loc="lower left", fontsize=8)
    ax.grid(True, color="#ffffff", alpha=0.08, linestyle="--")
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


# ==============================================================================
# 4. Parallel Multiprocessing Dataset Generation
# ==============================================================================

_PP_SCENE: Optional[Scene] = None
_PP_SENSOR: Optional[LidarProjectionModel] = None


def _init_pp_worker(scene: Scene, sensor: LidarProjectionModel) -> None:
    global _PP_SCENE, _PP_SENSOR
    _PP_SCENE = scene
    _PP_SENSOR = sensor


def _trace_pp_pose(
    task: Tuple[int, np.ndarray, np.ndarray, int, int, Optional[str]]
) -> Tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    i, pos, rot, samples_per_ray, pose_seed, scan_path = task
    assert _PP_SCENE is not None and _PP_SENSOR is not None
    pc = generate_point_cloud(
        sensor=_PP_SENSOR,
        scene=_PP_SCENE,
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


def generate_pleasant_park_dataset(
    out_dir: Union[str, Path] = "data_pleasant_park",
    trajectory: str = "full_tour",
    num_poses: int = 220,
    samples_per_ray: int = 4,
    sensor_height: float = 1.65,
    height_variation: float = 0.35,
    max_pitch_deg: float = 5.0,
    max_roll_deg: float = 4.0,
    num_detectors: int = 32,
    num_azimuth: int = 180,
    elev_min: float = -25.0,
    elev_max: float = 20.0,
    max_range: float = 45.0,
    seed: int = 42,
    workers: Optional[int] = None,
    save: bool = True,
) -> Dict[str, Any]:
    """Builds the 1:1 Pleasant Park scene and generates multi-view synthetic LiDAR scans."""
    samples_per_ray = int(samples_per_ray)
    if samples_per_ray < 1:
        raise ValueError(f"samples_per_ray must be >= 1, got {samples_per_ray}.")

    if workers is None:
        workers = min(8, os.cpu_count() or 1)
    workers = max(1, min(int(workers), int(num_poses)))

    out_path = Path(out_dir)
    scans_dir = out_path / "scans"
    if save:
        scans_dir.mkdir(parents=True, exist_ok=True)
        for old_scan in scans_dir.glob("scan_*.npz"):
            old_scan.unlink()

    scene = build_pleasant_park_scene(seed=seed)
    sensor = LidarProjectionModel(
        elevation_min=elev_min,
        elevation_max=elev_max,
        num_detectors=num_detectors,
        num_azimuth=num_azimuth,
        max_range=max_range,
    )
    positions, rotations, tour_len = generate_pleasant_park_poses(
        num_poses=num_poses,
        trajectory=trajectory,
        height=sensor_height,
        height_variation=height_variation,
        max_pitch_deg=max_pitch_deg,
        max_roll_deg=max_roll_deg,
        seed=seed,
    )

    # Primitive breakdown for informative logging
    type_counts: Dict[str, int] = {}
    for obj in scene.objects:
        t_name = obj.__class__.__name__
        type_counts[t_name] = type_counts.get(t_name, 0) + 1
    breakdown = ", ".join(f"{k}={v}" for k, v in sorted(type_counts.items()))

    dest_msg = f" -> {out_path.resolve()}" if save else " (in-memory)"
    print(
        f"Generating Pleasant Park (1:1 Fortnite OG): {num_poses} poses x {samples_per_ray} sample(s)/ray\n"
        f"  Scene primitives ({len(scene):,} total): {breakdown}\n"
        f"  Trajectory: '{trajectory}' (~{tour_len:.1f}m), {sensor.total_rays:,} rays/scan, "
        f"max_range={max_range:.1f}m, workers={workers}{dest_msg}",
        flush=True,
    )

    if save:
        map_png = out_path / "pleasant_park_map.png"
        save_topdown_map_png(scene, positions, map_png)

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
            initializer=_init_pp_worker,
            initargs=(scene, sensor),
        ) as ex:
            pose_results = list(ex.map(_trace_pp_pose, tasks))
    else:
        _init_pp_worker(scene, sensor)
        pose_results = [_trace_pp_pose(t) for t in tasks]

    pose_results.sort(key=lambda item: item[0])
    rays_o_cat = np.concatenate([r[1] for r in pose_results], axis=0)
    rays_d_cat = np.concatenate([r[2] for r in pose_results], axis=0)
    hit_ranges_cat = np.concatenate([r[3] for r in pose_results], axis=0)
    hit_masks_cat = np.concatenate([r[4] for r in pose_results], axis=0)
    pose_idx_cat = np.concatenate([np.full(len(r[1]), r[0], dtype=np.int32) for r in pose_results], axis=0)
    positions_f32 = positions.astype(np.float32)
    rotations_f32 = rotations.astype(np.float32)

    valid_hits = hit_masks_cat > 0.0
    max_hit = float(hit_ranges_cat[valid_hits].max()) if np.any(valid_hits) else 0.0

    config = {
        "scene_type": "pleasant_park",
        "scale_tile_meters": TILE,
        "trajectory_type": trajectory,
        "tour_length_m": round(tour_len, 2),
        "num_poses": num_poses,
        "samples_per_ray": samples_per_ray,
        "orbit_height": sensor_height,
        "height_variation": height_variation,
        "max_pitch_deg": max_pitch_deg,
        "max_roll_deg": max_roll_deg,
        "total_rays": int(len(rays_o_cat)),
        "hit_rate": float(valid_hits.mean()),
        "max_hit_range": max_hit,
        "seed": seed,
        "primitive_counts": type_counts,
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
            f"  - Scene config:   {config_path}\n"
            f"  - Top-down map:   {out_path / 'pleasant_park_map.png'}",
            flush=True,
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate 1:1 scale Fortnite Pleasant Park synthetic LiDAR training scans"
    )
    parser.add_argument("--out-dir", type=str, default="data_pleasant_park",
                        help="Output directory (default: data_pleasant_park)")
    parser.add_argument("--trajectory", type=str, choices=["full_tour", "street_loop", "park_and_soccer"],
                        default="full_tour", help="Sensor tour route (default: full_tour)")
    parser.add_argument("--num-poses", type=int, default=220,
                        help="Number of LiDAR poses along the tour (default: 220)")
    parser.add_argument("--samples-per-ray", type=int, default=4,
                        help="Independent stochastic volumetric samples per ray (default: 4)")
    parser.add_argument("--sensor-height", type=float, default=1.65,
                        help="Base LiDAR mount height Z in meters (default: 1.65)")
    parser.add_argument("--height-variation", type=float, default=0.35,
                        help="Max +/- Z height variation in meters (default: 0.35)")
    parser.add_argument("--max-pitch", type=float, default=5.0,
                        help="Max +/- pitch perturbation in degrees (default: 5.0)")
    parser.add_argument("--max-roll", type=float, default=4.0,
                        help="Max +/- roll perturbation in degrees (default: 4.0)")
    parser.add_argument("--num-detectors", type=int, default=32,
                        help="Vertical LiDAR channels (default: 32)")
    parser.add_argument("--num-azimuth", type=int, default=180,
                        help="Azimuthal rays per rotation (default: 180)")
    parser.add_argument("--elev-min", type=float, default=-25.0,
                        help="Minimum elevation angle in degrees (default: -25.0)")
    parser.add_argument("--elev-max", type=float, default=20.0,
                        help="Maximum elevation angle in degrees (default: 20.0)")
    parser.add_argument("--max-range", type=float, default=45.0,
                        help="Sensor max range in meters (default: 45.0)")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed (default: 42)")
    parser.add_argument("--workers", type=int, default=None,
                        help="Parallel CPU workers (default: min(8, cpu_count))")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    generate_pleasant_park_dataset(
        out_dir=args.out_dir,
        trajectory=args.trajectory,
        num_poses=args.num_poses,
        samples_per_ray=args.samples_per_ray,
        sensor_height=args.sensor_height,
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
