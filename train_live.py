#!/usr/bin/env python3
"""
train_live.py
=============
Executable live-training script with a real-time interactive Three.js 3D viewer
in your web browser.

Defaults to HashSCKNetwork (Instant-NGP Triton 3D Hash Grid), trains at 100%
native GPU speed on the main process, and serves live novel-view 360-degree
point cloud renders over a lightweight stdlib HTTP server (zero extra packages,
zero VTK/GIL contention, works locally or over SSH port-forwarding).

Usage:
  ./train_live.py                        # HashSCK, vis every 0.25 epochs, port 8765
  ./train_live.py --vis-every 1.0        # Update once per epoch
  ./train_live.py --vis-every 0.1        # Update 10x per epoch
  ./train_live.py --model fourier        # Compare with Fourier baseline
  ./train_live.py --compile              # Enable torch.compile (~19% faster after JIT)
"""

import argparse
import dataclasses
import inspect
import json
import logging
import math
import os
import struct
import sys
import threading
import time
import urllib.parse
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from generate_training_data import load_scene_from_config
from hash_sck_model import (
    HashSCKNetwork,
    KeyframeRoutedHashGrid,
    compute_3d_color_loss,
    compute_3d_curvature_loss,
    compute_hash_sck_loss,
)
from submap_sck import (
    KeyframeChunk,
    SubmapConfig,
    SubmapManager,
    invert_se3,
    make_se3,
    ray_aabb_intersect,
    transform_directions,
    transform_points,
    transform_rays,
)
from sck_model import (
    DeeperSCKNetwork,
    GPURayBatcher,
    compute_sck_loss,
    vectorized_gpu_origin_slide,
)
from synthetic_data_generation_utils import LidarProjectionModel

# Suppress benign TorchInductor SM-count warning on mobile GPUs
logging.getLogger("torch._inductor.utils").setLevel(logging.ERROR)


# ==============================================================================
# 1. Embedded Three.js Interactive 3D Viewer HTML
# ==============================================================================

VIEWER_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>LiZARD Live 3D Training Viewer</title>
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  html, body { width: 100%; height: 100%; overflow: hidden; background: #0e1117; color: #e6edf3; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, monospace; }
  #canvas-container { width: 100%; height: 100%; position: relative; }
  #hud {
    position: absolute; top: 14px; left: 14px; width: 310px;
    max-height: calc(100vh - 28px); overflow-y: auto;
    background: rgba(15, 19, 27, 0.86); backdrop-filter: blur(10px);
    border: 1px solid rgba(255, 255, 255, 0.12); border-radius: 10px;
    padding: 14px; box-shadow: 0 8px 32px rgba(0, 0, 0, 0.45);
    user-select: none; z-index: 10; font-size: 12px;
  }
  .hud-header { display: flex; justify-content: space-between; align-items: center; margin-bottom: 10px; }
  .title { font-size: 14px; font-weight: 700; letter-spacing: 0.5px; color: #f0f6fc; }
  .badge {
    font-size: 10px; font-weight: 600; padding: 2px 7px; border-radius: 999px;
    background: rgba(56, 139, 253, 0.22); color: #79c0ff; border: 1px solid rgba(56, 139, 253, 0.4);
  }
  .badge.paused { background: rgba(210, 153, 34, 0.25); color: #e3b341; border-color: rgba(210, 153, 34, 0.45); }
  .badge.done { background: rgba(46, 160, 67, 0.25); color: #56d364; border-color: rgba(46, 160, 67, 0.45); }
  .badge.loaded { background: rgba(163, 113, 247, 0.25); color: #d2a8ff; border-color: rgba(163, 113, 247, 0.45); }
  .stats-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 6px 10px; margin-bottom: 10px; }
  .stat { background: rgba(255, 255, 255, 0.04); padding: 6px 8px; border-radius: 6px; }
  .stat-label { font-size: 10px; color: #8b949e; text-transform: uppercase; letter-spacing: 0.4px; }
  .stat-value { font-size: 13px; font-weight: 600; color: #f0f6fc; margin-top: 2px; }
  #loss-canvas {
    width: 100%; height: 64px; background: rgba(0, 0, 0, 0.35);
    border: 1px solid rgba(255, 255, 255, 0.08); border-radius: 6px;
    display: block; margin-bottom: 10px;
  }
  .controls { display: flex; flex-direction: column; gap: 8px; }
  .btn-row { display: flex; gap: 6px; }
  button {
    flex: 1; padding: 6px 8px; border-radius: 6px; border: 1px solid rgba(255,255,255,0.14);
    background: rgba(255,255,255,0.07); color: #e6edf3; font-size: 11px; font-weight: 600;
    cursor: pointer; transition: background 0.15s;
  }
  button:hover { background: rgba(255,255,255,0.15); }
  button:disabled { opacity: 0.55; cursor: wait; }
  button.primary { background: rgba(56, 139, 253, 0.28); border-color: rgba(56, 139, 253, 0.5); color: #a5d6ff; }
  button.primary:hover { background: rgba(56, 139, 253, 0.42); }
  button.success { background: rgba(46, 160, 67, 0.24); border-color: rgba(46, 160, 67, 0.48); color: #7ee787; }
  button.success:hover { background: rgba(46, 160, 67, 0.38); }
  button.danger { background: rgba(248, 81, 73, 0.2); border-color: rgba(248, 81, 73, 0.4); color: #ffa198; }
  button.danger:hover { background: rgba(248, 81, 73, 0.35); }
  .row { display: flex; align-items: center; justify-content: space-between; gap: 8px; }
  .row label { color: #8b949e; font-size: 11px; }
  select, input[type="range"], input[type="text"] {
    background: rgba(255,255,255,0.08); color: #e6edf3; border: 1px solid rgba(255,255,255,0.14);
    border-radius: 5px; padding: 3px 6px; font-size: 11px;
  }
  input[type="text"] { font-family: inherit; user-select: text; }
  input[type="text"]:focus { outline: 1px solid #58a6ff; border-color: #58a6ff; }
  input[type="range"] { padding: 0; width: 120px; accent-color: #58a6ff; }
  .map-status {
    font-size: 10px; line-height: 1.35; padding: 5px 7px; border-radius: 5px;
    background: rgba(255,255,255,0.05); color: #8b949e; word-break: break-word; user-select: text;
  }
  .map-status.ok { background: rgba(46, 160, 67, 0.16); color: #7ee787; border: 1px solid rgba(46, 160, 67, 0.32); }
  .map-status.err { background: rgba(248, 81, 73, 0.16); color: #ffa198; border: 1px solid rgba(248, 81, 73, 0.35); }
  .footer-hint { margin-top: 8px; font-size: 10px; color: #6e7681; line-height: 1.4; }
  .cbar { height: 7px; border-radius: 4px; margin-top: 4px; background: linear-gradient(90deg, #0d0887, #6a00a8, #b12a90, #e16462, #fca636, #f0f921); }
  .cbar-labels { display: flex; justify-content: space-between; font-size: 9px; color: #8b949e; margin-top: 2px; }
</style>
<script type="importmap">
{
  "imports": {
    "three": "https://cdn.jsdelivr.net/npm/three@0.170.0/build/three.module.js",
    "three/addons/": "https://cdn.jsdelivr.net/npm/three@0.170.0/examples/jsm/"
  }
}
</script>
</head>
<body>
<div id="canvas-container"></div>
<div id="hud">
  <div class="hud-header">
    <div class="title" id="hud-title">LiZARD Live</div>
    <span class="badge" id="status-badge">Connecting...</span>
  </div>
  <div class="stats-grid">
    <div class="stat"><div class="stat-label">Epoch</div><div class="stat-value" id="st-epoch">0.00 / --</div></div>
    <div class="stat"><div class="stat-label">Loss</div><div class="stat-value" id="st-loss">--</div></div>
    <div class="stat"><div class="stat-label">Throughput</div><div class="stat-value" id="st-rps">--</div></div>
    <div class="stat"><div class="stat-label">Rendered Pts</div><div class="stat-value" id="st-pts">0</div></div>
    <div class="stat" style="grid-column: span 2;"><div class="stat-label">Scene Memory</div><div class="stat-value" id="st-mem">--</div></div>
    <div class="stat" style="grid-column: span 2;"><div class="stat-label">Raw Training Clouds</div><div class="stat-value" id="st-raw-mem">--</div></div>
  </div>
  <canvas id="loss-canvas" width="280" height="64"></canvas>
  <div class="controls">
    <div class="btn-row">
      <button id="btn-pause" class="primary">Pause (Space)</button>
      <button id="btn-reset" class="danger">Reset (R)</button>
    </div>
    <div class="btn-row">
      <button id="btn-mode">Mode: Sample (M)</button>
      <button id="btn-unobs">Unobserved: Off (U)</button>
    </div>
    <div class="btn-row">
      <button id="btn-cam">Reset Cam</button>
      <button id="btn-chunks">Chunks: Off (B)</button>
    </div>
    <div class="btn-row">
      <button id="btn-save-map" class="success">Save Map</button>
      <button id="btn-load-map">Load Map</button>
    </div>
    <div id="save-map-panel" style="display: none; border-top: 1px solid rgba(255,255,255,0.08); padding-top: 6px; margin-top: 2px; flex-direction: column; gap: 6px;">
      <div class="row">
        <label for="inp-save-name">File</label>
        <input id="inp-save-name" type="text" placeholder="my_map.pt" style="flex: 1; min-width: 0;" />
      </div>
      <div class="btn-row">
        <button id="btn-save-confirm" class="success">Confirm Save</button>
        <button id="btn-save-cancel">Cancel</button>
      </div>
    </div>
    <div id="load-map-panel" style="display: none; border-top: 1px solid rgba(255,255,255,0.08); padding-top: 6px; margin-top: 2px; flex-direction: column; gap: 6px;">
      <div class="row">
        <select id="sel-load-map" style="flex: 1; min-width: 0;"></select>
        <button id="btn-refresh-maps" title="Refresh saved maps list" style="flex: 0 0 auto; padding: 4px 7px;">&#8635;</button>
      </div>
      <div class="row">
        <input id="inp-load-path" type="text" placeholder="Or custom .pt path..." style="flex: 1; min-width: 0;" />
      </div>
      <div class="btn-row">
        <button id="btn-load-confirm" class="primary">Load Selected</button>
        <button id="btn-load-cancel">Cancel</button>
      </div>
    </div>
    <div id="map-io-status" class="map-status" style="display: none;"></div>
    <div class="btn-row">
      <button id="btn-raw-scans" style="grid-column: span 2;">Train Scans &amp; Poses: Off (T)</button>
    </div>
    <div id="raw-scan-controls" style="display: none; border-top: 1px solid rgba(255,255,255,0.08); padding-top: 6px; margin-top: 2px; flex-direction: column; gap: 6px;">
      <div class="row">
        <label for="chk-raw-pts">Raw training points</label>
        <input id="chk-raw-pts" type="checkbox" checked style="accent-color: #f59e0b; width: 15px; height: 15px;" />
      </div>
      <div class="row">
        <label for="chk-raw-poses">Keyframe poses &amp; path</label>
        <input id="chk-raw-poses" type="checkbox" checked style="accent-color: #38bdf8; width: 15px; height: 15px;" />
      </div>
      <div class="row">
        <label for="rng-raw-pose">Pose (<span id="lbl-raw-pose">All</span>)</label>
        <input id="rng-raw-pose" type="range" min="-1" max="0" step="1" value="-1" />
      </div>
      <div class="btn-row">
        <button id="btn-raw-prev">&larr; Prev Pose</button>
        <button id="btn-raw-next">Next Pose &rarr;</button>
      </div>
      <div class="btn-row">
        <button id="btn-raw-all">All Poses</button>
        <button id="btn-jump-pose" class="primary">Jump Sensor &rarr; Pose</button>
      </div>
      <div class="row">
        <label for="sel-raw-color">Raw color</label>
        <select id="sel-raw-color">
          <option value="pose" selected>By Pose ID</option>
          <option value="amber">Solid Amber</option>
          <option value="z">Height Z (m)</option>
        </select>
      </div>
      <div class="row">
        <label for="rng-raw-size">Raw pt size (<span id="lbl-raw-size">0.06</span>m)</label>
        <input id="rng-raw-size" type="range" min="0.02" max="0.20" step="0.01" value="0.06" />
      </div>
    </div>
    <div class="row">
      <label for="sel-geom">Point style (V)</label>
      <select id="sel-geom">
        <option value="points">Flat Points</option>
        <option value="spheres">3D Spheres</option>
        <option value="patches" selected>Normal Patches</option>
        <option value="mesh">3D Mesh (MC)</option>
        <option value="mesh+patches">Mesh + Patches</option>
      </select>
    </div>
    <div id="mesh-controls" style="display: none; border-top: 1px solid rgba(255,255,255,0.08); padding-top: 6px; margin-top: 2px; flex-direction: column; gap: 6px;">
      <div class="row">
        <label for="rng-iso">MC Iso-level (<span id="lbl-iso">0.45</span>)</label>
        <input id="rng-iso" type="range" min="0.05" max="0.95" step="0.02" value="0.45" />
      </div>
      <div class="row">
        <label for="rng-iso-clump">Clump isolate (<span id="lbl-clump">0.45</span>)</label>
        <input id="rng-iso-clump" type="range" min="0.00" max="1.00" step="0.05" value="0.45" />
      </div>
      <div class="row">
        <label for="chk-mask-unobs">Mask unobserved</label>
        <input id="chk-mask-unobs" type="checkbox" checked style="accent-color: #58a6ff; width: 15px; height: 15px;" />
      </div>
      <div class="row">
        <label for="chk-mesh-alpha">Density alpha</label>
        <input id="chk-mesh-alpha" type="checkbox" checked style="accent-color: #58a6ff; width: 15px; height: 15px;" />
      </div>
      <div class="row">
        <label for="sel-mres">MC Grid res</label>
        <select id="sel-mres">
          <option value="64">64&sup3; (Fast)</option>
          <option value="96" selected>96&sup3; (Balanced)</option>
          <option value="128">128&sup3; (Fine)</option>
          <option value="256">256&sup3; (KnotFlow)</option>
          <option value="384">384&sup3; (KnotFlow Ultra)</option>
          <option value="512">512&sup3; (KnotFlow Max)</option>
          <option value="1024">1024&sup3; (KnotFlow Extreme)</option>
        </select>
      </div>
    </div>
    <div class="row">
      <label for="sel-gt">GT Scene (G)</label>
      <select id="sel-gt">
        <option value="transparent" selected>Transparent</option>
        <option value="both">Transparent + Wire</option>
        <option value="wireframe">Wireframe Only</option>
        <option value="off">Hidden</option>
      </select>
    </div>
    <div class="row">
      <label for="sel-color">Color by</label>
      <select id="sel-color">
        <option value="range" selected>Range (m)</option>
        <option value="rgb">Learned Color (RGB)</option>
        <option value="z">Height Z (m)</option>
        <option value="prob">Return Prob (Total)</option>
        <option value="local_prob">Local Return Prob</option>
        <option value="density">3D Density (MC)</option>
        <option value="normal">Surface Normal</option>
        <option value="clump">Clump ID (MC)</option>
      </select>
    </div>
    <div class="row">
      <label for="rng-size">Element size (<span id="lbl-size">0.08</span>m)</label>
      <input id="rng-size" type="range" min="0.02" max="0.25" step="0.01" value="0.08" />
    </div>
    <div style="border-top: 1px solid rgba(255,255,255,0.08); padding-top: 6px; margin-top: 2px; display: flex; flex-direction: column; gap: 6px;">
      <div class="row">
        <label for="rng-emin">Elev min (<span id="lbl-emin">-25</span>&deg;)</label>
        <input id="rng-emin" type="range" min="-60" max="45" step="1" value="-25" />
      </div>
      <div class="row">
        <label for="rng-emax">Elev max (<span id="lbl-emax">15</span>&deg;)</label>
        <input id="rng-emax" type="range" min="-45" max="60" step="1" value="15" />
      </div>
      <div class="row">
        <label for="rng-ch">Channels (<span id="lbl-ch">32</span>)</label>
        <input id="rng-ch" type="range" min="4" max="128" step="1" value="32" />
      </div>
    </div>
    <div>
      <div class="cbar" id="cbar-grad"></div>
      <div class="cbar-labels"><span id="cbar-min">0.0</span><span id="cbar-mid">Range (m)</span><span id="cbar-max">15.0</span></div>
    </div>
  </div>
  <div class="footer-hint">Mouse drag: Turn &bull; WASD: Move Sensor (Const Z) &bull; Shift: Fast &bull; Scroll: Zoom &bull; B: Chunks &bull; T: Train Scans</div>
</div>

<script type="module">
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';

// LiDAR world frame is Z-up
THREE.Object3D.DEFAULT_UP.set(0, 0, 1);

const container = document.getElementById('canvas-container');
const scene = new THREE.Scene();
scene.background = new THREE.Color(0x0e1117);

const camera = new THREE.PerspectiveCamera(55, window.innerWidth / window.innerHeight, 0.05, 900);
camera.up.set(0, 0, 1);
const DEFAULT_CAM_POS = new THREE.Vector3(10.5, -10.5, 8.8);
const DEFAULT_CAM_TGT = new THREE.Vector3(0, 0, 1.2);
camera.position.copy(DEFAULT_CAM_POS);

const renderer = new THREE.WebGLRenderer({ antialias: true });
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
renderer.setSize(window.innerWidth, window.innerHeight);
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 1.1;
container.appendChild(renderer.domElement);

const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
controls.dampingFactor = 0.08;
controls.enablePan = false; // Mouse drag turns around the virtual sensor; WASD translates sensor in XY
controls.target.copy(DEFAULT_CAM_TGT);
controls.update();

// Chunk boundary wireframe overlay (toggled with 'B' or HUD button)
const chunkBoundsGroup = new THREE.Group();
scene.add(chunkBoundsGroup);
let showChunkBounds = false;
let chunkBoxEntries = []; // [{ cx, cy, bbox_min, bbox_max, line, mat }]
let sensorZ = 1.5;
const DEFAULT_CAM_OFFSET = new THREE.Vector3(10.5, -10.5, 7.3);

function updateChunksButton() {
  const btn = document.getElementById('btn-chunks');
  if (!btn) return;
  if (showChunkBounds) {
    btn.textContent = `Chunks: On (${chunkBoxEntries.length}) (B)`;
    btn.classList.add('primary');
  } else {
    btn.textContent = 'Chunks: Off (B)';
    btn.classList.remove('primary');
  }
  chunkBoundsGroup.visible = showChunkBounds;
}

function highlightOccupiedChunk() {
  const sx = sensorMarker.position.x;
  const sy = sensorMarker.position.y;
  for (const entry of chunkBoxEntries) {
    const bmin = entry.bbox_min;
    const bmax = entry.bbox_max;
    const inside = (sx >= bmin[0] && sx <= bmax[0] && sy >= bmin[1] && sy <= bmax[1]);
    entry.mat.color.setHex(inside ? 0x38bdf8 : 0x64748b);
    entry.mat.opacity = inside ? 0.90 : 0.30;
  }
}

// Raw training scans & keyframe pose overlay (toggled with 'T' or HUD button)
const rawDataGroup = new THREE.Group();
const rawScansGroup = new THREE.Group();
const rawPosesGroup = new THREE.Group();
rawDataGroup.add(rawScansGroup);
rawDataGroup.add(rawPosesGroup);
rawDataGroup.visible = false;
scene.add(rawDataGroup);

let showRawData = false;
let rawDataLoaded = false;
let rawDataLoading = false;
let rawMeta = null;         // { num_points, total_raw_hits, stride, poses: [...], keyframes: [...] }
let rawXyz = null;          // Float32Array (N * 3)
let rawPointsObj = null;    // THREE.Points
let rawPointsMat = null;    // THREE.PointsMaterial
let rawColorMode = 'pose';
let rawPtSize = 0.06;
let rawPoseFilter = -1;     // -1 = all poses, else index into rawMeta.poses
let rawSelectedPoseMarker = null;
let rawSelectedPoseTriad = null;

function hslToRgb(h, s, l) {
  const c = (1 - Math.abs(2 * l - 1)) * s;
  const x = c * (1 - Math.abs(((h * 6) % 2) - 1));
  const m = l - c * 0.5;
  let r = 0, g = 0, b = 0;
  const k = Math.floor(h * 6) % 6;
  if (k === 0) { r = c; g = x; }
  else if (k === 1) { r = x; g = c; }
  else if (k === 2) { g = c; b = x; }
  else if (k === 3) { g = x; b = c; }
  else if (k === 4) { r = x; b = c; }
  else { r = c; b = x; }
  return [r + m, g + m, b + m];
}

function rebuildRawScanColors() {
  if (!rawPointsObj || !rawXyz || !rawMeta) return;
  const N = rawMeta.num_points;
  const cols = rawPointsObj.geometry.getAttribute('color').array;
  const poses = rawMeta.poses || [];
  if (rawColorMode === 'amber') {
    for (let i = 0; i < N; i++) {
      cols[3 * i] = 0.96;
      cols[3 * i + 1] = 0.62;
      cols[3 * i + 2] = 0.08;
    }
  } else if (rawColorMode === 'z') {
    let zMin = Infinity, zMax = -Infinity;
    for (let i = 0; i < N; i++) {
      const z = rawXyz[3 * i + 2];
      if (z < zMin) zMin = z;
      if (z > zMax) zMax = z;
    }
    const zSpan = Math.max(zMax - zMin, 1e-3);
    for (let i = 0; i < N; i++) {
      const t = (rawXyz[3 * i + 2] - zMin) / zSpan;
      const [r, g, b] = hslToRgb(0.68 - 0.65 * t, 0.85, 0.56);
      cols[3 * i] = r;
      cols[3 * i + 1] = g;
      cols[3 * i + 2] = b;
    }
  } else {
    // Distinct cyclic color per pose (golden-angle hue shift so neighboring poses contrast cleanly)
    for (let p = 0; p < poses.length; p++) {
      const ps = poses[p];
      const hue = (p * 0.61803398875) % 1.0;
      const [r, g, b] = hslToRgb(hue, 0.82, 0.60);
      const end = Math.min(N, ps.start + ps.count);
      for (let i = ps.start; i < end; i++) {
        cols[3 * i] = r;
        cols[3 * i + 1] = g;
        cols[3 * i + 2] = b;
      }
    }
  }
  rawPointsObj.geometry.getAttribute('color').needsUpdate = true;
}

function updateRawPoseSelection() {
  if (!rawMeta || !rawPointsObj) return;
  const poses = rawMeta.poses || [];
  const lbl = document.getElementById('lbl-raw-pose');
  const rng = document.getElementById('rng-raw-pose');
  if (rawPoseFilter < 0 || rawPoseFilter >= poses.length) {
    rawPoseFilter = -1;
    rawPointsObj.geometry.setDrawRange(0, rawMeta.num_points);
    if (lbl) lbl.textContent = `All (${poses.length})`;
    if (rng) rng.value = '-1';
    if (rawSelectedPoseMarker) rawSelectedPoseMarker.visible = false;
    if (rawSelectedPoseTriad) rawSelectedPoseTriad.visible = false;
  } else {
    const ps = poses[rawPoseFilter];
    rawPointsObj.geometry.setDrawRange(ps.start, ps.count);
    const kfTag = ps.is_keyframe ? ' KF' : '';
    if (lbl) lbl.textContent = `#${ps.id}${kfTag} (${ps.count.toLocaleString()} pts)`;
    if (rng) rng.value = String(rawPoseFilter);
    if (rawSelectedPoseMarker && rawSelectedPoseTriad) {
      rawSelectedPoseMarker.position.set(ps.pos[0], ps.pos[1], ps.pos[2]);
      rawSelectedPoseMarker.visible = true;
      const r = ps.rot;
      const m = new THREE.Matrix4().set(
        r[0], r[1], r[2], ps.pos[0],
        r[3], r[4], r[5], ps.pos[1],
        r[6], r[7], r[8], ps.pos[2],
        0, 0, 0, 1
      );
      rawSelectedPoseTriad.matrixAutoUpdate = false;
      rawSelectedPoseTriad.matrix.copy(m);
      rawSelectedPoseTriad.matrixWorldNeedsUpdate = true;
      rawSelectedPoseTriad.visible = true;
    }
  }
}

function buildRawPosesVisual(meta) {
  while (rawPosesGroup.children.length > 0) {
    const ch = rawPosesGroup.children[0];
    rawPosesGroup.remove(ch);
    if (ch.geometry) ch.geometry.dispose();
    if (ch.material) ch.material.dispose();
  }
  const poses = meta.poses || [];
  const keyframes = meta.keyframes || [];

  // 1. Sensor trajectory polyline connecting training poses in order
  if (poses.length >= 2) {
    const pathPts = new Float32Array(poses.length * 3);
    for (let i = 0; i < poses.length; i++) {
      pathPts[3 * i] = poses[i].pos[0];
      pathPts[3 * i + 1] = poses[i].pos[1];
      pathPts[3 * i + 2] = poses[i].pos[2];
    }
    const pathGeom = new THREE.BufferGeometry();
    pathGeom.setAttribute('position', new THREE.BufferAttribute(pathPts, 3));
    const pathMat = new THREE.LineBasicMaterial({
      color: 0x38bdf8,
      transparent: true,
      opacity: 0.72,
    });
    rawPosesGroup.add(new THREE.Line(pathGeom, pathMat));
  }

  // 2. Batched RGB orientation triads for every training pose (1 draw call)
  if (poses.length > 0) {
    const triPos = new Float32Array(poses.length * 6 * 3);
    const triCol = new Float32Array(poses.length * 6 * 3);
    for (let i = 0; i < poses.length; i++) {
      const p = poses[i].pos;
      const r = poses[i].rot;
      const L = poses[i].is_keyframe ? 0.65 : 0.38;
      const base = i * 18;
      // +X axis (red - forward)
      triPos[base + 0] = p[0]; triPos[base + 1] = p[1]; triPos[base + 2] = p[2];
      triPos[base + 3] = p[0] + r[0] * L; triPos[base + 4] = p[1] + r[3] * L; triPos[base + 5] = p[2] + r[6] * L;
      triCol[base + 0] = 1.0; triCol[base + 1] = 0.28; triCol[base + 2] = 0.28;
      triCol[base + 3] = 1.0; triCol[base + 4] = 0.28; triCol[base + 5] = 0.28;
      // +Y axis (green - left)
      triPos[base + 6] = p[0]; triPos[base + 7] = p[1]; triPos[base + 8] = p[2];
      triPos[base + 9] = p[0] + r[1] * L; triPos[base + 10] = p[1] + r[4] * L; triPos[base + 11] = p[2] + r[7] * L;
      triCol[base + 6] = 0.25; triCol[base + 7] = 0.92; triCol[base + 8] = 0.42;
      triCol[base + 9] = 0.25; triCol[base + 10] = 0.92; triCol[base + 11] = 0.42;
      // +Z axis (blue - up)
      triPos[base + 12] = p[0]; triPos[base + 13] = p[1]; triPos[base + 14] = p[2];
      triPos[base + 15] = p[0] + r[2] * L; triPos[base + 16] = p[1] + r[5] * L; triPos[base + 17] = p[2] + r[8] * L;
      triCol[base + 12] = 0.30; triCol[base + 13] = 0.62; triCol[base + 14] = 1.0;
      triCol[base + 15] = 0.30; triCol[base + 16] = 0.62; triCol[base + 17] = 1.0;
    }
    const triGeom = new THREE.BufferGeometry();
    triGeom.setAttribute('position', new THREE.BufferAttribute(triPos, 3));
    triGeom.setAttribute('color', new THREE.BufferAttribute(triCol, 3));
    const triMat = new THREE.LineBasicMaterial({ vertexColors: true, transparent: true, opacity: 0.85 });
    rawPosesGroup.add(new THREE.LineSegments(triGeom, triMat));

    // Pose origin dots (InstancedMesh)
    const dotGeom = new THREE.OctahedronGeometry(0.11, 0);
    const dotMat = new THREE.MeshStandardMaterial({
      color: 0xffffff,
      roughness: 0.3,
      metalness: 0.2,
    });
    const dotInst = new THREE.InstancedMesh(dotGeom, dotMat, poses.length);
    const m4 = new THREE.Matrix4();
    const cTmp = new THREE.Color();
    for (let i = 0; i < poses.length; i++) {
      const p = poses[i].pos;
      const sc = poses[i].is_keyframe ? 1.5 : 0.9;
      m4.makeTranslation(p[0], p[1], p[2]).scale(new THREE.Vector3(sc, sc, sc));
      dotInst.setMatrixAt(i, m4);
      cTmp.setHex(poses[i].is_keyframe ? 0xf59e0b : 0x38bdf8);
      dotInst.setColorAt(i, cTmp);
    }
    dotInst.instanceMatrix.needsUpdate = true;
    if (dotInst.instanceColor) dotInst.instanceColor.needsUpdate = true;
    rawPosesGroup.add(dotInst);
  }

  // 3. Dedicated submap keyframe anchor diamonds (when running --submap)
  if (keyframes.length > 0) {
    const kfGeom = new THREE.OctahedronGeometry(0.28, 0);
    const kfMat = new THREE.MeshBasicMaterial({ color: 0xffffff, wireframe: true });
    const kfInst = new THREE.InstancedMesh(kfGeom, kfMat, keyframes.length);
    const m4 = new THREE.Matrix4();
    const cTmp = new THREE.Color();
    for (let i = 0; i < keyframes.length; i++) {
      const p = keyframes[i].pos;
      m4.makeTranslation(p[0], p[1], p[2]);
      kfInst.setMatrixAt(i, m4);
      cTmp.setHex(keyframes[i].is_ring ? 0xa78bfa : 0xfacc15);
      kfInst.setColorAt(i, cTmp);
    }
    kfInst.instanceMatrix.needsUpdate = true;
    if (kfInst.instanceColor) kfInst.instanceColor.needsUpdate = true;
    rawPosesGroup.add(kfInst);
  }

  // 4. Selected-pose bright highlight sphere + bold axes
  rawSelectedPoseMarker = new THREE.Mesh(
    new THREE.SphereGeometry(0.24, 16, 12),
    new THREE.MeshBasicMaterial({ color: 0xfef08a, wireframe: true })
  );
  rawSelectedPoseMarker.visible = false;
  rawPosesGroup.add(rawSelectedPoseMarker);

  rawSelectedPoseTriad = new THREE.AxesHelper(1.25);
  rawSelectedPoseTriad.visible = false;
  rawPosesGroup.add(rawSelectedPoseTriad);
}

async function ensureRawScansLoaded() {
  if (rawDataLoaded || rawDataLoading) return;
  rawDataLoading = true;
  const btn = document.getElementById('btn-raw-scans');
  if (btn) btn.textContent = 'Loading Raw Scans...';
  try {
    const resp = await fetch('/api/train_scans', { cache: 'no-store' });
    if (resp.status !== 200) {
      rawDataLoading = false;
      updateRawScansUI();
      return;
    }
    const buf = await resp.arrayBuffer();
    const dv = new DataView(buf);
    const metaLen = dv.getUint32(0, true);
    const metaStr = new TextDecoder().decode(new Uint8Array(buf, 4, metaLen));
    rawMeta = JSON.parse(metaStr);
    const pad = (4 - (metaLen % 4)) % 4;
    const dataOffset = 4 + metaLen + pad;
    rawXyz = new Float32Array(buf, dataOffset, rawMeta.num_points * 3);

    // Build Points geometry
    while (rawScansGroup.children.length > 0) {
      const ch = rawScansGroup.children[0];
      rawScansGroup.remove(ch);
      if (ch.geometry) ch.geometry.dispose();
      if (ch.material) ch.material.dispose();
    }
    const geom = new THREE.BufferGeometry();
    geom.setAttribute('position', new THREE.BufferAttribute(rawXyz, 3));
    geom.setAttribute('color', new THREE.BufferAttribute(new Float32Array(rawMeta.num_points * 3), 3));
    rawPointsMat = new THREE.PointsMaterial({
      size: rawPtSize,
      sizeAttenuation: true,
      vertexColors: true,
      transparent: true,
      opacity: 0.92,
    });
    rawPointsObj = new THREE.Points(geom, rawPointsMat);
    rawPointsObj.frustumCulled = false;
    rawScansGroup.add(rawPointsObj);

    rebuildRawScanColors();
    buildRawPosesVisual(rawMeta);

    const rng = document.getElementById('rng-raw-pose');
    if (rng) {
      rng.min = '-1';
      rng.max = String(Math.max(0, (rawMeta.poses || []).length - 1));
      rng.value = '-1';
    }
    rawPoseFilter = -1;
    updateRawPoseSelection();
    rawDataLoaded = true;
  } catch (e) {
    console.error('Failed to load /api/train_scans:', e);
  }
  rawDataLoading = false;
  updateRawScansUI();
}

function updateRawScansUI() {
  const btn = document.getElementById('btn-raw-scans');
  const panel = document.getElementById('raw-scan-controls');
  rawDataGroup.visible = showRawData;
  const chkPts = document.getElementById('chk-raw-pts');
  const chkPoses = document.getElementById('chk-raw-poses');
  rawScansGroup.visible = showRawData && (!chkPts || chkPts.checked);
  rawPosesGroup.visible = showRawData && (!chkPoses || chkPoses.checked);
  if (panel) panel.style.display = showRawData ? 'flex' : 'none';
  if (btn) {
    if (showRawData) {
      const nP = rawMeta ? (rawMeta.poses || []).length : 0;
      const nK = rawMeta && rawMeta.keyframes && rawMeta.keyframes.length > 0 ? ` / ${rawMeta.keyframes.length} KF` : '';
      btn.textContent = rawDataLoaded
        ? `Train Scans & Poses: On (${nP}p${nK}) (T)`
        : 'Train Scans & Poses: Loading...';
      btn.classList.add('primary');
    } else {
      btn.textContent = 'Train Scans & Poses: Off (T)';
      btn.classList.remove('primary');
    }
  }
}

function toggleRawScans() {
  showRawData = !showRawData;
  updateRawScansUI();
  if (showRawData && !rawDataLoaded) {
    ensureRawScansLoaded();
  }
}

// 3-point studio lighting + soft sensor headlight so spheres & normal patches reflect light nicely
scene.add(new THREE.HemisphereLight(0xdbeafe, 0x1e293b, 0.65));
const keyLight = new THREE.DirectionalLight(0xfff5e4, 1.35);
keyLight.position.set(8, -10, 14);
scene.add(keyLight);
const rimLight = new THREE.DirectionalLight(0x93c5fd, 0.75);
rimLight.position.set(-10, 9, 8);
scene.add(rimLight);
const sensorLight = new THREE.PointLight(0xffffff, 1.2, 20, 1.4);
sensorLight.position.set(0, 0, 1.5);
scene.add(sensorLight);

// Reference floor grid (rotated into XY plane for Z-up) + axes
const grid = new THREE.GridHelper(16, 16, 0x30363d, 0x1c2128);
grid.rotation.x = Math.PI / 2;
grid.position.z = -0.01;
scene.add(grid);
scene.add(new THREE.AxesHelper(1.2));

// Ground-truth scene groups (separated fill vs wireframe so user can toggle freely)
const gtGroup = new THREE.Group();
const gtFillGroup = new THREE.Group();
const gtWireGroup = new THREE.Group();
gtGroup.add(gtFillGroup);
gtGroup.add(gtWireGroup);
scene.add(gtGroup);
let gtMode = 'transparent';

function applyGtMode() {
  gtGroup.visible = (gtMode !== 'off');
  gtFillGroup.visible = (gtMode === 'transparent' || gtMode === 'both');
  gtWireGroup.visible = (gtMode === 'wireframe' || gtMode === 'both');
  document.getElementById('sel-gt').value = gtMode;
}

// Cartoon Velodyne VLP-32C (Ultra Puck) 3D LiDAR model centered at optical origin
function buildCartoonVLP32C() {
  const root = new THREE.Group();
  // Rotate local Y-up cylinders into scene Z-up so +Y inside body maps to world +Z
  const body = new THREE.Group();
  body.rotation.x = Math.PI / 2;
  root.add(body);

  const R = 0.135; // Stylized cartoon Ultra Puck radius (~2.6x real 51.5mm for clear visibility)
  const aluMat = new THREE.MeshStandardMaterial({ color: 0xcbd5e1, metalness: 0.72, roughness: 0.26 });
  const aluTopMat = new THREE.MeshStandardMaterial({ color: 0xdbe4ee, metalness: 0.70, roughness: 0.24 });
  const darkMat = new THREE.MeshStandardMaterial({ color: 0x1e2530, metalness: 0.25, roughness: 0.55 });
  const blueRingMat = new THREE.MeshStandardMaterial({ color: 0x1d8cf8, emissive: 0x0a3d7a, roughness: 0.25, metalness: 0.35 });
  const glassMat = new THREE.MeshStandardMaterial({
    color: 0x0b101b,
    roughness: 0.12,
    metalness: 0.45,
  });

  // 1. Rubber mounting pad & lower brushed-aluminum base
  const pad = new THREE.Mesh(new THREE.CylinderGeometry(R * 0.90, R * 0.86, 0.016, 28), darkMat);
  pad.position.y = -0.115;
  body.add(pad);

  const base = new THREE.Mesh(new THREE.CylinderGeometry(R, R * 0.96, 0.056, 32), aluMat);
  base.position.y = -0.079;
  body.add(base);

  // Subtle green status LED on front bezel (+X)
  const led = new THREE.Mesh(
    new THREE.SphereGeometry(0.0085, 10, 8),
    new THREE.MeshStandardMaterial({ color: 0x22c55e, emissive: 0x16a34a, emissiveIntensity: 1.5, roughness: 0.2 })
  );
  led.position.set(R * 0.99, -0.079, 0);
  body.add(led);

  // Rear armored cable boot & short cartoon pigtail (-X)
  const boot = new THREE.Mesh(new THREE.CylinderGeometry(0.017, 0.021, 0.044, 12), darkMat);
  boot.rotation.z = Math.PI / 2;
  boot.position.set(-R - 0.016, -0.082, 0);
  body.add(boot);

  const cableCurve = new THREE.QuadraticBezierCurve3(
    new THREE.Vector3(-R - 0.036, -0.082, 0),
    new THREE.Vector3(-R - 0.078, -0.088, 0),
    new THREE.Vector3(-R - 0.095, -0.135, 0)
  );
  const cable = new THREE.Mesh(new THREE.TubeGeometry(cableCurve, 10, 0.010, 8, false), darkMat);
  body.add(cable);

  // 2. Signature Velodyne blue accent trim rings framing the optical window
  const ringGeo = new THREE.TorusGeometry(R * 1.005, 0.0055, 10, 32);
  const lowerRing = new THREE.Mesh(ringGeo, blueRingMat);
  lowerRing.rotation.x = Math.PI / 2;
  lowerRing.position.y = -0.051;
  body.add(lowerRing);

  const upperRing = new THREE.Mesh(ringGeo, blueRingMat);
  upperRing.rotation.x = Math.PI / 2;
  upperRing.position.y = 0.051;
  body.add(upperRing);

  // 3. Glossy dark IR optical window band (centered at y=0 optical origin)
  const windowBand = new THREE.Mesh(new THREE.CylinderGeometry(R * 0.97, R * 0.97, 0.102, 32), glassMat);
  body.add(windowBand);

  // 4. Two-tier chamfered aluminum top cap & dark center medallion
  const topRim = new THREE.Mesh(new THREE.CylinderGeometry(R * 0.96, R, 0.044, 32), aluTopMat);
  topRim.position.y = 0.073;
  body.add(topRim);

  const topBevel = new THREE.Mesh(new THREE.CylinderGeometry(R * 0.78, R * 0.96, 0.018, 32), aluTopMat);
  topBevel.position.y = 0.104;
  body.add(topBevel);

  const topBadge = new THREE.Mesh(new THREE.CylinderGeometry(R * 0.48, R * 0.48, 0.006, 24), darkMat);
  topBadge.position.y = 0.114;
  body.add(topBadge);

  const topDot = new THREE.Mesh(new THREE.CylinderGeometry(R * 0.14, R * 0.14, 0.008, 16), blueRingMat);
  topDot.position.y = 0.115;
  body.add(topDot);

  return root;
}

const sensorMarker = buildCartoonVLP32C();
scene.add(sensorMarker);

// --- 3 Rendering Modes: Flat Points, Instanced 3D Spheres, Instanced Normal Patches (Surfels) ---
const cloudGeom = new THREE.BufferGeometry();
const cloudMat = new THREE.PointsMaterial({
  size: 0.08,
  vertexColors: true,
  sizeAttenuation: true,
});
const pointsMesh = new THREE.Points(cloudGeom, cloudMat);
pointsMesh.frustumCulled = false;
scene.add(pointsMesh);

const sphereGeo = new THREE.SphereGeometry(0.5, 10, 8);
const sphereMat = new THREE.MeshStandardMaterial({
  color: 0xffffff,
  roughness: 0.38,
  metalness: 0.12,
});

const patchGeo = new THREE.CircleGeometry(0.55, 10);
const patchMat = new THREE.MeshStandardMaterial({
  color: 0xffffff,
  roughness: 0.32,
  metalness: 0.15,
  side: THREE.DoubleSide,
});

let sphereInstMesh = null;
let patchInstMesh = null;
let instCapacity = 0;

// Live 3D Marching Cubes meshes (split into opaque solid + translucent porous layers
// when Density Alpha is enabled, avoiding WebGL depth-sorting artifacts on solid walls)
const mcSolidGeom = new THREE.BufferGeometry();
const mcSolidMat = new THREE.MeshStandardMaterial({
  color: 0xffffff,
  vertexColors: true,
  roughness: 0.45,
  metalness: 0.08,
  side: THREE.DoubleSide,
});
const mcSolidMesh = new THREE.Mesh(mcSolidGeom, mcSolidMat);
mcSolidMesh.frustumCulled = false;
mcSolidMesh.visible = false;
scene.add(mcSolidMesh);

const mcPorousGeom = new THREE.BufferGeometry();
const mcPorousMat = new THREE.MeshStandardMaterial({
  color: 0xffffff,
  vertexColors: true,
  transparent: true,
  depthWrite: false,
  roughness: 0.35,
  metalness: 0.05,
  side: THREE.DoubleSide,
});
const mcPorousMesh = new THREE.Mesh(mcPorousGeom, mcPorousMat);
mcPorousMesh.frustumCulled = false;
mcPorousMesh.visible = false;
mcPorousMesh.renderOrder = 2;
scene.add(mcPorousMesh);

let lastMeshVerts = null, lastMeshNorms = null, lastMeshIdx = null, lastMeshRegions = null, lastMeshDensities = null, lastMeshRgb = null;
let meshDensityAlpha = true;
let lastMeshVersion = -1;
let meshTrisCount = 0;
let meshMsLast = 0;

// Translucent 3D mesh highlighting online-tracked UNOBSERVED / blind-zone regions
const unobsGeom = new THREE.BufferGeometry();
const unobsMat = new THREE.MeshStandardMaterial({
  color: 0xef4444,
  emissive: 0x7f1d1d,
  emissiveIntensity: 0.35,
  transparent: true,
  opacity: 0.28,
  roughness: 0.35,
  metalness: 0.05,
  depthWrite: false,
  side: THREE.FrontSide,
});
const unobsMesh = new THREE.Mesh(unobsGeom, unobsMat);
unobsMesh.frustumCulled = false;
unobsMesh.visible = false;
scene.add(unobsMesh);

let showUnobs = false;
let lastUnobsVersion = -1;
let lastObsPct = 0.0;

function updateUnobsButton() {
  const btn = document.getElementById('btn-unobs');
  if (showUnobs) {
    const pctStr = lastObsPct > 0 ? ` (${(100 - lastObsPct).toFixed(0)}% blind)` : '';
    btn.textContent = `Unobserved: On${pctStr} (U)`;
    btn.classList.add('primary');
  } else {
    btn.textContent = 'Unobserved: Off (U)';
    btn.classList.remove('primary');
  }
  unobsMesh.visible = showUnobs && lastUnobsVersion > 0;
}

function ensureInstancedMeshes(count) {
  const needed = Math.max(1, count);
  if (needed <= instCapacity && sphereInstMesh && patchInstMesh) return;
  instCapacity = Math.max(needed, Math.ceil(needed * 1.25));

  if (sphereInstMesh) { scene.remove(sphereInstMesh); sphereInstMesh.dispose(); }
  if (patchInstMesh) { scene.remove(patchInstMesh); patchInstMesh.dispose(); }

  sphereInstMesh = new THREE.InstancedMesh(sphereGeo, sphereMat, instCapacity);
  sphereInstMesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
  sphereInstMesh.frustumCulled = false;
  sphereInstMesh.count = 0;
  scene.add(sphereInstMesh);

  patchInstMesh = new THREE.InstancedMesh(patchGeo, patchMat, instCapacity);
  patchInstMesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
  patchInstMesh.frustumCulled = false;
  patchInstMesh.count = 0;
  scene.add(patchInstMesh);
}

// Plasma colormap LUT (256 entries)
const PLASMA_STOPS = [
  [0.0,  13,   8, 135],
  [0.2, 106,   0, 168],
  [0.4, 177,  42, 144],
  [0.6, 225, 100,  98],
  [0.8, 252, 166,  54],
  [1.0, 240, 249,  33],
];
const PLASMA_LUT = new Float32Array(256 * 3);
for (let i = 0; i < 256; i++) {
  const t = i / 255;
  let s0 = PLASMA_STOPS[0], s1 = PLASMA_STOPS[PLASMA_STOPS.length - 1];
  for (let j = 0; j < PLASMA_STOPS.length - 1; j++) {
    if (t >= PLASMA_STOPS[j][0] && t <= PLASMA_STOPS[j + 1][0]) {
      s0 = PLASMA_STOPS[j]; s1 = PLASMA_STOPS[j + 1]; break;
    }
  }
  const a = (t - s0[0]) / Math.max(1e-6, s1[0] - s0[0]);
  PLASMA_LUT[i * 3 + 0] = (s0[1] + a * (s1[1] - s0[1])) / 255;
  PLASMA_LUT[i * 3 + 1] = (s0[2] + a * (s1[2] - s0[2])) / 255;
  PLASMA_LUT[i * 3 + 2] = (s0[3] + a * (s1[3] - s0[3])) / 255;
}

// Reusable scratch objects (zero GC churn per frame)
const _mat4 = new THREE.Matrix4();
const _pos = new THREE.Vector3();
const _quat = new THREE.Quaternion();
const _scale = new THREE.Vector3();
const _norm = new THREE.Vector3();
const _unitZ = new THREE.Vector3(0, 0, 1);
const _idQuat = new THREE.Quaternion();
const _col = new THREE.Color();

// Client-side state
let lastPts = null, lastNorms = null, lastRanges = null, lastProbs = null, lastLocalProbs = null, lastRgb = null;
let currentSMax = 15.0;
let colorMode = 'range';
let geomMode = 'patches';
let elemSize = 0.08;
let lastVersion = -1;

function computePointColors() {
  const n = lastPts ? lastPts.length / 3 : 0;
  const colors = new Float32Array(n * 3);
  let vmin = 0.0, vmax = currentSMax, label = 'Range (m)';
  if (colorMode === 'rgb') { vmin = 0.0; vmax = 1.0; label = lastRgb ? 'Learned Color (RGB)' : 'Range (no RGB head)'; }
  else if (colorMode === 'z') { vmin = 0.0; vmax = 3.0; label = 'Height Z (m)'; }
  else if (colorMode === 'prob') { vmin = 0.0; vmax = 1.0; label = 'Return Prob (Total)'; }
  else if (colorMode === 'local_prob') { vmin = 0.0; vmax = 1.0; label = 'Local Return Prob (±0.25m)'; }
  else if (colorMode === 'density') { vmin = 0.0; vmax = 1.0; label = '3D Field Density'; }
  else if (colorMode === 'normal') { vmin = -1.0; vmax = 1.0; label = 'Normal XYZ -> RGB'; }

  document.getElementById('cbar-min').textContent = vmin.toFixed(1);
  document.getElementById('cbar-mid').textContent = label;
  document.getElementById('cbar-max').textContent = vmax.toFixed(1);

  if (colorMode === 'rgb' && lastRgb && lastRgb.length === n * 3) {
    colors.set(lastRgb);
    return colors;
  }

  if (colorMode === 'normal' && lastNorms) {
    for (let i = 0; i < n; i++) {
      colors[i * 3 + 0] = Math.max(0, Math.min(1, lastNorms[i * 3 + 0] * 0.5 + 0.5));
      colors[i * 3 + 1] = Math.max(0, Math.min(1, lastNorms[i * 3 + 1] * 0.5 + 0.5));
      colors[i * 3 + 2] = Math.max(0, Math.min(1, lastNorms[i * 3 + 2] * 0.5 + 0.5));
    }
    return colors;
  }

  const inv = 1.0 / Math.max(1e-6, vmax - vmin);
  for (let i = 0; i < n; i++) {
    const val = colorMode === 'z' ? lastPts[i * 3 + 2]
              : colorMode === 'prob' ? lastProbs[i]
              : (colorMode === 'local_prob' || colorMode === 'density') ? (lastLocalProbs ? lastLocalProbs[i] : lastProbs[i])
              : lastRanges[i];
    const idx = Math.max(0, Math.min(255, Math.round((val - vmin) * inv * 255)));
    colors[i * 3 + 0] = PLASMA_LUT[idx * 3 + 0];
    colors[i * 3 + 1] = PLASMA_LUT[idx * 3 + 1];
    colors[i * 3 + 2] = PLASMA_LUT[idx * 3 + 2];
  }
  return colors;
}

const CLUMP_PALETTE = [
  [0.95, 0.45, 0.35], [0.30, 0.78, 0.95], [0.42, 0.88, 0.52], [0.98, 0.78, 0.25],
  [0.78, 0.45, 0.98], [0.98, 0.55, 0.78], [0.35, 0.92, 0.82], [0.98, 0.62, 0.25],
  [0.58, 0.68, 0.98], [0.85, 0.92, 0.38], [0.92, 0.38, 0.58], [0.45, 0.82, 0.68],
];

function rebuildMeshColors() {
  if (!lastMeshVerts || lastMeshVerts.length === 0 || !lastMeshIdx) return;
  const n = lastMeshVerts.length / 3;
  const useAlpha = meshDensityAlpha && lastMeshDensities && lastMeshDensities.length === n;
  const stride = useAlpha ? 4 : 3;
  const colors = new Float32Array(n * stride);

  // Update colorbar when in pure mesh mode so density / z / range labels stay accurate
  if (geomMode === 'mesh') {
    let vmin = 0.0, vmax = currentSMax, label = 'Range (m)';
    if (colorMode === 'rgb') { vmin = 0.0; vmax = 1.0; label = lastMeshRgb ? 'Learned Color (RGB)' : 'Range (no RGB head)'; }
    else if (colorMode === 'z') { vmin = 0.0; vmax = 3.0; label = 'Height Z (m)'; }
    else if (colorMode === 'density' || colorMode === 'prob' || colorMode === 'local_prob') {
      vmin = 0.0; vmax = 1.0; label = '3D Field Density';
    } else if (colorMode === 'normal') { vmin = -1.0; vmax = 1.0; label = 'Normal XYZ -> RGB'; }
    else if (colorMode === 'clump') { vmin = 0.0; vmax = 1.0; label = 'Clump ID (MC)'; }
    document.getElementById('cbar-min').textContent = vmin.toFixed(1);
    document.getElementById('cbar-mid').textContent = label;
    document.getElementById('cbar-max').textContent = vmax.toFixed(1);
  }

  if (colorMode === 'rgb' && lastMeshRgb && lastMeshRgb.length === n * 3) {
    for (let i = 0; i < n; i++) {
      colors[i * stride + 0] = Math.max(0, Math.min(1, lastMeshRgb[i * 3 + 0]));
      colors[i * stride + 1] = Math.max(0, Math.min(1, lastMeshRgb[i * 3 + 1]));
      colors[i * stride + 2] = Math.max(0, Math.min(1, lastMeshRgb[i * 3 + 2]));
    }
  } else if (colorMode === 'clump' && lastMeshRegions) {
    for (let i = 0; i < n; i++) {
      const c = CLUMP_PALETTE[lastMeshRegions[i] % CLUMP_PALETTE.length];
      colors[i * stride + 0] = c[0];
      colors[i * stride + 1] = c[1];
      colors[i * stride + 2] = c[2];
    }
  } else if (colorMode === 'normal' && lastMeshNorms) {
    for (let i = 0; i < n; i++) {
      colors[i * stride + 0] = Math.max(0, Math.min(1, lastMeshNorms[i * 3 + 0] * 0.5 + 0.5));
      colors[i * stride + 1] = Math.max(0, Math.min(1, lastMeshNorms[i * 3 + 1] * 0.5 + 0.5));
      colors[i * stride + 2] = Math.max(0, Math.min(1, lastMeshNorms[i * 3 + 2] * 0.5 + 0.5));
    }
  } else if ((colorMode === 'density' || colorMode === 'prob' || colorMode === 'local_prob') && lastMeshDensities) {
    // Map interior-probed 3D field density [0, 1] through Plasma LUT
    // (deep violet = porous foliage, magenta = glass windows, bright yellow/orange = solid walls/trunks)
    for (let i = 0; i < n; i++) {
      const d = lastMeshDensities[i];
      const idx = Math.max(0, Math.min(255, Math.round(d * 255)));
      colors[i * stride + 0] = PLASMA_LUT[idx * 3 + 0];
      colors[i * stride + 1] = PLASMA_LUT[idx * 3 + 1];
      colors[i * stride + 2] = PLASMA_LUT[idx * 3 + 2];
    }
  } else if (colorMode === 'prob' || colorMode === 'local_prob' || colorMode === 'density') {
    for (let i = 0; i < n; i++) {
      colors[i * stride + 0] = 0.78;
      colors[i * stride + 1] = 0.84;
      colors[i * stride + 2] = 0.92;
    }
  } else {
    const vmin = 0.0;
    const vmax = colorMode === 'z' ? 3.0 : currentSMax;
    const inv = 1.0 / Math.max(1e-6, vmax - vmin);
    const sx = sensorMarker.position.x, sy = sensorMarker.position.y, sz = sensorMarker.position.z;
    for (let i = 0; i < n; i++) {
      const vx = lastMeshVerts[i * 3], vy = lastMeshVerts[i * 3 + 1], vz = lastMeshVerts[i * 3 + 2];
      const val = colorMode === 'z' ? vz : Math.hypot(vx - sx, vy - sy, vz - sz);
      const idx = Math.max(0, Math.min(255, Math.round((val - vmin) * inv * 255)));
      colors[i * stride + 0] = PLASMA_LUT[idx * 3 + 0];
      colors[i * stride + 1] = PLASMA_LUT[idx * 3 + 1];
      colors[i * stride + 2] = PLASMA_LUT[idx * 3 + 2];
    }
  }

  const SOLID_THRESH = 0.72;
  if (useAlpha) {
    for (let i = 0; i < n; i++) {
      const d = lastMeshDensities[i];
      // Solid walls/trunks (>= 0.72) -> opaque 1.0; porous foliage/glass -> smooth alpha [0.16, 0.82]
      const a = d >= SOLID_THRESH
        ? 1.0
        : Math.max(0.16, Math.min(0.82, 0.16 + 0.66 * ((d - 0.25) / (SOLID_THRESH - 0.25))));
      colors[i * 4 + 3] = a;
    }

    // Split triangles cleanly into opaque solid layer + translucent porous layer
    const nt = lastMeshIdx.length / 3;
    const solidTmp = new Uint32Array(lastMeshIdx.length);
    const porousTmp = new Uint32Array(lastMeshIdx.length);
    let ns = 0, np = 0;
    for (let t = 0; t < nt; t++) {
      const i0 = lastMeshIdx[t * 3 + 0];
      const i1 = lastMeshIdx[t * 3 + 1];
      const i2 = lastMeshIdx[t * 3 + 2];
      const dAvg = (lastMeshDensities[i0] + lastMeshDensities[i1] + lastMeshDensities[i2]) * (1.0 / 3.0);
      if (dAvg >= SOLID_THRESH) {
        solidTmp[ns++] = i0; solidTmp[ns++] = i1; solidTmp[ns++] = i2;
      } else {
        porousTmp[np++] = i0; porousTmp[np++] = i1; porousTmp[np++] = i2;
      }
    }
    const colorAttr = new THREE.BufferAttribute(colors, 4);
    mcSolidGeom.setAttribute('color', colorAttr);
    mcPorousGeom.setAttribute('color', colorAttr);
    mcSolidGeom.setIndex(new THREE.BufferAttribute(solidTmp.subarray(0, ns), 1));
    mcPorousGeom.setIndex(new THREE.BufferAttribute(porousTmp.subarray(0, np), 1));
  } else {
    const colorAttr = new THREE.BufferAttribute(colors, 3);
    mcSolidGeom.setAttribute('color', colorAttr);
    mcSolidGeom.setIndex(new THREE.BufferAttribute(lastMeshIdx, 1));
    mcPorousGeom.setIndex(new THREE.BufferAttribute(new Uint32Array(0), 1));
  }
  syncMeshControlsUI();
}

function isMeshMode() {
  return geomMode === 'mesh' || geomMode === 'mesh+patches';
}

function syncMeshControlsUI() {
  const show = isMeshMode();
  document.getElementById('mesh-controls').style.display = show ? 'flex' : 'none';
  const hasVerts = show && lastMeshVerts !== null && lastMeshVerts.length > 0;
  mcSolidMesh.visible = hasVerts && mcSolidGeom.index !== null && mcSolidGeom.index.count > 0;
  mcPorousMesh.visible = hasVerts && meshDensityAlpha && mcPorousGeom.index !== null && mcPorousGeom.index.count > 0;
}

function rebuildCloudVisual() {
  const n = lastPts ? lastPts.length / 3 : 0;
  const showPatches = (geomMode === 'patches' || geomMode === 'mesh+patches');
  pointsMesh.visible = (geomMode === 'points');
  if (sphereInstMesh) sphereInstMesh.visible = (geomMode === 'spheres');
  if (patchInstMesh) patchInstMesh.visible = showPatches;
  syncMeshControlsUI();
  if (isMeshMode()) rebuildMeshColors();

  if (geomMode === 'mesh') return;

  if (n === 0) {
    cloudGeom.setAttribute('position', new THREE.BufferAttribute(new Float32Array(0), 3));
    if (sphereInstMesh) sphereInstMesh.count = 0;
    if (patchInstMesh) patchInstMesh.count = 0;
    return;
  }

  const colors = computePointColors();

  if (geomMode === 'points') {
    cloudMat.size = elemSize;
    cloudGeom.setAttribute('position', new THREE.BufferAttribute(lastPts, 3));
    cloudGeom.setAttribute('color', new THREE.BufferAttribute(colors, 3));
    cloudGeom.computeBoundingSphere();
  } else {
    ensureInstancedMeshes(n);
    sphereInstMesh.visible = (geomMode === 'spheres');
    patchInstMesh.visible = showPatches;

    if (geomMode === 'spheres') {
      _scale.set(elemSize, elemSize, elemSize);
      sphereInstMesh.count = n;
      for (let i = 0; i < n; i++) {
        _pos.set(lastPts[i * 3], lastPts[i * 3 + 1], lastPts[i * 3 + 2]);
        _mat4.compose(_pos, _idQuat, _scale);
        sphereInstMesh.setMatrixAt(i, _mat4);
        _col.setRGB(colors[i * 3], colors[i * 3 + 1], colors[i * 3 + 2]);
        sphereInstMesh.setColorAt(i, _col);
      }
      sphereInstMesh.instanceMatrix.needsUpdate = true;
      if (sphereInstMesh.instanceColor) sphereInstMesh.instanceColor.needsUpdate = true;
    } else if (showPatches) {
      const ps = elemSize * 1.65; // slightly larger disc so neighboring patches tile cleanly
      _scale.set(ps, ps, ps);
      patchInstMesh.count = n;
      for (let i = 0; i < n; i++) {
        _pos.set(lastPts[i * 3], lastPts[i * 3 + 1], lastPts[i * 3 + 2]);
        _norm.set(lastNorms[i * 3], lastNorms[i * 3 + 1], lastNorms[i * 3 + 2]);
        if (_norm.lengthSq() < 1e-6) _norm.set(0, 0, 1);
        else _norm.normalize();
        // Handle anti-parallel (0, 0, -1) cleanly
        if (_norm.z < -0.9999) _quat.set(1, 0, 0, 0);
        else _quat.setFromUnitVectors(_unitZ, _norm);
        _mat4.compose(_pos, _quat, _scale);
        patchInstMesh.setMatrixAt(i, _mat4);
        _col.setRGB(colors[i * 3], colors[i * 3 + 1], colors[i * 3 + 2]);
        patchInstMesh.setColorAt(i, _col);
      }
      patchInstMesh.instanceMatrix.needsUpdate = true;
      if (patchInstMesh.instanceColor) patchInstMesh.instanceColor.needsUpdate = true;
    }
  }
}

function drawSparkline(history) {
  const cvs = document.getElementById('loss-canvas');
  const ctx = cvs.getContext('2d');
  const W = cvs.width, H = cvs.height;
  ctx.clearRect(0, 0, W, H);
  if (!history || history.length < 2) {
    ctx.fillStyle = '#6e7681';
    ctx.font = '10px monospace';
    ctx.fillText('Waiting for loss curve...', 10, H / 2 + 3);
    return;
  }
  const vals = history.filter(v => Number.isFinite(v));
  if (vals.length < 2) return;
  const minV = Math.min(...vals);
  const maxV = Math.max(...vals);
  const span = Math.max(1e-5, maxV - minV);
  const pad = 8;

  ctx.strokeStyle = '#58a6ff';
  ctx.lineWidth = 1.8;
  ctx.beginPath();
  for (let i = 0; i < vals.length; i++) {
    const x = pad + (i / (vals.length - 1)) * (W - 2 * pad);
    const y = (H - pad) - ((vals[i] - minV) / span) * (H - 2 * pad);
    if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
  }
  ctx.stroke();

  ctx.fillStyle = '#8b949e';
  ctx.font = '9px monospace';
  ctx.fillText(`max ${maxV.toFixed(2)}`, 5, 11);
  ctx.fillText(`min ${minV.toFixed(2)}`, 5, H - 4);
}

let lastSceneVersion = 0;
let lastDataDir = null;
let sceneModelTag = 'hash';
let lastEpochFloat = 0.0;

function clearThreeGroup(group) {
  while (group.children.length > 0) {
    const ch = group.children[0];
    group.remove(ch);
    if (ch.geometry) ch.geometry.dispose();
    if (ch.material) {
      if (Array.isArray(ch.material)) ch.material.forEach(m => m.dispose());
      else ch.material.dispose();
    }
  }
}

// Load scene geometry from /api/scene (supports hot-reload when switching maps)
async function loadScene(isReload = false) {
  try {
    const resp = await fetch('/api/scene', { cache: 'no-store' });
    const data = await resp.json();
    const dataDirChanged = isReload && data.data_dir && lastDataDir && (data.data_dir !== lastDataDir);
    if (data.scene_version !== undefined) lastSceneVersion = Number(data.scene_version);
    if (data.data_dir) lastDataDir = data.data_dir;
    if (data.model) sceneModelTag = String(data.model);

    if (data.render_pos && (!isReload || dataDirChanged)) {
      sensorZ = Number(data.render_pos[2]);
      sensorMarker.position.set(data.render_pos[0], data.render_pos[1], sensorZ);
      sensorLight.position.copy(sensorMarker.position);
      controls.target.copy(sensorMarker.position);
      camera.position.copy(sensorMarker.position).add(DEFAULT_CAM_OFFSET);
      controls.update();
    }
    if (Array.isArray(data.mesh_chunks) && data.mesh_chunks.length > 0) {
      chunkBoxEntries = [];
      clearThreeGroup(chunkBoundsGroup);
      for (const ch of data.mesh_chunks) {
        const bmin = ch.bbox_min;
        const bmax = ch.bbox_max;
        const sx = Math.max(1e-3, bmax[0] - bmin[0]);
        const sy = Math.max(1e-3, bmax[1] - bmin[1]);
        const sz = Math.max(1e-3, bmax[2] - bmin[2]);
        const boxGeom = new THREE.BoxGeometry(sx, sy, sz);
        const edgesGeom = new THREE.EdgesGeometry(boxGeom);
        const mat = new THREE.LineBasicMaterial({
          color: 0x64748b,
          transparent: true,
          opacity: 0.30,
          depthWrite: false,
        });
        const line = new THREE.LineSegments(edgesGeom, mat);
        line.position.set(0.5 * (bmin[0] + bmax[0]), 0.5 * (bmin[1] + bmax[1]), 0.5 * (bmin[2] + bmax[2]));
        chunkBoundsGroup.add(line);
        chunkBoxEntries.push({ cx: ch.cx, cy: ch.cy, bbox_min: bmin, bbox_max: bmax, line, mat });
      }
      if (!isReload) showChunkBounds = (chunkBoxEntries.length > 1);
      highlightOccupiedChunk();
      updateChunksButton();
    }
    if (data.s_max) currentSMax = data.s_max;
    if (data.model) document.getElementById('hud-title').textContent = `LiZARD Live (${data.model.toUpperCase()} SCK)`;
    if (data.model_mem_str) document.getElementById('st-mem').textContent = data.model_mem_str;
    else if (data.model_mem_mb !== undefined) document.getElementById('st-mem').textContent = `${data.model_mem_mb.toFixed(2)} MB`;
    if (data.raw_train_mem_str) document.getElementById('st-raw-mem').textContent = data.raw_train_mem_str;

    if (!isReload) {
      if (data.no_gt_scene) gtMode = 'off';
      else if (data.gt_style) gtMode = data.gt_style;
      if (data.point_style) {
        geomMode = data.point_style;
        document.getElementById('sel-geom').value = geomMode;
      }
      if (data.mesh_iso !== undefined) {
        document.getElementById('rng-iso').value = data.mesh_iso;
        document.getElementById('lbl-iso').textContent = Number(data.mesh_iso).toFixed(2);
      }
      if (data.clump_isolate !== undefined) {
        document.getElementById('rng-iso-clump').value = data.clump_isolate;
        document.getElementById('lbl-clump').textContent = Number(data.clump_isolate).toFixed(2);
      }
      if (data.mesh_res !== undefined) {
        document.getElementById('sel-mres').value = String(data.mesh_res);
      }
      if (data.mask_unobserved !== undefined) {
        document.getElementById('chk-mask-unobs').checked = Boolean(data.mask_unobserved);
      }
      if (data.show_unobserved !== undefined) {
        showUnobs = Boolean(data.show_unobserved);
        updateUnobsButton();
      }
      if (data.show_train_scans) {
        showRawData = true;
        updateRawScansUI();
        ensureRawScansLoaded();
      }
      if (data.color_by) {
        colorMode = data.color_by === 'probability' ? 'prob' : data.color_by;
        document.getElementById('sel-color').value = colorMode;
      }
      if (data.render_elev_min !== undefined) {
        document.getElementById('rng-emin').value = data.render_elev_min;
        document.getElementById('lbl-emin').textContent = Math.round(data.render_elev_min);
      }
      if (data.render_elev_max !== undefined) {
        document.getElementById('rng-emax').value = data.render_elev_max;
        document.getElementById('lbl-emax').textContent = Math.round(data.render_elev_max);
      }
      if (data.render_channels !== undefined) {
        document.getElementById('rng-ch').value = data.render_channels;
        document.getElementById('lbl-ch').textContent = data.render_channels;
      }
    } else {
      // Force fresh mesh, unobserved overlay, and raw training scans for the newly loaded map
      lastMeshVersion = -1;
      lastUnobsVersion = -1;
      rawDataLoaded = false;
      rawMeta = null;
      clearThreeGroup(rawScansGroup);
      clearThreeGroup(rawPosesGroup);
      rawPointsObj = null;
      if (showRawData) {
        ensureRawScansLoaded();
      }
    }
    syncMeshControlsUI();
    applyGtMode();

    clearThreeGroup(gtFillGroup);
    clearThreeGroup(gtWireGroup);

    const meshLib = data.mesh_library || {};
    const meshGeomCache = {};
    function getMeshGeom(meshPath) {
      if (meshGeomCache[meshPath]) return meshGeomCache[meshPath];
      const entry = meshLib[meshPath];
      if (!entry) return null;
      const g = new THREE.BufferGeometry();
      g.setAttribute('position', new THREE.Float32BufferAttribute(entry.verts, 3));
      g.setIndex(entry.faces);
      g.computeVertexNormals();
      meshGeomCache[meshPath] = g;
      return g;
    }
    function buildWedgeGeom(size, profile) {
      const hx = size[0] * 0.5, hy = size[1] * 0.5, hz = size[2] * 0.5;
      let v;
      if (profile === 'ramp') {
        v = [
          -hx, -hy, -hz,   hx, -hy, -hz,  -hx, -hy,  hz,
          -hx,  hy, -hz,   hx,  hy, -hz,  -hx,  hy,  hz,
        ];
      } else {
        v = [
          -hx, -hy, -hz,  -hx,  hy, -hz,  -hx, 0,  hz,
           hx, -hy, -hz,   hx,  hy, -hz,   hx, 0,  hz,
        ];
      }
      const idx = [
        0, 1, 2,  3, 5, 4,
        0, 3, 4,  0, 4, 1,
        1, 4, 5,  1, 5, 2,
        2, 5, 3,  2, 3, 0,
      ];
      const g = new THREE.BufferGeometry();
      g.setAttribute('position', new THREE.Float32BufferAttribute(v, 3));
      g.setIndex(idx);
      g.computeVertexNormals();
      return g;
    }

    const palette = [0x4ea8de, 0x56cfe1, 0x64dfdf, 0x80ffdb, 0xf77f00, 0xfcbf49, 0xe63946, 0xa8dadc];
    (data.scene_objects || []).forEach((obj, idx) => {
      const name = (obj.name || '').toLowerCase();
      const isFoliage =
        name.includes('foliage') || name.includes('crown') || name.includes('leaf') ||
        name.includes('leaves') || name.includes('canopy') || name.includes('bush') ||
        name.includes('shrub') || name.includes('hedge') || name.includes('pine_foliage');
      const isWood = name.includes('trunk') || name.includes('branch') || name.includes('log') || name.includes('picket');
      const isFenceMesh = name.includes('fence_mesh');
      const isFenceMetal = name.includes('fence_') && !isFenceMesh;
      const isWindow = name.includes('window') || name.includes('glass');
      const isVehicle =
        (name.includes('sedan') || name.includes('pickup') || name.includes('suv') || name.includes('reboot_van')) && !isWindow;
      const isRoof = name.includes('roof') || name.includes('gable');
      const isWall = obj.density >= 50 && !isWood && !isFenceMetal && !isVehicle && !isRoof;

      let color = palette[idx % palette.length];
      let opacity = 0.28;
      if (isFoliage) { color = 0x22c55e; opacity = 0.26; }
      else if (isWood) { color = 0x8b5a2b; opacity = 0.26; }
      else if (isFenceMesh) { color = 0x94a3b8; opacity = 0.22; }
      else if (isFenceMetal) { color = 0x64748b; opacity = 0.55; }
      else if (isWindow) { color = 0x38bdf8; opacity = 0.22; }
      else if (isVehicle) { color = name.includes('reboot') ? 0x3b82f6 : 0xef4444; opacity = 0.34; }
      else if (isRoof) { color = 0x9a5b3c; opacity = 0.16; }
      else if (isWall) { color = 0x4b5c73; opacity = 0.10; }

      const mat = new THREE.MeshStandardMaterial({
        color,
        transparent: true,
        opacity,
        roughness: isWall ? 0.7 : 0.28,
        metalness: 0.05,
        depthWrite: false,
        side: (isWall || isWindow) ? THREE.DoubleSide : THREE.FrontSide,
      });
      const edgeMat = new THREE.LineBasicMaterial({ color, transparent: true, opacity: isWall ? 0.25 : 0.42 });

      let geom = null;
      if (obj.type === 'box') {
        geom = new THREE.BoxGeometry(obj.size[0], obj.size[1], obj.size[2]);
      } else if (obj.type === 'sphere') {
        geom = new THREE.SphereGeometry(obj.radius, 24, 18);
      } else if (obj.type === 'cylinder') {
        geom = new THREE.CylinderGeometry(obj.radius, obj.radius, obj.height, 24);
      } else if (obj.type === 'cone') {
        geom = new THREE.CylinderGeometry(obj.radius_top || 0.0, obj.radius_bottom, obj.height, 20);
      } else if (obj.type === 'ellipsoid') {
        geom = new THREE.SphereGeometry(1.0, 20, 14);
      } else if (obj.type === 'wedge') {
        geom = buildWedgeGeom(obj.size, obj.profile || 'gable');
      } else if (obj.type === 'mesh') {
        geom = getMeshGeom(obj.mesh_path);
      }
      if (!geom) return;

      const mesh = new THREE.Mesh(geom, mat);
      mesh.position.set(...obj.center);

      const edges = new THREE.LineSegments(new THREE.EdgesGeometry(geom, 18), edgeMat);
      edges.position.set(...obj.center);

      if (obj.type === 'ellipsoid' && obj.radii) {
        mesh.scale.set(...obj.radii);
        edges.scale.set(...obj.radii);
      } else if (obj.type === 'mesh' && obj.scale) {
        const sc = Array.isArray(obj.scale) ? obj.scale : [obj.scale, obj.scale, obj.scale];
        mesh.scale.set(...sc);
        edges.scale.set(...sc);
      }

      if (obj.type === 'cylinder' || obj.type === 'cone') {
        const axis = new THREE.Vector3(...(obj.axis || [0, 0, 1])).normalize();
        const q = new THREE.Quaternion().setFromUnitVectors(new THREE.Vector3(0, 1, 0), axis);
        mesh.quaternion.copy(q);
        edges.quaternion.copy(q);
      } else if ((obj.type === 'box' || obj.type === 'ellipsoid' || obj.type === 'wedge' || obj.type === 'mesh') && obj.rotation) {
        const r = obj.rotation;
        const m4 = new THREE.Matrix4().set(
          r[0][0], r[0][1], r[0][2], 0,
          r[1][0], r[1][1], r[1][2], 0,
          r[2][0], r[2][1], r[2][2], 0,
          0, 0, 0, 1
        );
        mesh.quaternion.setFromRotationMatrix(m4);
        edges.quaternion.setFromRotationMatrix(m4);
      }

      gtFillGroup.add(mesh);
      gtWireGroup.add(edges);
    });
  } catch (e) {
    console.error('Failed to load scene:', e);
  }
}

// Poll binary frames from /api/frame
async function pollFrame() {
  try {
    const resp = await fetch(`/api/frame?v=${lastVersion}`, { cache: 'no-store' });
    if (resp.status === 200) {
      const buf = await resp.arrayBuffer();
      const dv = new DataView(buf);
      const metaLen = dv.getUint32(0, true);
      const metaStr = new TextDecoder().decode(new Uint8Array(buf, 4, metaLen));
      const meta = JSON.parse(metaStr);

      let offset = 4 + metaLen;
      offset = (offset + 3) & ~3; // 4-byte alignment
      const n = meta.num_points || 0;
      const pts = new Float32Array(buf, offset, n * 3);
      const norms = new Float32Array(buf, offset + n * 12, n * 3);
      const rngs = new Float32Array(buf, offset + n * 24, n);
      const probs = new Float32Array(buf, offset + n * 28, n);
      const localProbs = new Float32Array(buf, offset + n * 32, n);
      const rgb = meta.has_color ? new Float32Array(buf, offset + n * 36, n * 3) : null;

      lastVersion = meta.version;
      lastEpochFloat = Number(meta.epoch_float || 0);
      currentSMax = meta.s_max || currentSMax;
      if (meta.scene_version && lastSceneVersion > 0 && Number(meta.scene_version) !== lastSceneVersion) {
        loadScene(true);
      }
      lastPts = pts;
      lastNorms = norms;
      lastRanges = rngs;
      lastProbs = probs;
      lastLocalProbs = localProbs;
      lastRgb = rgb;

      rebuildCloudVisual();

      // Update HUD
      document.getElementById('st-epoch').textContent = `${meta.epoch_float.toFixed(2)} / ${meta.total_epochs}`;
      document.getElementById('st-loss').textContent = Number.isFinite(meta.loss) ? meta.loss.toFixed(4) : '--';
      document.getElementById('st-rps').textContent = meta.rays_per_sec > 0 ? `${Math.round(meta.rays_per_sec).toLocaleString()}/s` : '--';
      document.getElementById('st-pts').textContent = `${n.toLocaleString()} (${Math.round(meta.render_ms)}ms)`;

      const badge = document.getElementById('status-badge');
      badge.className = 'badge';
      if (meta.paused) { badge.textContent = 'Paused'; badge.classList.add('paused'); }
      else if ((meta.status || '').startsWith('Loaded')) { badge.textContent = meta.status; badge.classList.add('loaded'); }
      else if ((meta.status || '').startsWith('Complete')) { badge.textContent = 'Complete'; badge.classList.add('done'); }
      else { badge.textContent = meta.status || 'Training'; }

      document.getElementById('btn-pause').textContent = meta.paused ? 'Resume (Space)' : 'Pause (Space)';
      document.getElementById('btn-mode').textContent = `Mode: ${meta.render_method === 'threshold' ? 'Threshold' : 'Sample'} (M)`;
      drawSparkline(meta.loss_history);
    }
  } catch (e) {
    // Server restarting or unreachable
  }
  setTimeout(pollFrame, 100);
}

// Poll binary 3D Marching Cubes meshes from /api/mesh
async function pollMesh() {
  try {
    if (isMeshMode()) {
      const resp = await fetch(`/api/mesh?v=${lastMeshVersion}`, { cache: 'no-store' });
      if (resp.status === 200) {
        const buf = await resp.arrayBuffer();
        const dv = new DataView(buf);
        const metaLen = dv.getUint32(0, true);
        const metaStr = new TextDecoder().decode(new Uint8Array(buf, 4, metaLen));
        const meta = JSON.parse(metaStr);

        let offset = (4 + metaLen + 3) & ~3;
        const nv = meta.num_verts || 0;
        const nt = meta.num_tris || 0;
        const verts = new Float32Array(buf, offset, nv * 3);
        const norms = new Float32Array(buf, offset + nv * 12, nv * 3);
        const regions = new Uint32Array(buf, offset + nv * 24, nv);
        const densities = new Float32Array(buf, offset + nv * 28, nv);
        const indices = new Uint32Array(buf, offset + nv * 32, nt * 3);
        const meshRgb = meta.has_color ? new Float32Array(buf, offset + nv * 32 + nt * 12, nv * 3) : null;

        lastMeshVersion = meta.version;
        meshTrisCount = nt;
        meshMsLast = meta.mesh_ms || 0;
        lastMeshVerts = verts;
        lastMeshNorms = norms;
        lastMeshRegions = regions;
        lastMeshDensities = densities;
        lastMeshIdx = indices;
        lastMeshRgb = meshRgb;

        const posAttr = new THREE.BufferAttribute(verts, 3);
        const normAttr = new THREE.BufferAttribute(norms, 3);
        mcSolidGeom.setAttribute('position', posAttr);
        mcSolidGeom.setAttribute('normal', normAttr);
        mcPorousGeom.setAttribute('position', posAttr);
        mcPorousGeom.setAttribute('normal', normAttr);
        rebuildMeshColors();
        mcSolidGeom.computeBoundingSphere();
        mcPorousGeom.computeBoundingSphere();
        syncMeshControlsUI();

        if (geomMode === 'mesh') {
          document.getElementById('st-pts').textContent = `${nt.toLocaleString()} tris (${Math.round(meshMsLast)}ms)`;
        }
      }
    }
  } catch (e) {}
  setTimeout(pollMesh, 120);
}

// Poll binary 3D Unobserved / Blind-Zone mesh from /api/unobs
async function pollUnobs() {
  try {
    if (showUnobs) {
      const resp = await fetch(`/api/unobs?v=${lastUnobsVersion}`, { cache: 'no-store' });
      if (resp.status === 200) {
        const buf = await resp.arrayBuffer();
        const dv = new DataView(buf);
        const metaLen = dv.getUint32(0, true);
        const metaStr = new TextDecoder().decode(new Uint8Array(buf, 4, metaLen));
        const meta = JSON.parse(metaStr);

        let offset = (4 + metaLen + 3) & ~3;
        const nv = meta.num_verts || 0;
        const nt = meta.num_tris || 0;
        const verts = new Float32Array(buf, offset, nv * 3);
        const norms = new Float32Array(buf, offset + nv * 12, nv * 3);
        const indices = new Uint32Array(buf, offset + nv * 24, nt * 3);

        lastUnobsVersion = meta.version;
        lastObsPct = meta.observed_pct || 0.0;

        unobsGeom.setAttribute('position', new THREE.BufferAttribute(verts, 3));
        unobsGeom.setAttribute('normal', new THREE.BufferAttribute(norms, 3));
        unobsGeom.setIndex(new THREE.BufferAttribute(indices, 1));
        unobsGeom.computeBoundingSphere();
        updateUnobsButton();
      }
    }
  } catch (e) {}
  setTimeout(pollUnobs, 150);
}

async function sendControl(action, extra = {}) {
  try {
    await fetch('/api/control', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ action, ...extra }),
    });
  } catch (e) {}
}

let sensorTimer = null;
function scheduleSensorUpdate() {
  const eminEl = document.getElementById('rng-emin');
  const emaxEl = document.getElementById('rng-emax');
  const chEl = document.getElementById('rng-ch');
  let emin = parseFloat(eminEl.value);
  let emax = parseFloat(emaxEl.value);
  const ch = parseInt(chEl.value, 10);

  if (emin > emax - 1) {
    emax = Math.min(60, emin + 1);
    emaxEl.value = emax;
  }
  document.getElementById('lbl-emin').textContent = Math.round(emin);
  document.getElementById('lbl-emax').textContent = Math.round(emax);
  document.getElementById('lbl-ch').textContent = ch;

  clearTimeout(sensorTimer);
  sensorTimer = setTimeout(() => {
    sendControl('set_sensor', { elev_min: emin, elev_max: emax, num_detectors: ch });
  }, 75);
}

document.getElementById('rng-emin').addEventListener('input', () => {
  const eminEl = document.getElementById('rng-emin');
  const emaxEl = document.getElementById('rng-emax');
  if (parseFloat(eminEl.value) >= parseFloat(emaxEl.value)) {
    emaxEl.value = Math.min(60, parseFloat(eminEl.value) + 1);
  }
  scheduleSensorUpdate();
});
document.getElementById('rng-emax').addEventListener('input', () => {
  const eminEl = document.getElementById('rng-emin');
  const emaxEl = document.getElementById('rng-emax');
  if (parseFloat(emaxEl.value) <= parseFloat(eminEl.value)) {
    eminEl.value = Math.max(-60, parseFloat(emaxEl.value) - 1);
  }
  scheduleSensorUpdate();
});
document.getElementById('rng-ch').addEventListener('input', scheduleSensorUpdate);

document.getElementById('btn-pause').addEventListener('click', () => sendControl('toggle_pause'));
document.getElementById('btn-reset').addEventListener('click', () => sendControl('reset'));
document.getElementById('btn-mode').addEventListener('click', () => sendControl('toggle_method'));

let meshTimer = null;
function pushMeshSettings(immediate = false) {
  const iso = parseFloat(document.getElementById('rng-iso').value);
  const clump = parseFloat(document.getElementById('rng-iso-clump').value);
  const res = parseInt(document.getElementById('sel-mres').value, 10);
  const maskUnobs = document.getElementById('chk-mask-unobs').checked;
  document.getElementById('lbl-iso').textContent = iso.toFixed(2);
  document.getElementById('lbl-clump').textContent = clump.toFixed(2);
  clearTimeout(meshTimer);
  const doSend = () => sendControl('set_mesh', {
    enabled: isMeshMode(),
    iso_level: iso,
    clump_isolate: clump,
    grid_res: res,
    mask_unobserved: maskUnobs,
  });
  if (immediate) doSend();
  else meshTimer = setTimeout(doSend, 60);
}

function toggleUnobs() {
  showUnobs = !showUnobs;
  updateUnobsButton();
  sendControl('set_unobs', { enabled: showUnobs });
}

document.getElementById('btn-unobs').addEventListener('click', toggleUnobs);
document.getElementById('rng-iso').addEventListener('input', () => pushMeshSettings(false));
document.getElementById('rng-iso-clump').addEventListener('input', () => pushMeshSettings(false));
document.getElementById('chk-mask-unobs').addEventListener('change', () => pushMeshSettings(true));
document.getElementById('chk-mesh-alpha').addEventListener('change', (e) => {
  meshDensityAlpha = Boolean(e.target.checked);
  rebuildMeshColors();
});
document.getElementById('sel-mres').addEventListener('change', () => pushMeshSettings(true));

document.getElementById('sel-geom').addEventListener('change', (e) => {
  geomMode = e.target.value;
  rebuildCloudVisual();
  pushMeshSettings(true);
});
document.getElementById('sel-gt').addEventListener('change', (e) => {
  gtMode = e.target.value;
  applyGtMode();
});
document.getElementById('sel-color').addEventListener('change', (e) => {
  colorMode = e.target.value;
  rebuildCloudVisual();
});
document.getElementById('rng-size').addEventListener('input', (e) => {
  elemSize = parseFloat(e.target.value);
  document.getElementById('lbl-size').textContent = elemSize.toFixed(2);
  rebuildCloudVisual();
});
document.getElementById('btn-cam').addEventListener('click', () => {
  controls.target.copy(sensorMarker.position);
  camera.position.copy(sensorMarker.position).add(DEFAULT_CAM_OFFSET);
  controls.update();
});
function toggleChunkBounds() {
  showChunkBounds = !showChunkBounds;
  updateChunksButton();
}
document.getElementById('btn-chunks').addEventListener('click', toggleChunkBounds);

// --- Save / Load Learned Map UI ---
const saveMapPanel = document.getElementById('save-map-panel');
const loadMapPanel = document.getElementById('load-map-panel');
const mapIoStatus = document.getElementById('map-io-status');
let mapStatusTimer = null;

function setMapStatus(msg, kind = '') {
  clearTimeout(mapStatusTimer);
  if (!msg) {
    mapIoStatus.style.display = 'none';
    return;
  }
  mapIoStatus.textContent = msg;
  mapIoStatus.className = 'map-status' + (kind ? ` ${kind}` : '');
  mapIoStatus.style.display = 'block';
  if (kind === 'ok') {
    mapStatusTimer = setTimeout(() => { mapIoStatus.style.display = 'none'; }, 9000);
  }
}

function defaultSaveFilename() {
  const ds = (lastDataDir || 'map').replace(/\/+$/, '').split('/').pop() || 'map';
  const tag = (sceneModelTag || 'hash').replace(/[^a-z0-9_-]/gi, '_');
  const ep = Math.max(0, Math.round(lastEpochFloat * 10) / 10);
  const epStr = Number.isInteger(ep) ? `${ep}` : `${ep.toFixed(1).replace('.', 'p')}`;
  return `${ds}_${tag}_ep${epStr}.pt`;
}

async function refreshSavedMapsList() {
  const sel = document.getElementById('sel-load-map');
  sel.innerHTML = '<option value="">Loading...</option>';
  try {
    const resp = await fetch('/api/maps', { cache: 'no-store' });
    const data = await resp.json();
    const maps = Array.isArray(data.maps) ? data.maps : [];
    sel.innerHTML = '';
    if (maps.length === 0) {
      const opt = document.createElement('option');
      opt.value = '';
      opt.textContent = `(No maps in ${data.maps_dir || 'saved_maps'}/)`;
      sel.appendChild(opt);
    } else {
      for (const m of maps) {
        const opt = document.createElement('option');
        opt.value = m.path;
        opt.textContent = `${m.name} (${m.size_mb.toFixed(1)} MB)`;
        opt.title = `${m.path} • ${m.mtime}`;
        sel.appendChild(opt);
      }
    }
  } catch (e) {
    sel.innerHTML = '<option value="">Failed to list maps</option>';
  }
}

document.getElementById('btn-save-map').addEventListener('click', () => {
  const opening = saveMapPanel.style.display === 'none';
  loadMapPanel.style.display = 'none';
  saveMapPanel.style.display = opening ? 'flex' : 'none';
  if (opening) {
    const inp = document.getElementById('inp-save-name');
    inp.value = defaultSaveFilename();
    inp.focus();
    inp.select();
  }
});

document.getElementById('btn-save-cancel').addEventListener('click', () => {
  saveMapPanel.style.display = 'none';
});

async function submitSaveMap() {
  const inp = document.getElementById('inp-save-name');
  const btn = document.getElementById('btn-save-confirm');
  const name = (inp.value || '').trim() || defaultSaveFilename();
  btn.disabled = true;
  btn.textContent = 'Saving...';
  setMapStatus(`Saving ${name}...`);
  try {
    const resp = await fetch('/api/save_map', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ name }),
    });
    const data = await resp.json();
    if (resp.ok && data.ok) {
      setMapStatus(`Saved ${data.path} (${data.size_mb.toFixed(1)} MB)`, 'ok');
      saveMapPanel.style.display = 'none';
      if (loadMapPanel.style.display !== 'none') refreshSavedMapsList();
    } else {
      setMapStatus(`Save failed: ${data.error || resp.statusText}`, 'err');
    }
  } catch (e) {
    setMapStatus(`Save failed: ${e}`, 'err');
  } finally {
    btn.disabled = false;
    btn.textContent = 'Confirm Save';
  }
}

document.getElementById('btn-save-confirm').addEventListener('click', submitSaveMap);
document.getElementById('inp-save-name').addEventListener('keydown', (e) => {
  if (e.key === 'Enter') { e.preventDefault(); submitSaveMap(); }
  else if (e.key === 'Escape') { saveMapPanel.style.display = 'none'; }
});

document.getElementById('btn-load-map').addEventListener('click', () => {
  const opening = loadMapPanel.style.display === 'none';
  saveMapPanel.style.display = 'none';
  loadMapPanel.style.display = opening ? 'flex' : 'none';
  if (opening) {
    refreshSavedMapsList();
  }
});

document.getElementById('btn-load-cancel').addEventListener('click', () => {
  loadMapPanel.style.display = 'none';
});

document.getElementById('btn-refresh-maps').addEventListener('click', refreshSavedMapsList);

async function submitLoadMap() {
  const customPath = (document.getElementById('inp-load-path').value || '').trim();
  const selPath = document.getElementById('sel-load-map').value || '';
  const path = customPath || selPath;
  if (!path) {
    setMapStatus('Select a saved map or enter a .pt path first.', 'err');
    return;
  }
  const btn = document.getElementById('btn-load-confirm');
  btn.disabled = true;
  btn.textContent = 'Loading...';
  setMapStatus(`Loading ${path}...`);
  try {
    const resp = await fetch('/api/load_map', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ path }),
    });
    const data = await resp.json();
    if (resp.ok && data.ok) {
      const epStr = Number.isFinite(data.epoch_float) ? ` (ep ${data.epoch_float.toFixed(1)})` : '';
      setMapStatus(`Loaded ${data.name || path}${epStr}`, 'ok');
      loadMapPanel.style.display = 'none';
      document.getElementById('inp-load-path').value = '';
    } else {
      setMapStatus(`Load failed: ${data.error || resp.statusText}`, 'err');
    }
  } catch (e) {
    setMapStatus(`Load failed: ${e}`, 'err');
  } finally {
    btn.disabled = false;
    btn.textContent = 'Load Selected';
  }
}

document.getElementById('btn-load-confirm').addEventListener('click', submitLoadMap);
document.getElementById('inp-load-path').addEventListener('keydown', (e) => {
  if (e.key === 'Enter') { e.preventDefault(); submitLoadMap(); }
  else if (e.key === 'Escape') { loadMapPanel.style.display = 'none'; }
});

document.getElementById('btn-raw-scans').addEventListener('click', toggleRawScans);
document.getElementById('chk-raw-pts').addEventListener('change', updateRawScansUI);
document.getElementById('chk-raw-poses').addEventListener('change', updateRawScansUI);
document.getElementById('rng-raw-pose').addEventListener('input', (e) => {
  rawPoseFilter = parseInt(e.target.value, 10);
  updateRawPoseSelection();
});
document.getElementById('btn-raw-prev').addEventListener('click', () => {
  if (!rawMeta || !rawMeta.poses || rawMeta.poses.length === 0) return;
  if (rawPoseFilter <= 0) rawPoseFilter = rawMeta.poses.length - 1;
  else rawPoseFilter -= 1;
  updateRawPoseSelection();
});
document.getElementById('btn-raw-next').addEventListener('click', () => {
  if (!rawMeta || !rawMeta.poses || rawMeta.poses.length === 0) return;
  if (rawPoseFilter < 0 || rawPoseFilter >= rawMeta.poses.length - 1) rawPoseFilter = 0;
  else rawPoseFilter += 1;
  updateRawPoseSelection();
});
document.getElementById('btn-raw-all').addEventListener('click', () => {
  rawPoseFilter = -1;
  updateRawPoseSelection();
});
document.getElementById('btn-jump-pose').addEventListener('click', () => {
  if (!rawMeta || !rawMeta.poses || rawMeta.poses.length === 0) return;
  const idx = rawPoseFilter >= 0 ? rawPoseFilter : 0;
  const ps = rawMeta.poses[idx];
  if (!ps) return;
  const targetPos = new THREE.Vector3(ps.pos[0], ps.pos[1], ps.pos[2]);
  const camDelta = camera.position.clone().sub(controls.target);
  sensorZ = ps.pos[2];
  sensorMarker.position.copy(targetPos);
  sensorLight.position.copy(targetPos);
  controls.target.copy(targetPos);
  camera.position.copy(targetPos).add(camDelta);
  controls.update();
  highlightOccupiedChunk();
  sendControl('set_sensor_pos', { pos: [ps.pos[0], ps.pos[1], ps.pos[2]], use_z: true });
});
document.getElementById('sel-raw-color').addEventListener('change', (e) => {
  rawColorMode = e.target.value;
  rebuildRawScanColors();
});
document.getElementById('rng-raw-size').addEventListener('input', (e) => {
  rawPtSize = parseFloat(e.target.value);
  document.getElementById('lbl-raw-size').textContent = rawPtSize.toFixed(2);
  if (rawPointsMat) {
    rawPointsMat.size = rawPtSize;
    rawPointsMat.needsUpdate = true;
  }
});

const GEOM_CYCLE = ['patches', 'mesh', 'mesh+patches', 'spheres', 'points'];
const GT_CYCLE = ['transparent', 'both', 'wireframe', 'off'];
const keysDown = new Set();
function normMoveKey(key) {
  if (key === 'ArrowUp' || key === 'ArrowDown' || key === 'ArrowLeft' || key === 'ArrowRight' || key === 'Shift') {
    return key;
  }
  return key.toLowerCase();
}
window.addEventListener('blur', () => keysDown.clear());
window.addEventListener('keyup', (e) => keysDown.delete(normMoveKey(e.key)));
window.addEventListener('keydown', (e) => {
  if (e.target.tagName === 'INPUT' || e.target.tagName === 'SELECT') return;
  const nk = normMoveKey(e.key);
  if (
    nk === 'w' || nk === 'a' || nk === 's' || nk === 'd' ||
    nk === 'ArrowUp' || nk === 'ArrowDown' || nk === 'ArrowLeft' || nk === 'ArrowRight' ||
    nk === 'Shift'
  ) {
    if (e.key.startsWith('Arrow')) e.preventDefault();
    keysDown.add(nk);
    return;
  }
  const k = e.key.toLowerCase();
  if (k === ' ' || k === 'p') { e.preventDefault(); sendControl('toggle_pause'); }
  else if (k === 'r') sendControl('reset');
  else if (k === 'm') sendControl('toggle_method');
  else if (k === 'u') toggleUnobs();
  else if (k === 'b') toggleChunkBounds();
  else if (k === 't') toggleRawScans();
  else if (k === 'v') {
    geomMode = GEOM_CYCLE[(GEOM_CYCLE.indexOf(geomMode) + 1) % GEOM_CYCLE.length];
    document.getElementById('sel-geom').value = geomMode;
    rebuildCloudVisual();
    pushMeshSettings(true);
  }
  else if (k === 'g') {
    gtMode = GT_CYCLE[(GT_CYCLE.indexOf(gtMode) + 1) % GT_CYCLE.length];
    applyGtMode();
  }
});

window.addEventListener('resize', () => {
  camera.aspect = window.innerWidth / window.innerHeight;
  camera.updateProjectionMatrix();
  renderer.setSize(window.innerWidth, window.innerHeight);
});

const _flyFwd = new THREE.Vector3();
const _flyRight = new THREE.Vector3();
const _flyDelta = new THREE.Vector3();
let _lastFrameTime = performance.now();
let _lastSensorPushTime = 0;
let _sensorPosDirty = false;

function pushSensorPosNow() {
  _sensorPosDirty = false;
  _lastSensorPushTime = performance.now();
  sendControl('set_sensor_pos', {
    pos: [sensorMarker.position.x, sensorMarker.position.y, sensorZ],
  });
}

function animate() {
  requestAnimationFrame(animate);
  const now = performance.now();
  const dt = Math.min(0.05, (now - _lastFrameTime) * 0.001);
  _lastFrameTime = now;

  // Horizontal look direction from camera (mouse drag controls turning)
  camera.getWorldDirection(_flyFwd);
  _flyFwd.z = 0;
  if (_flyFwd.lengthSq() > 1e-6) {
    _flyFwd.normalize();
    sensorMarker.rotation.z = Math.atan2(_flyFwd.y, _flyFwd.x);
  } else {
    _flyFwd.set(1, 0, 0);
  }

  let moved = false;
  if (keysDown.size > 0) {
    const fwdInput = ((keysDown.has('w') || keysDown.has('ArrowUp')) ? 1 : 0)
                   - ((keysDown.has('s') || keysDown.has('ArrowDown')) ? 1 : 0);
    const strafeInput = ((keysDown.has('d') || keysDown.has('ArrowRight')) ? 1 : 0)
                      - ((keysDown.has('a') || keysDown.has('ArrowLeft')) ? 1 : 0);
    if (fwdInput !== 0 || strafeInput !== 0) {
      const speed = (keysDown.has('Shift') ? 14.0 : 5.5) * dt;
      _flyRight.crossVectors(_flyFwd, camera.up).normalize();
      _flyDelta.set(0, 0, 0);
      if (fwdInput !== 0) _flyDelta.addScaledVector(_flyFwd, fwdInput);
      if (strafeInput !== 0) _flyDelta.addScaledVector(_flyRight, strafeInput);
      _flyDelta.z = 0;
      if (_flyDelta.lengthSq() > 1e-8) {
        _flyDelta.normalize().multiplyScalar(speed);
        sensorMarker.position.x += _flyDelta.x;
        sensorMarker.position.y += _flyDelta.y;
        sensorMarker.position.z = sensorZ;
        sensorLight.position.copy(sensorMarker.position);
        camera.position.add(_flyDelta);
        controls.target.copy(sensorMarker.position);
        highlightOccupiedChunk();
        _sensorPosDirty = true;
        moved = true;
      }
    }
  }

  if (_sensorPosDirty && (!moved || (now - _lastSensorPushTime) >= 90)) {
    pushSensorPosNow();
  }

  controls.update();
  renderer.render(scene, camera);
}

loadScene();
pollFrame();
pollMesh();
pollUnobs();
animate();
</script>
</body>
</html>
"""


# ==============================================================================
# 2. Data Loading & Fast GPU Novel-View Rendering
# ==============================================================================

def load_training_data(
    data_dir: Path,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Dict[str, Any], LidarProjectionModel]:
    """Loads training rays from <data_dir>/training_scans.npz (or scans/*.npz)."""
    consolidated = data_dir / "training_scans.npz"
    scans_dir = data_dir / "scans"

    if consolidated.exists():
        npz = np.load(consolidated)
        rays_o = npz["rays_o"].astype(np.float32)
        rays_d = npz["rays_d"].astype(np.float32)
        hit_ranges = npz["hit_ranges"].astype(np.float32)
        hit_masks = npz["hit_masks"].astype(np.float32)
    elif scans_dir.exists() and any(scans_dir.glob("scan_*.npz")):
        scan_files = sorted(scans_dir.glob("scan_*.npz"))
        parts_o, parts_d, parts_r, parts_m = [], [], [], []
        for sf in scan_files:
            d = np.load(sf)
            parts_o.append(d["rays_o"].astype(np.float32))
            parts_d.append(d["rays_d"].astype(np.float32))
            parts_r.append(d["hit_ranges"].astype(np.float32))
            parts_m.append(d["hit_masks"].astype(np.float32))
        rays_o = np.concatenate(parts_o, axis=0)
        rays_d = np.concatenate(parts_d, axis=0)
        hit_ranges = np.concatenate(parts_r, axis=0)
        hit_masks = np.concatenate(parts_m, axis=0)
    else:
        raise FileNotFoundError(
            f"No training scans found in '{data_dir.resolve()}'. "
            "Run './generate_training_data.py' first to generate synthetic scans."
        )

    config_path = data_dir / "scene_config.json"
    if config_path.exists():
        _, sensor, cfg = load_scene_from_config(config_path)
    else:
        cfg = {"scene_objects": []}
        sensor = LidarProjectionModel(
            elevation_min=-25.0, elevation_max=15.0, num_detectors=32, num_azimuth=180
        )

    return rays_o, rays_d, hit_ranges, hit_masks, cfg, sensor


def load_training_colors(
    data_dir: Path,
    n_rays: int,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """Loads optional per-ray RGB colors (N, 3) in [0, 1] and validity masks (N,) from dataset.

    Supports:
      - `hit_colors` (N, 3) float32 in [0, 1] or uint8 in [0, 255] + optional `color_masks` (N,)
      - Fallback: `hit_intensities` (N,) percentile-normalized into grayscale RGB (I, I, I)
    Returns (None, None) when no color or intensity channel is present.
    """
    consolidated = data_dir / "training_scans.npz"
    scans_dir = data_dir / "scans"

    def _normalize_colors(arr: np.ndarray) -> np.ndarray:
        c = arr.astype(np.float32)
        if c.ndim == 1:
            p1, p99 = np.percentile(c, [1.0, 99.0])
            c = np.clip((c - p1) / max(float(p99 - p1), 1e-6), 0.0, 1.0)
            c = np.repeat(c[:, None], 3, axis=1)
        elif c.max() > 1.5:
            c = np.clip(c / 255.0, 0.0, 1.0)
        else:
            c = np.clip(c, 0.0, 1.0)
        return np.ascontiguousarray(c, dtype=np.float32)

    if consolidated.exists():
        npz = np.load(consolidated)
        if "hit_colors" in npz.files and len(npz["hit_colors"]) == n_rays:
            colors = _normalize_colors(npz["hit_colors"])
            cmask = (
                npz["color_masks"].astype(np.float32)
                if ("color_masks" in npz.files and len(npz["color_masks"]) == n_rays)
                else None
            )
            return colors, cmask
        if "hit_intensities" in npz.files and len(npz["hit_intensities"]) == n_rays:
            colors = _normalize_colors(npz["hit_intensities"])
            return colors, None
    elif scans_dir.exists() and any(scans_dir.glob("scan_*.npz")):
        scan_files = sorted(scans_dir.glob("scan_*.npz"))
        first = np.load(scan_files[0])
        key = "hit_colors" if "hit_colors" in first.files else ("hit_intensities" if "hit_intensities" in first.files else None)
        if key is not None:
            c_parts = [np.load(sf)[key] for sf in scan_files]
            raw_c = np.concatenate(c_parts, axis=0)
            if len(raw_c) == n_rays:
                colors = _normalize_colors(raw_c)
                if "color_masks" in first.files:
                    cmask = np.concatenate([np.load(sf)["color_masks"].astype(np.float32) for sf in scan_files], axis=0)
                else:
                    cmask = None
                return colors, cmask
    return None, None


@torch.no_grad()
def estimate_grid_normals_gpu(
    pts_grid: torch.Tensor,
    ranges_grid: torch.Tensor,
    valid_grid: torch.Tensor,
    dirs_grid: torch.Tensor,
) -> torch.Tensor:
    """Computes edge-aware surface normals from a structured (H, W, 3) LiDAR range image.

    Uses central differences along azimuth (periodic wrap) and elevation with
    depth-discontinuity fallback to one-sided differences, and falls back to
    -ray_d for isolated volumetric points (e.g. inside porous spheres).
    All normals are oriented to face back toward the sensor origin.
    """
    H, W, _ = pts_grid.shape
    jump_thresh = 0.25 + 0.05 * ranges_grid  # adaptive depth-jump guard (meters)

    # Azimuth neighbors (wrap around 360 degrees)
    p_r = torch.roll(pts_grid, shifts=-1, dims=1)
    r_r = torch.roll(ranges_grid, shifts=-1, dims=1)
    v_r = torch.roll(valid_grid, shifts=-1, dims=1) & ((r_r - ranges_grid).abs() < jump_thresh)

    p_l = torch.roll(pts_grid, shifts=1, dims=1)
    r_l = torch.roll(ranges_grid, shifts=1, dims=1)
    v_l = torch.roll(valid_grid, shifts=1, dims=1) & ((r_l - ranges_grid).abs() < jump_thresh)

    t_az = torch.where(
        (v_r & v_l).unsqueeze(-1),
        p_r - p_l,
        torch.where(
            v_r.unsqueeze(-1),
            p_r - pts_grid,
            torch.where(v_l.unsqueeze(-1), pts_grid - p_l, torch.zeros_like(pts_grid)),
        ),
    )

    # Elevation neighbors (clamped boundaries)
    p_u = torch.cat([pts_grid[1:], pts_grid[-1:]], dim=0)
    r_u = torch.cat([ranges_grid[1:], ranges_grid[-1:]], dim=0)
    v_u = torch.cat([valid_grid[1:], torch.zeros_like(valid_grid[-1:])], dim=0)
    v_u = v_u & ((r_u - ranges_grid).abs() < jump_thresh)

    p_d = torch.cat([pts_grid[:1], pts_grid[:-1]], dim=0)
    r_d = torch.cat([ranges_grid[:1], ranges_grid[:-1]], dim=0)
    v_d = torch.cat([torch.zeros_like(valid_grid[:1]), valid_grid[:-1]], dim=0)
    v_d = v_d & ((r_d - ranges_grid).abs() < jump_thresh)

    t_el = torch.where(
        (v_u & v_d).unsqueeze(-1),
        p_u - p_d,
        torch.where(
            v_u.unsqueeze(-1),
            p_u - pts_grid,
            torch.where(v_d.unsqueeze(-1), pts_grid - p_d, torch.zeros_like(pts_grid)),
        ),
    )

    normals = torch.cross(t_az, t_el, dim=-1)
    norm_len = torch.linalg.norm(normals, dim=-1, keepdim=True)
    has_normal = norm_len > 1e-6

    fallback = -dirs_grid  # point isolated volumetric hits back at sensor
    normals = torch.where(has_normal, normals / torch.clamp(norm_len, min=1e-6), fallback)

    # Orient all normals to face toward the sensor (-dirs_grid)
    dot = (normals * (-dirs_grid)).sum(dim=-1, keepdim=True)
    normals = torch.where(dot < 0.0, -normals, normals)
    return normals


@torch.no_grad()
def render_cloud_fast_gpu(
    model: torch.nn.Module,
    render_rays_o: torch.Tensor,
    render_rays_d: torch.Tensor,
    grid_shape: Tuple[int, int],
    method: str = "sample",
    threshold: float = 0.5,
    non_return_threshold: float = 0.5,
    batch_size: int = 2048,
    local_prob_delta: float = 0.25,
    render_knots: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Fast GPU novel-view point cloud + surface normal render using pre-cached rays.

    Unwraps torch.compile (_orig_mod) so odd render batch sizes never trigger
    TorchInductor recompilation. Supports test-time knot upsampling (render_knots)
    for UDF-mode HashSCKNetwork without altering model weights.
    """
    eval_model = getattr(model, "_orig_mod", model)
    was_training = eval_model.training
    orig_knots = getattr(eval_model, "num_knots", None)
    if (
        render_knots is not None
        and orig_knots is not None
        and getattr(eval_model, "knot_mode", None) == "udf"
    ):
        eval_model.num_knots = int(render_knots)
    eval_model.eval()

    total_rays = render_rays_o.shape[0]
    H, W = grid_shape
    all_pts = torch.empty((total_rays, 3), device=render_rays_o.device, dtype=torch.float32)
    all_med_pts = torch.empty((total_rays, 3), device=render_rays_o.device, dtype=torch.float32)
    all_med_ranges = torch.empty((total_rays,), device=render_rays_o.device, dtype=torch.float32)
    all_ranges = torch.empty((total_rays,), device=render_rays_o.device, dtype=torch.float32)
    all_probs = torch.empty((total_rays,), device=render_rays_o.device, dtype=torch.float32)
    all_local_probs = torch.empty((total_rays,), device=render_rays_o.device, dtype=torch.float32)
    all_valid = torch.empty((total_rays,), device=render_rays_o.device, dtype=torch.bool)
    all_med_valid = torch.empty((total_rays,), device=render_rays_o.device, dtype=torch.bool)

    def _invert_cdf(s_ext, c_ext, target, K):
        idx = torch.searchsorted(c_ext.contiguous(), target.contiguous(), right=True)
        idx = torch.clamp(idx, 1, K)
        idx_left = idx - 1
        s_0 = torch.gather(s_ext, 1, idx_left).squeeze(-1)
        s_1 = torch.gather(s_ext, 1, idx).squeeze(-1)
        c_0 = torch.gather(c_ext, 1, idx_left).squeeze(-1)
        c_1 = torch.gather(c_ext, 1, idx).squeeze(-1)
        alpha = torch.clamp((target.squeeze(-1) - c_0) / torch.clamp(c_1 - c_0, min=1e-5), 0.0, 1.0)
        return s_0 + alpha * (s_1 - s_0)

    def _eval_cdf(s_ext, c_ext, q_ranges, K):
        q = q_ranges.unsqueeze(-1).contiguous()
        idx = torch.searchsorted(s_ext.contiguous(), q, right=True)
        idx = torch.clamp(idx, 1, K)
        idx_left = idx - 1
        s_0 = torch.gather(s_ext, 1, idx_left).squeeze(-1)
        s_1 = torch.gather(s_ext, 1, idx).squeeze(-1)
        c_0 = torch.gather(c_ext, 1, idx_left).squeeze(-1)
        c_1 = torch.gather(c_ext, 1, idx).squeeze(-1)
        alpha = torch.clamp((q_ranges - s_0) / torch.clamp(s_1 - s_0, min=1e-5), 0.0, 1.0)
        return c_0 + alpha * (c_1 - c_0)

    for i in range(0, total_rays, batch_size):
        j = min(i + batch_size, total_rays)
        bo = render_rays_o[i:j]
        bd = render_rays_d[i:j]
        B = bo.shape[0]

        s_knots, c_knots, _, p_hit = eval_model(bo, bd)
        K = s_knots.shape[1]

        s_ext = F.pad(s_knots, (1, 0), value=0.0)
        c_ext = F.pad(c_knots, (1, 0), value=0.0)
        c_max = c_ext[:, -1]

        p_non_return = (1.0 - p_hit).squeeze(-1)
        ray_hit_mask = p_non_return <= non_return_threshold

        med_target = torch.full((B, 1), threshold, device=bo.device)
        med_ranges = _invert_cdf(s_ext, c_ext, med_target, K)
        med_valid = ray_hit_mask & (c_max >= threshold)

        if method == "threshold":
            pred_ranges = med_ranges
            valid = med_valid
        else:
            u = torch.rand((B, 1), device=bo.device)
            valid = ray_hit_mask & (u.squeeze(-1) <= c_max)
            pred_ranges = _invert_cdf(s_ext, c_ext, u, K)

        c_hi = _eval_cdf(s_ext, c_ext, pred_ranges + local_prob_delta, K)
        c_lo = _eval_cdf(s_ext, c_ext, torch.clamp(pred_ranges - local_prob_delta, min=0.0), K)
        local_probs = torch.clamp(c_hi - c_lo, 0.0, 1.0)

        all_pts[i:j] = bo + pred_ranges.unsqueeze(-1) * bd
        all_med_pts[i:j] = bo + med_ranges.unsqueeze(-1) * bd
        all_med_ranges[i:j] = med_ranges
        all_ranges[i:j] = pred_ranges
        all_probs[i:j] = c_max
        all_local_probs[i:j] = local_probs
        all_valid[i:j] = valid
        all_med_valid[i:j] = med_valid

    if orig_knots is not None:
        eval_model.num_knots = orig_knots
    if was_training:
        eval_model.train()

    if not all_valid.any():
        return (
            np.empty((0, 3), dtype=np.float32),
            np.empty((0, 3), dtype=np.float32),
            np.empty((0,), dtype=np.float32),
            np.empty((0,), dtype=np.float32),
            np.empty((0,), dtype=np.float32),
        )

    # Compute noise-free surface normals from the deterministic median range grid (< 0.3 ms)
    normals_grid = estimate_grid_normals_gpu(
        all_med_pts.view(H, W, 3),
        all_med_ranges.view(H, W),
        all_med_valid.view(H, W),
        render_rays_d.view(H, W, 3),
    )
    all_normals = normals_grid.view(total_rays, 3)

    return (
        all_pts[all_valid].cpu().numpy().astype(np.float32, copy=False),
        all_normals[all_valid].cpu().numpy().astype(np.float32, copy=False),
        all_ranges[all_valid].cpu().numpy().astype(np.float32, copy=False),
        all_probs[all_valid].cpu().numpy().astype(np.float32, copy=False),
        all_local_probs[all_valid].cpu().numpy().astype(np.float32, copy=False),
    )


@torch.no_grad()
def render_submap_cloud_fast_gpu(
    chunks: List[KeyframeChunk],
    render_rays_o: torch.Tensor,
    render_rays_d: torch.Tensor,
    grid_shape: Tuple[int, int],
    method: str = "sample",
    threshold: float = 0.5,
    non_return_threshold: float = 0.5,
    batch_size: int = 8192,
    local_prob_delta: float = 0.25,
    render_knots: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Multi-chunk Beer-Lambert novel-view renderer chaining rays across overlapping/neighboring chunks.

    Processes chunks in near-to-far order from the sensor origin, accumulating survival
    transmittance T = prod(1 - c_max_chunk) so rays passing through empty air in the
    occupied chunk seamlessly hit surfaces in surrounding/perimeter chunks.
    """
    H, W = grid_shape
    total_rays = render_rays_o.shape[0]
    device = render_rays_o.device
    if not chunks or total_rays == 0:
        empty3 = np.empty((0, 3), dtype=np.float32)
        empty1 = np.empty((0,), dtype=np.float32)
        return empty3, empty3, empty1, empty1, empty1

    # Order candidate chunks near-to-far from sensor origin
    sensor_o = render_rays_o[0]
    max_reach = max(c.model.s_max for c in chunks) + 2.0 * max(c.bound for c in chunks)
    ordered = sorted(
        [c for c in chunks if float(torch.linalg.norm(c.center_world - sensor_o).item()) <= max_reach],
        key=lambda c: float(torch.linalg.norm(c.center_world - sensor_o).item()),
    )
    if not ordered:
        ordered = [min(chunks, key=lambda c: float(torch.linalg.norm(c.center_world - sensor_o).item()))]

    transmittance = torch.ones((total_rays,), device=device, dtype=torch.float32)
    # Track farthest already-integrated range per ray to prevent double-counting overlapping chunks
    t_cursor = torch.zeros((total_rays,), device=device, dtype=torch.float32)
    u_target = (
        torch.full((total_rays,), float(threshold), device=device, dtype=torch.float32)
        if method == "threshold"
        else torch.rand((total_rays,), device=device, dtype=torch.float32)
    )
    med_target_val = float(threshold)

    all_ranges = torch.zeros((total_rays,), device=device, dtype=torch.float32)
    all_med_ranges = torch.zeros((total_rays,), device=device, dtype=torch.float32)
    all_probs = torch.zeros((total_rays,), device=device, dtype=torch.float32)
    all_local_probs = torch.zeros((total_rays,), device=device, dtype=torch.float32)
    all_valid = torch.zeros((total_rays,), device=device, dtype=torch.bool)
    all_med_valid = torch.zeros((total_rays,), device=device, dtype=torch.bool)

    def _invert_cdf(s_ext: torch.Tensor, c_ext: torch.Tensor, target: torch.Tensor, K: int) -> torch.Tensor:
        idx = torch.searchsorted(c_ext.contiguous(), target, right=True).clamp(1, K)
        idx_left = idx - 1
        c_0 = torch.gather(c_ext, 1, idx_left).squeeze(-1)
        c_1 = torch.gather(c_ext, 1, idx).squeeze(-1)
        s_0 = torch.gather(s_ext, 1, idx_left).squeeze(-1)
        s_1 = torch.gather(s_ext, 1, idx).squeeze(-1)
        alpha = torch.clamp((target.squeeze(-1) - c_0) / torch.clamp(c_1 - c_0, min=1e-5), 0.0, 1.0)
        return s_0 + alpha * (s_1 - s_0)

    def _eval_cdf(s_ext: torch.Tensor, c_ext: torch.Tensor, q_ranges: torch.Tensor, K: int) -> torch.Tensor:
        idx = torch.searchsorted(s_ext.contiguous(), q_ranges.unsqueeze(-1), right=True).clamp(1, K)
        idx_left = idx - 1
        s_0 = torch.gather(s_ext, 1, idx_left).squeeze(-1)
        s_1 = torch.gather(s_ext, 1, idx).squeeze(-1)
        c_0 = torch.gather(c_ext, 1, idx_left).squeeze(-1)
        c_1 = torch.gather(c_ext, 1, idx).squeeze(-1)
        alpha = torch.clamp((q_ranges - s_0) / torch.clamp(s_1 - s_0, min=1e-5), 0.0, 1.0)
        return c_0 + alpha * (c_1 - c_0)

    for c in ordered:
        need_any = (~all_valid) | (~all_med_valid)
        if not need_any.any():
            break

        T_k_w = invert_se3(c.T_world_from_kf)
        ro_k, rd_k = transform_rays(render_rays_o, render_rays_d, T_k_w)
        hits_box, t_enter, t_exit = ray_aabb_intersect(ro_k, rd_k, c.bound)
        t_start = torch.maximum(t_enter, t_cursor)
        active_mask = need_any & hits_box & ((t_exit - t_start) >= c.model.s_min)
        if not active_mask.any():
            continue

        active_idx = torch.nonzero(active_mask, as_tuple=False).squeeze(-1)
        was_training = c.model.training
        orig_k = c.model.num_knots
        if render_knots is not None and getattr(c.model, "knot_mode", None) == "udf":
            c.model.num_knots = int(render_knots)
        c.model.eval()

        for b0 in range(0, active_idx.shape[0], batch_size):
            b_idx = active_idx[b0 : b0 + batch_size]
            te = t_start[b_idx]
            chord = torch.clamp(t_exit[b_idx] - te, min=c.model.s_min, max=c.model.s_max)
            bo = ro_k[b_idx] + te.unsqueeze(-1) * rd_k[b_idx]
            bd = rd_k[b_idx]

            s_knots, c_knots, _, p_hit = c.model(bo, bd)
            K = s_knots.shape[1]
            s_ext = F.pad(s_knots, (1, 0), value=0.0)
            c_ext = F.pad(c_knots, (1, 0), value=0.0)

            # Clamp local CDF at this chunk's exit face (chord) so knots beyond the chunk never leak in
            c_at_chord = _eval_cdf(s_ext, c_ext, chord, K)
            c_ext = torch.minimum(c_ext, c_at_chord.unsqueeze(-1))

            ray_hit_ok = (1.0 - p_hit).squeeze(-1) <= non_return_threshold
            # If this chunk predicts non-return, it contributes 0 hazard so it never corrupts downstream chunks
            c_eff = torch.where(ray_hit_ok.unsqueeze(-1), c_ext, torch.zeros_like(c_ext))
            c_max_loc = c_eff[:, -1]

            T_prev = transmittance[b_idx]
            c_entry = 1.0 - T_prev
            c_global = 1.0 - T_prev.unsqueeze(-1) * (1.0 - c_eff)
            c_max_g = c_global[:, -1]

            # Deterministic median hit (for smooth normals)
            need_med = ~all_med_valid[b_idx]
            med_hit_now = need_med & ray_hit_ok & (c_max_g >= med_target_val) & (med_target_val > c_entry)
            if med_hit_now.any():
                mt = torch.full((b_idx.shape[0], 1), med_target_val, device=device)
                s_med = torch.clamp(_invert_cdf(s_ext, c_global, mt, K), max=chord)
                all_med_ranges[b_idx[med_hit_now]] = te[med_hit_now] + s_med[med_hit_now]
                all_med_valid[b_idx[med_hit_now]] = True

            # Sampled / threshold hit
            need_val = ~all_valid[b_idx]
            ut_1d = u_target[b_idx]
            hit_now = need_val & ray_hit_ok & (c_max_g >= ut_1d) & (ut_1d > c_entry)
            if hit_now.any():
                s_pred = torch.clamp(_invert_cdf(s_ext, c_global, ut_1d.unsqueeze(-1), K), max=chord)
                c_hi = _eval_cdf(s_ext, c_eff, s_pred + local_prob_delta, K)
                c_lo = _eval_cdf(s_ext, c_eff, torch.clamp(s_pred - local_prob_delta, min=0.0), K)
                loc_p = torch.clamp(c_hi - c_lo, 0.0, 1.0)
                sel = b_idx[hit_now]
                all_ranges[sel] = te[hit_now] + s_pred[hit_now]
                all_probs[sel] = c_max_g[hit_now]
                all_local_probs[sel] = loc_p[hit_now]
                all_valid[sel] = True

            # Update remaining transmittance ONLY from clamped, valid in-chunk hazard
            transmittance[b_idx] = T_prev * torch.clamp(1.0 - c_max_loc, min=0.0, max=1.0)
            t_cursor[b_idx] = torch.maximum(t_cursor[b_idx], te + chord)

        c.model.num_knots = orig_k
        if was_training:
            c.model.train()

    if not all_valid.any():
        empty3 = np.empty((0, 3), dtype=np.float32)
        empty1 = np.empty((0,), dtype=np.float32)
        return empty3, empty3, empty1, empty1, empty1

    all_pts = render_rays_o + all_ranges.unsqueeze(-1) * render_rays_d
    all_med_pts = render_rays_o + all_med_ranges.unsqueeze(-1) * render_rays_d
    normals_grid = estimate_grid_normals_gpu(
        all_med_pts.view(H, W, 3),
        all_med_ranges.view(H, W),
        all_med_valid.view(H, W),
        render_rays_d.view(H, W, 3),
    )
    all_normals = normals_grid.view(total_rays, 3)

    return (
        all_pts[all_valid].cpu().numpy().astype(np.float32, copy=False),
        all_normals[all_valid].cpu().numpy().astype(np.float32, copy=False),
        all_ranges[all_valid].cpu().numpy().astype(np.float32, copy=False),
        all_probs[all_valid].cpu().numpy().astype(np.float32, copy=False),
        all_local_probs[all_valid].cpu().numpy().astype(np.float32, copy=False),
    )


# ==============================================================================
# 2b. Live 3D Field Marching Cubes (vtkFlyingEdges3D)
# ==============================================================================

def compute_scene_bbox(
    scene_cfg: Dict[str, Any], s_max: float
) -> Tuple[Tuple[float, float, float], Tuple[float, float, float]]:
    """Computes a tight 3D bounding box for Marching Cubes from scene_config.json."""
    objs = scene_cfg.get("scene_objects", [])
    if not objs:
        wb_min = scene_cfg.get("world_bbox_min")
        wb_max = scene_cfg.get("world_bbox_max")
        if wb_min is not None and wb_max is not None and len(wb_min) == 3 and len(wb_max) == 3:
            pad = 0.5
            return (
                (float(wb_min[0]) - pad, float(wb_min[1]) - pad, float(wb_min[2]) - pad),
                (float(wb_max[0]) + pad, float(wb_max[1]) + pad, float(wb_max[2]) + pad),
            )
        return (-s_max, -s_max, -0.4), (s_max, s_max, 3.6)

    lo = np.array([np.inf, np.inf, np.inf], dtype=np.float64)
    hi = np.array([-np.inf, -np.inf, -np.inf], dtype=np.float64)
    for o in objs:
        c = np.asarray(o["center"], dtype=np.float64)
        kind = o["type"]
        if kind in ("box", "wedge"):
            half = np.asarray(o["size"], dtype=np.float64) * 0.5
        elif kind == "sphere":
            half = np.full(3, float(o["radius"]))
        elif kind == "ellipsoid":
            half = np.full(3, float(np.max(o["radii"])))
        elif kind in ("cylinder", "cone"):
            r = float(o["radius"]) if kind == "cylinder" else float(max(o["radius_bottom"], o.get("radius_top", 0.0)))
            hh = float(o["height"]) * 0.5
            axis = np.asarray(o.get("axis", [0.0, 0.0, 1.0]), dtype=np.float64)
            axis_norm = np.linalg.norm(axis)
            axis = axis / axis_norm if axis_norm > 1e-9 else np.array([0.0, 0.0, 1.0])
            # Exact axis-aligned bounding box half-extents for an arbitrarily oriented cylinder/cone
            half = hh * np.abs(axis) + r * np.sqrt(np.maximum(0.0, 1.0 - axis * axis))
        elif kind == "mesh" and "aabb_min" in o and "aabb_max" in o:
            lo = np.minimum(lo, np.asarray(o["aabb_min"], dtype=np.float64))
            hi = np.maximum(hi, np.asarray(o["aabb_max"], dtype=np.float64))
            continue
        else:
            continue
        lo = np.minimum(lo, c - half)
        hi = np.maximum(hi, c + half)

    # Small padding around geometry while staying close to observed interior
    pad = np.array([0.15, 0.15, 0.15], dtype=np.float64)
    lo = lo - pad
    hi = hi + pad
    return (float(lo[0]), float(lo[1]), float(lo[2])), (float(hi[0]), float(hi[1]), float(hi[2]))


def _gaussian_blur_3d(vol_5d: torch.Tensor, sigma: float, radius: int) -> torch.Tensor:
    """Separable 3D Gaussian blur on GPU for (B, 1, nx, ny, nz) volume (same-size output).

    Uses replicate padding so chunk/tile edges do not darken toward zero.
    """
    if radius <= 0:
        return vol_5d
    coords = torch.arange(-radius, radius + 1, device=vol_5d.device, dtype=vol_5d.dtype)
    k = torch.exp(-0.5 * (coords / sigma) ** 2)
    k = k / k.sum()
    r = int(radius)
    x = F.pad(vol_5d, (r, r, r, r, r, r), mode="replicate")
    x = F.conv3d(x, k.view(1, 1, -1, 1, 1))
    x = F.conv3d(x, k.view(1, 1, 1, -1, 1))
    x = F.conv3d(x, k.view(1, 1, 1, 1, -1))
    return x


def compute_mesh_chunks(
    bbox_min: Tuple[float, float, float],
    bbox_max: Tuple[float, float, float],
    chunk_size: float = 16.0,
) -> Tuple[List[Dict[str, Any]], int, int]:
    """Partitions the XY scene bounding box into a grid of spatial chunks for Marching Cubes.

    Returns:
        (chunks, ncx, ncy) where each chunk dict has keys:
        'cx', 'cy', 'id', 'bbox_min', 'bbox_max'.
    """
    x0, y0, z0 = bbox_min
    x1, y1, z1 = bbox_max
    sx = max(x1 - x0, 1e-3)
    sy = max(y1 - y0, 1e-3)
    if chunk_size <= 0.0:
        ncx, ncy = 1, 1
    else:
        ncx = max(1, int(math.ceil(sx / float(chunk_size))))
        ncy = max(1, int(math.ceil(sy / float(chunk_size))))
    dx = sx / ncx
    dy = sy / ncy
    chunks: List[Dict[str, Any]] = []
    cid = 0
    for cx in range(ncx):
        for cy in range(ncy):
            chunks.append(
                {
                    "id": cid,
                    "cx": cx,
                    "cy": cy,
                    "bbox_min": (x0 + cx * dx, y0 + cy * dy, z0),
                    "bbox_max": (x0 + (cx + 1) * dx, y0 + (cy + 1) * dy, z1),
                }
            )
            cid += 1
    return chunks, ncx, ncy


def spiral_chunk_order(ncx: int, ncy: int, start_cx: int, start_cy: int) -> List[Tuple[int, int]]:
    """Returns all (cx, cy) chunk coordinates ordered in an outward 2D spiral from (start_cx, start_cy)."""
    scx = max(0, min(ncx - 1, int(start_cx)))
    scy = max(0, min(ncy - 1, int(start_cy)))
    order: List[Tuple[int, int]] = [(scx, scy)]
    total = ncx * ncy
    if total <= 1:
        return order

    cx, cy = scx, scy
    # Standard counter-clockwise outward grid spiral: +X, +Y, -X, -Y
    dirs = [(1, 0), (0, 1), (-1, 0), (0, -1)]
    step_len = 1
    d_idx = 0
    max_steps = (max(ncx, ncy) + 1) * 2
    while len(order) < total and step_len <= max_steps:
        for _ in range(2):
            dx, dy = dirs[d_idx % 4]
            d_idx += 1
            for _ in range(step_len):
                cx += dx
                cy += dy
                if 0 <= cx < ncx and 0 <= cy < ncy:
                    order.append((cx, cy))
                    if len(order) >= total:
                        return order
        step_len += 1
    return order


def keyframe_then_spiral_chunk_order(
    ncx: int,
    ncy: int,
    bbox_min: Tuple[float, float, float],
    bbox_max: Tuple[float, float, float],
    keyframe_positions: Optional[List[Tuple[float, float]]],
    fallback_pos: Optional[List[float]] = None,
) -> List[Tuple[int, int]]:
    """Orders Marching Cubes chunks by keyframe trajectory first, then spirals outward.

    1. Visits every unique (cx, cy) chunk containing a keyframe in keyframe order
       (KF 0 -> KF 1 -> ...), so scenes whose keyframes do not start at (0, 0, 0)
       immediately reconstruct along the traversed map.
    2. Expands outward ring-by-ring from the keyframe chunks (breaking ties using an
       outward spiral anchored at the first keyframe) until all chunks are covered.
    3. Falls back to `spiral_chunk_order` around `fallback_pos` if no keyframes exist.
    """
    gx0, gy0, _ = bbox_min
    gx1, gy1, _ = bbox_max
    csx = max(gx1 - gx0, 1e-3) / max(1, ncx)
    csy = max(gy1 - gy0, 1e-3) / max(1, ncy)

    def _xy_to_chunk(x: float, y: float) -> Tuple[int, int]:
        cx = max(0, min(ncx - 1, int(math.floor((float(x) - gx0) / csx))))
        cy = max(0, min(ncy - 1, int(math.floor((float(y) - gy0) / csy))))
        return (cx, cy)

    if not keyframe_positions:
        if fallback_pos is not None:
            scx, scy = _xy_to_chunk(fallback_pos[0], fallback_pos[1])
        else:
            scx, scy = ncx // 2, ncy // 2
        return spiral_chunk_order(ncx, ncy, scx, scy)

    # Phase 1: unique chunks occupied by keyframes, in keyframe order
    order: List[Tuple[int, int]] = []
    seen: set[Tuple[int, int]] = set()
    for kx, ky in keyframe_positions:
        cell = _xy_to_chunk(kx, ky)
        if cell not in seen:
            seen.add(cell)
            order.append(cell)

    total = ncx * ncy
    if len(order) >= total:
        return order

    # Phase 2: spiral outward from the keyframe chunks (Chebyshev ring distance to
    # nearest keyframe chunk, tie-broken by spiral order from KF 0)
    kf0_cx, kf0_cy = order[0]
    spiral_from_kf0 = spiral_chunk_order(ncx, ncy, kf0_cx, kf0_cy)
    spiral_rank = {cell: idx for idx, cell in enumerate(spiral_from_kf0)}
    kf_cells = list(order)

    remaining: List[Tuple[int, int, Tuple[int, int]]] = []
    for cx in range(ncx):
        for cy in range(ncy):
            cell = (cx, cy)
            if cell in seen:
                continue
            ring_dist = min(max(abs(cx - kcx), abs(cy - kcy)) for kcx, kcy in kf_cells)
            remaining.append((ring_dist, spiral_rank[cell], cell))

    remaining.sort(key=lambda item: (item[0], item[1]))
    order.extend(cell for _, _, cell in remaining)
    return order


def load_trajectory_poses(
    data_dir: Path,
    rays_o: np.ndarray,
    use_sensor_rotation: bool = False,
) -> List[torch.Tensor]:
    """Loads SE(3) keyframe anchor poses from training_scans.npz (or falls back to ray origins).

    By default, chunks are initialized with identity orientation (gravity/world-axis-aligned)
    at each sensor position so adjacent chunks align cleanly without tilted wedge seams,
    while still storing a full 4x4 SE(3) T_world_from_kf for 6-DoF loop-closure updates.
    """
    consolidated = data_dir / "training_scans.npz"
    poses: List[torch.Tensor] = []
    if consolidated.exists():
        npz = np.load(consolidated)
        if "sensor_positions" in npz.files:
            pos = npz["sensor_positions"].astype(np.float32)
            rots = (
                npz["sensor_rotations"].astype(np.float32)
                if (use_sensor_rotation and "sensor_rotations" in npz.files)
                else None
            )
            for i in range(len(pos)):
                R = torch.from_numpy(rots[i]) if rots is not None else None
                t = torch.from_numpy(pos[i])
                poses.append(make_se3(R=R, t=t))
            if poses:
                return poses

    # Fallback: subsample unique ray origins along the dataset
    step = max(1, len(rays_o) // 256)
    for i in range(0, len(rays_o), step):
        poses.append(make_se3(t=torch.from_numpy(rays_o[i].astype(np.float32))))
    return poses


def compute_raw_training_storage_str(data_dir: Path, hit_masks: np.ndarray) -> str:
    """Computes human-readable storage footprint of the raw training LiDAR clouds (XYZ + on-disk files)."""
    n_hits = int((hit_masks > 0.5).sum())
    xyz_mb = (n_hits * 12) / 1e6  # uncompressed float32 (x, y, z) = 12 bytes/point
    consolidated = data_dir / "training_scans.npz"
    scans_dir = data_dir / "scans"
    disk_bytes = 0
    if consolidated.exists():
        disk_bytes = consolidated.stat().st_size
    elif scans_dir.exists():
        disk_bytes = sum(f.stat().st_size for f in scans_dir.glob("scan_*.npz"))
    disk_mb = disk_bytes / 1e6
    hits_str = f"{n_hits / 1e6:.2f}M" if n_hits >= 1_000_000 else f"{n_hits / 1e3:.1f}k"
    if disk_mb > 0.0:
        return f"{xyz_mb:.1f} MB XYZ ({hits_str} pts) • {disk_mb:.1f} MB disk"
    return f"{xyz_mb:.1f} MB XYZ ({hits_str} pts)"


def build_raw_train_scans_blob(
    data_dir: Path,
    rays_o: np.ndarray,
    rays_d: np.ndarray,
    hit_ranges: np.ndarray,
    hit_masks: np.ndarray,
    scene_cfg: Dict[str, Any],
    keyframe_chunks: Optional[List[KeyframeChunk]] = None,
    keyframe_poses: Optional[List[torch.Tensor]] = None,
    traj_kf_count: int = 0,
    max_points: int = 400_000,
) -> bytes:
    """Packs raw training LiDAR hit scans + sensor/keyframe poses into a binary blob for /api/train_scans."""
    spr = max(1, int(scene_cfg.get("samples_per_ray", 1)))
    pose_indices: Optional[np.ndarray] = None
    sensor_positions: Optional[np.ndarray] = None
    sensor_rotations: Optional[np.ndarray] = None

    consolidated = data_dir / "training_scans.npz"
    if consolidated.exists():
        npz = np.load(consolidated)
        if "pose_indices" in npz.files and len(npz["pose_indices"]) == len(rays_o):
            pose_indices = npz["pose_indices"].astype(np.int32)
        if "sensor_positions" in npz.files:
            sensor_positions = npz["sensor_positions"].astype(np.float32)
        if "sensor_rotations" in npz.files:
            sensor_rotations = npz["sensor_rotations"].astype(np.float32)

    # Fallback: group by rounded ray origin if pose_indices is absent
    if pose_indices is None:
        rounded = np.round(rays_o, 3)
        uniq_o, inv = np.unique(rounded, axis=0, return_inverse=True)
        pose_indices = inv.astype(np.int32)
        sensor_positions = uniq_o.astype(np.float32)

    uniq_pids = np.unique(pose_indices)
    id_rot = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]

    # Collect submap keyframe anchor transforms if running in --submap mode
    kf_payload: List[Dict[str, Any]] = []
    kf_positions: Optional[np.ndarray] = None
    if keyframe_chunks:
        kf_pos_list = []
        for idx, ch in enumerate(keyframe_chunks):
            T = ch.T_world_from_kf.detach().cpu().numpy()
            t_vec = [round(float(v), 4) for v in T[:3, 3]]
            r_mat = [round(float(v), 5) for v in T[:3, :3].reshape(-1)]
            is_ring = (traj_kf_count > 0) and (int(ch.chunk_id) >= traj_kf_count)
            kf_payload.append({
                "id": int(ch.chunk_id),
                "pos": t_vec,
                "rot": r_mat,
                "is_ring": bool(is_ring),
            })
            if not is_ring:
                kf_pos_list.append(T[:3, 3].astype(np.float32))
        if kf_pos_list:
            kf_positions = np.stack(kf_pos_list, axis=0)
    elif keyframe_poses:
        kf_pos_list = []
        for idx, T_kf in enumerate(keyframe_poses):
            T = T_kf.detach().cpu().numpy()
            t_vec = [round(float(v), 4) for v in T[:3, 3]]
            r_mat = [round(float(v), 5) for v in T[:3, :3].reshape(-1)]
            kf_payload.append({
                "id": int(idx),
                "pos": t_vec,
                "rot": r_mat,
                "is_ring": False,
            })
            kf_pos_list.append(T[:3, 3].astype(np.float32))
        if kf_pos_list:
            kf_positions = np.stack(kf_pos_list, axis=0)

    # Extract sample-0 hit points per pose
    per_pose_pts: List[Tuple[int, np.ndarray, List[float], List[float], bool]] = []
    total_raw_hits = 0
    for pid in uniq_pids:
        sel = np.flatnonzero(pose_indices == pid)
        if spr > 1 and (len(sel) % spr == 0):
            sel = sel[: len(sel) // spr]
        m = hit_masks[sel] > 0.5
        sel_h = sel[m]
        pts = rays_o[sel_h] + hit_ranges[sel_h, None] * rays_d[sel_h]
        total_raw_hits += len(pts)

        if sensor_positions is not None and 0 <= int(pid) < len(sensor_positions):
            p_vec = sensor_positions[int(pid)]
        elif len(sel) > 0:
            p_vec = rays_o[sel[0]]
        else:
            p_vec = np.zeros(3, dtype=np.float32)

        if sensor_rotations is not None and 0 <= int(pid) < len(sensor_rotations):
            r_list = [round(float(v), 5) for v in sensor_rotations[int(pid)].reshape(-1)]
        else:
            r_list = id_rot

        is_kf = False
        if kf_positions is not None and len(kf_positions) > 0:
            d_min = float(np.linalg.norm(kf_positions - p_vec[None, :], axis=1).min())
            is_kf = d_min < 0.25

        per_pose_pts.append((
            int(pid),
            pts.astype(np.float32),
            [round(float(v), 4) for v in p_vec],
            r_list,
            is_kf,
        ))

    stride = max(1, math.ceil(total_raw_hits / max(1, max_points)))
    chunks_xyz: List[np.ndarray] = []
    poses_meta: List[Dict[str, Any]] = []
    cursor = 0
    for pid, pts, p_list, r_list, is_kf in per_pose_pts:
        pts_sub = pts[::stride] if stride > 1 else pts
        cnt = int(len(pts_sub))
        poses_meta.append({
            "id": pid,
            "pos": p_list,
            "rot": r_list,
            "start": cursor,
            "count": cnt,
            "is_keyframe": is_kf,
        })
        if cnt > 0:
            chunks_xyz.append(pts_sub)
            cursor += cnt

    xyz_all = (
        np.ascontiguousarray(np.concatenate(chunks_xyz, axis=0), dtype=np.float32)
        if chunks_xyz
        else np.empty((0, 3), dtype=np.float32)
    )
    meta = {
        "num_points": int(xyz_all.shape[0]),
        "total_raw_hits": int(total_raw_hits),
        "stride": int(stride),
        "poses": poses_meta,
        "keyframes": kf_payload,
    }
    meta_bytes = json.dumps(meta).encode("utf-8")
    pad = (-len(meta_bytes)) % 4
    header = struct.pack("<I", len(meta_bytes)) + meta_bytes + (b"\x00" * pad)
    return header + xyz_all.tobytes()


def chunk_world_aabb(chunk: KeyframeChunk, use_core: bool = False) -> Tuple[Tuple[float, float, float], Tuple[float, float, float]]:
    """Computes world-space axis-aligned bounding box enclosing a KeyframeChunk's local cube."""
    b = chunk.core_bound if use_core else chunk.bound
    corners = torch.tensor(
        [
            [-b, -b, -b], [-b, -b, b], [-b, b, -b], [-b, b, b],
            [b, -b, -b], [b, -b, b], [b, b, -b], [b, b, b],
        ],
        device=chunk.device,
        dtype=torch.float32,
    )
    w_corners = transform_points(corners, chunk.T_world_from_kf)
    lo = w_corners.min(dim=0).values.cpu().tolist()
    hi = w_corners.max(dim=0).values.cpu().tolist()
    return (float(lo[0]), float(lo[1]), float(lo[2])), (float(hi[0]), float(hi[1]), float(hi[2]))


def spiral_submap_order(
    chunks: List[KeyframeChunk],
    sensor_pos: List[float],
    ring_step: float = 6.0,
) -> List[KeyframeChunk]:
    """Orders KeyframeChunks in an outward spiral starting from the chunk closest to sensor_pos."""
    if len(chunks) <= 1:
        return list(chunks)
    sx, sy = float(sensor_pos[0]), float(sensor_pos[1])
    step = max(float(ring_step), 1e-3)
    scored: List[Tuple[int, float, float, KeyframeChunk]] = []
    for c in chunks:
        ctr = c.center_world.detach().cpu()
        dx = float(ctr[0].item()) - sx
        dy = float(ctr[1].item()) - sy
        dist = math.hypot(dx, dy)
        ring = int(dist / step)
        ang = math.atan2(dy, dx)
        scored.append((ring, ang, dist, c))
    # Closest chunk is always strictly first, followed by outward rings swept counter-clockwise
    closest_idx = min(range(len(scored)), key=lambda i: scored[i][2])
    first = scored.pop(closest_idx)[3]
    scored.sort(key=lambda item: (item[0], item[1], item[2]))
    return [first] + [item[3] for item in scored]


@torch.no_grad()
def _eval_hash_points_gpu(
    orig: HashSCKNetwork,
    pts_flat: torch.Tensor,
    chunk_size: int = 65536,
) -> torch.Tensor:
    """Evaluates HashSCKNetwork's local 3D field scalar in (0, 1) at arbitrary 3D points."""
    N = pts_flat.shape[0]
    vals = torch.empty((N,), device=pts_flat.device, dtype=torch.float32)
    bound = orig.hash_grid.bound
    for i in range(0, N, chunk_size):
        j = min(i + chunk_size, N)
        p = pts_flat[i:j]
        h = orig.hash_grid(p)
        parts = [h]
        if getattr(orig, "use_coords_in_cdf", True):
            parts.append(p / bound)
        if orig.use_viewdir:
            parts.append(torch.zeros_like(p))
        if not orig.local_cdf:
            hidden_dim = orig.ray_proj.out_features
            parts.append(torch.zeros((j - i, hidden_dim), device=pts_flat.device, dtype=torch.float32))
        feat = orig.cdf_mlp(parts[0] if len(parts) == 1 else torch.cat(parts, dim=-1))
        raw = orig.cdf_out(feat).squeeze(-1)
        if orig.cdf_mode == "softmax":
            # In softmax mode, learned logits span ~[-2 (air), +4 (porous), +6 (pillar), +11 (wall)].
            # Centering & scaling keeps the full physical dynamic range inside (0, 1) instead of
            # saturating everything above +3 into 0.99+.
            vals[i:j] = torch.sigmoid((raw - 3.5) / 2.5)
        else:
            vals[i:j] = 1.0 - torch.exp(-orig.density_from_raw(raw))
    return vals


@torch.no_grad()
def eval_mesh_vertex_densities_gpu(
    model: torch.nn.Module,
    verts: np.ndarray,
    norms: np.ndarray,
    spacing: Tuple[float, float, float],
    device: Optional[torch.device] = None,
) -> np.ndarray:
    """Evaluates per-vertex interior solidity in (0, 1) for density color/alpha coding.

    Since every Marching Cubes vertex sits on the iso-surface itself, probing symmetrically
    at [v, v - s*n, v + s*n] and taking the max cleanly separates solid walls/trunks (~0.85-0.98)
    from semi-transparent windows (~0.55-0.75) and porous foliage (~0.30-0.55), independent
    of normal orientation.
    """
    n = len(verts)
    if n == 0:
        return np.empty((0,), dtype=np.float32)
    orig = getattr(model, "_orig_mod", model)
    if not isinstance(orig, HashSCKNetwork):
        return np.ones((n,), dtype=np.float32)
    if device is None:
        device = next(orig.parameters()).device

    was_training = orig.training
    orig.eval()

    v_t = torch.from_numpy(verts).to(device=device, dtype=torch.float32)
    n_t = torch.from_numpy(norms).to(device=device, dtype=torch.float32)
    n_len = torch.linalg.norm(n_t, dim=-1, keepdim=True)
    n_unit = torch.where(n_len > 1e-6, n_t / torch.clamp(n_len, min=1e-6), torch.zeros_like(n_t))

    step = min(max(spacing) * 1.25, 0.14)
    pts_probe = torch.cat([v_t, v_t - step * n_unit, v_t + step * n_unit], dim=0)
    vals = _eval_hash_points_gpu(orig, pts_probe, chunk_size=65536).view(3, n)
    peak_density = vals.max(dim=0).values

    if was_training:
        orig.train()

    return peak_density.cpu().numpy().astype(np.float32, copy=False)


@torch.no_grad()
def eval_points_color_gpu(
    model: torch.nn.Module,
    pts: np.ndarray,
    device: Optional[torch.device] = None,
    chunk_size: int = 65536,
) -> Optional[np.ndarray]:
    """Evaluates learned 3D RGB colors (N, 3) in [0, 1] at arbitrary world points or mesh vertices."""
    orig = getattr(model, "_orig_mod", model)
    if not isinstance(orig, HashSCKNetwork) or not getattr(orig, "use_color", False):
        return None
    n = len(pts)
    if n == 0:
        return np.empty((0, 3), dtype=np.float32)
    if device is None:
        device = next(orig.parameters()).device

    was_training = orig.training
    orig.eval()
    pts_t = torch.from_numpy(pts).to(device=device, dtype=torch.float32)
    out = torch.empty((n, 3), device=device, dtype=torch.float32)
    for s0 in range(0, n, chunk_size):
        s1 = min(s0 + chunk_size, n)
        out[s0:s1] = orig.eval_local_3d_color(pts_t[s0:s1])
    if was_training:
        orig.train()
    return np.ascontiguousarray(out.cpu().numpy(), dtype=np.float32)


@torch.no_grad()
def eval_hash_3d_volume_gpu(
    model: torch.nn.Module,
    bbox_min: Tuple[float, float, float],
    bbox_max: Tuple[float, float, float],
    grid_res: int = 96,
    device: Optional[torch.device] = None,
    chunk_size: int = 65536,
) -> Optional[Tuple[np.ndarray, np.ndarray, Tuple[float, float, float], Tuple[float, float, float]]]:
    """Evaluates HashSCKNetwork's continuous 3D field on a dense uniform voxel grid.

    Returns (v_smooth, v_wide, origin, spacing) so Marching Cubes can apply
    real-time Difference-of-Gaussians clump isolation without re-querying the GPU.
    """
    orig = getattr(model, "_orig_mod", model)
    if not isinstance(orig, HashSCKNetwork):
        return None
    if device is None:
        device = next(orig.parameters()).device

    was_training = orig.training
    orig.eval()

    x0, y0, z0 = bbox_min
    x1, y1, z1 = bbox_max
    sx, sy, sz = x1 - x0, y1 - y0, z1 - z0
    max_xy = max(sx, sy, 1e-3)
    nx = max(16, int(round(grid_res * (sx / max_xy))))
    ny = max(16, int(round(grid_res * (sy / max_xy))))
    nz = max(16, int(round(grid_res * (sz / max_xy))))

    xs = torch.linspace(x0, x1, nx, device=device, dtype=torch.float32)
    ys = torch.linspace(y0, y1, ny, device=device, dtype=torch.float32)
    zs = torch.linspace(z0, z1, nz, device=device, dtype=torch.float32)
    gx, gy, gz = torch.meshgrid(xs, ys, zs, indexing="ij")
    pts = torch.stack([gx, gy, gz], dim=-1).reshape(-1, 3)  # (N, 3)

    vals = _eval_hash_points_gpu(orig, pts, chunk_size=chunk_size)

    if was_training:
        orig.train()

    vol_5d = vals.view(1, 1, nx, ny, nz)
    v_wide_t = _gaussian_blur_3d(vol_5d, sigma=3.0, radius=6)

    v_smooth = vol_5d[0, 0].cpu().numpy().astype(np.float32)
    v_wide = v_wide_t[0, 0].cpu().numpy().astype(np.float32)

    origin = (x0, y0, z0)
    spacing = (sx / max(1, nx - 1), sy / max(1, ny - 1), sz / max(1, nz - 1))
    return v_smooth, v_wide, origin, spacing


def build_knotflow_probe_rays(
    bbox_min: Tuple[float, float, float],
    bbox_max: Tuple[float, float, float],
    render_pos: List[float],
    device: torch.device,
    num_ring_views: int = 6,
    num_detectors: int = 24,
    num_azimuth: int = 120,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Pre-builds virtual multi-viewpoint 360-degree probe rays purely from scene bounds.

    Used by Knot-Flow-Guided Coarse-to-Fine Marching Cubes to query the learned model's
    own self-conditioned knot shift network (zero training-data dependency) and discover
    thin structures (glass panes, doors, branches) that a coarse uniform grid could miss.
    """
    x0, y0, z0 = bbox_min
    x1, y1, z1 = bbox_max
    sx, sy, sz = x1 - x0, y1 - y0, z1 - z0
    cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
    z_lo = z0 + min(0.5, 0.15 * sz)
    z_hi = z1 - min(0.5, 0.15 * sz)
    z_base = float(np.clip(render_pos[2], z_lo, z_hi))

    probe_positions: List[List[float]] = [
        [
            float(np.clip(render_pos[0], x0 + 0.5, x1 - 0.5)),
            float(np.clip(render_pos[1], y0 + 0.5, y1 - 0.5)),
            z_base,
        ]
    ]
    r_probe = 0.22 * min(sx, sy)
    for k in range(num_ring_views):
        theta = 2.0 * math.pi * (k / num_ring_views)
        zk = float(np.clip(z_base + (0.45 if k % 2 == 0 else -0.35), z_lo, z_hi))
        probe_positions.append([cx + r_probe * math.cos(theta), cy + r_probe * math.sin(theta), zk])

    probe_sensor = LidarProjectionModel(
        elevation_min=-30.0,
        elevation_max=25.0,
        num_detectors=num_detectors,
        num_azimuth=num_azimuth,
    )
    all_o = []
    all_d = []
    for pos in probe_positions:
        ro, rd = probe_sensor.get_rays(sensor_position=pos, flatten=True)
        all_o.append(ro)
        all_d.append(rd)
    ro_cat = np.concatenate(all_o, axis=0).astype(np.float32)
    rd_cat = np.concatenate(all_d, axis=0).astype(np.float32)
    return torch.from_numpy(ro_cat).to(device), torch.from_numpy(rd_cat).to(device)


@torch.no_grad()
def eval_hash_3d_blocks_knotflow_gpu(
    model: torch.nn.Module,
    bbox_min: Tuple[float, float, float],
    bbox_max: Tuple[float, float, float],
    probe_rays_o: torch.Tensor,
    probe_rays_d: torch.Tensor,
    grid_res: int = 256,
    block_size: int = 16,
    coarse_res: int = 64,
    dc_thresh: float = 0.04,
    coarse_thresh: float = 0.28,
    device: Optional[torch.device] = None,
    probe_batch_size: int = 4096,
    block_batch_size: int = 16,
) -> Optional[Dict[str, Any]]:
    """Model-only Knot-Flow-Guided Coarse-to-Fine 3D block evaluation for high-res Marching Cubes.

    1. Runs the learned model's self-conditioned knot flow on virtual multi-viewpoint probe
       rays and marks every fine block where shifted knot intervals predict return mass
       (dc > dc_thresh), catching thin features without touching training data.
    2. Runs a fast coarse 3D field pass (coarse_res=64) to catch any large occluded regions
       and compute the wide low-frequency blur (v_wide_coarse) for clump isolation.
    3. Evaluates the raw (unblurred) fine 3D hash+MLP field ONLY inside active blocks
       so shared block faces are bit-for-bit identical across adjacent blocks.
    """
    orig = getattr(model, "_orig_mod", model)
    if not isinstance(orig, HashSCKNetwork):
        return None
    if device is None:
        device = next(orig.parameters()).device

    was_training = orig.training
    orig.eval()

    x0, y0, z0 = bbox_min
    x1, y1, z1 = bbox_max
    sx, sy, sz = x1 - x0, y1 - y0, z1 - z0
    max_xy = max(sx, sy, 1e-3)
    nx = max(16, int(round(grid_res * (sx / max_xy))))
    ny = max(16, int(round(grid_res * (sy / max_xy))))
    nz = max(16, int(round(grid_res * (sz / max_xy))))
    dx = sx / max(1, nx - 1)
    dy = sy / max(1, ny - 1)
    dz = sz / max(1, nz - 1)

    B = int(block_size)
    nbx = max(1, math.ceil((nx - 1) / B))
    nby = max(1, math.ceil((ny - 1) / B))
    nbz = max(1, math.ceil((nz - 1) / B))

    bbox_min_t = torch.tensor([x0, y0, z0], device=device, dtype=torch.float32)
    inv_blk_span = torch.tensor([1.0 / (B * dx), 1.0 / (B * dy), 1.0 / (B * dz)], device=device, dtype=torch.float32)

    # --- Stage 1: Discover occupied blocks via Coarse UDF (udf mode) OR self-conditioned knot flow ---
    active_kf = torch.zeros((nbx, nby, nbz), device=device, dtype=torch.bool)
    if orig.knot_mode == "udf" and orig.udf_grid is not None and orig.udf_grid._has_data:
        pts_occ = orig.udf_grid.get_occupied_world_points()
        if pts_occ.numel() > 0:
            b_ijk = torch.floor((pts_occ - bbox_min_t) * inv_blk_span).long()
            inb = (
                (b_ijk[:, 0] >= 0) & (b_ijk[:, 0] < nbx)
                & (b_ijk[:, 1] >= 0) & (b_ijk[:, 1] < nby)
                & (b_ijk[:, 2] >= 0) & (b_ijk[:, 2] < nbz)
            )
            b_ijk = b_ijk[inb]
            if b_ijk.numel() > 0:
                active_kf[b_ijk[:, 0], b_ijk[:, 1], b_ijk[:, 2]] = True
    else:
        total_probes = probe_rays_o.shape[0]
        for i in range(0, total_probes, probe_batch_size):
            j = min(i + probe_batch_size, total_probes)
            bo = probe_rays_o[i:j]
            bd = probe_rays_d[i:j]
            s_knots, c_knots, _, p_hit = orig(bo, bd)
            dc = c_knots[:, 1:] - c_knots[:, :-1]  # (P, K-1)
            hit_interval = (p_hit > 0.25) & (dc > dc_thresh)
            if not hit_interval.any():
                continue
            ray_idx, k_idx = torch.nonzero(hit_interval, as_tuple=True)
            o_sel = bo[ray_idx]
            d_sel = bd[ray_idx]
            s_l = s_knots[ray_idx, k_idx]
            s_r = s_knots[ray_idx, k_idx + 1]
            s_m = 0.5 * (s_l + s_r)
            # Mark midpoint + bracketing knot endpoints so surfaces near block faces activate both sides
            pts_hit = torch.cat(
                [
                    o_sel + s_m.unsqueeze(-1) * d_sel,
                    o_sel + s_l.unsqueeze(-1) * d_sel,
                    o_sel + s_r.unsqueeze(-1) * d_sel,
                ],
                dim=0,
            )
            b_ijk = torch.floor((pts_hit - bbox_min_t) * inv_blk_span).long()
            inb = (
                (b_ijk[:, 0] >= 0) & (b_ijk[:, 0] < nbx)
                & (b_ijk[:, 1] >= 0) & (b_ijk[:, 1] < nby)
                & (b_ijk[:, 2] >= 0) & (b_ijk[:, 2] < nbz)
            )
            b_ijk = b_ijk[inb]
            if b_ijk.numel() > 0:
                active_kf[b_ijk[:, 0], b_ijk[:, 1], b_ijk[:, 2]] = True

    # --- Stage 2: Fast coarse 3D pass (fallback for occluded pockets + wide blur v_wide) ---
    cnx = max(16, int(round(coarse_res * (sx / max_xy))))
    cny = max(16, int(round(coarse_res * (sy / max_xy))))
    cnz = max(16, int(round(coarse_res * (sz / max_xy))))
    cxs = torch.linspace(x0, x1, cnx, device=device, dtype=torch.float32)
    cys = torch.linspace(y0, y1, cny, device=device, dtype=torch.float32)
    czs = torch.linspace(z0, z1, cnz, device=device, dtype=torch.float32)
    cgx, cgy, cgz = torch.meshgrid(cxs, cys, czs, indexing="ij")
    cpts = torch.stack([cgx, cgy, cgz], dim=-1).reshape(-1, 3)
    cvals = _eval_hash_points_gpu(orig, cpts, chunk_size=65536).view(1, 1, cnx, cny, cnz)
    v_wide_coarse = _gaussian_blur_3d(cvals, sigma=2.0, radius=4)

    # Dilate coarse occupancy by 1 coarse voxel (~30cm) and map to fine blocks
    c_dilated = F.max_pool3d(cvals, kernel_size=3, stride=1, padding=1)[0, 0]
    active_coarse = torch.zeros((nbx, nby, nbz), device=device, dtype=torch.bool)
    c_occ_idx = torch.nonzero(c_dilated > coarse_thresh, as_tuple=False)
    if c_occ_idx.numel() > 0:
        cx_pts = torch.stack([cxs[c_occ_idx[:, 0]], cys[c_occ_idx[:, 1]], czs[c_occ_idx[:, 2]]], dim=-1)
        cb_ijk = torch.floor((cx_pts - bbox_min_t) * inv_blk_span).long()
        cb_ijk[:, 0].clamp_(0, nbx - 1)
        cb_ijk[:, 1].clamp_(0, nby - 1)
        cb_ijk[:, 2].clamp_(0, nbz - 1)
        active_coarse[cb_ijk[:, 0], cb_ijk[:, 1], cb_ijk[:, 2]] = True

    active_blocks = active_kf | active_coarse
    n_kf_only = int((active_kf & ~active_coarse).sum().item())
    active_coords = torch.nonzero(active_blocks, as_tuple=False).cpu().tolist()

    # --- Stage 3: Evaluate raw (unblurred) fine 3D field ONLY inside active blocks ---
    core_len = B + 1  # 17 for B=16
    local_core = torch.arange(0, core_len, device=device, dtype=torch.long)  # (17,)
    inv_span_x = 2.0 / max(sx, 1e-6)
    inv_span_y = 2.0 / max(sy, 1e-6)
    inv_span_z = 2.0 / max(sz, 1e-6)

    blocks_out: List[Tuple[int, int, int, int, int, int, np.ndarray, np.ndarray]] = []
    num_active = len(active_coords)

    for b_start in range(0, num_active, block_batch_size):
        batch_coords = active_coords[b_start : b_start + block_batch_size]
        mb = len(batch_coords)

        pts_list = []
        grid_norm_list = []
        dims_list = []
        for bx, by, bz in batch_coords:
            ix0, iy0, iz0 = bx * B, by * B, bz * B
            wx = min(core_len, nx - ix0)
            wy = min(core_len, ny - iy0)
            wz = min(core_len, nz - iz0)
            dims_list.append((bx, by, bz, wx, wy, wz))

            ix_c = (ix0 + local_core).clamp(0, nx - 1)
            iy_c = (iy0 + local_core).clamp(0, ny - 1)
            iz_c = (iz0 + local_core).clamp(0, nz - 1)
            px = x0 + ix_c.float() * dx
            py = y0 + iy_c.float() * dy
            pz = z0 + iz_c.float() * dz
            gx, gy, gz = torch.meshgrid(px, py, pz, indexing="ij")
            pts_list.append(torch.stack([gx, gy, gz], dim=-1))

            cx_n = (ix_c.float() * dx) * inv_span_x - 1.0
            cy_n = (iy_c.float() * dy) * inv_span_y - 1.0
            cz_n = (iz_c.float() * dz) * inv_span_z - 1.0
            gnx, gny, gnz = torch.meshgrid(cx_n, cy_n, cz_n, indexing="ij")
            # F.grid_sample expects (z, y, x) order for (D, H, W) = (cnx, cny, cnz)
            grid_norm_list.append(torch.stack([gnz, gny, gnx], dim=-1))

        pts_batch = torch.stack(pts_list, dim=0).reshape(-1, 3)  # (mb * 17^3, 3)
        smooth_batch = _eval_hash_points_gpu(orig, pts_batch, chunk_size=65536).view(
            mb, core_len, core_len, core_len
        )

        # Trilinearly sample wide background blur for all blocks in the mini-batch
        grid_norm_batch = torch.stack(grid_norm_list, dim=0)  # (mb, 17, 17, 17, 3)
        wide_batch = F.grid_sample(
            v_wide_coarse.expand(mb, -1, -1, -1, -1),
            grid_norm_batch,
            mode="bilinear",
            padding_mode="border",
            align_corners=True,
        )[:, 0]

        smooth_np = smooth_batch.cpu().numpy().astype(np.float32)
        wide_np = wide_batch.cpu().numpy().astype(np.float32)
        for bi, (bx, by, bz, wx, wy, wz) in enumerate(dims_list):
            blocks_out.append(
                (
                    bx,
                    by,
                    bz,
                    wx,
                    wy,
                    wz,
                    np.ascontiguousarray(smooth_np[bi, :wx, :wy, :wz]),
                    np.ascontiguousarray(wide_np[bi, :wx, :wy, :wz]),
                )
            )

    if was_training:
        orig.train()

    return {
        "blocks": blocks_out,
        "dims": (nx, ny, nz),
        "origin": (x0, y0, z0),
        "spacing": (dx, dy, dz),
        "block_size": B,
        "n_active_blocks": num_active,
        "n_total_blocks": nbx * nby * nbz,
        "n_kf_only_blocks": n_kf_only,
    }


def run_marching_cubes_vtk(
    vol: np.ndarray,
    origin: Tuple[float, float, float],
    spacing: Tuple[float, float, float],
    iso_level: float = 0.45,
    min_clump_verts: int = 60,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Extracts a smooth triangle mesh via VTK Flying Edges + connected-component clump pruning.

    Prunes tiny isolated dust floaters (< min_clump_verts) and returns per-vertex clump IDs.
    """
    import vtk
    from vtkmodules.util import numpy_support

    nx, ny, nz = vol.shape
    img = vtk.vtkImageData()
    img.SetDimensions(nx, ny, nz)
    img.SetOrigin(*origin)
    img.SetSpacing(*spacing)
    flat_f = np.ascontiguousarray(vol.ravel(order="F"), dtype=np.float32)
    vtk_arr = numpy_support.numpy_to_vtk(flat_f, deep=False, array_type=vtk.VTK_FLOAT)
    img.GetPointData().SetScalars(vtk_arr)

    fe = vtk.vtkFlyingEdges3D()
    fe.SetInputData(img)
    fe.SetValue(0, float(iso_level))
    fe.ComputeNormalsOn()
    fe.Update()

    if fe.GetOutput().GetNumberOfPoints() == 0 or fe.GetOutput().GetNumberOfCells() == 0:
        return (
            np.empty((0, 3), dtype=np.float32),
            np.empty((0, 3), dtype=np.float32),
            np.empty((0,), dtype=np.uint32),
            np.empty((0,), dtype=np.uint32),
        )

    # Label connected 3D clumps so we can drop tiny floaters & support Clump ID coloring
    conn = vtk.vtkPolyDataConnectivityFilter()
    conn.SetInputConnection(fe.GetOutputPort())
    conn.SetExtractionModeToAllRegions()
    conn.ColorRegionsOn()
    conn.Update()

    poly = conn.GetOutput()
    n_pts = poly.GetNumberOfPoints()
    n_tris = poly.GetNumberOfCells()
    if n_pts == 0 or n_tris == 0:
        return (
            np.empty((0, 3), dtype=np.float32),
            np.empty((0, 3), dtype=np.float32),
            np.empty((0,), dtype=np.uint32),
            np.empty((0,), dtype=np.uint32),
        )

    verts = numpy_support.vtk_to_numpy(poly.GetPoints().GetData()).astype(np.float32, copy=True)
    norms_vtk = poly.GetPointData().GetNormals()
    norms = (
        numpy_support.vtk_to_numpy(norms_vtk).astype(np.float32, copy=True)
        if norms_vtk is not None
        else np.zeros_like(verts)
    )
    regions_vtk = poly.GetPointData().GetArray("RegionId")
    regions = (
        numpy_support.vtk_to_numpy(regions_vtk).astype(np.uint32, copy=True)
        if regions_vtk is not None
        else np.zeros((n_pts,), dtype=np.uint32)
    )
    indices = numpy_support.vtk_to_numpy(poly.GetPolys().GetConnectivityArray()).astype(np.uint32, copy=True)

    # Prune tiny isolated floater specks (< min_clump_verts)
    if min_clump_verts > 0 and len(regions) > 0:
        counts = np.bincount(regions)
        keep_vert = counts[regions] >= min_clump_verts
        if not np.all(keep_vert):
            if not np.any(keep_vert):
                return (
                    np.empty((0, 3), dtype=np.float32),
                    np.empty((0, 3), dtype=np.float32),
                    np.empty((0,), dtype=np.uint32),
                    np.empty((0,), dtype=np.uint32),
                )
            tris = indices.reshape(-1, 3)
            keep_tri = keep_vert[tris[:, 0]] & keep_vert[tris[:, 1]] & keep_vert[tris[:, 2]]
            tris = tris[keep_tri]
            remap = np.full(len(verts), -1, dtype=np.int64)
            kept_idx = np.nonzero(keep_vert)[0]
            remap[kept_idx] = np.arange(len(kept_idx), dtype=np.int64)
            verts = np.ascontiguousarray(verts[kept_idx])
            norms = np.ascontiguousarray(norms[kept_idx])
            regions = np.ascontiguousarray(regions[kept_idx])
            indices = np.ascontiguousarray(remap[tris].reshape(-1).astype(np.uint32))

    return verts, norms, regions, indices


def run_marching_cubes_blocks_vtk(
    blocks: List[Tuple[int, int, int, int, int, int, np.ndarray, np.ndarray]],
    dims: Tuple[int, int, int],
    origin: Tuple[float, float, float],
    spacing: Tuple[float, float, float],
    block_size: int,
    iso_level: float = 0.45,
    clump_isolate: float = 0.45,
    obs_masks: Optional[List[np.ndarray]] = None,
    min_clump_verts: int = 60,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Extracts a seamless triangle mesh from sparse 3D blocks via VTK Flying Edges.

    Runs Flying Edges only on active blocks whose effective scalar field straddles
    `iso_level`, welds shared block-face vertices via vtkCleanPolyData, recomputes
    seamless smooth normals, and applies the same connected-component clump pruning.
    """
    import vtk
    from vtkmodules.util import numpy_support

    if not blocks:
        return (
            np.empty((0, 3), dtype=np.float32),
            np.empty((0, 3), dtype=np.float32),
            np.empty((0,), dtype=np.uint32),
            np.empty((0,), dtype=np.uint32),
        )

    nx, ny, nz = dims
    x0, y0, z0 = origin
    dx, dy, dz = spacing
    B = int(block_size)

    append = vtk.vtkAppendPolyData()
    added = 0

    for idx, (bx, by, bz, wx, wy, wz, v_smooth, v_wide) in enumerate(blocks):
        if wx < 2 or wy < 2 or wz < 2:
            continue
        vol_eff = np.clip(v_smooth - (clump_isolate * 0.75) * v_wide, 0.0, 1.0).astype(
            np.float32, copy=False
        )
        if obs_masks is not None:
            vol_eff = vol_eff * obs_masks[idx]

        # Zero ONLY global outer bbox faces so Marching Cubes closes cleanly at room/scene walls
        ix0, iy0, iz0 = bx * B, by * B, bz * B
        if ix0 == 0:
            vol_eff[0, :, :] = 0.0
        if ix0 + wx == nx:
            vol_eff[-1, :, :] = 0.0
        if iy0 == 0:
            vol_eff[:, 0, :] = 0.0
        if iy0 + wy == ny:
            vol_eff[:, -1, :] = 0.0
        if iz0 == 0:
            vol_eff[:, :, 0] = 0.0
        if iz0 + wz == nz:
            vol_eff[:, :, -1] = 0.0

        # Fast early-out if this block does not cross the isosurface
        if float(vol_eff.max()) < iso_level or float(vol_eff.min()) > iso_level:
            continue

        img = vtk.vtkImageData()
        img.SetDimensions(wx, wy, wz)
        img.SetOrigin(x0 + ix0 * dx, y0 + iy0 * dy, z0 + iz0 * dz)
        img.SetSpacing(dx, dy, dz)
        flat_f = np.ascontiguousarray(vol_eff.ravel(order="F"), dtype=np.float32)
        vtk_arr = numpy_support.numpy_to_vtk(flat_f, deep=True, array_type=vtk.VTK_FLOAT)
        img.GetPointData().SetScalars(vtk_arr)

        fe = vtk.vtkFlyingEdges3D()
        fe.SetInputData(img)
        fe.SetValue(0, float(iso_level))
        fe.ComputeNormalsOff()
        fe.Update()

        out_poly = fe.GetOutput()
        if out_poly.GetNumberOfCells() > 0:
            append.AddInputData(out_poly)
            added += 1

    if added == 0:
        return (
            np.empty((0, 3), dtype=np.float32),
            np.empty((0, 3), dtype=np.float32),
            np.empty((0,), dtype=np.uint32),
            np.empty((0,), dtype=np.uint32),
        )

    append.Update()

    # Weld duplicate vertices along shared block faces so clumps & normals are seamless
    clean = vtk.vtkCleanPolyData()
    clean.SetInputConnection(append.GetOutputPort())
    clean.SetToleranceIsAbsolute(True)
    clean.SetAbsoluteTolerance(0.25 * min(dx, dy, dz))
    clean.Update()

    normals = vtk.vtkPolyDataNormals()
    normals.SetInputConnection(clean.GetOutputPort())
    normals.ComputePointNormalsOn()
    normals.ComputeCellNormalsOff()
    normals.SplittingOff()
    normals.ConsistencyOff()
    normals.AutoOrientNormalsOff()
    normals.Update()

    conn = vtk.vtkPolyDataConnectivityFilter()
    conn.SetInputConnection(normals.GetOutputPort())
    conn.SetExtractionModeToAllRegions()
    conn.ColorRegionsOn()
    conn.Update()

    poly = conn.GetOutput()
    n_pts = poly.GetNumberOfPoints()
    n_tris = poly.GetNumberOfCells()
    if n_pts == 0 or n_tris == 0:
        return (
            np.empty((0, 3), dtype=np.float32),
            np.empty((0, 3), dtype=np.float32),
            np.empty((0,), dtype=np.uint32),
            np.empty((0,), dtype=np.uint32),
        )

    verts = numpy_support.vtk_to_numpy(poly.GetPoints().GetData()).astype(np.float32, copy=True)
    norms_vtk = poly.GetPointData().GetNormals()
    norms = (
        numpy_support.vtk_to_numpy(norms_vtk).astype(np.float32, copy=True)
        if norms_vtk is not None
        else np.zeros_like(verts)
    )
    regions_vtk = poly.GetPointData().GetArray("RegionId")
    regions = (
        numpy_support.vtk_to_numpy(regions_vtk).astype(np.uint32, copy=True)
        if regions_vtk is not None
        else np.zeros((n_pts,), dtype=np.uint32)
    )
    indices = numpy_support.vtk_to_numpy(poly.GetPolys().GetConnectivityArray()).astype(np.uint32, copy=True)

    if min_clump_verts > 0 and len(regions) > 0:
        counts = np.bincount(regions)
        keep_vert = counts[regions] >= min_clump_verts
        if not np.all(keep_vert):
            if not np.any(keep_vert):
                return (
                    np.empty((0, 3), dtype=np.float32),
                    np.empty((0, 3), dtype=np.float32),
                    np.empty((0,), dtype=np.uint32),
                    np.empty((0,), dtype=np.uint32),
                )
            tris = indices.reshape(-1, 3)
            keep_tri = keep_vert[tris[:, 0]] & keep_vert[tris[:, 1]] & keep_vert[tris[:, 2]]
            tris = tris[keep_tri]
            remap = np.full(len(verts), -1, dtype=np.int64)
            kept_idx = np.nonzero(keep_vert)[0]
            remap[kept_idx] = np.arange(len(kept_idx), dtype=np.int64)
            verts = np.ascontiguousarray(verts[kept_idx])
            norms = np.ascontiguousarray(norms[kept_idx])
            regions = np.ascontiguousarray(regions[kept_idx])
            indices = np.ascontiguousarray(remap[tris].reshape(-1).astype(np.uint32))

    return verts, norms, regions, indices


class OnlineVisibilityGrid:
    """Online GPU-resident 3D observed/unobserved voxel tracker.

    Incrementally carves observed space directly from incoming LiDAR batches
    (~0.7 ms/batch, zero preprocessing required):
      - Hitting rays mark [s_min, hit_range + margin] as observed (1) and leave
        occluded regions beyond the hit surface unobserved (0).
      - Sky / non-returning rays mark [s_min, s_max] as observed free space (1).
    """

    def __init__(
        self,
        bbox_min: Tuple[float, float, float],
        bbox_max: Tuple[float, float, float],
        grid_res: int = 96,
        s_min: float = 0.1,
        s_max: float = 15.0,
        samples_per_ray: int = 48,
        device: Optional[torch.device] = None,
    ):
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        x0, y0, z0 = bbox_min
        x1, y1, z1 = bbox_max
        sx, sy, sz = x1 - x0, y1 - y0, z1 - z0
        max_xy = max(sx, sy, 1e-3)
        self.nx = max(16, int(round(grid_res * (sx / max_xy))))
        self.ny = max(16, int(round(grid_res * (sy / max_xy))))
        self.nz = max(16, int(round(grid_res * (sz / max_xy))))
        self.origin = (x0, y0, z0)
        self.spacing = (
            sx / max(1, self.nx - 1),
            sy / max(1, self.ny - 1),
            sz / max(1, self.nz - 1),
        )
        self.voxel_size = max(self.spacing)
        self.hit_margin = 1.5 * self.voxel_size  # include hit surface voxel, not behind it
        self.s_min = float(s_min)
        self.s_max = float(s_max)

        self.bbox_min_t = torch.tensor([x0, y0, z0], device=self.device, dtype=torch.float32)
        dims_t = torch.tensor([self.nx, self.ny, self.nz], device=self.device, dtype=torch.float32)
        span_t = torch.tensor([sx, sy, sz], device=self.device, dtype=torch.float32)
        self.inv_span = (dims_t - 1.0) / torch.clamp(span_t, min=1e-6)
        self.t_frac = torch.linspace(0.0, 1.0, samples_per_ray, device=self.device, dtype=torch.float32)

        # Allocate +1 sentinel slot so out-of-bounds indices scatter without a CPU-GPU sync
        self._sentinel_idx = self.nx * self.ny * self.nz
        self.grid_buf = torch.zeros((self._sentinel_idx + 1,), device=self.device, dtype=torch.uint8)
        self.grid = self.grid_buf[:-1]

    def reset(self) -> None:
        """Clears observed mask back to 0 (e.g. when resetting weights)."""
        self.grid_buf.zero_()

    @torch.no_grad()
    def update_batch(
        self,
        ray_o: torch.Tensor,
        ray_d: torch.Tensor,
        hit_range: torch.Tensor,
        hit_mask: Optional[torch.Tensor] = None,
    ) -> None:
        """Marks voxels traversed by the observed segment of each ray (zero CPU-GPU sync)."""
        r = hit_range.view(-1)
        if hit_mask is not None:
            m = hit_mask.view(-1)
            t_end = torch.where(
                m > 0.5,
                torch.clamp(r + self.hit_margin, max=self.s_max),
                torch.full_like(r, self.s_max),
            )
        else:
            t_end = torch.clamp(r + self.hit_margin, max=self.s_max)

        ts = self.s_min + self.t_frac.unsqueeze(0) * torch.clamp(t_end - self.s_min, min=0.0).unsqueeze(1)
        pts = ray_o.unsqueeze(1) + ts.unsqueeze(-1) * ray_d.unsqueeze(1)  # (B, S, 3)
        ijk = torch.round((pts - self.bbox_min_t) * self.inv_span).long()
        inb = (
            (ijk[..., 0] >= 0) & (ijk[..., 0] < self.nx)
            & (ijk[..., 1] >= 0) & (ijk[..., 1] < self.ny)
            & (ijk[..., 2] >= 0) & (ijk[..., 2] < self.nz)
        )
        flat = (ijk[..., 0] * self.ny + ijk[..., 1]) * self.nz + ijk[..., 2]
        flat = torch.where(inb, flat, self._sentinel_idx).reshape(-1)
        self.grid_buf.index_fill_(0, flat, 1)

    @torch.no_grad()
    def get_observed_mask_numpy(self, target_shape: Tuple[int, int, int]) -> np.ndarray:
        """Returns a float32 [nx, ny, nz] observed mask resampled to target_shape."""
        obs_5d = self.grid.view(1, 1, self.nx, self.ny, self.nz).float()
        if target_shape != (self.nx, self.ny, self.nz):
            obs_5d = F.interpolate(obs_5d, size=target_shape, mode="trilinear", align_corners=True)
        # Small 1-voxel dilation/blur keeps hit boundaries smooth without leaking into shadows
        obs_5d = _gaussian_blur_3d(obs_5d, sigma=0.7, radius=1)
        return (obs_5d[0, 0] > 0.15).float().cpu().numpy().astype(np.float32)

    @torch.no_grad()
    def get_observed_mask_subbox(
        self,
        sub_bbox_min: Tuple[float, float, float],
        sub_bbox_max: Tuple[float, float, float],
        target_shape: Tuple[int, int, int],
    ) -> np.ndarray:
        """Samples the smoothed global observed mask onto an arbitrary sub-box (e.g. a Marching Cubes chunk)."""
        obs_5d = _gaussian_blur_3d(
            self.grid.view(1, 1, self.nx, self.ny, self.nz).float(), sigma=0.7, radius=1
        )
        gx0, gy0, gz0 = self.origin
        gsx = max(self.spacing[0] * max(1, self.nx - 1), 1e-6)
        gsy = max(self.spacing[1] * max(1, self.ny - 1), 1e-6)
        gsz = max(self.spacing[2] * max(1, self.nz - 1), 1e-6)
        sx0, sy0, sz0 = sub_bbox_min
        sx1, sy1, sz1 = sub_bbox_max
        tnx, tny, tnz = target_shape
        xs = (torch.linspace(sx0, sx1, tnx, device=self.device, dtype=torch.float32) - gx0) * (2.0 / gsx) - 1.0
        ys = (torch.linspace(sy0, sy1, tny, device=self.device, dtype=torch.float32) - gy0) * (2.0 / gsy) - 1.0
        zs = (torch.linspace(sz0, sz1, tnz, device=self.device, dtype=torch.float32) - gz0) * (2.0 / gsz) - 1.0
        gnx, gny, gnz = torch.meshgrid(xs, ys, zs, indexing="ij")
        grid = torch.stack([gnz, gny, gnx], dim=-1).unsqueeze(0)
        sampled = F.grid_sample(
            obs_5d, grid, mode="bilinear", padding_mode="zeros", align_corners=True
        )[0, 0]
        return (sampled > 0.15).float().cpu().numpy().astype(np.float32)

    @torch.no_grad()
    def get_observed_mask_oriented_box(
        self,
        local_bbox_min: Tuple[float, float, float],
        local_bbox_max: Tuple[float, float, float],
        target_shape: Tuple[int, int, int],
        T_world_from_local: torch.Tensor,
    ) -> np.ndarray:
        """Samples the smoothed global observed mask onto an oriented local chunk grid."""
        obs_5d = _gaussian_blur_3d(
            self.grid.view(1, 1, self.nx, self.ny, self.nz).float(), sigma=0.7, radius=1
        )
        gx0, gy0, gz0 = self.origin
        gsx = max(self.spacing[0] * max(1, self.nx - 1), 1e-6)
        gsy = max(self.spacing[1] * max(1, self.ny - 1), 1e-6)
        gsz = max(self.spacing[2] * max(1, self.nz - 1), 1e-6)
        lx0, ly0, lz0 = local_bbox_min
        lx1, ly1, lz1 = local_bbox_max
        tnx, tny, tnz = target_shape
        xs = torch.linspace(lx0, lx1, tnx, device=self.device, dtype=torch.float32)
        ys = torch.linspace(ly0, ly1, tny, device=self.device, dtype=torch.float32)
        zs = torch.linspace(lz0, lz1, tnz, device=self.device, dtype=torch.float32)
        lx, ly, lz = torch.meshgrid(xs, ys, zs, indexing="ij")
        pts_l = torch.stack([lx, ly, lz], dim=-1)
        pts_w = transform_points(pts_l, T_world_from_local.to(device=self.device, dtype=torch.float32))
        gnx = (pts_w[..., 0] - gx0) * (2.0 / gsx) - 1.0
        gny = (pts_w[..., 1] - gy0) * (2.0 / gsy) - 1.0
        gnz = (pts_w[..., 2] - gz0) * (2.0 / gsz) - 1.0
        grid = torch.stack([gnz, gny, gnx], dim=-1).unsqueeze(0)
        sampled = F.grid_sample(
            obs_5d, grid, mode="bilinear", padding_mode="zeros", align_corners=True
        )[0, 0]
        return (sampled > 0.15).float().cpu().numpy().astype(np.float32)

    @torch.no_grad()
    def sample_observed_blocks(
        self,
        blocks: List[Tuple[int, int, int, int, int, int, np.ndarray, np.ndarray]],
        dims: Tuple[int, int, int],
        spacing: Tuple[float, float, float],
        block_size: int,
        sub_origin: Optional[Tuple[float, float, float]] = None,
        T_world_from_local: Optional[torch.Tensor] = None,
    ) -> List[np.ndarray]:
        """Samples the smoothed observed mask ONLY on sparse active blocks via GPU grid_sample."""
        if not blocks:
            return []
        obs_5d = _gaussian_blur_3d(
            self.grid.view(1, 1, self.nx, self.ny, self.nz).float(), sigma=0.7, radius=1
        )
        nx, ny, nz = dims
        dx, dy, dz = spacing
        gx0, gy0, gz0 = self.origin
        gsx = max(self.spacing[0] * max(1, self.nx - 1), 1e-6)
        gsy = max(self.spacing[1] * max(1, self.ny - 1), 1e-6)
        gsz = max(self.spacing[2] * max(1, self.nz - 1), 1e-6)
        ox, oy, oz = sub_origin if sub_origin is not None else self.origin
        inv_sx, inv_sy, inv_sz = 2.0 / gsx, 2.0 / gsy, 2.0 / gsz
        B = int(block_size)
        local_core = torch.arange(0, B + 1, device=self.device, dtype=torch.long)
        T_w_l = T_world_from_local.to(device=self.device, dtype=torch.float32) if T_world_from_local is not None else None

        masks_out: List[np.ndarray] = []
        batch_sz = 16
        for start in range(0, len(blocks), batch_sz):
            chunk = blocks[start : start + batch_sz]
            mb = len(chunk)
            grids = []
            shapes = []
            for bx, by, bz, wx, wy, wz, _, _ in chunk:
                shapes.append((wx, wy, wz))
                ix_c = (bx * B + local_core).clamp(0, nx - 1)
                iy_c = (by * B + local_core).clamp(0, ny - 1)
                iz_c = (bz * B + local_core).clamp(0, nz - 1)
                if T_w_l is not None:
                    px = ox + ix_c.float() * dx
                    py = oy + iy_c.float() * dy
                    pz = oz + iz_c.float() * dz
                    glx, gly, glz = torch.meshgrid(px, py, pz, indexing="ij")
                    pw = transform_points(torch.stack([glx, gly, glz], dim=-1), T_w_l)
                    gnx = (pw[..., 0] - gx0) * inv_sx - 1.0
                    gny = (pw[..., 1] - gy0) * inv_sy - 1.0
                    gnz = (pw[..., 2] - gz0) * inv_sz - 1.0
                else:
                    cx_n = ((ox + ix_c.float() * dx) - gx0) * inv_sx - 1.0
                    cy_n = ((oy + iy_c.float() * dy) - gy0) * inv_sy - 1.0
                    cz_n = ((oz + iz_c.float() * dz) - gz0) * inv_sz - 1.0
                    gnx, gny, gnz = torch.meshgrid(cx_n, cy_n, cz_n, indexing="ij")
                grids.append(torch.stack([gnz, gny, gnx], dim=-1))
            grid_b = torch.stack(grids, dim=0)
            sampled = (
                F.grid_sample(
                    obs_5d.expand(mb, -1, -1, -1, -1),
                    grid_b,
                    mode="bilinear",
                    padding_mode="zeros",
                    align_corners=True,
                )[:, 0]
                > 0.15
            ).float().cpu().numpy().astype(np.float32)
            for bi, (wx, wy, wz) in enumerate(shapes):
                masks_out.append(np.ascontiguousarray(sampled[bi, :wx, :wy, :wz]))
        return masks_out

    @torch.no_grad()
    def extract_unobserved_mesh_vtk(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        """Extracts a smooth 3D Marching Cubes mesh enclosing all UNOBSERVED voxels."""
        obs_5d = self.grid.view(1, 1, self.nx, self.ny, self.nz).float()
        observed_pct = float(obs_5d.mean().item() * 100.0)
        unobs_5d = 1.0 - obs_5d
        unobs_smooth = _gaussian_blur_3d(unobs_5d, sigma=0.8, radius=2)[0, 0].cpu().numpy().astype(np.float32)

        # Close outer 1-voxel boundary so blind cones & pillar shadows form crisp closed shells
        unobs_smooth[0, :, :] = 0.0
        unobs_smooth[-1, :, :] = 0.0
        unobs_smooth[:, 0, :] = 0.0
        unobs_smooth[:, -1, :] = 0.0
        unobs_smooth[:, :, 0] = 0.0
        unobs_smooth[:, :, -1] = 0.0

        verts, norms, _, indices = run_marching_cubes_vtk(
            unobs_smooth,
            self.origin,
            self.spacing,
            iso_level=0.5,
            min_clump_verts=40,
        )
        return verts, norms, indices, observed_pct


# ==============================================================================
# 2b. Learned Map Serialization & Reconstruction Helpers
# ==============================================================================

LEARNED_MAP_FORMAT = "lizard_learned_map_v1"


def extract_model_config(
    orig_model: torch.nn.Module,
) -> Tuple[str, Dict[str, Any], Optional[Dict[str, Any]]]:
    """Extracts architecture metadata needed to rebuild `orig_model` without CLI flags."""
    if isinstance(orig_model, HashSCKNetwork):
        is_ray_submap = isinstance(orig_model.hash_grid, KeyframeRoutedHashGrid)
        mode = "ray-submap" if is_ray_submap else "hash"
        cfg: Dict[str, Any] = {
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
            "curv_eps_start": float(orig_model.curv_eps_start),
            "curv_eps_end": float(orig_model.curv_eps_end),
            "lambda_hash_l2": float(orig_model.lambda_hash_l2),
            "reg_every": int(orig_model.reg_every),
            "perp_jitter": float(orig_model.perp_jitter),
            "use_color": bool(getattr(orig_model, "use_color", False)),
            "color_detach_hash": bool(getattr(orig_model, "color_detach_hash", False)),
        }
        submap_grid_cfg: Optional[Dict[str, Any]] = None
        if is_ray_submap:
            g0 = orig_model.hash_grid.grids[0]
            cfg["log2_hashmap_size"] = 12
            cfg["base_resolution"] = int(g0.base_resolution)
            cfg["max_resolution"] = int(g0.max_resolution)
            cfg["scene_bound"] = float(orig_model.hash_grid.bound)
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
            cfg["log2_hashmap_size"] = int(orig_model.hash_grid.log2_hashmap_size)
            cfg["base_resolution"] = int(orig_model.hash_grid.base_resolution)
            cfg["max_resolution"] = int(orig_model.hash_grid.max_resolution)
            cfg["scene_bound"] = float(orig_model.hash_grid.bound)
            if getattr(orig_model.hash_grid, "anisotropic", False):
                lo = orig_model.hash_grid._norm_min.detach().cpu().tolist()
                inv = orig_model.hash_grid._norm_inv_span.detach().cpu().tolist()
                cfg["hash_bbox_min"] = [float(v) for v in lo]
                cfg["hash_bbox_max"] = [float(lo[i] + 1.0 / max(inv[i], 1e-8)) for i in range(3)]
        if orig_model.udf_grid is not None:
            ug = orig_model.udf_grid
            cfg["udf_bbox_min"] = [float(v) for v in ug.bbox_min]
            cfg["udf_bbox_max"] = [float(v) for v in ug.bbox_max]
            cfg["udf_grid_res"] = int(max(ug.nx, ug.ny, ug.nz))
            cfg["udf_band_radius"] = float(ug.band_radius)
            cfg["udf_max_bands"] = int(ug.max_bands)
            cfg["udf_min_hits"] = int(ug.min_hits)
        if orig_model.shift_hash_grid is not None:
            sg = orig_model.shift_hash_grid
            cfg["shift_n_levels"] = int(sg.n_levels)
            cfg["shift_log2_hashmap_size"] = int(sg.log2_hashmap_size)
            cfg["shift_base_resolution"] = int(sg.base_resolution)
            cfg["shift_max_resolution"] = int(sg.max_resolution)
        if orig_model.shift_blocks is not None:
            cfg["num_hidden_blocks"] = int(len(orig_model.shift_blocks))
        return mode, cfg, submap_grid_cfg

    # Fourier DeeperSCKNetwork
    cfg = {
        "num_knots": int(orig_model.num_knots),
        "s_min": float(orig_model.s_min),
        "s_max": float(orig_model.s_max),
        "hidden_dim": int(orig_model.out_head.in_features),
        "num_hidden_blocks": int(len(orig_model.res_blocks)),
        "num_rounds": int(orig_model.num_rounds),
        "max_displacement": float(orig_model.max_displacement),
        "cdf_mode": str(orig_model.cdf_mode),
    }
    return "fourier", cfg, None


def build_model_from_map_bundle(
    bundle: Dict[str, Any],
    device: torch.device,
) -> Tuple[torch.nn.Module, List[torch.Tensor]]:
    """Reconstructs a HashSCKNetwork (global or ray-submap) or DeeperSCKNetwork from a saved bundle."""
    mode = str(bundle.get("mode", "hash"))
    raw_cfg = dict(bundle.get("model_config", {}))
    ray_submap_kfs: List[torch.Tensor] = []

    if mode in ("hash", "ray-submap"):
        sig_params = set(inspect.signature(HashSCKNetwork.__init__).parameters.keys()) - {"self"}
        kwargs: Dict[str, Any] = {}
        for k, v in raw_cfg.items():
            if k not in sig_params or v is None:
                continue
            if k in ("udf_bbox_min", "udf_bbox_max", "hash_bbox_min", "hash_bbox_max"):
                kwargs[k] = tuple(float(x) for x in v)
            else:
                kwargs[k] = v
        model: torch.nn.Module = HashSCKNetwork(**kwargs)
        sub_cfg = bundle.get("submap_grid_config")
        if mode == "ray-submap" and sub_cfg is not None:
            kf_t = sub_cfg["kf_poses"]
            if isinstance(kf_t, torch.Tensor):
                ray_submap_kfs = [kf_t[i].detach().float().cpu() for i in range(kf_t.shape[0])]
            else:
                ray_submap_kfs = [torch.tensor(p, dtype=torch.float32) for p in kf_t]
            model.hash_grid = KeyframeRoutedHashGrid(
                kf_poses=ray_submap_kfs,
                n_levels=int(sub_cfg["n_levels"]),
                n_features=int(sub_cfg["n_features"]),
                log2_hashmap_size=int(sub_cfg["log2_hashmap_size"]),
                base_resolution=int(sub_cfg.get("base_resolution", 16)),
                max_resolution=int(sub_cfg["max_resolution"]),
                local_bound=float(sub_cfg["local_bound"]),
                blend_width=float(sub_cfg.get("blend_width", 0.0)),
            )
        model.load_state_dict(bundle["model_state_dict"])
        if bundle.get("freeze_decoder"):
            model.freeze_decoder(True)
        model = model.to(device)
        model.eval()
        return model, ray_submap_kfs

    if mode == "fourier":
        sig_params = set(inspect.signature(DeeperSCKNetwork.__init__).parameters.keys()) - {"self"}
        kwargs = {k: v for k, v in raw_cfg.items() if k in sig_params and v is not None}
        model = DeeperSCKNetwork(**kwargs)
        model.load_state_dict(bundle["model_state_dict"])
        model = model.to(device)
        model.eval()
        return model, ray_submap_kfs

    raise ValueError(f"Unsupported learned map mode: {mode!r}")


def serialize_vis_grid(vis_grid: OnlineVisibilityGrid) -> Dict[str, Any]:
    """Serializes OnlineVisibilityGrid into a compact CPU dict (~0.9 MB for 96^3)."""
    x0, y0, z0 = vis_grid.origin
    x1 = x0 + vis_grid.spacing[0] * max(1, vis_grid.nx - 1)
    y1 = y0 + vis_grid.spacing[1] * max(1, vis_grid.ny - 1)
    z1 = z0 + vis_grid.spacing[2] * max(1, vis_grid.nz - 1)
    return {
        "bbox_min": [float(x0), float(y0), float(z0)],
        "bbox_max": [float(x1), float(y1), float(z1)],
        "grid_res": int(max(vis_grid.nx, vis_grid.ny, vis_grid.nz)),
        "s_min": float(vis_grid.s_min),
        "s_max": float(vis_grid.s_max),
        "grid": vis_grid.grid.detach().cpu().clone(),
    }


def restore_vis_grid(
    vis_data: Optional[Dict[str, Any]],
    fallback_bbox_min: Tuple[float, float, float],
    fallback_bbox_max: Tuple[float, float, float],
    fallback_s_max: float,
    device: torch.device,
) -> OnlineVisibilityGrid:
    """Rebuilds OnlineVisibilityGrid from saved map metadata (or creates an empty one)."""
    if vis_data and isinstance(vis_data, dict):
        bmin = tuple(float(v) for v in vis_data.get("bbox_min", fallback_bbox_min))
        bmax = tuple(float(v) for v in vis_data.get("bbox_max", fallback_bbox_max))
        gres = int(vis_data.get("grid_res", 96))
        s_min = float(vis_data.get("s_min", 0.1))
        s_max = float(vis_data.get("s_max", fallback_s_max))
        vg = OnlineVisibilityGrid(
            bbox_min=bmin,
            bbox_max=bmax,
            grid_res=gres,
            s_min=s_min,
            s_max=s_max,
            samples_per_ray=48,
            device=device,
        )
        saved_grid = vis_data.get("grid")
        if isinstance(saved_grid, torch.Tensor) and saved_grid.numel() == vg.grid.numel():
            vg.grid.copy_(saved_grid.to(device=device, dtype=torch.uint8))
        return vg
    return OnlineVisibilityGrid(
        bbox_min=fallback_bbox_min,
        bbox_max=fallback_bbox_max,
        grid_res=96,
        s_min=0.1,
        s_max=fallback_s_max,
        samples_per_ray=48,
        device=device,
    )


def resolve_save_map_path(name: str, maps_dir: Path) -> Path:
    """Resolves a user-entered save name into a safe .pt output path."""
    cleaned = (name or "").strip()
    if not cleaned:
        cleaned = f"map_{time.strftime('%Y%m%d_%H%M%S')}.pt"
    if not cleaned.endswith(".pt"):
        cleaned += ".pt"
    p = Path(cleaned)
    if p.is_absolute() or len(p.parts) > 1:
        return p
    return maps_dir / p


def atomic_torch_save(obj: Any, path: Path) -> Path:
    """Atomically writes a PyTorch file via temp sibling + os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp_path)
    os.replace(tmp_path, path)
    return path


def list_saved_maps(maps_dir: Path) -> List[Dict[str, Any]]:
    """Lists saved .pt files in `maps_dir`, newest first."""
    if not maps_dir.is_dir():
        return []
    entries: List[Tuple[float, Dict[str, Any]]] = []
    for p in maps_dir.iterdir():
        if not p.is_file() or p.suffix != ".pt":
            continue
        try:
            st = p.stat()
        except OSError:
            continue
        entries.append((
            st.st_mtime,
            {
                "name": p.name,
                "path": str(p),
                "size_mb": round(st.st_size / 1e6, 2),
                "mtime": time.strftime("%Y-%m-%d %H:%M", time.localtime(st.st_mtime)),
            },
        ))
    entries.sort(key=lambda item: item[0], reverse=True)
    return [item[1] for item in entries]


def format_model_mem_str(
    orig_model: torch.nn.Module,
    freeze_decoder: bool = False,
) -> Tuple[float, str]:
    """Formats the HUD Scene Memory label for any model."""
    param_bytes = sum(p.numel() * p.element_size() for p in orig_model.parameters())
    buf_bytes = sum(b.numel() * b.element_size() for b in orig_model.buffers())
    total_params = sum(p.numel() for p in orig_model.parameters())
    model_mem_mb = (param_bytes + buf_bytes) / 1e6
    fp16_storage_mb = (total_params * 2 + buf_bytes) / 1e6
    if isinstance(orig_model, HashSCKNetwork) and isinstance(orig_model.hash_grid, KeyframeRoutedHashGrid):
        n_kf = orig_model.hash_grid.num_keyframes
        frz_tag = " • 1 frozen MLP" if freeze_decoder else " • 1 shared MLP"
        return model_mem_mb, f"{n_kf} KF{frz_tag} • {fp16_storage_mb:.1f} MB fp16 ({model_mem_mb:.1f} MB fp32)"
    return model_mem_mb, f"{fp16_storage_mb:.1f} MB fp16 / {model_mem_mb:.1f} MB fp32 ({total_params / 1e6:.2f}M params)"


def load_mesh_library(scene_cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Loads OBJ mesh assets referenced by `scene_cfg` for the Three.js GT overlay."""
    mesh_library: Dict[str, Any] = {}
    mesh_paths = sorted({
        o["mesh_path"] for o in scene_cfg.get("scene_objects", [])
        if o.get("type") == "mesh" and o.get("mesh_path")
    })
    if mesh_paths:
        from assets.primitives import load_obj_mesh
        for mp in mesh_paths:
            p = Path(mp)
            if not p.is_file():
                p = Path(__file__).resolve().parent / mp
            if p.is_file():
                verts, faces = load_obj_mesh(p)
                mesh_library[mp] = {
                    "verts": np.round(verts.reshape(-1), 4).tolist(),
                    "faces": faces.reshape(-1).tolist(),
                }
    return mesh_library


# ==============================================================================
# 3. Shared Binary Frame Store + Stdlib HTTP Server
# ==============================================================================

class LiveServerState:
    """Thread-safe container holding the latest pre-packed binary point cloud frame."""

    def __init__(
        self,
        scene_payload: Dict[str, Any],
        args: argparse.Namespace,
        raw_scans_blob: Optional[bytes] = None,
    ):
        self.lock = threading.Lock()
        self.stop_event = threading.Event()
        self.pause_event = threading.Event()
        self.reset_event = threading.Event()
        self.rerender_event = threading.Event()
        self.sensor_dirty_event = threading.Event()
        self.mesh_dirty_event = threading.Event()
        self.unobs_dirty_event = threading.Event()
        self.map_io_event = threading.Event()

        self.maps_dir = Path(getattr(args, "maps_dir", "saved_maps"))
        self.scene_version = 1
        scene_payload = dict(scene_payload)
        scene_payload["scene_version"] = self.scene_version
        self.scene_json = json.dumps(scene_payload).encode("utf-8")
        self.raw_scans_blob: Optional[bytes] = raw_scans_blob
        self._map_io_req: Optional[Dict[str, Any]] = None
        self._map_io_done: Optional[threading.Event] = None
        self._map_io_resp: Optional[Dict[str, Any]] = None

        self.render_method = args.render_method
        self.render_pos = [float(v) for v in scene_payload["render_pos"]]
        self.render_z_const = float(self.render_pos[2])
        self.render_elev_min = float(scene_payload["render_elev_min"])
        self.render_elev_max = float(scene_payload["render_elev_max"])
        self.render_channels = int(scene_payload["render_channels"])
        self.mesh_enabled = args.point_style in ("mesh", "mesh+patches")
        self.mesh_iso = float(args.mesh_iso)
        self.clump_isolate = float(args.clump_isolate)
        self.mask_unobserved = not args.no_mask_unobserved
        self.mesh_res = int(args.mesh_res)
        self.mesh_version = 0
        self.latest_mesh_blob: Optional[bytes] = None
        self.unobs_enabled = bool(args.show_unobserved)
        self.unobs_version = 0
        self.latest_unobs_blob: Optional[bytes] = None
        self.s_max = float(args.s_max)
        self.version = 0
        self.loss_history: List[float] = []
        self.latest_blob: Optional[bytes] = None
        self.latest_meta: Dict[str, Any] = {
            "version": 0,
            "scene_version": self.scene_version,
            "epoch_float": 0.0,
            "total_epochs": args.epochs,
            "step": 0,
            "loss": None,
            "loss_history": [],
            "rays_per_sec": 0.0,
            "render_ms": 0.0,
            "status": "Initializing...",
            "paused": False,
            "render_method": args.render_method,
            "num_points": 0,
            "s_max": self.s_max,
        }
        self._last_pts = np.empty((0, 3), dtype=np.float32)
        self._last_norms = np.empty((0, 3), dtype=np.float32)
        self._last_rngs = np.empty((0,), dtype=np.float32)
        self._last_probs = np.empty((0,), dtype=np.float32)
        self._last_local_probs = np.empty((0,), dtype=np.float32)
        self._last_colors: Optional[np.ndarray] = None

    def update_scene(
        self,
        scene_payload: Dict[str, Any],
        raw_scans_blob: Optional[bytes] = None,
        update_raw_scans: bool = False,
    ) -> None:
        """Atomically swaps scene metadata & bumps scene_version so clients hot-reload."""
        with self.lock:
            self.scene_version += 1
            payload = dict(scene_payload)
            payload["scene_version"] = self.scene_version
            self.scene_json = json.dumps(payload).encode("utf-8")
            if "s_max" in payload:
                self.s_max = float(payload["s_max"])
            if update_raw_scans:
                self.raw_scans_blob = raw_scans_blob

    def request_map_io(self, req: Dict[str, Any], timeout: float = 120.0) -> Dict[str, Any]:
        """Submits a save/load map request from an HTTP handler to the main GPU thread."""
        with self.lock:
            if self._map_io_req is not None:
                return {"ok": False, "error": "Another map save/load operation is already in progress."}
            done = threading.Event()
            self._map_io_req = dict(req)
            self._map_io_done = done
            self._map_io_resp = None
            self.map_io_event.set()
            self.rerender_event.set()
        if not done.wait(timeout=timeout):
            with self.lock:
                self._map_io_req = None
                self._map_io_done = None
                self.map_io_event.clear()
            return {"ok": False, "error": "Timed out waiting for main loop to process map I/O."}
        with self.lock:
            return dict(self._map_io_resp or {"ok": False, "error": "No response from main loop."})

    def pop_map_io_request(self) -> Optional[Dict[str, Any]]:
        """Retrieves a pending map save/load request on the main thread (keeps lock-out until finish)."""
        with self.lock:
            return dict(self._map_io_req) if self._map_io_req is not None else None

    def finish_map_io_request(self, resp: Dict[str, Any]) -> None:
        """Completes the pending map save/load request and wakes the waiting HTTP handler."""
        with self.lock:
            self._map_io_resp = dict(resp)
            done = self._map_io_done
            self._map_io_req = None
            self._map_io_done = None
            self.map_io_event.clear()
        if done is not None:
            done.set()

    def _pack_blob(
        self,
        meta: Dict[str, Any],
        pts: np.ndarray,
        norms: np.ndarray,
        rngs: np.ndarray,
        probs: np.ndarray,
        local_probs: np.ndarray,
        colors: Optional[np.ndarray] = None,
    ) -> bytes:
        meta_bytes = json.dumps(meta).encode("utf-8")
        pad = (-len(meta_bytes)) % 4
        header = struct.pack("<I", len(meta_bytes)) + meta_bytes + (b"\x00" * pad)
        payload = (
            header
            + pts.tobytes()
            + norms.tobytes()
            + rngs.tobytes()
            + probs.tobytes()
            + local_probs.tobytes()
        )
        if colors is not None:
            payload += np.ascontiguousarray(colors, dtype=np.float32).tobytes()
        return payload

    def publish(
        self,
        pts: np.ndarray,
        norms: np.ndarray,
        rngs: np.ndarray,
        probs: np.ndarray,
        local_probs: np.ndarray,
        epoch_float: float,
        total_epochs: int,
        step: int,
        loss_val: float,
        rays_per_sec: float,
        render_ms: float,
        status: str,
        append_loss: bool = True,
        colors: Optional[np.ndarray] = None,
    ) -> None:
        with self.lock:
            self.version += 1
            if append_loss and np.isfinite(loss_val):
                self.loss_history.append(float(loss_val))
                if len(self.loss_history) > 300:
                    self.loss_history = self.loss_history[-300:]

            meta = {
                "version": self.version,
                "scene_version": self.scene_version,
                "epoch_float": float(epoch_float),
                "total_epochs": int(total_epochs),
                "step": int(step),
                "loss": float(loss_val) if np.isfinite(loss_val) else None,
                "loss_history": list(self.loss_history),
                "rays_per_sec": float(rays_per_sec),
                "render_ms": float(render_ms),
                "status": status,
                "paused": self.pause_event.is_set(),
                "render_method": self.render_method,
                "num_points": int(len(pts)),
                "s_max": self.s_max,
                "has_color": bool(colors is not None),
            }
            self._last_pts = pts
            self._last_norms = norms
            self._last_rngs = rngs
            self._last_probs = probs
            self._last_local_probs = local_probs
            self._last_colors = colors
            self.latest_meta = meta
            self.latest_blob = self._pack_blob(meta, pts, norms, rngs, probs, local_probs, colors)

    def bump_meta_only(self) -> None:
        """Repacks latest cloud with updated pause/method flags so UI reflects clicks instantly."""
        with self.lock:
            if self.latest_blob is None:
                return
            self.version += 1
            meta = dict(self.latest_meta)
            meta["version"] = self.version
            meta["scene_version"] = self.scene_version
            meta["paused"] = self.pause_event.is_set()
            meta["render_method"] = self.render_method
            self.latest_meta = meta
            self.latest_blob = self._pack_blob(
                meta,
                self._last_pts,
                self._last_norms,
                self._last_rngs,
                self._last_probs,
                self._last_local_probs,
                self._last_colors,
            )

    def get_frame_if_newer(self, client_version: int) -> Optional[bytes]:
        with self.lock:
            if self.latest_blob is None or self.version == client_version:
                return None
            return self.latest_blob

    def publish_mesh(
        self,
        verts: np.ndarray,
        norms: np.ndarray,
        regions: np.ndarray,
        densities: np.ndarray,
        indices: np.ndarray,
        mesh_ms: float,
        iso_level: float,
        grid_res: int,
        epoch_float: float,
        colors: Optional[np.ndarray] = None,
    ) -> None:
        with self.lock:
            self.mesh_version += 1
            meta = {
                "version": self.mesh_version,
                "num_verts": int(len(verts)),
                "num_tris": int(len(indices) // 3),
                "mesh_ms": float(mesh_ms),
                "iso_level": float(iso_level),
                "grid_res": int(grid_res),
                "epoch_float": float(epoch_float),
                "has_color": bool(colors is not None),
            }
            meta_bytes = json.dumps(meta).encode("utf-8")
            pad = (-len(meta_bytes)) % 4
            header = struct.pack("<I", len(meta_bytes)) + meta_bytes + (b"\x00" * pad)
            blob = (
                header
                + verts.tobytes()
                + norms.tobytes()
                + regions.tobytes()
                + densities.tobytes()
                + indices.tobytes()
            )
            if colors is not None:
                blob += np.ascontiguousarray(colors, dtype=np.float32).tobytes()
            self.latest_mesh_blob = blob

    def get_mesh_if_newer(self, client_version: int) -> Optional[bytes]:
        with self.lock:
            if self.latest_mesh_blob is None or self.mesh_version == client_version:
                return None
            return self.latest_mesh_blob

    def publish_unobs(
        self,
        verts: np.ndarray,
        norms: np.ndarray,
        indices: np.ndarray,
        observed_pct: float,
        epoch_float: float,
    ) -> None:
        with self.lock:
            self.unobs_version += 1
            meta = {
                "version": self.unobs_version,
                "num_verts": int(len(verts)),
                "num_tris": int(len(indices) // 3),
                "observed_pct": float(observed_pct),
                "epoch_float": float(epoch_float),
            }
            meta_bytes = json.dumps(meta).encode("utf-8")
            pad = (-len(meta_bytes)) % 4
            header = struct.pack("<I", len(meta_bytes)) + meta_bytes + (b"\x00" * pad)
            self.latest_unobs_blob = header + verts.tobytes() + norms.tobytes() + indices.tobytes()

    def get_unobs_if_newer(self, client_version: int) -> Optional[bytes]:
        with self.lock:
            if self.latest_unobs_blob is None or self.unobs_version == client_version:
                return None
            return self.latest_unobs_blob


def start_http_server(state: LiveServerState, host: str, port: int) -> ThreadingHTTPServer:
    html_bytes = VIEWER_HTML.encode("utf-8")

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return  # Keep terminal clean for training logs

        def do_GET(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            if parsed.path in ("/", "/index.html"):
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(html_bytes)))
                self.end_headers()
                self.wfile.write(html_bytes)
            elif parsed.path == "/api/scene":
                with state.lock:
                    scene_bytes = state.scene_json
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(scene_bytes)))
                self.end_headers()
                self.wfile.write(scene_bytes)
            elif parsed.path == "/api/maps":
                resp_bytes = json.dumps({
                    "maps_dir": str(state.maps_dir),
                    "maps": list_saved_maps(state.maps_dir),
                }).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(resp_bytes)))
                self.end_headers()
                self.wfile.write(resp_bytes)
            elif parsed.path == "/api/frame":
                qs = urllib.parse.parse_qs(parsed.query)
                try:
                    client_v = int(qs.get("v", ["-1"])[0])
                except ValueError:
                    client_v = -1
                blob = state.get_frame_if_newer(client_v)
                if blob is None:
                    self.send_response(204)
                    self.end_headers()
                else:
                    self.send_response(200)
                    self.send_header("Content-Type", "application/octet-stream")
                    self.send_header("Cache-Control", "no-store")
                    self.send_header("Content-Length", str(len(blob)))
                    self.end_headers()
                    self.wfile.write(blob)
            elif parsed.path == "/api/mesh":
                qs = urllib.parse.parse_qs(parsed.query)
                try:
                    client_v = int(qs.get("v", ["-1"])[0])
                except ValueError:
                    client_v = -1
                blob = state.get_mesh_if_newer(client_v)
                if blob is None:
                    self.send_response(204)
                    self.end_headers()
                else:
                    self.send_response(200)
                    self.send_header("Content-Type", "application/octet-stream")
                    self.send_header("Cache-Control", "no-store")
                    self.send_header("Content-Length", str(len(blob)))
                    self.end_headers()
                    self.wfile.write(blob)
            elif parsed.path == "/api/unobs":
                qs = urllib.parse.parse_qs(parsed.query)
                try:
                    client_v = int(qs.get("v", ["-1"])[0])
                except ValueError:
                    client_v = -1
                blob = state.get_unobs_if_newer(client_v)
                if blob is None:
                    self.send_response(204)
                    self.end_headers()
                else:
                    self.send_response(200)
                    self.send_header("Content-Type", "application/octet-stream")
                    self.send_header("Cache-Control", "no-store")
                    self.send_header("Content-Length", str(len(blob)))
                    self.end_headers()
                    self.wfile.write(blob)
            elif parsed.path == "/api/train_scans":
                with state.lock:
                    blob = state.raw_scans_blob
                if blob is None:
                    self.send_response(204)
                    self.end_headers()
                else:
                    self.send_response(200)
                    self.send_header("Content-Type", "application/octet-stream")
                    self.send_header("Cache-Control", "no-store")
                    self.send_header("Content-Length", str(len(blob)))
                    self.end_headers()
                    self.wfile.write(blob)
            else:
                self.send_response(404)
                self.end_headers()

        def do_POST(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            length = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(length) if length > 0 else b"{}"
            try:
                payload = json.loads(body.decode("utf-8"))
            except Exception:
                payload = {}

            if parsed.path == "/api/save_map":
                name = str(payload.get("name", "")).strip()
                result = state.request_map_io({"op": "save", "name": name})
                resp = json.dumps(result).encode("utf-8")
                self.send_response(200 if result.get("ok") else 400)
                self.send_header("Content-Type", "application/json")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(resp)))
                self.end_headers()
                self.wfile.write(resp)
                return

            if parsed.path == "/api/load_map":
                req_path = str(payload.get("path", "")).strip()
                result = state.request_map_io({"op": "load", "path": req_path})
                resp = json.dumps(result).encode("utf-8")
                self.send_response(200 if result.get("ok") else 400)
                self.send_header("Content-Type", "application/json")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(resp)))
                self.end_headers()
                self.wfile.write(resp)
                return

            if parsed.path != "/api/control":
                self.send_response(404)
                self.end_headers()
                return
            cmd = payload.get("action", "")

            if cmd == "toggle_pause":
                if state.pause_event.is_set():
                    state.pause_event.clear()
                else:
                    state.pause_event.set()
                state.bump_meta_only()
            elif cmd == "toggle_method":
                with state.lock:
                    state.render_method = "threshold" if state.render_method == "sample" else "sample"
                state.rerender_event.set()
                state.bump_meta_only()
            elif cmd == "reset":
                state.reset_event.set()
            elif cmd == "set_sensor":
                with state.lock:
                    emin = float(payload.get("elev_min", state.render_elev_min))
                    emax = float(payload.get("elev_max", state.render_elev_max))
                    ch = int(payload.get("num_detectors", state.render_channels))
                    emin = max(-80.0, min(79.0, emin))
                    emax = max(emin + 0.5, min(80.0, emax))
                    ch = max(2, min(256, ch))
                    state.render_elev_min = emin
                    state.render_elev_max = emax
                    state.render_channels = ch
                state.sensor_dirty_event.set()
                state.rerender_event.set()
            elif cmd == "set_mesh":
                with state.lock:
                    if "enabled" in payload:
                        state.mesh_enabled = bool(payload["enabled"])
                    if "iso_level" in payload:
                        state.mesh_iso = max(0.01, min(0.99, float(payload["iso_level"])))
                    if "clump_isolate" in payload:
                        state.clump_isolate = max(0.0, min(1.0, float(payload["clump_isolate"])))
                    if "mask_unobserved" in payload:
                        state.mask_unobserved = bool(payload["mask_unobserved"])
                    if "grid_res" in payload:
                        state.mesh_res = max(32, min(1024, int(payload["grid_res"])))
                state.mesh_dirty_event.set()
                state.rerender_event.set()
            elif cmd == "set_sensor_pos":
                pos = payload.get("pos", None)
                if isinstance(pos, (list, tuple)) and len(pos) >= 2:
                    with state.lock:
                        if payload.get("use_z") and len(pos) >= 3:
                            state.render_z_const = float(pos[2])
                        state.render_pos = [float(pos[0]), float(pos[1]), state.render_z_const]
                    state.sensor_dirty_event.set()
                    state.rerender_event.set()
            elif cmd == "set_unobs":
                with state.lock:
                    state.unobs_enabled = bool(payload.get("enabled", False))
                state.unobs_dirty_event.set()
                state.rerender_event.set()

            resp = b'{"ok":true}'
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(resp)))
            self.end_headers()
            self.wfile.write(resp)

    server = None
    last_err: Optional[OSError] = None
    for candidate_port in range(port, port + 20):
        try:
            server = ThreadingHTTPServer((host, candidate_port), Handler)
            break
        except OSError as exc:
            last_err = exc
    if server is None:
        assert last_err is not None
        raise last_err
    if server.server_port != port:
        print(f"Port {port} already in use; bound Live 3D Viewer to port {server.server_port} instead.", flush=True)
    server.daemon_threads = True
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    return server


# ==============================================================================
# 4. Main Training Loop (100% Native Speed on Main Thread)
# ==============================================================================

def make_optimizer_and_scheduler(
    model: torch.nn.Module,
    args: argparse.Namespace,
    device: torch.device,
    total_steps: Optional[int] = None,
) -> Tuple[torch.optim.Optimizer, Optional[torch.optim.lr_scheduler.LRScheduler], List[torch.nn.Parameter]]:
    fused_ok = device.type == "cuda"
    if args.model == "hash":
        orig = getattr(model, "_orig_mod", model)
        param_groups = orig.parameter_groups(
            lr_mlp=args.lr_mlp,
            lr_hash=args.lr_hash,
            lr_shift_hash=args.lr_shift_hash,
        )
        mlp_params = orig.trainable_mlp_parameters()
        optimizer = torch.optim.Adam(
            param_groups,
            betas=(0.9, 0.99),
            eps=1e-15,
            fused=fused_ok,
        )
        t_steps = max(1, int(total_steps) if total_steps is not None else int(args.epochs))
        warm = min(100, max(0, t_steps // 10)) if total_steps is not None else 0

        def _lr_fn(st: int) -> float:
            if warm > 0 and st < warm:
                return float(st + 1) / float(warm)
            prog = min(1.0, max(0.0, float(st - warm) / max(1.0, float(t_steps - warm))))
            return 0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * prog))

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_fn)
    else:
        mlp_params = list(model.parameters())
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr_fourier, fused=fused_ok)
        scheduler = None
    return optimizer, scheduler, mlp_params


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train LiZARD SCK models with a real-time Three.js 3D browser viewer."
    )
    parser.add_argument("--data-dir", type=str, default="data", help="Directory containing training_scans.npz / scans/ (default: data)")
    parser.add_argument("--model", type=str, choices=["hash", "fourier"], default="hash", help="Model architecture (default: hash)")
    parser.add_argument("--epochs", type=int, default=16, help="Number of training epochs (default: 16)")
    parser.add_argument(
        "--vis-every",
        type=float,
        default=0.25,
        help="Epochs between visual updates; supports floats < 1.0 for sub-epoch updates (default: 0.25)",
    )
    parser.add_argument("--batch-size", type=int, default=None, help="Batch size (default: auto 4096 on <=8GB GPUs, 16384 on >=12GB GPUs; 1024 for fourier)")
    parser.add_argument("--s-max", type=float, default=None, help="Max ray range in meters (default: auto from dataset max hit range)")
    parser.add_argument("--num-knots", type=int, default=None, help="Number of spline knots K per ray during training (default: from model)")
    parser.add_argument("--hit-refine-knots", type=int, default=8, help="(UDF mode) Extra unbiased training-only local quadrature knots around hit_range (default: 8; 0 disables)")
    parser.add_argument("--render-knots", type=int, default=128, help="(UDF mode) Test-time / live-viewer knot count K_eval for crisp rendering (default: 128)")
    parser.add_argument("--num-rounds", type=int, default=None, help="Self-conditioning rounds R (default: from model)")
    parser.add_argument("--hidden-dim", type=int, default=None, help="MLP hidden dim (default: from model)")
    parser.add_argument("--cdf-mlp-layers", type=int, default=None, help="(Hash model) Hidden layers in cdf_mlp (default: 1)")
    parser.add_argument("--cdf-mode", type=str, choices=["softmax", "hazard"], default=None, help="CDF parameterization (default: from model)")
    parser.add_argument("--density-act", type=str, choices=["exp", "softplus"], default=None, help="(Hash hazard mode) Extinction activation: 'exp' (trunc_exp) or 'softplus'")
    parser.add_argument("--n-levels", type=int, default=None, help="(Hash model) Number of HashGrid3D levels (default: 12)")
    parser.add_argument("--log2-hashmap-size", type=int, default=None, help="(Hash model) Log2 hash table entries per level (default: 18)")
    parser.add_argument("--max-resolution", type=int, default=None, help="(Hash model) Finest HashGrid3D resolution (default: 4096)")
    parser.add_argument("--knot-mode", type=str, choices=["shift", "udf"], default=None, help="(Hash model) Knot placement: 'udf' or 'shift' (default: from HashSCKNetwork)")
    parser.add_argument("--udf-res", type=int, default=None, help="(UDF mode) Coarse 3D UDF grid resolution along longest axis (default: auto 512 on >50m scenes, 128 otherwise)")
    parser.add_argument("--udf-active-frac", type=float, default=None, help="(UDF mode) Fraction of interior knots placed in active bands (default: from HashSCKNetwork)")
    parser.add_argument("--udf-band-radius", type=float, default=None, help="(UDF mode) Active band half-width in meters (default: auto)")
    parser.add_argument("--udf-online", action="store_true", help="(UDF mode) Build coarse UDF incrementally online during Epoch 0 instead of upfront")
    parser.add_argument("--joint-cdf", action="store_true", help="(Hash model) Condition CDF head on ray_feat instead of pure 3D local readout")
    parser.add_argument("--shared-shift-grid", action="store_true", help="(Hash model) Share the fine scene hash grid with the knot-shift MLP instead of using a separate coarse shift hash grid")
    parser.add_argument("--lr-mlp", type=float, default=5e-3, help="(Hash model) MLP learning rate (default: 5e-3)")
    parser.add_argument("--lr-hash", type=float, default=3e-2, help="(Hash model) Scene hash table learning rate (default: 3e-2)")
    parser.add_argument("--lr-shift-hash", type=float, default=2e-3, help="(Hash model) Shift hash table learning rate (default: 2e-3)")
    parser.add_argument("--lr-fourier", type=float, default=5e-4, help="(Fourier model) Learning rate (default: 5e-4)")
    parser.add_argument("--lambda-raydrop", type=float, default=0.1, help="Ray-drop BCE loss weight (default: 0.1)")
    parser.add_argument("--lambda-sky-cdf", type=float, default=0.1, help="(Hash model, legacy non-unified CRPS) Sky empty-space carving weight (default: 0.1)")
    parser.add_argument("--no-unified-crps", action="store_true", help="(Hash model) Use legacy separate hit/sky CRPS instead of exact unified Bayes-proper CRPS")
    parser.add_argument("--lambda-curv", type=float, default=None, help="(Hash model) 3D curvature (2nd-order Laplacian) smoothness weight (default: from HashSCKNetwork)")
    parser.add_argument("--curv-samples", type=int, default=None, help="(Hash model) 3D points per batch for curvature loss (default: from HashSCKNetwork)")
    parser.add_argument("--no-coarse-to-fine", action="store_true", help="(Hash model) Disable progressive coarse-to-fine hash level masking")
    parser.add_argument("--ctf-start-levels", type=int, default=None, help="(Hash model) Initial active coarse hash levels at Epoch 0 (default: from HashSCKNetwork)")
    parser.add_argument("--ctf-end-frac", type=float, default=None, help="(Hash model) Training fraction at which all hash levels unlock (default: from HashSCKNetwork)")
    parser.add_argument("--lambda-hash-l2", type=float, default=None, help="(Hash model) Fine-level-only L2 decay on hash tables (default: from HashSCKNetwork; 0 to disable)")
    parser.add_argument("--reg-every", type=int, default=None, help="(Hash model) Regularization cadence for curvature + fine hash L2 (default: from HashSCKNetwork)")
    parser.add_argument("--origin-slide", action="store_true", help="Enable vectorized GPU origin-sliding augmentation")
    parser.add_argument("--compile", action="store_true", help="Enable torch.compile (adds one-time JIT compile at Epoch 1, ~28%% faster after)")
    parser.add_argument("--amp", action="store_true", default=True, help="Enable BF16 mixed precision for MLP forward/backward on Ampere+ GPUs (cc >= 8; pure FP32 on Turing/older)")
    parser.add_argument("--no-amp", action="store_true", help="Disable BF16 mixed precision")

    # Viewer & server options
    parser.add_argument("--host", type=str, default="127.0.0.1", help="HTTP server bind address (default: 127.0.0.1; use 0.0.0.0 for LAN)")
    parser.add_argument("--port", type=int, default=8765, help="HTTP server port (default: 8765)")
    parser.add_argument("--no-browser", action="store_true", help="Do not automatically open the browser tab")
    parser.add_argument("--exit-on-finish", action="store_true", help="Exit immediately when training finishes instead of keeping viewer alive")
    parser.add_argument("--render-pos", type=float, nargs=3, default=[0.0, 0.0, 1.5], metavar=("X", "Y", "Z"), help="Novel viewpoint position (default: 0.0 0.0 1.5)")
    parser.add_argument("--render-azimuth", type=int, default=360, help="Azimuthal rays for live novel-view render (default: 360)")
    parser.add_argument("--render-channels", type=int, default=None, help="Initial vertical channels for live render (default: match training sensor)")
    parser.add_argument("--render-elev-min", type=float, default=None, help="Initial min elevation angle in degrees for live render (default: match training sensor)")
    parser.add_argument("--render-elev-max", type=float, default=None, help="Initial max elevation angle in degrees for live render (default: match training sensor)")
    parser.add_argument("--render-method", type=str, choices=["sample", "threshold"], default="sample", help="CDF point extraction mode (default: sample)")
    parser.add_argument("--threshold", type=float, default=0.5, help="CDF threshold when --render-method=threshold (default: 0.5)")
    parser.add_argument("--non-return-threshold", type=float, default=0.5, help="Prune ray if P(non-return) > threshold (default: 0.5)")
    parser.add_argument("--color-by", type=str, choices=["range", "rgb", "z", "probability", "local_prob", "density", "normal", "clump"], default="range", help="Initial point/mesh color scalar (default: range; 'rgb' for learned color head)")
    parser.add_argument("--use-color", action="store_true", help="(Hash model) Enable 3-channel RGB color head (auto-enabled when dataset contains hit_colors/hit_intensities)")
    parser.add_argument("--no-color", action="store_true", help="(Hash model) Disable color head even if dataset provides hit_colors/hit_intensities")
    parser.add_argument("--lambda-color", type=float, default=0.05, help="(Hash model) Slight Smooth-L1 RGB color loss weight for visualization (default: 0.05)")
    parser.add_argument("--color-detach-hash", action="store_true", help="(Hash model) Detach hash features before color_mlp so color loss never modifies geometry hash tables")
    parser.add_argument("--point-style", type=str, choices=["points", "spheres", "patches", "mesh", "mesh+patches"], default="patches", help="Initial visual style (default: patches)")
    parser.add_argument("--mesh-iso", type=float, default=0.45, help="Initial Marching Cubes iso-level in (0, 1) (default: 0.45)")
    parser.add_argument("--clump-isolate", type=float, default=0.45, help="Difference-of-Gaussians clump isolation strength in [0, 1] (default: 0.45)")
    parser.add_argument("--mesh-res", type=int, default=96, help="Initial Marching Cubes grid resolution (default: 96)")
    parser.add_argument("--mesh-chunk-size", type=float, default=16.0, help="XY chunk size in meters for spiral Marching Cubes (0 = single global chunk, default: 16.0)")
    parser.add_argument("--submap", action="store_true", help="Train loop-closure-ready keyframe-anchored local HashGrid3Ds simultaneously by ray (shared SE(3)-invariant MLP)")
    parser.add_argument("--submap-legacy", action="store_true", help="Use legacy chunk-by-chunk Beer-Lambert chained --submap mode instead of simultaneous ray-routed submaps")
    parser.add_argument("--submap-low-vram", action="store_true", help="(--submap-legacy) Stream chunk rays & train sequentially to keep VRAM < 1 GiB")
    parser.add_argument("--submap-bound", type=float, default=22.0, help="(--submap) Half-extent in meters of each keyframe's local hash cube [-bound, +bound]^3 (default: 22.0)")
    parser.add_argument("--submap-core", type=float, default=None, help="(--submap-legacy) Inner core half-extent for Marching Cubes (default: 0.75 * submap-bound)")
    parser.add_argument("--submap-spawn-dist", type=float, default=18.0, help="(--submap) Min translation (m) between spawned keyframe anchors (default: 18.0)")
    parser.add_argument("--submap-spawn-angle", type=float, default=90.0, help="(--submap-legacy) Min rotation (deg) between spawned keyframe chunks (default: 90.0)")
    parser.add_argument("--submap-hashmap-log2", type=int, default=15, help="(--submap) log2_hashmap_size per keyframe chunk (default: 15)")
    parser.add_argument("--submap-blend", type=float, default=0.0, help="(--submap) Smooth Top-2 seam blend width in meters around Voronoi boundary (default: 0.0 = fast hard Voronoi)")
    parser.add_argument("--submap-ring", type=int, default=0, help="(--submap-legacy) Extra circumscribing perimeter chunk rings (default: 0)")
    parser.add_argument("--show-unobserved", action="store_true", help="Show translucent 3D overlay of unobserved/blind-zone regions on startup")
    parser.add_argument("--show-train-scans", action="store_true", help="Show raw training LiDAR scans and keyframe/sensor poses overlay on startup")
    parser.add_argument("--no-mask-unobserved", action="store_true", help="Do not mask Marching Cubes mesh to online-observed voxels")
    parser.add_argument("--gt-style", type=str, choices=["transparent", "both", "wireframe", "off"], default="transparent", help="Initial ground-truth scene overlay style (default: transparent)")
    parser.add_argument("--no-gt-scene", action="store_true", help="Hide ground-truth room overlay on startup (alias for --gt-style off)")
    parser.add_argument("--save-checkpoint", type=str, default=None, help="Optional path to save trained model weights (.pt)")
    parser.add_argument("--load-map", type=str, default=None, help="Load a saved learned map (.pt) directly into the viewer without retraining")
    parser.add_argument("--maps-dir", type=str, default="saved_maps", help="Directory for saving/loading learned maps from the UI (default: saved_maps)")
    parser.add_argument("--coord-free", action="store_true", help="(Hash model) Drop world x_mid from cdf_mlp for a strictly SE(3)/loop-closure-invariant decoder")
    parser.add_argument("--save-decoder", type=str, default=None, help="(Hash model) Save compact pretrained MLP decoder (cdf_mlp + cdf_out + ray_drop_head, ~24 KB) to .pt")
    parser.add_argument("--load-decoder", type=str, default=None, help="(Hash model) Load pretrained MLP decoder (.pt) and share it across all chunks in --submap mode")
    parser.add_argument("--freeze-decoder", action="store_true", help="(Hash model) Freeze the MLP decoder (SHINE-style) so only hash grid(s) train")
    return parser.parse_args()


def run_submap_live(
    args: argparse.Namespace,
    device: torch.device,
    amp_enabled: bool,
    data_dir: Path,
    rays_o: np.ndarray,
    rays_d: np.ndarray,
    hit_ranges: np.ndarray,
    hit_masks: np.ndarray,
    scene_cfg: Dict[str, Any],
    train_sensor: LidarProjectionModel,
    loaded_bundle: Optional[Dict[str, Any]] = None,
) -> None:
    """Runs live training + spiral Marching Cubes with a unique HashSCKNetwork (UDF+HashGrid+MLP) per keyframe chunk."""
    if loaded_bundle is not None and isinstance(loaded_bundle.get("submap_cfg"), dict):
        saved_scfg = dict(loaded_bundle["submap_cfg"])
        saved_scfg["device"] = str(device)
        sig_scfg = set(inspect.signature(SubmapConfig.__init__).parameters.keys()) - {"self"}
        submap_cfg = SubmapConfig(**{k: v for k, v in saved_scfg.items() if k in sig_scfg})
        bound = float(submap_cfg.bound)
        core_bound = float(submap_cfg.core_bound)
        eff_s_max = float(submap_cfg.s_max)
        args.s_max = eff_s_max
        decoder_state: Optional[Dict[str, Any]] = None
    else:
        bound = float(args.submap_bound)
        core_bound = float(args.submap_core) if args.submap_core is not None else float(0.75 * bound)
        eff_s_max = float(args.s_max) if args.s_max is not None else min(2.0 * bound, float(train_sensor.max_range))
        args.s_max = eff_s_max

        decoder_state = None
        if args.load_decoder:
            decoder_state = torch.load(args.load_decoder, map_location="cpu", weights_only=True)
            print(f"[Submap] Loaded pretrained decoder from {args.load_decoder}", flush=True)

        use_coords_in_cdf = not bool(args.coord_free)
        if decoder_state is not None and "use_coords_in_cdf" in decoder_state:
            use_coords_in_cdf = bool(decoder_state["use_coords_in_cdf"])

        cfg_kwargs: Dict[str, Any] = {
            "bound": bound,
            "core_bound": core_bound,
            "s_max": eff_s_max,
            "spawn_dist": float(args.submap_spawn_dist),
            "spawn_angle_deg": float(args.submap_spawn_angle),
            "log2_hashmap_size": int(args.submap_hashmap_log2),
            "lr_mlp": float(args.lr_mlp),
            "lr_hash": float(args.lr_hash),
            "coarse_to_fine": not args.no_coarse_to_fine,
            "use_coords_in_cdf": use_coords_in_cdf,
            "device": str(device),
        }
        if decoder_state is not None:
            for dk in ("hidden_dim", "cdf_mlp_layers", "n_levels", "n_features", "cdf_mode", "density_act"):
                if dk in decoder_state:
                    cfg_kwargs[dk] = decoder_state[dk]
        for key, val in {
            "num_knots": args.num_knots,
            "hidden_dim": args.hidden_dim,
            "cdf_mlp_layers": args.cdf_mlp_layers,
            "n_levels": args.n_levels,
            "max_resolution": args.max_resolution,
            "num_rounds": args.num_rounds,
            "cdf_mode": args.cdf_mode,
            "density_act": args.density_act,
            "knot_mode": args.knot_mode,
            "udf_grid_res": args.udf_res,
            "udf_active_frac": args.udf_active_frac,
            "udf_band_radius": args.udf_band_radius,
            "ctf_start_levels": args.ctf_start_levels,
            "ctf_end_frac": args.ctf_end_frac,
            "lambda_curv": args.lambda_curv,
            "curv_samples": args.curv_samples,
            "lambda_hash_l2": args.lambda_hash_l2,
            "reg_every": args.reg_every,
        }.items():
            if val is not None:
                cfg_kwargs[key] = val

        submap_cfg = SubmapConfig(**cfg_kwargs)
    mgr = SubmapManager(submap_cfg)

    if loaded_bundle is not None and isinstance(loaded_bundle.get("chunks"), list):
        for ch_d in loaded_bundle["chunks"]:
            T_kf = ch_d["T_world_from_kf"].to(device=device, dtype=torch.float32)
            c = mgr.maybe_spawn_keyframe(T_kf, force=True)
            assert c is not None
            c.optimizer = None
            c.model.load_state_dict(ch_d["state_dict"])
            c.model.eval()
        n_traj_chunks = int(loaded_bundle.get("n_traj_chunks", len(mgr.chunks)))
        print(f"[Load Map] Restored {len(mgr.chunks)} legacy submap chunk(s).", flush=True)
    else:
        # 1. Spawn overlapping keyframe chunks along the sensor trajectory
        poses = load_trajectory_poses(data_dir, rays_o)
        for T_pose in poses:
            mgr.maybe_spawn_keyframe(T_pose)
        n_traj_chunks = len(mgr.chunks)

        # 1b. Optionally spawn circumscribing perimeter ring(s) around trajectory keyframes
        #     so off-trail structures observed from outside get their own chunks.
        ring_count = max(0, int(args.submap_ring))
        if ring_count > 0 and mgr.chunks:
            # Subsample hit points on GPU to pre-filter empty perimeter candidates before allocating models
            hit_idx = np.nonzero(hit_masks > 0.5)[0]
            if len(hit_idx) > 65536:
                hit_idx = hit_idx[np.linspace(0, len(hit_idx) - 1, 65536, dtype=np.int64)]
            probe_o = torch.from_numpy(rays_o[hit_idx]).to(device)
            probe_d = torch.from_numpy(rays_d[hit_idx]).to(device)
            probe_r = torch.from_numpy(hit_ranges[hit_idx]).to(device)
            probe_hits_w = probe_o + probe_r.unsqueeze(-1) * probe_d  # (P, 3)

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
                        local_off = torch.tensor(
                            [dx * ring_step, dy * ring_step, 0.0], device=device, dtype=torch.float32
                        )
                        cand_pos = t_p + R_p @ local_off
                        # Skip if too close to any existing chunk center
                        if any(
                            float(torch.linalg.norm(cand_pos - ec.center_world).item()) < min_sep
                            for ec in mgr.chunks
                        ):
                            continue
                        T_cand = make_se3(R=R_p, t=cand_pos, device=device)
                        # Only allocate chunk if off-trail LiDAR hits actually fall inside its [-bound, +bound]^3 box
                        pts_loc = transform_points(probe_hits_w, invert_se3(T_cand))
                        n_in = int((pts_loc.abs() <= bound).all(dim=-1).sum().item())
                        if n_in >= 16:
                            mgr.maybe_spawn_keyframe(T_cand, force=True)

        n_ring_chunks = len(mgr.chunks) - n_traj_chunks
        print(
            f"[Submap] Spawned {len(mgr.chunks)} chunk(s) "
            f"({n_traj_chunks} trajectory + {n_ring_chunks} perimeter ring={ring_count}) | "
            f"bound=±{bound:g}m, core=±{core_bound:g}m, spawn_dist={submap_cfg.spawn_dist:g}m, "
            f"hashmap=2^{submap_cfg.log2_hashmap_size}",
            flush=True,
        )

    # 2. Pre-assign & transform training rays into each chunk's local frame + build local UDFs
    low_vram_submap = bool(args.submap_low_vram) or (
        device.type == "cuda" and (torch.cuda.get_device_properties(device).total_memory / (1024 ** 3)) <= 8.5
    )
    t_assign0 = time.perf_counter()
    chunk_batchers: Dict[int, GPURayBatcher] = {}
    chunk_cpu_rays: Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]] = {}
    valid_chunks: List[KeyframeChunk] = []
    slice_sz = 200_000 if low_vram_submap else 500_000
    n_total_rays = len(rays_o)
    for c in mgr.chunks:
        c.optimizer = None  # Free pre-created optimizer until needed
        if loaded_bundle is not None:
            valid_chunks.append(c)
            continue
        lo_parts, ld_parts, lr_parts, lm_parts = [], [], [], []
        for s0 in range(0, n_total_rays, slice_sz):
            s1 = min(s0 + slice_sz, n_total_rays)
            bo = torch.from_numpy(rays_o[s0:s1]).to(device)
            bd = torch.from_numpy(rays_d[s0:s1]).to(device)
            br = torch.from_numpy(hit_ranges[s0:s1]).to(device)
            bm = torch.from_numpy(hit_masks[s0:s1]).to(device)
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
        # Ensure sparser/perimeter chunks (like the cabin chunk) still get >= 16 gradient steps/epoch
        min_batches_per_chunk = 16
        b_sz = min(args.batch_size, max(1024, len(co) // min_batches_per_chunk))
        b_sz = min(b_sz, len(co))
        if low_vram_submap:
            if c.model.knot_mode == "udf" and c.model.udf_grid is not None:
                c.model.udf_grid.build_from_rays(
                    torch.from_numpy(co).to(device),
                    torch.from_numpy(cd).to(device),
                    torch.from_numpy(cr).to(device),
                    torch.from_numpy(cm).to(device),
                )
            chunk_cpu_rays[c.chunk_id] = (co, cd, cr, cm, b_sz)
        else:
            batcher = GPURayBatcher(
                rays_o=co,
                rays_d=cd,
                hit_ranges=cr,
                hit_masks=cm,
                batch_size=b_sz,
                shuffle=True,
                drop_last=len(co) >= b_sz,
                device=device,
            )
            if c.model.knot_mode == "udf" and c.model.udf_grid is not None:
                c.model.udf_grid.build_from_rays(
                    batcher.rays_o, batcher.rays_d, batcher.hit_ranges, batcher.hit_masks
                )
            chunk_batchers[c.chunk_id] = batcher
        valid_chunks.append(c)

    mgr.chunks = valid_chunks
    if not mgr.chunks:
        raise RuntimeError("No submap chunks received overlapping training rays.")

    # Optional SHINE-style shared (and/or frozen) pretrained decoder across all keyframe chunks
    if decoder_state is not None or args.freeze_decoder:
        anchor_model = mgr.chunks[0].model
        if decoder_state is not None:
            anchor_model.load_decoder_state(decoder_state, freeze=bool(args.freeze_decoder))
        elif args.freeze_decoder:
            anchor_model.freeze_decoder(True)
        for c in mgr.chunks[1:]:
            c.model.share_decoder_from(anchor_model, freeze=bool(args.freeze_decoder))
        tag = "FROZEN " if args.freeze_decoder else ""
        src_tag = f" (from {args.load_decoder})" if decoder_state is not None else ""
        print(
            f"[Submap] Sharing ONE {tag}SE(3)-invariant decoder across all {len(mgr.chunks)} chunks{src_tag}",
            flush=True,
        )
    if loaded_bundle is not None:
        steps_per_epoch = max(1, int(loaded_bundle.get("global_step", 1)))
        vis_every_steps = max(1, int(round(args.vis_every * steps_per_epoch)))
    elif low_vram_submap:
        steps_per_epoch = sum(max(1, len(chunk_cpu_rays[c.chunk_id][0]) // max(1, chunk_cpu_rays[c.chunk_id][4])) for c in mgr.chunks)
        vis_every_steps = max(1, int(round(args.vis_every * steps_per_epoch)))
    else:
        steps_per_epoch = sum(max(1, len(chunk_batchers[c.chunk_id])) for c in mgr.chunks)
        vis_every_steps = max(1, int(round(args.vis_every * steps_per_epoch)))
    if loaded_bundle is None:
        print(
            f"[Submap] Assigned rays & built {len(mgr.chunks)} local CoarseUDFGrids in "
            f"{time.perf_counter() - t_assign0:.2f}s | {steps_per_epoch} batches/epoch"
            + (" [Low-VRAM Sequential Mode]" if low_vram_submap else ""),
            flush=True,
        )

    # 3. Global scene bbox, visibility grid, and viewer chunk boxes
    mesh_bbox_min, mesh_bbox_max = compute_scene_bbox(scene_cfg, eff_s_max)
    if loaded_bundle is not None and loaded_bundle.get("vis_grid") is not None:
        vis_grid = restore_vis_grid(
            vis_data=loaded_bundle.get("vis_grid"),
            fallback_bbox_min=mesh_bbox_min,
            fallback_bbox_max=mesh_bbox_max,
            fallback_s_max=eff_s_max,
            device=device,
        )
    else:
        vis_grid = OnlineVisibilityGrid(
            bbox_min=mesh_bbox_min,
            bbox_max=mesh_bbox_max,
            grid_res=96,
            s_min=0.1,
            s_max=eff_s_max,
            samples_per_ray=48,
            device=device,
        )
        # Populate visibility grid upfront in VRAM-safe 50k-ray slices
        vis_slice_sz = 50_000
        for s0 in range(0, n_total_rays, vis_slice_sz):
            s1 = min(s0 + vis_slice_sz, n_total_rays)
            vis_grid.update_batch(
                torch.from_numpy(rays_o[s0:s1]).to(device),
                torch.from_numpy(rays_d[s0:s1]).to(device),
                torch.from_numpy(hit_ranges[s0:s1]).to(device),
                torch.from_numpy(hit_masks[s0:s1]).to(device),
            )

    mesh_chunks_payload = []
    for c in mgr.chunks:
        lo, hi = chunk_world_aabb(c, use_core=False)
        mesh_chunks_payload.append(
            {"id": c.chunk_id, "cx": c.chunk_id, "cy": 0, "bbox_min": lo, "bbox_max": hi}
        )

    # 4. Pre-cache novel-view rays on GPU
    init_elev_min = float(args.render_elev_min) if args.render_elev_min is not None else float(train_sensor.elevation_min_deg)
    init_elev_max = float(args.render_elev_max) if args.render_elev_max is not None else float(train_sensor.elevation_max_deg)
    init_channels = int(args.render_channels) if args.render_channels is not None else int(train_sensor.num_detectors)

    def build_render_rays(
        elev_min: float,
        elev_max: float,
        num_channels: int,
        sensor_pos: Optional[List[float]] = None,
    ):
        rs = LidarProjectionModel(
            elevation_min=elev_min,
            elevation_max=elev_max,
            num_detectors=num_channels,
            num_azimuth=args.render_azimuth,
            max_range=train_sensor.max_range,
        )
        pos = sensor_pos if sensor_pos is not None else args.render_pos
        ro_np, rd_np = rs.get_rays(sensor_position=pos, flatten=True)
        return (
            torch.from_numpy(ro_np).float().to(device),
            torch.from_numpy(rd_np).float().to(device),
            (rs.num_detectors, rs.num_azimuth),
        )

    render_rays_o, render_rays_d, render_grid_shape = build_render_rays(
        init_elev_min, init_elev_max, init_channels, args.render_pos
    )

    seen_p = set()
    param_bytes = 0
    total_params = 0
    for c in mgr.chunks:
        for p in c.model.parameters():
            if id(p) not in seen_p:
                seen_p.add(id(p))
                param_bytes += p.numel() * p.element_size()
                total_params += p.numel()
    buf_bytes = sum(
        sum(b.numel() * b.element_size() for b in c.model.buffers()) for c in mgr.chunks
    )
    model_mem_mb = (param_bytes + buf_bytes) / 1e6
    shared_tag = " • 1 frozen MLP" if args.freeze_decoder else (" • 1 shared MLP" if decoder_state is not None else "")
    model_mem_str = f"{len(mgr.chunks)} chunks{shared_tag} • {model_mem_mb:.1f} MB ({total_params / 1e6:.2f}M params)"

    mesh_library: Dict[str, Any] = {}
    mesh_paths = sorted({
        o["mesh_path"] for o in scene_cfg.get("scene_objects", [])
        if o.get("type") == "mesh" and o.get("mesh_path")
    })
    if mesh_paths:
        from assets.primitives import load_obj_mesh
        for mp in mesh_paths:
            p = Path(mp)
            if not p.is_file():
                p = Path(__file__).resolve().parent / mp
            if p.is_file():
                v_m, f_m = load_obj_mesh(p)
                mesh_library[mp] = {
                    "verts": np.round(v_m.reshape(-1), 4).tolist(),
                    "faces": f_m.reshape(-1).tolist(),
                }

    scene_payload = {
        "model": "submap-hash",
        "data_dir": str(data_dir),
        "model_mem_mb": model_mem_mb,
        "model_mem_str": model_mem_str,
        "raw_train_mem_str": compute_raw_training_storage_str(data_dir, hit_masks),
        "s_max": eff_s_max,
        "render_pos": args.render_pos,
        "no_gt_scene": args.no_gt_scene,
        "gt_style": args.gt_style,
        "point_style": args.point_style,
        "color_by": args.color_by,
        "render_elev_min": init_elev_min,
        "render_elev_max": init_elev_max,
        "render_channels": init_channels,
        "mesh_iso": args.mesh_iso,
        "clump_isolate": args.clump_isolate,
        "mask_unobserved": not args.no_mask_unobserved,
        "show_unobserved": args.show_unobserved,
        "show_train_scans": args.show_train_scans,
        "mesh_res": args.mesh_res,
        "mesh_chunk_size": 2.0 * bound,
        "mesh_ncx": len(mgr.chunks),
        "mesh_ncy": 1,
        "mesh_chunks": mesh_chunks_payload,
        "scene_objects": scene_cfg.get("scene_objects", []),
        "mesh_library": mesh_library,
    }
    raw_scans_blob = build_raw_train_scans_blob(
        data_dir=data_dir,
        rays_o=rays_o,
        rays_d=rays_d,
        hit_ranges=hit_ranges,
        hit_masks=hit_masks,
        scene_cfg=scene_cfg,
        keyframe_chunks=mgr.chunks,
        traj_kf_count=n_traj_chunks,
    )
    state = LiveServerState(scene_payload=scene_payload, args=args, raw_scans_blob=raw_scans_blob)
    server = start_http_server(state, args.host, args.port)
    url = f"http://{args.host}:{server.server_port}"
    print(f"\n>>> Live 3D Submap Viewer running at: {url}  (Ctrl+C to stop) <<<\n", flush=True)
    if not args.no_browser:
        webbrowser.open(url)

    chunk_vol_cache: Dict[int, Dict[str, Any]] = {}
    chunk_mesh_cache: Dict[int, Dict[str, Any]] = {}
    dummy_probe_o = torch.zeros((1, 3), device=device, dtype=torch.float32)
    dummy_probe_d = torch.tensor([[1.0, 0.0, 0.0]], device=device, dtype=torch.float32)

    def _publish_combined_submaps(iso: float, res: int, epoch_float: float, mesh_ms: float) -> None:
        v_list, n_list, r_list, d_list, i_list = [], [], [], [], []
        v_off = 0
        r_off = 0
        for cid, entry in chunk_mesh_cache.items():
            cv_loc = entry["verts_local"]
            ci = entry["indices"]
            if len(cv_loc) == 0 or len(ci) == 0:
                continue
            c = mgr.get_chunk(cid)
            T_np = c.T_world_from_kf.detach().cpu().numpy()
            R_np, t_np = T_np[:3, :3], T_np[:3, 3]
            cv_w = (cv_loc @ R_np.T + t_np).astype(np.float32, copy=False)
            cn_w = (entry["norms_local"] @ R_np.T).astype(np.float32, copy=False)
            v_list.append(cv_w)
            n_list.append(cn_w)
            cr = entry["regions"]
            r_list.append(cr + np.uint32(r_off))
            d_list.append(entry["densities"])
            i_list.append(ci + np.uint32(v_off))
            v_off += len(cv_w)
            r_off += int(cr.max()) + 1 if len(cr) > 0 else 1

        if v_list:
            verts = np.ascontiguousarray(np.concatenate(v_list, axis=0), dtype=np.float32)
            norms = np.ascontiguousarray(np.concatenate(n_list, axis=0), dtype=np.float32)
            regions = np.ascontiguousarray(np.concatenate(r_list, axis=0), dtype=np.uint32)
            densities = np.ascontiguousarray(np.concatenate(d_list, axis=0), dtype=np.float32)
            indices = np.ascontiguousarray(np.concatenate(i_list, axis=0), dtype=np.uint32)
        else:
            verts = np.empty((0, 3), dtype=np.float32)
            norms = np.empty((0, 3), dtype=np.float32)
            regions = np.empty((0,), dtype=np.uint32)
            densities = np.empty((0,), dtype=np.float32)
            indices = np.empty((0,), dtype=np.uint32)

        state.publish_mesh(
            verts=verts,
            norms=norms,
            regions=regions,
            densities=densities,
            indices=indices,
            mesh_ms=mesh_ms,
            iso_level=iso,
            grid_res=res,
            epoch_float=epoch_float,
        )

    def push_unobs(epoch_float: float) -> None:
        with state.lock:
            enabled = state.unobs_enabled
        if not enabled:
            return
        verts, norms, indices, obs_pct = vis_grid.extract_unobserved_mesh_vtk()
        state.publish_unobs(
            verts=verts,
            norms=norms,
            indices=indices,
            observed_pct=obs_pct,
            epoch_float=epoch_float,
        )

    def push_mesh(epoch_float: float, step: int, force_eval: bool = False) -> None:
        with state.lock:
            enabled = state.mesh_enabled
            iso = state.mesh_iso
            clump = state.clump_isolate
            mask_unobs = state.mask_unobserved
            res = state.mesh_res
            cur_pos = list(state.render_pos)
        if not enabled:
            return

        # Visit trajectory keyframes in keyframe order first, then spiral any perimeter ring chunks from KF 0
        traj_chunks = [c for c in mgr.chunks if c.chunk_id < n_traj_chunks]
        ring_chunks = [c for c in mgr.chunks if c.chunk_id >= n_traj_chunks]
        if ring_chunks:
            kf0_pos = (
                mgr.chunks[0].center_world.detach().cpu().tolist()
                if mgr.chunks
                else cur_pos
            )
            order = traj_chunks + spiral_submap_order(ring_chunks, kf0_pos, ring_step=submap_cfg.spawn_dist)
        else:
            order = traj_chunks if traj_chunks else spiral_submap_order(mgr.chunks, cur_pos, ring_step=submap_cfg.spawn_dist)
        t_m0 = time.perf_counter()
        use_sparse = res > 128
        target_mode = "sparse" if use_sparse else "dense"
        any_updated = False

        for c in order:
            if (
                state.stop_event.is_set()
                or state.reset_event.is_set()
                or state.mesh_dirty_event.is_set()
                or state.sensor_dirty_event.is_set()
                or state.map_io_event.is_set()
            ):
                break
            cid = c.chunk_id
            m_entry = chunk_mesh_cache.get(cid)
            if (
                not force_eval
                and m_entry is not None
                and m_entry["mode"] == target_mode
                and m_entry["step"] == step
                and m_entry["res"] == res
                and m_entry["iso"] == iso
                and m_entry["clump"] == clump
                and m_entry["mask_unobs"] == mask_unobs
            ):
                continue

            v_entry = chunk_vol_cache.get(cid)
            need_vol = (
                force_eval
                or v_entry is None
                or v_entry["mode"] != target_mode
                or v_entry["step"] != step
                or v_entry["res"] != res
            )
            cb = c.core_bound
            cz = float(c.center_world[2].item())
            lz0 = max(-cb, float(mesh_bbox_min[2]) - cz)
            lz1 = min(cb, float(mesh_bbox_max[2]) - cz)
            if lz1 <= lz0 + 0.25:
                lz0, lz1 = -cb, cb
            lb_min = (-cb, -cb, lz0)
            lb_max = (cb, cb, lz1)

            if use_sparse:
                if need_vol:
                    sp = eval_hash_3d_blocks_knotflow_gpu(
                        model=c.model,
                        bbox_min=lb_min,
                        bbox_max=lb_max,
                        probe_rays_o=dummy_probe_o,
                        probe_rays_d=dummy_probe_d,
                        grid_res=res,
                        device=device,
                    )
                    if sp is None:
                        continue
                    v_entry = {
                        "mode": "sparse",
                        "sparse": sp,
                        "origin": sp["origin"],
                        "spacing": sp["spacing"],
                        "step": step,
                        "res": res,
                    }
                    chunk_vol_cache[cid] = v_entry
                sp = v_entry["sparse"]
                obs_masks = (
                    vis_grid.sample_observed_blocks(
                        sp["blocks"],
                        sp["dims"],
                        sp["spacing"],
                        sp["block_size"],
                        sub_origin=sp["origin"],
                        T_world_from_local=c.T_world_from_kf,
                    )
                    if mask_unobs
                    else None
                )
                verts_l, norms_l, regions, indices = run_marching_cubes_blocks_vtk(
                    blocks=sp["blocks"],
                    dims=sp["dims"],
                    origin=sp["origin"],
                    spacing=sp["spacing"],
                    block_size=sp["block_size"],
                    iso_level=iso,
                    clump_isolate=clump,
                    obs_masks=obs_masks,
                )
            else:
                if need_vol:
                    vol_out = eval_hash_3d_volume_gpu(
                        model=c.model,
                        bbox_min=lb_min,
                        bbox_max=lb_max,
                        grid_res=res,
                        device=device,
                    )
                    if vol_out is None:
                        continue
                    v_smooth, v_wide, origin, spacing = vol_out
                    v_entry = {
                        "mode": "dense",
                        "v_smooth": v_smooth,
                        "v_wide": v_wide,
                        "origin": origin,
                        "spacing": spacing,
                        "step": step,
                        "res": res,
                    }
                    chunk_vol_cache[cid] = v_entry
                vol_eff = np.clip(
                    v_entry["v_smooth"] - (clump * 0.75) * v_entry["v_wide"],
                    0.0,
                    1.0,
                ).astype(np.float32, copy=False)
                if mask_unobs:
                    obs_mask = vis_grid.get_observed_mask_oriented_box(
                        lb_min, lb_max, vol_eff.shape, c.T_world_from_kf
                    )
                    vol_eff = vol_eff * obs_mask
                vol_eff[:, :, 0] = 0.0
                vol_eff[:, :, -1] = 0.0
                verts_l, norms_l, regions, indices = run_marching_cubes_vtk(
                    vol_eff,
                    v_entry["origin"],
                    v_entry["spacing"],
                    iso_level=iso,
                )

            densities = eval_mesh_vertex_densities_gpu(
                model=c.model,
                verts=verts_l,
                norms=norms_l,
                spacing=v_entry["spacing"],
                device=device,
            )
            chunk_mesh_cache[cid] = {
                "mode": target_mode,
                "step": step,
                "res": res,
                "iso": iso,
                "clump": clump,
                "mask_unobs": mask_unobs,
                "verts_local": verts_l,
                "norms_local": norms_l,
                "regions": regions,
                "densities": densities,
                "indices": indices,
            }
            any_updated = True
            mesh_ms = (time.perf_counter() - t_m0) * 1000.0
            _publish_combined_submaps(iso=iso, res=res, epoch_float=epoch_float, mesh_ms=mesh_ms)

        if not any_updated and force_eval:
            mesh_ms = (time.perf_counter() - t_m0) * 1000.0
            _publish_combined_submaps(iso=iso, res=res, epoch_float=epoch_float, mesh_ms=mesh_ms)

    def push_render(
        epoch_float: float,
        step: int,
        loss_val: float,
        rps: float,
        status: str,
        append_loss: bool = True,
    ) -> None:
        nonlocal render_rays_o, render_rays_d, render_grid_shape
        aux_only_dirty = (
            (state.mesh_dirty_event.is_set() or state.unobs_dirty_event.is_set())
            and not state.sensor_dirty_event.is_set()
        )
        if state.mesh_dirty_event.is_set():
            state.mesh_dirty_event.clear()
        if state.unobs_dirty_event.is_set():
            state.unobs_dirty_event.clear()
        if state.sensor_dirty_event.is_set():
            state.sensor_dirty_event.clear()
            with state.lock:
                emin = state.render_elev_min
                emax = state.render_elev_max
                ch = state.render_channels
                spos = list(state.render_pos)
            render_rays_o, render_rays_d, render_grid_shape = build_render_rays(emin, emax, ch, spos)
        with state.lock:
            method = state.render_method
            cur_pos = list(state.render_pos)
        if not (aux_only_dirty and not append_loss):
            if device.type == "cuda":
                torch.cuda.synchronize()
            t_r0 = time.perf_counter()
            # Render novel view across the occupied chunk + surrounding/perimeter ring via Beer-Lambert chaining
            pts, norms, rngs, probs, local_probs = render_submap_cloud_fast_gpu(
                chunks=mgr.chunks,
                render_rays_o=render_rays_o,
                render_rays_d=render_rays_d,
                grid_shape=render_grid_shape,
                method=method,
                threshold=args.threshold,
                non_return_threshold=args.non_return_threshold,
                batch_size=args.batch_size,
                render_knots=args.render_knots,
            )
            render_ms = (time.perf_counter() - t_r0) * 1000.0
            state.publish(
                pts=pts,
                norms=norms,
                rngs=rngs,
                probs=probs,
                local_probs=local_probs,
                epoch_float=epoch_float,
                total_epochs=args.epochs,
                step=step,
                loss_val=loss_val,
                rays_per_sec=rps,
                render_ms=render_ms,
                status=status,
                append_loss=append_loss,
            )
        push_mesh(epoch_float, step)
        push_unobs(epoch_float)

    # 5. Round-robin training across all keyframe chunks
    total_train_steps = max(1, args.epochs * steps_per_epoch)
    use_ctf = not args.no_coarse_to_fine
    ctf_steps = max(1.0, float(submap_cfg.ctf_end_frac) * total_train_steps)

    def _reset_all_chunks() -> Tuple[Dict[int, torch.optim.Optimizer], Dict[int, torch.optim.lr_scheduler.LRScheduler]]:
        opts: Dict[int, torch.optim.Optimizer] = {}
        scheds: Dict[int, torch.optim.lr_scheduler.LRScheduler] = {}
        fused_ok = device.type == "cuda"
        t_max = max(1, args.epochs)
        for c in mgr.chunks:
            opt = torch.optim.Adam(
                c.model.parameter_groups(lr_mlp=args.lr_mlp, lr_hash=args.lr_hash),
                eps=1e-15,
                fused=fused_ok,
            )
            sched = torch.optim.lr_scheduler.LambdaLR(
                opt,
                lr_lambda=lambda ep: 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, ep / t_max))),
            )
            c.optimizer = opt
            opts[c.chunk_id] = opt
            scheds[c.chunk_id] = sched
            if use_ctf:
                c.model.set_coarse_to_fine_progress(0.0)
            else:
                c.model.hash_grid.set_active_levels(c.model.hash_grid.n_levels)
        return opts, scheds

    submap_loaded_start = loaded_bundle is not None
    submap_view_epoch = float(loaded_bundle.get("epoch_float", args.epochs)) if loaded_bundle is not None else 0.0
    submap_view_step = max(1, int(loaded_bundle.get("global_step", 1))) if loaded_bundle is not None else 0
    submap_view_loss = (
        float(loaded_bundle["last_loss"])
        if (loaded_bundle is not None and loaded_bundle.get("last_loss") is not None)
        else float("nan")
    )
    submap_view_hist = (
        [float(x) for x in (loaded_bundle.get("loss_history") or [])]
        if loaded_bundle is not None
        else []
    )

    def handle_submap_io(epoch_float_now: float, global_step_now: int, last_loss_now: float) -> Optional[str]:
        nonlocal mgr, submap_cfg, n_traj_chunks, vis_grid
        nonlocal submap_view_epoch, submap_view_step, submap_view_loss, submap_view_hist
        req = state.pop_map_io_request()
        if req is None:
            return None
        op = req.get("op", "")
        try:
            if op == "save":
                if device.type == "cuda":
                    torch.cuda.synchronize()
                with state.lock:
                    r_pos = list(state.render_pos)
                    r_emin = float(state.render_elev_min)
                    r_emax = float(state.render_elev_max)
                    r_ch = int(state.render_channels)
                    l_hist = list(state.loss_history)
                bundle: Dict[str, Any] = {
                    "format": LEARNED_MAP_FORMAT,
                    "saved_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "mode": "submap-legacy",
                    "data_dir": str(data_dir),
                    "s_max": float(eff_s_max),
                    "mesh_bbox_min": [float(v) for v in mesh_bbox_min],
                    "mesh_bbox_max": [float(v) for v in mesh_bbox_max],
                    "render_pos": r_pos,
                    "render_elev_min": r_emin,
                    "render_elev_max": r_emax,
                    "render_channels": r_ch,
                    "epoch_float": float(epoch_float_now),
                    "total_epochs": int(args.epochs),
                    "global_step": int(global_step_now),
                    "last_loss": float(last_loss_now) if np.isfinite(last_loss_now) else None,
                    "loss_history": l_hist,
                    "submap_cfg": dataclasses.asdict(submap_cfg),
                    "n_traj_chunks": int(n_traj_chunks),
                    "chunks": [
                        {
                            "chunk_id": int(c.chunk_id),
                            "T_world_from_kf": c.T_world_from_kf.detach().cpu(),
                            "bound": float(c.bound),
                            "core_bound": float(c.core_bound),
                            "state_dict": {k: v.detach().cpu() for k, v in c.model.state_dict().items()},
                        }
                        for c in mgr.chunks
                    ],
                    "vis_grid": serialize_vis_grid(vis_grid),
                    "freeze_decoder": bool(args.freeze_decoder),
                }
                out_path = resolve_save_map_path(req.get("name", ""), state.maps_dir)
                atomic_torch_save(bundle, out_path)
                size_mb = out_path.stat().st_size / 1e6
                print(
                    f"[Save Map] Saved legacy submap ({len(mgr.chunks)} chunks) -> {out_path} ({size_mb:.2f} MB)",
                    flush=True,
                )
                state.finish_map_io_request({
                    "ok": True,
                    "path": str(out_path),
                    "name": out_path.name,
                    "size_mb": round(size_mb, 2),
                    "mode": "submap-legacy",
                })
                return "saved"

            if op == "load":
                raw_path = str(req.get("path", "")).strip()
                load_path = Path(raw_path)
                if not load_path.is_file():
                    cand = state.maps_dir / load_path
                    if cand.is_file():
                        load_path = cand
                if not load_path.is_file():
                    state.finish_map_io_request({"ok": False, "error": f"File not found: {raw_path}"})
                    return None
                ckpt = torch.load(load_path, map_location="cpu", weights_only=False)
                if not (isinstance(ckpt, dict) and ckpt.get("format") == LEARNED_MAP_FORMAT and ckpt.get("mode") == "submap-legacy"):
                    state.finish_map_io_request({
                        "ok": False,
                        "error": f"'{load_path.name}' is not a legacy submap; launch with: ./train_live.py --load-map {load_path}",
                    })
                    return None
                saved_scfg = dict(ckpt["submap_cfg"])
                saved_scfg["device"] = str(device)
                sig_scfg = set(inspect.signature(SubmapConfig.__init__).parameters.keys()) - {"self"}
                submap_cfg = SubmapConfig(**{k: v for k, v in saved_scfg.items() if k in sig_scfg})
                mgr = SubmapManager(submap_cfg)
                for ch_d in ckpt["chunks"]:
                    T_kf = ch_d["T_world_from_kf"].to(device=device, dtype=torch.float32)
                    c = mgr.maybe_spawn_keyframe(T_kf, force=True)
                    assert c is not None
                    c.optimizer = None
                    c.model.load_state_dict(ch_d["state_dict"])
                    c.model.eval()
                n_traj_chunks = int(ckpt.get("n_traj_chunks", len(mgr.chunks)))
                if ckpt.get("vis_grid") is not None:
                    vis_grid = restore_vis_grid(
                        ckpt.get("vis_grid"), mesh_bbox_min, mesh_bbox_max, eff_s_max, device
                    )
                submap_view_epoch = float(ckpt.get("epoch_float", args.epochs))
                submap_view_step = max(1, int(ckpt.get("global_step", 1)))
                raw_ll = ckpt.get("last_loss", None)
                submap_view_loss = float(raw_ll) if raw_ll is not None else float("nan")
                submap_view_hist = [float(x) for x in (ckpt.get("loss_history") or [])]
                chunk_vol_cache.clear()
                chunk_mesh_cache.clear()
                with state.lock:
                    state.loss_history = list(submap_view_hist)
                state.pause_event.clear()
                state.rerender_event.set()
                print(f"[Load Map] Loaded legacy submap ({len(mgr.chunks)} chunks) <- {load_path}", flush=True)
                state.finish_map_io_request({
                    "ok": True,
                    "path": str(load_path),
                    "name": load_path.name,
                    "mode": "submap-legacy",
                    "epoch_float": submap_view_epoch,
                    "data_dir": str(data_dir),
                })
                return "loaded"

            state.finish_map_io_request({"ok": False, "error": f"Unknown map I/O op: {op!r}"})
            return None
        except Exception as exc:
            print(f"[Submap Map I/O Error] {op}: {exc}", flush=True)
            state.finish_map_io_request({"ok": False, "error": str(exc)})
            return None

    try:
        while not state.stop_event.is_set():
            if submap_loaded_start:
                global_step = submap_view_step
                last_loss = submap_view_loss
                last_rps = 0.0
                with state.lock:
                    state.loss_history = list(submap_view_hist)
                chunk_vol_cache.clear()
                chunk_mesh_cache.clear()
                state.rerender_event.clear()
                push_render(submap_view_epoch, global_step, last_loss, 0.0, "Loaded", append_loss=False)
                print(f"Loaded legacy submap ready! Viewer live at {url} (Ctrl+C to exit).", flush=True)
                while not state.stop_event.is_set():
                    if state.map_io_event.is_set():
                        io_res = handle_submap_io(submap_view_epoch, global_step, last_loss)
                        if io_res == "loaded":
                            global_step = submap_view_step
                            last_loss = submap_view_loss
                            continue
                    if state.rerender_event.is_set():
                        state.rerender_event.clear()
                        push_render(submap_view_epoch, global_step, last_loss, 0.0, "Loaded", append_loss=False)
                    time.sleep(0.05)
                break

            global_step = 0
            last_loss = float("nan")
            last_rps = 0.0
            with state.lock:
                state.loss_history.clear()
            chunk_vol_cache.clear()
            chunk_mesh_cache.clear()
            push_render(0.0, 0, float("nan"), 0.0, "Untrained", append_loss=False)

            restarted = False
            if low_vram_submap:
                # Sequential low-VRAM training: keep ONLY 1 chunk's batcher + optimizer in GPU VRAM at once.
                # Order chunks outward from the virtual sensor so the visible chunk trains & renders immediately!
                t_all0 = time.perf_counter()
                total_rays_done = 0
                with state.lock:
                    start_pos = list(state.render_pos)
                train_chunks = spiral_submap_order(mgr.chunks, start_pos, ring_step=submap_cfg.spawn_dist)
                for idx_c, c in enumerate(train_chunks):
                    if state.stop_event.is_set():
                        break
                    co, cd, cr, cm, b_sz = chunk_cpu_rays[c.chunk_id]
                    batcher = GPURayBatcher(
                        rays_o=co, rays_d=cd, hit_ranges=cr, hit_masks=cm,
                        batch_size=b_sz, shuffle=True, drop_last=(len(co) >= b_sz), device=device,
                    )
                    c_steps_ep = max(1, len(batcher))
                    c_total_steps = max(1, args.epochs * c_steps_ep)
                    c_ctf_steps = max(1.0, float(submap_cfg.ctf_end_frac) * c_total_steps)
                    c_vis_every = max(16, int(round(args.vis_every * c_steps_ep)))
                    pgs = c.model.parameter_groups(lr_mlp=args.lr_mlp, lr_hash=args.lr_hash)
                    c_mlp_params = c.model.trainable_mlp_parameters()
                    opt = torch.optim.Adam(pgs, betas=(0.9, 0.99), eps=1e-15, fused=(device.type == "cuda"))
                    sched = torch.optim.lr_scheduler.LambdaLR(
                        opt,
                        lr_lambda=lambda st, ts=c_total_steps: 0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, st / ts))),
                    )
                    if use_ctf:
                        c.model.set_coarse_to_fine_progress(0.0)
                    else:
                        c.model.hash_grid.set_active_levels(c.model.hash_grid.n_levels)
                    c.model.train()
                    c_step = 0
                    c_t0 = time.perf_counter()
                    win_loss_gpu = torch.zeros((), device=device, dtype=torch.float32)
                    win_b = 0
                    for epoch in range(args.epochs):
                        ep_loss_gpu = torch.zeros((), device=device, dtype=torch.float32)
                        ep_b = 0
                        for batch in batcher:
                            if state.stop_event.is_set():
                                break
                            if state.reset_event.is_set():
                                state.reset_event.clear()
                                state.pause_event.clear()
                                for c_r in mgr.chunks:
                                    c_r.model.reset_weights()
                                if decoder_state is not None or args.freeze_decoder:
                                    anchor_m = mgr.chunks[0].model
                                    if decoder_state is not None:
                                        anchor_m.load_decoder_state(decoder_state, freeze=bool(args.freeze_decoder))
                                    elif args.freeze_decoder:
                                        anchor_m.freeze_decoder(True)
                                    for c_r in mgr.chunks[1:]:
                                        c_r.model.share_decoder_from(anchor_m, freeze=bool(args.freeze_decoder))
                                restarted = True
                                break
                            while state.pause_event.is_set() and not state.stop_event.is_set():
                                if state.reset_event.is_set():
                                    break
                                if state.rerender_event.is_set():
                                    state.rerender_event.clear()
                                    eff_ep = args.epochs * (idx_c + (c_step / c_total_steps)) / len(train_chunks)
                                    push_render(eff_ep, global_step, last_loss, last_rps, "Paused", append_loss=False)
                                time.sleep(0.05)
                            if state.reset_event.is_set() or state.stop_event.is_set():
                                break

                            ctf_prog = min(1.0, c_step / c_ctf_steps)
                            if use_ctf:
                                c.model.set_coarse_to_fine_progress(ctf_prog)
                            opt.zero_grad(set_to_none=True)
                            ray_o, ray_d, hit_range, hit_mask = batch["ray_o"], batch["ray_d"], batch["hit_range"], batch["hit_mask"]
                            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_enabled):
                                if args.hit_refine_knots > 0 and c.model.knot_mode == "udf":
                                    _, _, round_outputs, p_hit = c.model(
                                        ray_o, ray_d, hit_range=hit_range, hit_mask=hit_mask,
                                        hit_refine_knots=args.hit_refine_knots,
                                    )
                                else:
                                    _, _, round_outputs, p_hit = c.model(ray_o, ray_d)
                            loss = compute_hash_sck_loss(
                                round_outputs=round_outputs, hit_range=hit_range, p_hit=p_hit, hit_mask=hit_mask,
                                lambda_raydrop=args.lambda_raydrop, lambda_sky_cdf=args.lambda_sky_cdf,
                                s_max=c.model.s_max, unified_crps=not args.no_unified_crps,
                            )
                            if (c_step % c.model.reg_every) == 0:
                                reg_scale = float(c.model.reg_every)
                                if c.model.lambda_curv > 0.0:
                                    curv_eps = c.model.curv_eps_start + ctf_prog * (c.model.curv_eps_end - c.model.curv_eps_start)
                                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_enabled):
                                        loss_curv = compute_3d_curvature_loss(
                                            model=c.model, ray_o=ray_o, ray_d=ray_d, hit_range=hit_range, hit_mask=hit_mask,
                                            num_samples=c.model.curv_samples, eps=curv_eps, s_max=c.model.s_max,
                                        )
                                    loss = loss + (reg_scale * c.model.lambda_curv) * loss_curv
                                if c.model.lambda_hash_l2 > 0.0:
                                    loss = loss + (reg_scale * c.model.lambda_hash_l2) * c.model.fine_hash_l2_loss()
                            loss.backward()
                            if c_mlp_params:
                                torch.nn.utils.clip_grad_norm_(c_mlp_params, 5.0)
                            opt.step()
                            sched.step()
                            l_det = loss.detach()
                            ep_loss_gpu += l_det
                            win_loss_gpu += l_det
                            ep_b += 1
                            win_b += 1
                            c_step += 1
                            global_step += 1
                            total_rays_done += ray_o.shape[0]

                            do_vis = (c_step % c_vis_every == 0) or state.rerender_event.is_set()
                            if do_vis:
                                is_manual = state.rerender_event.is_set()
                                state.rerender_event.clear()
                                last_loss = (win_loss_gpu / max(1, win_b)).item()
                                last_rps = total_rays_done / max(time.perf_counter() - t_all0, 1e-6)
                                eff_ep = args.epochs * (idx_c + (c_step / c_total_steps)) / len(train_chunks)
                                push_render(
                                    eff_ep,
                                    global_step,
                                    last_loss,
                                    last_rps,
                                    f"Training Chunk {idx_c + 1}/{len(train_chunks)} (Ep {epoch + 1}/{args.epochs})",
                                    append_loss=(not is_manual),
                                )
                                win_loss_gpu.zero_()
                                win_b = 0
                                c.model.train()
                        if restarted or state.stop_event.is_set():
                            break
                        last_loss = (ep_loss_gpu / max(1, ep_b)).item()
                    c.model.eval()
                    for p_param in c.model.parameters():
                        p_param.grad = None
                    del opt, sched, batcher
                    if restarted or state.stop_event.is_set():
                        break
                    last_rps = total_rays_done / max(time.perf_counter() - t_all0, 1e-6)
                    print(
                        f"[Submap] Chunk [{idx_c + 1:02d}/{len(train_chunks):02d}] (id={c.chunk_id}, {args.epochs} ep, {len(co):,} rays) - "
                        f"Loss: {last_loss:.5f} | {time.perf_counter() - c_t0:.2f}s",
                        flush=True,
                    )
                    push_render(
                        args.epochs * (idx_c + 1) / len(train_chunks),
                        global_step,
                        last_loss,
                        last_rps,
                        f"Training Chunk {idx_c + 1}/{len(train_chunks)} Done",
                    )
                if restarted:
                    continue
            else:
                optimizers, schedulers = _reset_all_chunks()
                for epoch in range(args.epochs):
                    if device.type == "cuda":
                        torch.cuda.synchronize()
                    epoch_t0 = time.perf_counter()
                    window_t0 = epoch_t0
                    window_rays = 0
                    window_loss_gpu = torch.zeros((), device=device, dtype=torch.float32)
                    window_batches = 0
                    epoch_loss_gpu = torch.zeros((), device=device, dtype=torch.float32)
                    epoch_rays = 0
                    epoch_batches = 0

                    iters = {c.chunk_id: iter(chunk_batchers[c.chunk_id]) for c in mgr.chunks}
                    active_ids = [c.chunk_id for c in mgr.chunks]
                    for c in mgr.chunks:
                        c.model.train()

                    while active_ids:
                        next_active: List[int] = []
                        for cid in active_ids:
                            if state.reset_event.is_set():
                                state.reset_event.clear()
                                state.pause_event.clear()
                                for c_r in mgr.chunks:
                                    c_r.model.reset_weights()
                                print("\n[Reset] All chunk weights re-initialized — restarting from Epoch 0.", flush=True)
                                restarted = True
                                break

                            while state.pause_event.is_set():
                                if state.reset_event.is_set():
                                    break
                                if state.rerender_event.is_set():
                                    state.rerender_event.clear()
                                    push_render(global_step / steps_per_epoch, global_step, last_loss, last_rps, "Paused", append_loss=False)
                                time.sleep(0.05)

                            if state.reset_event.is_set():
                                state.reset_event.clear()
                                state.pause_event.clear()
                                for c_r in mgr.chunks:
                                    c_r.model.reset_weights()
                                restarted = True
                                break

                            try:
                                batch = next(iters[cid])
                            except StopIteration:
                                continue
                            next_active.append(cid)

                            c = mgr.get_chunk(cid)
                            opt = optimizers[cid]
                            ctf_prog = min(1.0, global_step / ctf_steps)
                            if use_ctf:
                                c.model.set_coarse_to_fine_progress(ctf_prog)

                            opt.zero_grad(set_to_none=True)
                            ray_o = batch["ray_o"]
                            ray_d = batch["ray_d"]
                            hit_range = batch["hit_range"]
                            hit_mask = batch["hit_mask"]

                            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_enabled):
                                if args.hit_refine_knots > 0 and c.model.knot_mode == "udf":
                                    _, _, round_outputs, p_hit = c.model(
                                        ray_o, ray_d, hit_range=hit_range, hit_mask=hit_mask,
                                        hit_refine_knots=args.hit_refine_knots,
                                    )
                                else:
                                    _, _, round_outputs, p_hit = c.model(ray_o, ray_d)

                            loss = compute_hash_sck_loss(
                                round_outputs=round_outputs,
                                hit_range=hit_range,
                                p_hit=p_hit,
                                hit_mask=hit_mask,
                                lambda_raydrop=args.lambda_raydrop,
                                lambda_sky_cdf=args.lambda_sky_cdf,
                                s_max=c.model.s_max,
                                unified_crps=not args.no_unified_crps,
                            )
                            if (global_step % c.model.reg_every) == 0:
                                reg_scale = float(c.model.reg_every)
                                if c.model.lambda_curv > 0.0:
                                    curv_eps = c.model.curv_eps_start + ctf_prog * (
                                        c.model.curv_eps_end - c.model.curv_eps_start
                                    )
                                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_enabled):
                                        loss_curv = compute_3d_curvature_loss(
                                            model=c.model,
                                            ray_o=ray_o,
                                            ray_d=ray_d,
                                            hit_range=hit_range,
                                            hit_mask=hit_mask,
                                            num_samples=c.model.curv_samples,
                                            eps=curv_eps,
                                            s_max=c.model.s_max,
                                        )
                                    loss = loss + (reg_scale * c.model.lambda_curv) * loss_curv
                                if c.model.lambda_hash_l2 > 0.0:
                                    loss = loss + (reg_scale * c.model.lambda_hash_l2) * c.model.fine_hash_l2_loss()

                            loss.backward()
                            opt.step()

                            loss_det = loss.detach()
                            epoch_loss_gpu += loss_det
                            window_loss_gpu += loss_det
                            window_batches += 1
                            epoch_batches += 1
                            window_rays += ray_o.shape[0]
                            epoch_rays += ray_o.shape[0]
                            global_step += 1

                            if global_step % vis_every_steps == 0 or state.rerender_event.is_set():
                                state.rerender_event.clear()
                                if device.type == "cuda":
                                    torch.cuda.synchronize()
                                now = time.perf_counter()
                                last_rps = window_rays / max(now - window_t0, 1e-6)
                                last_loss = (window_loss_gpu / max(1, window_batches)).item()
                                push_render(global_step / steps_per_epoch, global_step, last_loss, last_rps, "Training")
                                if device.type == "cuda":
                                    torch.cuda.synchronize()
                                window_t0 = time.perf_counter()
                                window_rays = 0
                                window_loss_gpu.zero_()
                                window_batches = 0

                        if restarted:
                            break
                        active_ids = next_active

                    if restarted:
                        break

                    for sched in schedulers.values():
                        sched.step()

                    if device.type == "cuda":
                        torch.cuda.synchronize()
                    ep_time = time.perf_counter() - epoch_t0
                    ep_loss = (epoch_loss_gpu / max(1, epoch_batches)).item()
                    ep_rps = epoch_rays / max(ep_time, 1e-6)
                    last_loss = ep_loss
                    last_rps = ep_rps
                    print(
                        f"[Submap] Epoch [{epoch + 1:02d}/{args.epochs:02d}] - "
                        f"Loss: {ep_loss:.6f} | {ep_time:.2f}s ({ep_rps:,.0f} rays/s) | {len(mgr.chunks)} chunks",
                        flush=True,
                    )

            if restarted:
                continue

            push_render(global_step / steps_per_epoch, global_step, last_loss, last_rps, "Complete", append_loss=False)
            if args.save_checkpoint:
                ckpt_path = Path(args.save_checkpoint)
                ckpt_path.parent.mkdir(parents=True, exist_ok=True)
                torch.save(
                    {
                        c.chunk_id: {
                            "T_world_from_kf": c.T_world_from_kf.detach().cpu(),
                            "bound": c.bound,
                            "core_bound": c.core_bound,
                            "state_dict": c.model.state_dict(),
                        }
                        for c in mgr.chunks
                    },
                    ckpt_path,
                )
                print(f"Saved {len(mgr.chunks)} submap chunks -> {ckpt_path}", flush=True)

            if args.exit_on_finish:
                break

            print(f"Training complete! Submap viewer live at {url} (press R to retrain, Ctrl+C to exit).", flush=True)
            submap_view_epoch = global_step / steps_per_epoch
            while not state.stop_event.is_set():
                if state.map_io_event.is_set():
                    io_res = handle_submap_io(submap_view_epoch, global_step, last_loss)
                    if io_res == "loaded":
                        global_step = submap_view_step
                        last_loss = submap_view_loss
                        last_rps = 0.0
                        continue
                if state.reset_event.is_set():
                    state.reset_event.clear()
                    state.pause_event.clear()
                    for c_r in mgr.chunks:
                        c_r.model.reset_weights()
                    print("\n[Reset] All chunk weights re-initialized — restarting from Epoch 0.", flush=True)
                    break
                if state.rerender_event.is_set():
                    state.rerender_event.clear()
                    push_render(submap_view_epoch, global_step, last_loss, last_rps, "Complete", append_loss=False)
                time.sleep(0.05)
    except KeyboardInterrupt:
        print("\nShutting down live submap viewer...", flush=True)
    finally:
        state.stop_event.set()
        server.shutdown()


def main() -> None:
    args = parse_args()
    if args.vis_every <= 0.0:
        raise ValueError("--vis-every must be strictly positive (e.g. 0.25 or 1.0).")

    cli_args = sys.argv[1:]
    cli_has_data_dir = any(a == "--data-dir" or a.startswith("--data-dir=") for a in cli_args)
    cli_has_render_pos = any(a == "--render-pos" or a.startswith("--render-pos=") for a in cli_args)
    cli_has_s_max = any(a == "--s-max" or a.startswith("--s-max=") for a in cli_args)

    startup_bundle: Optional[Dict[str, Any]] = None
    startup_is_full_bundle = False
    if args.load_map:
        load_map_path = Path(args.load_map)
        if not load_map_path.is_file():
            candidate = Path(args.maps_dir) / load_map_path
            if candidate.is_file():
                load_map_path = candidate
        if not load_map_path.is_file():
            raise FileNotFoundError(f"Saved map file not found: {args.load_map}")
        print(f"Loading saved map from '{load_map_path}'...", flush=True)
        startup_bundle = torch.load(load_map_path, map_location="cpu", weights_only=False)
        if isinstance(startup_bundle, dict) and startup_bundle.get("format") == LEARNED_MAP_FORMAT:
            startup_is_full_bundle = True
            saved_dir = startup_bundle.get("data_dir")
            if not cli_has_data_dir and saved_dir and Path(saved_dir).is_dir():
                args.data_dir = str(saved_dir)
            if not cli_has_render_pos and startup_bundle.get("render_pos") is not None:
                args.render_pos = [float(v) for v in startup_bundle["render_pos"]]
            if not cli_has_s_max and startup_bundle.get("s_max") is not None:
                args.s_max = float(startup_bundle["s_max"])
            b_mode = str(startup_bundle.get("mode", "hash"))
            if b_mode == "submap-legacy":
                args.submap_legacy = True
                args.submap = False
                args.model = "hash"
            elif b_mode == "ray-submap":
                args.submap = True
                args.submap_legacy = False
                args.model = "hash"
            elif b_mode == "fourier":
                args.model = "fourier"
                args.submap = False
                args.submap_legacy = False
            else:
                args.model = "hash"
                args.submap = False
                args.submap_legacy = False
            if startup_bundle.get("freeze_decoder"):
                args.freeze_decoder = True

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
        gpu_vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        gpu_cc_major = torch.cuda.get_device_capability(0)[0]
    else:
        gpu_vram_gb = 0.0
        gpu_cc_major = 0

    if args.batch_size is None:
        if args.model == "hash":
            args.batch_size = 4096 if (device.type == "cuda" and gpu_vram_gb <= 8.5) else 16384
        else:
            args.batch_size = 1024

    # Only enable BF16 AMP on Ampere+ GPUs (cc >= 8) with native BF16 Tensor Cores;
    # Turing/Volta (e.g. GTX 1650 cc 7.5) emulate BF16 in software (~26% slower than FP32).
    amp_enabled = bool(
        args.amp
        and not args.no_amp
        and device.type == "cuda"
        and gpu_cc_major >= 8
        and torch.cuda.is_bf16_supported()
    )
    print(
        f"Device: {device}"
        + (f" ({torch.cuda.get_device_name(0)}, {gpu_vram_gb:.1f} GiB)" if device.type == "cuda" else "")
        + (" [BF16 AMP]" if amp_enabled else " [FP32]"),
        flush=True,
    )

    # 1. Load training data from ./data/
    data_dir = Path(args.data_dir)
    rays_o, rays_d, hit_ranges, hit_masks, scene_cfg, train_sensor = load_training_data(data_dir)
    hit_colors, color_masks = load_training_colors(data_dir, len(rays_o))
    enable_color = (not args.no_color) and (args.use_color or (hit_colors is not None))
    if hit_colors is not None and enable_color and args.color_by == "range":
        args.color_by = "rgb"
    color_info = (
        f" | color channel loaded ({(color_masks > 0.5).mean() * 100:.1f}% valid)"
        if (hit_colors is not None and color_masks is not None)
        else (" | color channel loaded" if hit_colors is not None else "")
    )
    print(
        f"Loaded {len(rays_o):,} training rays from '{data_dir}' "
        f"({(hit_masks > 0).mean() * 100:.1f}% hits){color_info}",
        flush=True,
    )

    if args.submap_legacy:
        run_submap_live(
            args=args,
            device=device,
            amp_enabled=amp_enabled,
            data_dir=data_dir,
            rays_o=rays_o,
            rays_d=rays_d,
            hit_ranges=hit_ranges,
            hit_masks=hit_masks,
            scene_cfg=scene_cfg,
            train_sensor=train_sensor,
            loaded_bundle=(startup_bundle if startup_is_full_bundle else None),
        )
        return

    ray_submap_kfs: List[torch.Tensor] = []
    if args.submap and not startup_is_full_bundle:
        all_poses = load_trajectory_poses(data_dir, rays_o)
        kf_centers_np: List[np.ndarray] = []
        for T_p in all_poses:
            c_np = T_p[:3, 3].cpu().numpy()
            if not kf_centers_np or min(float(np.linalg.norm(c_np - prev)) for prev in kf_centers_np) >= float(args.submap_spawn_dist):
                kf_centers_np.append(c_np)
                ray_submap_kfs.append(T_p)
        print(
            f"[Ray-Submap] Spawned {len(ray_submap_kfs)} keyframe anchor(s) "
            f"(spawn_dist={args.submap_spawn_dist:g}m, bound=±{args.submap_bound:g}m, "
            f"hashmap=2^{args.submap_hashmap_log2}, blend={args.submap_blend:g}m)",
            flush=True,
        )

    dataloader = GPURayBatcher(
        rays_o=rays_o,
        rays_d=rays_d,
        hit_ranges=hit_ranges,
        hit_masks=hit_masks,
        hit_colors=(hit_colors if enable_color else None),
        color_masks=(color_masks if enable_color else None),
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=True,
        device=device,
    )
    steps_per_epoch = max(1, len(dataloader))
    vis_every_steps = max(1, int(round(args.vis_every * steps_per_epoch)))
    print(
        f"Schedule: {args.epochs} epochs x {steps_per_epoch} batches/epoch (B={args.batch_size}) | "
        f"Visual update every {args.vis_every} epoch(s) (= {vis_every_steps} batches)",
        flush=True,
    )

    # 2. Compute tight scene AABB and build model (or restore from --load-map)
    if args.s_max is not None:
        eff_s_max = float(args.s_max)
    else:
        valid_r = hit_ranges[hit_masks > 0.5]
        data_max_r = float(valid_r.max()) if len(valid_r) > 0 else 15.0
        eff_s_max = float(min(float(train_sensor.max_range), max(15.0, math.ceil(data_max_r))))
    mesh_bbox_min, mesh_bbox_max = compute_scene_bbox(scene_cfg, eff_s_max)

    if startup_is_full_bundle and startup_bundle is not None:
        model, ray_submap_kfs = build_model_from_map_bundle(startup_bundle, device=device)
        args.s_max = float(model.s_max)
        if startup_bundle.get("mesh_bbox_min") is not None and startup_bundle.get("mesh_bbox_max") is not None:
            mesh_bbox_min = tuple(float(v) for v in startup_bundle["mesh_bbox_min"])
            mesh_bbox_max = tuple(float(v) for v in startup_bundle["mesh_bbox_max"])
        print(
            f"[Load Map] Restored {startup_bundle.get('mode', 'hash')} model "
            f"(ep {float(startup_bundle.get('epoch_float', 0.0)):.2f}, s_max={args.s_max:g}m, "
            f"{len(ray_submap_kfs)} KF)" if ray_submap_kfs else
            f"[Load Map] Restored {startup_bundle.get('mode', 'hash')} model "
            f"(ep {float(startup_bundle.get('epoch_float', 0.0)):.2f}, s_max={args.s_max:g}m)",
            flush=True,
        )
    elif args.model == "hash":
        bbox_bound = max(
            max(abs(v) for v in mesh_bbox_min),
            max(abs(v) for v in mesh_bbox_max),
        )
        scene_bound = max(eff_s_max, float(bbox_bound))
        max_span = max(mesh_bbox_max[i] - mesh_bbox_min[i] for i in range(3))
        auto_udf_res = args.udf_res if args.udf_res is not None else (512 if max_span > 50.0 else 128)
        auto_udf_br = args.udf_band_radius if args.udf_band_radius is not None else (0.35 if max_span > 50.0 else None)
        hash_kwargs: Dict[str, Any] = {
            "s_max": eff_s_max,
            "scene_bound": scene_bound,
            "udf_bbox_min": mesh_bbox_min,
            "udf_bbox_max": mesh_bbox_max,
            "udf_grid_res": auto_udf_res,
        }
        if auto_udf_br is not None:
            hash_kwargs["udf_band_radius"] = auto_udf_br
        optional_hash_args = {
            "num_knots": args.num_knots,
            "hidden_dim": args.hidden_dim,
            "cdf_mlp_layers": args.cdf_mlp_layers,
            "num_rounds": args.num_rounds,
            "cdf_mode": args.cdf_mode,
            "density_act": args.density_act,
            "n_levels": args.n_levels,
            "log2_hashmap_size": args.log2_hashmap_size,
            "max_resolution": args.max_resolution,
            "knot_mode": args.knot_mode,
            "udf_active_frac": args.udf_active_frac,
            "ctf_start_levels": args.ctf_start_levels,
            "ctf_end_frac": args.ctf_end_frac,
            "lambda_curv": args.lambda_curv,
            "curv_samples": args.curv_samples,
            "lambda_hash_l2": args.lambda_hash_l2,
            "reg_every": args.reg_every,
        }
        decoder_state: Optional[Dict[str, Any]] = None
        if args.load_decoder:
            decoder_state = torch.load(args.load_decoder, map_location="cpu", weights_only=True)
            print(f"Loaded pretrained decoder from {args.load_decoder}", flush=True)
        use_coords_in_cdf = False if args.submap else (not bool(args.coord_free))
        if decoder_state is not None and "use_coords_in_cdf" in decoder_state:
            use_coords_in_cdf = bool(decoder_state["use_coords_in_cdf"])
        hash_kwargs["use_coords_in_cdf"] = use_coords_in_cdf
        hash_kwargs["use_color"] = bool(enable_color)
        hash_kwargs["color_detach_hash"] = bool(args.color_detach_hash)
        if decoder_state is not None:
            for dk in ("hidden_dim", "cdf_mlp_layers", "n_levels", "n_features", "cdf_mode", "density_act"):
                if dk in decoder_state:
                    hash_kwargs[dk] = decoder_state[dk]
        for k, v in optional_hash_args.items():
            if v is not None:
                hash_kwargs[k] = v
        if args.submap:
            # Tiny placeholder table before swapping to KeyframeRoutedHashGrid
            hash_kwargs["log2_hashmap_size"] = 12
        if args.joint_cdf:
            hash_kwargs["local_cdf"] = False
        if args.shared_shift_grid:
            hash_kwargs["separate_shift_grid"] = False
        if args.no_coarse_to_fine:
            hash_kwargs["coarse_to_fine"] = False
        model: torch.nn.Module = HashSCKNetwork(**hash_kwargs)
        if args.submap and ray_submap_kfs:
            local_max_res = int(args.max_resolution) if args.max_resolution is not None else 2048
            model.hash_grid = KeyframeRoutedHashGrid(
                kf_poses=ray_submap_kfs,
                n_levels=model.hash_grid.n_levels,
                n_features=model.hash_grid.n_features,
                log2_hashmap_size=int(args.submap_hashmap_log2),
                base_resolution=16,
                max_resolution=local_max_res,
                local_bound=float(args.submap_bound),
                blend_width=float(args.submap_blend),
            )
        model = model.to(device)
        if decoder_state is not None:
            model.load_decoder_state(decoder_state, freeze=bool(args.freeze_decoder))
        elif args.freeze_decoder:
            model.freeze_decoder(True)
        if args.freeze_decoder:
            if getattr(model, "use_color", False):
                print("Decoder MLP is FROZEN (SHINE-style; training HashGrid(s) + color_mlp).", flush=True)
            else:
                print("Decoder MLP is FROZEN (SHINE-style; training HashGrid(s) only).", flush=True)
        if getattr(model, "use_color", False):
            print(
                f"Color channel: enabled (lambda_color={args.lambda_color:g}, "
                f"detach_hash={bool(args.color_detach_hash)})",
                flush=True,
            )
        args.s_max = float(model.s_max)
        if model.knot_mode == "udf" and not args.udf_online:
            if device.type == "cuda":
                torch.cuda.synchronize()
            t_udf = time.perf_counter()
            occ_frac = model.udf_grid.build_from_rays(
                dataloader.rays_o, dataloader.rays_d, dataloader.hit_ranges, dataloader.hit_masks
            )
            if device.type == "cuda":
                torch.cuda.synchronize()
            print(
                f"Built CoarseUDFGrid in {(time.perf_counter() - t_udf) * 1000.0:.2f} ms "
                f"({occ_frac * 100.0:.2f}% occupied voxels, K={model.num_knots}, R={model.num_rounds})",
                flush=True,
            )
    else:
        fourier_kwargs: Dict[str, Any] = {
            "num_hidden_blocks": 2,
        }
        for k, v in {
            "num_knots": args.num_knots,
            "s_max": args.s_max,
            "hidden_dim": args.hidden_dim,
            "num_rounds": args.num_rounds,
            "cdf_mode": args.cdf_mode,
        }.items():
            if v is not None:
                fourier_kwargs[k] = v
        model = DeeperSCKNetwork(**fourier_kwargs).to(device)
        args.s_max = float(model.s_max)

    loaded_start = False
    loaded_epoch_float = 0.0
    loaded_total_epochs = int(args.epochs)
    loaded_global_step = 0
    loaded_last_loss = float("nan")
    loaded_loss_history: List[float] = []

    if startup_bundle is not None:
        if not startup_is_full_bundle:
            model.load_state_dict(startup_bundle)
            model.eval()
            print(f"[Load Map] Loaded raw checkpoint weights from '{args.load_map}'", flush=True)
            loaded_epoch_float = float(args.epochs)
            loaded_global_step = max(1, args.epochs * steps_per_epoch)
        else:
            loaded_epoch_float = float(startup_bundle.get("epoch_float", args.epochs))
            loaded_total_epochs = int(startup_bundle.get("total_epochs", max(1, int(round(loaded_epoch_float)) or args.epochs)))
            loaded_global_step = max(1, int(startup_bundle.get("global_step", max(1, int(round(loaded_epoch_float * steps_per_epoch))))))
            raw_ll = startup_bundle.get("last_loss", None)
            loaded_last_loss = float(raw_ll) if raw_ll is not None else float("nan")
            loaded_loss_history = [float(x) for x in (startup_bundle.get("loss_history") or [])]
        loaded_start = True

    if args.compile and not loaded_start:
        if args.submap:
            print("Wrapping loss with torch.compile() (skipping model compile for dynamic keyframe routing)...", flush=True)
        else:
            print("Wrapping model & loss with torch.compile() (first step incurs one-time JIT compile)...", flush=True)
            model = torch.compile(model)
        hash_loss_fn = torch.compile(compute_hash_sck_loss)
        curv_loss_fn = compute_3d_curvature_loss
        sck_loss_fn = torch.compile(compute_sck_loss)
    else:
        hash_loss_fn = compute_hash_sck_loss
        curv_loss_fn = compute_3d_curvature_loss
        sck_loss_fn = compute_sck_loss

    # 3. Pre-cache novel-view rays on GPU (dynamically rebuilt when user adjusts HUD sliders)
    saved_emin = startup_bundle.get("render_elev_min") if startup_is_full_bundle and startup_bundle is not None else None
    saved_emax = startup_bundle.get("render_elev_max") if startup_is_full_bundle and startup_bundle is not None else None
    saved_ch = startup_bundle.get("render_channels") if startup_is_full_bundle and startup_bundle is not None else None
    init_elev_min = float(args.render_elev_min) if args.render_elev_min is not None else (
        float(saved_emin) if saved_emin is not None else float(train_sensor.elevation_min_deg)
    )
    init_elev_max = float(args.render_elev_max) if args.render_elev_max is not None else (
        float(saved_emax) if saved_emax is not None else float(train_sensor.elevation_max_deg)
    )
    init_channels = int(args.render_channels) if args.render_channels is not None else (
        int(saved_ch) if saved_ch is not None else int(train_sensor.num_detectors)
    )

    def build_render_rays(
        elev_min: float,
        elev_max: float,
        num_channels: int,
        sensor_pos: Optional[List[float]] = None,
    ):
        rs = LidarProjectionModel(
            elevation_min=elev_min,
            elevation_max=elev_max,
            num_detectors=num_channels,
            num_azimuth=args.render_azimuth,
            max_range=train_sensor.max_range,
        )
        pos = sensor_pos if sensor_pos is not None else args.render_pos
        ro_np, rd_np = rs.get_rays(sensor_position=pos, flatten=True)
        return (
            torch.from_numpy(ro_np).float().to(device),
            torch.from_numpy(rd_np).float().to(device),
            (rs.num_detectors, rs.num_azimuth),
        )

    render_rays_o, render_rays_d, render_grid_shape = build_render_rays(
        init_elev_min, init_elev_max, init_channels, args.render_pos
    )
    print(
        f"Live render viewpoint: {args.render_pos} "
        f"({render_grid_shape[0]}x{render_grid_shape[1]} = {render_rays_o.shape[0]:,} rays, "
        f"elev=[{init_elev_min:.1f}°, {init_elev_max:.1f}°])",
        flush=True,
    )

    # 4. Start Three.js HTTP server + online GPU 3D visibility tracker + knot-flow probe rays
    mesh_chunks, mesh_ncx, mesh_ncy = compute_mesh_chunks(
        mesh_bbox_min, mesh_bbox_max, args.mesh_chunk_size
    )
    chunk_lookup: Dict[Tuple[int, int], Dict[str, Any]] = {
        (c["cx"], c["cy"]): c for c in mesh_chunks
    }
    print(
        f"Marching Cubes chunk grid: {mesh_ncx}x{mesh_ncy} = {len(mesh_chunks)} chunk(s) "
        f"(chunk_size={args.mesh_chunk_size:g}m)",
        flush=True,
    )

    kf_probe_rays_o, kf_probe_rays_d = build_knotflow_probe_rays(
        bbox_min=mesh_bbox_min,
        bbox_max=mesh_bbox_max,
        render_pos=args.render_pos,
        device=device,
    )
    vis_grid = restore_vis_grid(
        vis_data=(startup_bundle.get("vis_grid") if startup_is_full_bundle and startup_bundle is not None else None),
        fallback_bbox_min=mesh_bbox_min,
        fallback_bbox_max=mesh_bbox_max,
        fallback_s_max=args.s_max,
        device=device,
    )
    if loaded_start and not bool(vis_grid.grid.any().item()):
        # Backfill observed mask from dataset rays (~30ms) if the checkpoint didn't include one
        for b_vis in dataloader:
            vis_grid.update_batch(b_vis["ray_o"], b_vis["ray_d"], b_vis["hit_range"], b_vis["hit_mask"])

    chunk_vol_cache: Dict[Tuple[int, int], Dict[str, Any]] = {}
    chunk_mesh_cache: Dict[Tuple[int, int], Dict[str, Any]] = {}

    orig_model = getattr(model, "_orig_mod", model)
    model_mem_mb, model_mem_str = format_model_mem_str(orig_model, freeze_decoder=bool(args.freeze_decoder))
    mesh_library = load_mesh_library(scene_cfg)

    def _build_scene_payload() -> Dict[str, Any]:
        orig_m = getattr(model, "_orig_mod", model)
        m_mb, m_str = format_model_mem_str(orig_m, freeze_decoder=bool(args.freeze_decoder))
        return {
            "model": "ray-submap" if args.submap else args.model,
            "data_dir": str(data_dir),
            "model_mem_mb": m_mb,
            "model_mem_str": m_str,
            "raw_train_mem_str": compute_raw_training_storage_str(data_dir, hit_masks),
            "s_max": args.s_max,
            "render_pos": list(args.render_pos),
            "no_gt_scene": args.no_gt_scene,
            "gt_style": args.gt_style,
            "point_style": args.point_style,
            "color_by": args.color_by,
            "render_elev_min": init_elev_min,
            "render_elev_max": init_elev_max,
            "render_channels": init_channels,
            "mesh_iso": args.mesh_iso,
            "clump_isolate": args.clump_isolate,
            "mask_unobserved": not args.no_mask_unobserved,
            "show_unobserved": args.show_unobserved,
            "show_train_scans": args.show_train_scans,
            "mesh_res": args.mesh_res,
            "mesh_chunk_size": args.mesh_chunk_size,
            "mesh_ncx": mesh_ncx,
            "mesh_ncy": mesh_ncy,
            "mesh_chunks": mesh_chunks,
            "scene_objects": scene_cfg.get("scene_objects", []),
            "mesh_library": mesh_library,
        }

    scene_payload = _build_scene_payload()
    raw_scans_blob = build_raw_train_scans_blob(
        data_dir=data_dir,
        rays_o=rays_o,
        rays_d=rays_d,
        hit_ranges=hit_ranges,
        hit_masks=hit_masks,
        scene_cfg=scene_cfg,
        keyframe_poses=(ray_submap_kfs if args.submap else None),
    )
    state = LiveServerState(scene_payload=scene_payload, args=args, raw_scans_blob=raw_scans_blob)
    server = start_http_server(state, args.host, args.port)
    url = f"http://{args.host}:{server.server_port}"
    print(f"\n>>> Live 3D Viewer running at: {url}  (Ctrl+C to stop) <<<\n", flush=True)
    if not args.no_browser:
        webbrowser.open(url)

    def push_unobs(epoch_float: float) -> None:
        with state.lock:
            enabled = state.unobs_enabled
        if not enabled:
            return
        verts, norms, indices, obs_pct = vis_grid.extract_unobserved_mesh_vtk()
        state.publish_unobs(
            verts=verts,
            norms=norms,
            indices=indices,
            observed_pct=obs_pct,
            epoch_float=epoch_float,
        )

    def _publish_combined_chunks(
        iso: float,
        res: int,
        epoch_float: float,
        mesh_ms: float,
    ) -> None:
        v_list: List[np.ndarray] = []
        n_list: List[np.ndarray] = []
        r_list: List[np.ndarray] = []
        d_list: List[np.ndarray] = []
        c_list: List[np.ndarray] = []
        i_list: List[np.ndarray] = []
        has_mesh_color = False
        v_off = 0
        r_off = 0
        for entry in chunk_mesh_cache.values():
            cv = entry["verts"]
            ci = entry["indices"]
            if len(cv) == 0 or len(ci) == 0:
                continue
            v_list.append(cv)
            n_list.append(entry["norms"])
            cr = entry["regions"]
            r_list.append(cr + np.uint32(r_off))
            d_list.append(entry["densities"])
            if entry.get("colors") is not None:
                c_list.append(entry["colors"])
                has_mesh_color = True
            i_list.append(ci + np.uint32(v_off))
            v_off += len(cv)
            r_off += int(cr.max()) + 1 if len(cr) > 0 else 1

        if v_list:
            verts = np.ascontiguousarray(np.concatenate(v_list, axis=0), dtype=np.float32)
            norms = np.ascontiguousarray(np.concatenate(n_list, axis=0), dtype=np.float32)
            regions = np.ascontiguousarray(np.concatenate(r_list, axis=0), dtype=np.uint32)
            densities = np.ascontiguousarray(np.concatenate(d_list, axis=0), dtype=np.float32)
            indices = np.ascontiguousarray(np.concatenate(i_list, axis=0), dtype=np.uint32)
            colors = (
                np.ascontiguousarray(np.concatenate(c_list, axis=0), dtype=np.float32)
                if (has_mesh_color and len(c_list) == len(v_list))
                else None
            )
        else:
            verts = np.empty((0, 3), dtype=np.float32)
            norms = np.empty((0, 3), dtype=np.float32)
            regions = np.empty((0,), dtype=np.uint32)
            densities = np.empty((0,), dtype=np.float32)
            indices = np.empty((0,), dtype=np.uint32)
            colors = np.empty((0, 3), dtype=np.float32) if enable_color else None

        state.publish_mesh(
            verts=verts,
            norms=norms,
            regions=regions,
            densities=densities,
            indices=indices,
            mesh_ms=mesh_ms,
            iso_level=iso,
            grid_res=res,
            epoch_float=epoch_float,
            colors=colors,
        )

    # Collect trajectory/keyframe XY centers for keyframe-first Marching Cubes ordering
    traj_poses_for_mesh = ray_submap_kfs if (args.submap and ray_submap_kfs) else load_trajectory_poses(data_dir, rays_o)
    mesh_kf_xy: List[Tuple[float, float]] = [
        (float(T_p[0, 3].item()), float(T_p[1, 3].item())) for T_p in traj_poses_for_mesh
    ]

    def push_mesh(epoch_float: float, step: int, force_eval: bool = False) -> None:
        with state.lock:
            enabled = state.mesh_enabled
            iso = state.mesh_iso
            clump = state.clump_isolate
            mask_unobs = state.mask_unobserved
            res = state.mesh_res
            cur_pos = list(state.render_pos)
        if not enabled:
            return

        # Order chunks by keyframe locations first (supporting live SE(3) pose updates),
        # then spiral outward from the keyframes instead of starting at the world origin.
        orig_m = getattr(model, "_orig_mod", model)
        if hasattr(orig_m, "hash_grid") and isinstance(orig_m.hash_grid, KeyframeRoutedHashGrid):
            c_np = orig_m.hash_grid.kf_centers.detach().cpu().numpy()
            kf_xy_now: List[Tuple[float, float]] = [(float(p[0]), float(p[1])) for p in c_np]
        else:
            kf_xy_now = mesh_kf_xy
        order = keyframe_then_spiral_chunk_order(
            mesh_ncx,
            mesh_ncy,
            mesh_bbox_min,
            mesh_bbox_max,
            keyframe_positions=kf_xy_now,
            fallback_pos=cur_pos,
        )

        t_m0 = time.perf_counter()
        use_sparse = res > 128
        target_mode = "sparse" if use_sparse else "dense"
        any_updated = False

        for cx, cy in order:
            if (
                state.stop_event.is_set()
                or state.reset_event.is_set()
                or state.mesh_dirty_event.is_set()
                or state.sensor_dirty_event.is_set()
                or state.map_io_event.is_set()
            ):
                break

            cinfo = chunk_lookup[(cx, cy)]
            cb_min = cinfo["bbox_min"]
            cb_max = cinfo["bbox_max"]
            m_entry = chunk_mesh_cache.get((cx, cy))
            if (
                not force_eval
                and m_entry is not None
                and m_entry["mode"] == target_mode
                and m_entry["step"] == step
                and m_entry["res"] == res
                and m_entry["iso"] == iso
                and m_entry["clump"] == clump
                and m_entry["mask_unobs"] == mask_unobs
            ):
                continue

            v_entry = chunk_vol_cache.get((cx, cy))
            need_vol = (
                force_eval
                or v_entry is None
                or v_entry["mode"] != target_mode
                or v_entry["step"] != step
                or v_entry["res"] != res
            )

            if use_sparse:
                if need_vol:
                    sparse_out = eval_hash_3d_blocks_knotflow_gpu(
                        model=model,
                        bbox_min=cb_min,
                        bbox_max=cb_max,
                        probe_rays_o=kf_probe_rays_o,
                        probe_rays_d=kf_probe_rays_d,
                        grid_res=res,
                        device=device,
                    )
                    if sparse_out is None:
                        return
                    v_entry = {
                        "mode": "sparse",
                        "sparse": sparse_out,
                        "origin": sparse_out["origin"],
                        "spacing": sparse_out["spacing"],
                        "step": step,
                        "res": res,
                    }
                    chunk_vol_cache[(cx, cy)] = v_entry

                sp = v_entry["sparse"]
                obs_masks = (
                    vis_grid.sample_observed_blocks(
                        sp["blocks"],
                        sp["dims"],
                        sp["spacing"],
                        sp["block_size"],
                        sub_origin=sp["origin"],
                    )
                    if (mask_unobs and step > 0)
                    else None
                )
                verts, norms, regions, indices = run_marching_cubes_blocks_vtk(
                    blocks=sp["blocks"],
                    dims=sp["dims"],
                    origin=sp["origin"],
                    spacing=sp["spacing"],
                    block_size=sp["block_size"],
                    iso_level=iso,
                    clump_isolate=clump,
                    obs_masks=obs_masks,
                )
            else:
                if need_vol:
                    vol_out = eval_hash_3d_volume_gpu(
                        model=model,
                        bbox_min=cb_min,
                        bbox_max=cb_max,
                        grid_res=res,
                        device=device,
                    )
                    if vol_out is None:
                        return
                    v_smooth, v_wide, origin, spacing = vol_out
                    v_entry = {
                        "mode": "dense",
                        "v_smooth": v_smooth,
                        "v_wide": v_wide,
                        "origin": origin,
                        "spacing": spacing,
                        "step": step,
                        "res": res,
                    }
                    chunk_vol_cache[(cx, cy)] = v_entry

                vol_eff = np.clip(
                    v_entry["v_smooth"] - (clump * 0.75) * v_entry["v_wide"],
                    0.0,
                    1.0,
                ).astype(np.float32, copy=False)
                if mask_unobs and step > 0:
                    obs_mask = vis_grid.get_observed_mask_subbox(cb_min, cb_max, vol_eff.shape)
                    vol_eff = vol_eff * obs_mask
                # Zero ONLY global outer bbox walls (not internal chunk seams)
                if cx == 0:
                    vol_eff[0, :, :] = 0.0
                if cx == mesh_ncx - 1:
                    vol_eff[-1, :, :] = 0.0
                if cy == 0:
                    vol_eff[:, 0, :] = 0.0
                if cy == mesh_ncy - 1:
                    vol_eff[:, -1, :] = 0.0
                vol_eff[:, :, 0] = 0.0
                vol_eff[:, :, -1] = 0.0

                verts, norms, regions, indices = run_marching_cubes_vtk(
                    vol_eff,
                    v_entry["origin"],
                    v_entry["spacing"],
                    iso_level=iso,
                )

            densities = eval_mesh_vertex_densities_gpu(
                model=model,
                verts=verts,
                norms=norms,
                spacing=v_entry["spacing"],
                device=device,
            )
            mesh_colors = eval_points_color_gpu(model=model, pts=verts, device=device)
            chunk_mesh_cache[(cx, cy)] = {
                "mode": target_mode,
                "step": step,
                "res": res,
                "iso": iso,
                "clump": clump,
                "mask_unobs": mask_unobs,
                "verts": verts,
                "norms": norms,
                "regions": regions,
                "densities": densities,
                "colors": mesh_colors,
                "indices": indices,
            }
            any_updated = True
            # Publish progressively after each chunk so the viewer fills outward in a spiral
            mesh_ms = (time.perf_counter() - t_m0) * 1000.0
            _publish_combined_chunks(iso=iso, res=res, epoch_float=epoch_float, mesh_ms=mesh_ms)

        if not any_updated and force_eval:
            mesh_ms = (time.perf_counter() - t_m0) * 1000.0
            _publish_combined_chunks(iso=iso, res=res, epoch_float=epoch_float, mesh_ms=mesh_ms)

    def push_render(
        epoch_float: float,
        step: int,
        loss_val: float,
        rps: float,
        status: str,
        append_loss: bool = True,
        total_epochs_override: Optional[int] = None,
    ) -> None:
        nonlocal render_rays_o, render_rays_d, render_grid_shape
        aux_only_dirty = (
            (state.mesh_dirty_event.is_set() or state.unobs_dirty_event.is_set())
            and not state.sensor_dirty_event.is_set()
        )
        if state.mesh_dirty_event.is_set():
            state.mesh_dirty_event.clear()
        if state.unobs_dirty_event.is_set():
            state.unobs_dirty_event.clear()
        if state.sensor_dirty_event.is_set():
            state.sensor_dirty_event.clear()
            with state.lock:
                emin = state.render_elev_min
                emax = state.render_elev_max
                ch = state.render_channels
                spos = list(state.render_pos)
            render_rays_o, render_rays_d, render_grid_shape = build_render_rays(emin, emax, ch, spos)
        with state.lock:
            method = state.render_method
        if not (aux_only_dirty and not append_loss):
            if device.type == "cuda":
                torch.cuda.synchronize()
            t_r0 = time.perf_counter()
            pts, norms, rngs, probs, local_probs = render_cloud_fast_gpu(
                model=model,
                render_rays_o=render_rays_o,
                render_rays_d=render_rays_d,
                grid_shape=render_grid_shape,
                method=method,
                threshold=args.threshold,
                non_return_threshold=args.non_return_threshold,
                batch_size=args.batch_size,
                render_knots=args.render_knots,
            )
            cloud_colors = eval_points_color_gpu(model=model, pts=pts, device=device)
            render_ms = (time.perf_counter() - t_r0) * 1000.0
            state.publish(
                pts=pts,
                norms=norms,
                rngs=rngs,
                probs=probs,
                local_probs=local_probs,
                epoch_float=epoch_float,
                total_epochs=(total_epochs_override if total_epochs_override is not None else args.epochs),
                step=step,
                loss_val=loss_val,
                rays_per_sec=rps,
                render_ms=render_ms,
                status=status,
                append_loss=append_loss,
                colors=cloud_colors,
            )
        push_mesh(epoch_float, step)
        push_unobs(epoch_float)

    # 5. Train directly on the main thread at 100% native GPU speed (or start directly in Loaded view mode)
    orig_model = getattr(model, "_orig_mod", model)
    total_train_steps = max(1, args.epochs * steps_per_epoch)
    use_ctf = (args.model == "hash") and orig_model.coarse_to_fine
    ctf_steps = max(1.0, float(orig_model.ctf_end_frac) * total_train_steps) if args.model == "hash" else 1.0
    if args.model == "hash" and not loaded_start:
        if orig_model.knot_mode == "udf":
            shift_lr_str = f" (coarse UDF knot placer, online={args.udf_online})"
        elif orig_model.shift_hash_grid is not None:
            shift_lr_str = f", lr_shift_hash={args.lr_shift_hash:g}"
        else:
            shift_lr_str = " (shared shift grid)"
        print(
            f"Optimizer LRs: lr_mlp={args.lr_mlp:g}, lr_hash={args.lr_hash:g}{shift_lr_str} "
            f"(proportional cosine -> 5%)\n"
            f"3D Regularization: coarse_to_fine={use_ctf} "
            f"(lvls {orig_model.ctf_start_levels}->{orig_model.hash_grid.n_levels} over {orig_model.ctf_end_frac * 100:.0f}% epochs), "
            f"lambda_curv={orig_model.lambda_curv} ({orig_model.curv_samples} pts/batch), "
            f"lambda_hash_l2={orig_model.lambda_hash_l2} (every {orig_model.reg_every} steps)",
            flush=True,
        )

    def handle_map_io(
        epoch_float_now: float,
        total_epochs_now: int,
        global_step_now: int,
        last_loss_now: float,
    ) -> Optional[str]:
        """Processes pending UI Save Map / Load Map requests safely on the main GPU thread."""
        nonlocal model, orig_model, ray_submap_kfs, data_dir
        nonlocal rays_o, rays_d, hit_ranges, hit_masks, scene_cfg, train_sensor
        nonlocal dataloader, steps_per_epoch, vis_every_steps
        nonlocal mesh_bbox_min, mesh_bbox_max, mesh_chunks, mesh_ncx, mesh_ncy, chunk_lookup
        nonlocal kf_probe_rays_o, kf_probe_rays_d, vis_grid, mesh_library, mesh_kf_xy
        nonlocal total_train_steps, use_ctf, ctf_steps
        nonlocal loaded_epoch_float, loaded_total_epochs, loaded_global_step, loaded_last_loss, loaded_loss_history

        req = state.pop_map_io_request()
        if req is None:
            return None

        op = req.get("op", "")
        try:
            if op == "save":
                if device.type == "cuda":
                    torch.cuda.synchronize()
                orig_m = getattr(model, "_orig_mod", model)
                mode, model_cfg, submap_grid_cfg = extract_model_config(orig_m)
                with state.lock:
                    r_pos = list(state.render_pos)
                    r_emin = float(state.render_elev_min)
                    r_emax = float(state.render_elev_max)
                    r_ch = int(state.render_channels)
                    l_hist = list(state.loss_history)
                bundle: Dict[str, Any] = {
                    "format": LEARNED_MAP_FORMAT,
                    "saved_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "mode": mode,
                    "data_dir": str(data_dir),
                    "s_max": float(args.s_max),
                    "mesh_bbox_min": [float(v) for v in mesh_bbox_min],
                    "mesh_bbox_max": [float(v) for v in mesh_bbox_max],
                    "render_pos": r_pos,
                    "render_elev_min": r_emin,
                    "render_elev_max": r_emax,
                    "render_channels": r_ch,
                    "epoch_float": float(epoch_float_now),
                    "total_epochs": int(total_epochs_now),
                    "global_step": int(global_step_now),
                    "last_loss": float(last_loss_now) if np.isfinite(last_loss_now) else None,
                    "loss_history": l_hist,
                    "model_config": model_cfg,
                    "submap_grid_config": submap_grid_cfg,
                    "model_state_dict": {k: v.detach().cpu() for k, v in orig_m.state_dict().items()},
                    "vis_grid": serialize_vis_grid(vis_grid),
                    "freeze_decoder": bool(args.freeze_decoder),
                }
                out_path = resolve_save_map_path(req.get("name", ""), state.maps_dir)
                atomic_torch_save(bundle, out_path)
                size_mb = out_path.stat().st_size / 1e6
                print(
                    f"[Save Map] Saved {mode} map (ep {epoch_float_now:.2f}) -> {out_path} ({size_mb:.2f} MB)",
                    flush=True,
                )
                state.finish_map_io_request({
                    "ok": True,
                    "path": str(out_path),
                    "name": out_path.name,
                    "size_mb": round(size_mb, 2),
                    "mode": mode,
                })
                return "saved"

            if op == "load":
                raw_path = str(req.get("path", "")).strip()
                load_path = Path(raw_path)
                if not load_path.is_file():
                    cand = state.maps_dir / load_path
                    if cand.is_file():
                        load_path = cand
                if not load_path.is_file():
                    state.finish_map_io_request({"ok": False, "error": f"File not found: {raw_path}"})
                    return None

                if device.type == "cuda":
                    torch.cuda.synchronize()
                ckpt = torch.load(load_path, map_location="cpu", weights_only=False)
                is_full = isinstance(ckpt, dict) and ckpt.get("format") == LEARNED_MAP_FORMAT

                if is_full:
                    b_mode = str(ckpt.get("mode", "hash"))
                    if b_mode == "submap-legacy":
                        state.finish_map_io_request({
                            "ok": False,
                            "error": f"'{load_path.name}' is a legacy submap file; launch with: ./train_live.py --load-map {load_path}",
                        })
                        return None

                    new_model, new_kfs = build_model_from_map_bundle(ckpt, device=device)
                    model = new_model
                    orig_model = new_model
                    ray_submap_kfs = new_kfs
                    args.submap = (b_mode == "ray-submap")
                    args.model = "fourier" if b_mode == "fourier" else "hash"
                    args.freeze_decoder = bool(ckpt.get("freeze_decoder", False))
                    args.s_max = float(orig_model.s_max)

                    saved_dir_str = ckpt.get("data_dir")
                    data_dir_changed = False
                    if saved_dir_str:
                        cand_dir = Path(saved_dir_str)
                        if cand_dir.is_dir() and cand_dir.resolve() != data_dir.resolve():
                            data_dir = cand_dir
                            rays_o, rays_d, hit_ranges, hit_masks, scene_cfg, train_sensor = load_training_data(data_dir)
                            loaded_hit_colors, loaded_color_masks = load_training_colors(data_dir, len(rays_o))
                            dataloader = GPURayBatcher(
                                rays_o=rays_o,
                                rays_d=rays_d,
                                hit_ranges=hit_ranges,
                                hit_masks=hit_masks,
                                hit_colors=loaded_hit_colors,
                                color_masks=loaded_color_masks,
                                batch_size=args.batch_size,
                                shuffle=True,
                                drop_last=True,
                                device=device,
                            )
                            steps_per_epoch = max(1, len(dataloader))
                            vis_every_steps = max(1, int(round(args.vis_every * steps_per_epoch)))
                            mesh_library = load_mesh_library(scene_cfg)
                            data_dir_changed = True

                    if ckpt.get("mesh_bbox_min") is not None and ckpt.get("mesh_bbox_max") is not None:
                        mesh_bbox_min = tuple(float(v) for v in ckpt["mesh_bbox_min"])
                        mesh_bbox_max = tuple(float(v) for v in ckpt["mesh_bbox_max"])
                    else:
                        mesh_bbox_min, mesh_bbox_max = compute_scene_bbox(scene_cfg, args.s_max)

                    if data_dir_changed and ckpt.get("render_pos") is not None:
                        new_rpos = [float(v) for v in ckpt["render_pos"]]
                        args.render_pos = new_rpos
                        with state.lock:
                            state.render_pos = list(new_rpos)
                            state.render_z_const = float(new_rpos[2])
                        state.sensor_dirty_event.set()

                    mesh_chunks, mesh_ncx, mesh_ncy = compute_mesh_chunks(
                        mesh_bbox_min, mesh_bbox_max, args.mesh_chunk_size
                    )
                    chunk_lookup = {(c["cx"], c["cy"]): c for c in mesh_chunks}
                    kf_probe_rays_o, kf_probe_rays_d = build_knotflow_probe_rays(
                        bbox_min=mesh_bbox_min,
                        bbox_max=mesh_bbox_max,
                        render_pos=args.render_pos,
                        device=device,
                    )
                    traj_poses_now = ray_submap_kfs if (args.submap and ray_submap_kfs) else load_trajectory_poses(data_dir, rays_o)
                    mesh_kf_xy = [
                        (float(T_p[0, 3].item()), float(T_p[1, 3].item())) for T_p in traj_poses_now
                    ]

                    vis_grid = restore_vis_grid(
                        vis_data=ckpt.get("vis_grid"),
                        fallback_bbox_min=mesh_bbox_min,
                        fallback_bbox_max=mesh_bbox_max,
                        fallback_s_max=args.s_max,
                        device=device,
                    )
                    if not bool(vis_grid.grid.any().item()):
                        for b_vis in dataloader:
                            vis_grid.update_batch(b_vis["ray_o"], b_vis["ray_d"], b_vis["hit_range"], b_vis["hit_mask"])

                    new_raw_blob = build_raw_train_scans_blob(
                        data_dir=data_dir,
                        rays_o=rays_o,
                        rays_d=rays_d,
                        hit_ranges=hit_ranges,
                        hit_masks=hit_masks,
                        scene_cfg=scene_cfg,
                        keyframe_poses=(ray_submap_kfs if args.submap else None),
                    )
                    state.update_scene(_build_scene_payload(), raw_scans_blob=new_raw_blob, update_raw_scans=True)

                    loaded_epoch_float = float(ckpt.get("epoch_float", args.epochs))
                    loaded_total_epochs = int(ckpt.get("total_epochs", max(1, int(round(loaded_epoch_float)) or args.epochs)))
                    loaded_global_step = max(1, int(ckpt.get("global_step", max(1, int(round(loaded_epoch_float * steps_per_epoch))))))
                    raw_ll = ckpt.get("last_loss", None)
                    loaded_last_loss = float(raw_ll) if raw_ll is not None else float("nan")
                    loaded_loss_history = [float(x) for x in (ckpt.get("loss_history") or [])]
                    mode_tag = b_mode
                else:
                    # Raw state_dict fallback (e.g., --save-checkpoint output)
                    orig_m = getattr(model, "_orig_mod", model)
                    orig_m.load_state_dict(ckpt)
                    orig_m.eval()
                    if not bool(vis_grid.grid.any().item()):
                        for b_vis in dataloader:
                            vis_grid.update_batch(b_vis["ray_o"], b_vis["ray_d"], b_vis["hit_range"], b_vis["hit_mask"])
                    loaded_epoch_float = float(args.epochs)
                    loaded_total_epochs = int(args.epochs)
                    loaded_global_step = max(1, args.epochs * steps_per_epoch)
                    loaded_last_loss = float("nan")
                    loaded_loss_history = []
                    mode_tag = "ray-submap" if args.submap else args.model

                total_train_steps = max(1, args.epochs * steps_per_epoch)
                use_ctf = (args.model == "hash") and orig_model.coarse_to_fine
                ctf_steps = max(1.0, float(orig_model.ctf_end_frac) * total_train_steps) if args.model == "hash" else 1.0

                chunk_vol_cache.clear()
                chunk_mesh_cache.clear()
                with state.lock:
                    state.loss_history = list(loaded_loss_history)
                state.pause_event.clear()
                state.mesh_dirty_event.clear()
                state.unobs_dirty_event.clear()
                state.rerender_event.set()
                print(
                    f"[Load Map] Loaded {mode_tag} map <- {load_path} (ep {loaded_epoch_float:.2f}, data='{data_dir}')",
                    flush=True,
                )
                state.finish_map_io_request({
                    "ok": True,
                    "path": str(load_path),
                    "name": load_path.name,
                    "mode": mode_tag,
                    "epoch_float": loaded_epoch_float,
                    "data_dir": str(data_dir),
                })
                return "loaded"

            state.finish_map_io_request({"ok": False, "error": f"Unknown map I/O op: {op!r}"})
            return None
        except Exception as exc:
            print(f"[Map I/O Error] {op}: {exc}", flush=True)
            state.finish_map_io_request({"ok": False, "error": str(exc)})
            return None

    try:
        while not state.stop_event.is_set():
            restarted = False
            if loaded_start:
                global_step = loaded_global_step
                last_loss = loaded_last_loss
                last_rps = 0.0
                view_epoch_float = loaded_epoch_float
                view_total_epochs = loaded_total_epochs
                view_status = "Loaded"
                with state.lock:
                    state.loss_history = list(loaded_loss_history)
                chunk_vol_cache.clear()
                chunk_mesh_cache.clear()
                state.rerender_event.clear()
                push_render(
                    view_epoch_float,
                    global_step,
                    last_loss,
                    0.0,
                    view_status,
                    append_loss=False,
                    total_epochs_override=view_total_epochs,
                )
                print(
                    f"Loaded map ready! Viewer live at {url} (press R in browser to retrain from scratch, Ctrl+C to exit).",
                    flush=True,
                )
            else:
                optimizer, scheduler, mlp_params = make_optimizer_and_scheduler(
                    model, args, device, total_steps=total_train_steps
                )
                global_step = 0
                ctf_done = False
                last_loss = float("nan")
                last_rps = 0.0
                active_lvls = float(orig_model.hash_grid.n_levels) if args.model == "hash" else 0.0

                with state.lock:
                    state.loss_history.clear()
                vis_grid.reset()
                if args.model == "hash":
                    if orig_model.knot_mode == "udf" and args.udf_online and orig_model.udf_grid is not None:
                        orig_model.udf_grid.clear()
                    if use_ctf:
                        active_lvls = orig_model.set_coarse_to_fine_progress(0.0)
                    else:
                        orig_model.hash_grid.set_active_levels(orig_model.hash_grid.n_levels)
                chunk_vol_cache.clear()
                chunk_mesh_cache.clear()
                push_render(0.0, 0, float("nan"), 0.0, "Untrained", append_loss=False)

                loaded_mid_run = False
                for epoch in range(args.epochs):
                    if device.type == "cuda":
                        torch.cuda.synchronize()
                    epoch_t0 = time.perf_counter()
                    window_t0 = epoch_t0
                    window_rays = 0
                    window_loss_gpu = torch.zeros((), device=device, dtype=torch.float32)
                    window_batches = 0
                    epoch_loss_gpu = torch.zeros((), device=device, dtype=torch.float32)

                    model.train()
                    for batch in dataloader:
                        if state.map_io_event.is_set():
                            io_res = handle_map_io(global_step / steps_per_epoch, args.epochs, global_step, last_loss)
                            if io_res == "loaded":
                                loaded_start = True
                                loaded_mid_run = True
                                break
                            model.train()

                        if state.reset_event.is_set():
                            state.reset_event.clear()
                            state.pause_event.clear()
                            orig_model.reset_weights()
                            print("\n[Reset] Weights re-initialized in-place — restarting from Epoch 0.", flush=True)
                            restarted = True
                            break

                        while state.pause_event.is_set():
                            if state.map_io_event.is_set():
                                io_res = handle_map_io(global_step / steps_per_epoch, args.epochs, global_step, last_loss)
                                if io_res == "loaded":
                                    loaded_start = True
                                    loaded_mid_run = True
                                    break
                            if state.reset_event.is_set():
                                break
                            if state.rerender_event.is_set():
                                state.rerender_event.clear()
                                push_render(global_step / steps_per_epoch, global_step, last_loss, last_rps, "Paused", append_loss=False)
                            time.sleep(0.05)

                        if loaded_mid_run:
                            break

                        if state.reset_event.is_set():
                            state.reset_event.clear()
                            state.pause_event.clear()
                            orig_model.reset_weights()
                            print("\n[Reset] Weights re-initialized in-place — restarting from Epoch 0.", flush=True)
                            restarted = True
                            break

                        ctf_prog = min(1.0, global_step / ctf_steps)
                        if use_ctf and not ctf_done:
                            active_lvls = orig_model.set_coarse_to_fine_progress(ctf_prog)
                            if ctf_prog >= 1.0:
                                ctf_done = True

                        optimizer.zero_grad(set_to_none=True)
                        ray_o = batch["ray_o"]
                        ray_d = batch["ray_d"]
                        hit_range = batch["hit_range"]
                        hit_mask = batch["hit_mask"]

                        # Online visibility tracking (sync-free; dataset is fixed so Epoch 0 covers all rays)
                        if epoch == 0:
                            vis_grid.update_batch(ray_o, ray_d, hit_range, hit_mask)
                            if (
                                args.model == "hash"
                                and orig_model.knot_mode == "udf"
                                and args.udf_online
                                and orig_model.udf_grid is not None
                            ):
                                do_rebuild = ((global_step % 8) == 0) or (global_step == steps_per_epoch - 1)
                                orig_model.udf_grid.update_from_batch(
                                    ray_o, ray_d, hit_range, hit_mask, rebuild=do_rebuild
                                )

                        if args.origin_slide:
                            ray_o, hit_range, _ = vectorized_gpu_origin_slide(
                                ray_o=ray_o,
                                ray_d=ray_d,
                                hit_ranges=hit_range,
                                hit_masks=hit_mask,
                            )

                        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_enabled):
                            if args.model == "hash" and orig_model.knot_mode == "udf" and args.hit_refine_knots > 0:
                                _, _, round_outputs, p_hit = model(
                                    ray_o, ray_d,
                                    hit_range=hit_range, hit_mask=hit_mask,
                                    hit_refine_knots=args.hit_refine_knots,
                                )
                            else:
                                _, _, round_outputs, p_hit = model(ray_o, ray_d)

                        if args.model == "hash":
                            loss = hash_loss_fn(
                                round_outputs=round_outputs,
                                hit_range=hit_range,
                                p_hit=p_hit,
                                hit_mask=hit_mask,
                                lambda_raydrop=args.lambda_raydrop,
                                lambda_sky_cdf=args.lambda_sky_cdf,
                                s_max=args.s_max,
                                unified_crps=not args.no_unified_crps,
                            )
                            if orig_model.use_color and "hit_color" in batch and args.lambda_color > 0.0:
                                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_enabled):
                                    loss_col = compute_3d_color_loss(
                                        model=orig_model,
                                        ray_o=ray_o,
                                        ray_d=ray_d,
                                        hit_range=hit_range,
                                        hit_color=batch["hit_color"],
                                        hit_mask=hit_mask,
                                        color_mask=batch.get("color_mask"),
                                    )
                                loss = loss + float(args.lambda_color) * loss_col
                            if (global_step % orig_model.reg_every) == 0:
                                reg_scale = float(orig_model.reg_every)
                                if orig_model.lambda_curv > 0.0:
                                    curv_eps = orig_model.curv_eps_start + ctf_prog * (
                                        orig_model.curv_eps_end - orig_model.curv_eps_start
                                    )
                                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_enabled):
                                        loss_curv = curv_loss_fn(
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
                        else:
                            loss, _ = sck_loss_fn(
                                round_outputs=round_outputs,
                                hit_range=hit_range,
                                p_hit=p_hit,
                                hit_mask=hit_mask,
                                lambda_raydrop=args.lambda_raydrop,
                                s_max=args.s_max,
                                return_metrics=False,
                            )

                        loss.backward()
                        if args.model == "hash" and mlp_params:
                            torch.nn.utils.clip_grad_norm_(mlp_params, 5.0)
                        optimizer.step()
                        if scheduler is not None:
                            scheduler.step()

                        loss_det = loss.detach()
                        epoch_loss_gpu += loss_det
                        window_loss_gpu += loss_det
                        window_batches += 1
                        window_rays += ray_o.shape[0]
                        global_step += 1

                        if global_step % vis_every_steps == 0 or state.rerender_event.is_set():
                            state.rerender_event.clear()
                            if device.type == "cuda":
                                torch.cuda.synchronize()
                            now = time.perf_counter()
                            last_rps = window_rays / max(now - window_t0, 1e-6)
                            last_loss = (window_loss_gpu / max(1, window_batches)).item()
                            push_render(global_step / steps_per_epoch, global_step, last_loss, last_rps, "Training")

                            if device.type == "cuda":
                                torch.cuda.synchronize()
                            window_t0 = time.perf_counter()
                            window_rays = 0
                            window_loss_gpu.zero_()
                            window_batches = 0

                    if restarted or loaded_mid_run:
                        break

                    if device.type == "cuda":
                        torch.cuda.synchronize()
                    ep_time = time.perf_counter() - epoch_t0
                    ep_loss = (epoch_loss_gpu / steps_per_epoch).item()
                    ep_rps = dataloader.N / max(ep_time, 1e-6)
                    last_loss = ep_loss
                    last_rps = ep_rps
                    lvl_str = f" | lvls {active_lvls:.1f}/{orig_model.hash_grid.n_levels}" if use_ctf else ""
                    print(
                        f"Epoch [{epoch + 1:02d}/{args.epochs:02d}] - "
                        f"Loss: {ep_loss:.6f} | {ep_time:.2f}s ({ep_rps:,.0f} rays/s){lvl_str}",
                        flush=True,
                    )

                if restarted or loaded_mid_run:
                    continue

                view_epoch_float = global_step / steps_per_epoch
                view_total_epochs = int(args.epochs)
                view_status = "Complete"
                push_render(
                    view_epoch_float,
                    global_step,
                    last_loss,
                    last_rps,
                    view_status,
                    append_loss=False,
                    total_epochs_override=view_total_epochs,
                )
                if args.save_checkpoint:
                    orig = getattr(model, "_orig_mod", model)
                    ckpt_path = Path(args.save_checkpoint)
                    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
                    torch.save(orig.state_dict(), ckpt_path)
                    print(f"Saved model weights -> {ckpt_path}", flush=True)
                if args.save_decoder and args.model == "hash":
                    orig = getattr(model, "_orig_mod", model)
                    dec_path = Path(args.save_decoder)
                    dec_path.parent.mkdir(parents=True, exist_ok=True)
                    torch.save(orig.get_decoder_state(), dec_path)
                    dec_kb = dec_path.stat().st_size / 1024.0
                    print(f"Saved portable MLP decoder ({dec_kb:.1f} KB) -> {dec_path}", flush=True)

                if args.exit_on_finish:
                    break

                print(f"Training complete! Viewer still live at {url} (press R in browser to retrain, Ctrl+C to exit).", flush=True)

            while not state.stop_event.is_set():
                if state.map_io_event.is_set():
                    io_res = handle_map_io(view_epoch_float, view_total_epochs, global_step, last_loss)
                    if io_res == "loaded":
                        loaded_start = True
                        global_step = loaded_global_step
                        last_loss = loaded_last_loss
                        last_rps = 0.0
                        view_epoch_float = loaded_epoch_float
                        view_total_epochs = loaded_total_epochs
                        view_status = "Loaded"
                        continue
                if state.reset_event.is_set():
                    state.reset_event.clear()
                    state.pause_event.clear()
                    loaded_start = False
                    orig_model.reset_weights()
                    print("\n[Reset] Weights re-initialized in-place — restarting from Epoch 0.", flush=True)
                    break
                if state.rerender_event.is_set():
                    state.rerender_event.clear()
                    push_render(
                        view_epoch_float,
                        global_step,
                        last_loss,
                        last_rps,
                        view_status,
                        append_loss=False,
                        total_epochs_override=view_total_epochs,
                    )
                time.sleep(0.05)

    except KeyboardInterrupt:
        print("\nShutting down live viewer...", flush=True)
    finally:
        state.stop_event.set()
        server.shutdown()


if __name__ == "__main__":
    main()
