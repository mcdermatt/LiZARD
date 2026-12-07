# LiZARD
Exploring LiDAR-Based Neural Hazard Fields

## TODO:

* break up marching cubes into smaller per scene chunks

* anchor view and look direction wrt nodes, make knots be treated as factors, alowwing online correcton of poses in training data (start with per-chunk `HashSCKNetwork` [Option A]; later optimize by sharing/freezing `cdf_mlp` + `ray_drop_head` across chunks after warmup so new chunks only train `HashGrid3D` [Option B])

* incorporate density into total hashmap visualiztion

* add rgb color channel

* implement **knot-flow-guided coarse-to-fine Marching Cubes** in `train_live.py` (use the learned knot shift network on virtual multi-viewpoint probe rays to discover thin occupied blocks without leaking training data, enabling $O(R^2)$ high-res `256–512+` meshing)

* make online 3D visualization for trainig (alternative to jupyter notebook)

* try instant-ngp hash encoding

* tune network sizes

* view-dependant reflectivity?

* Point-Net Front end-- this vs transformer?

* Switch compact `H=64` MLPs in `HashSCKNetwork` to `tcnn.FullyFusedMLP` (FP16 Tensor Core fused MLP) on Ampere+ GPUs (e.g. RTX 3090, where CUDA toolkit/`nvcc` is available) — ~62% of `HashSCKNetwork` step time is currently spent in the small PyTorch MLPs rather than the Triton hash grid. Note: keep FP32 cast before softmax/Root-CRPS loss, pad batch sizes to multiples of 128, and verify `dL/dx` input-gradient support if also switching `HashGrid3D` to `tcnn`.

* Take advantage of the UKF for new-scan registraiton?

* add view dependant ray drop and glass penetration

## Summary

1. **Exact segment additivity is easy, but it isn't the hard problem.** If $A$ is written as a monotone per-line potential $\Phi(\ell,t)$, you get nonnegativity, monotonicity, $A(\mathbf a,\mathbf a)=0$, additivity and reversal symmetry by construction. No regularization is needed, and the network runs once per ray: every query distance is then closed-form.
2. **None of your three losses touches cross-ray consistency.** The additivity, symmetry and CDF terms each act on points of a single line. A model that satisfies all of them exactly can still give unrelated hazards to the same voxel on two crossing rays. Additivity buys independence from the sensor origin, not independence from direction.
3. **Exact cross-ray consistency is the same thing as being a line integral of a 3D field** (Prop. 2 below). So you have two choices. You can integrate, either numerically or analytically over a basis with closed-form line integrals. Or you can accept approximate consistency, enforced by a regularizer that has to cover 4D line space.
4. **Current direction: the Self-Conditioned Knot CDF (SCK, §0).** A recurrent network places $K$ knots on each ray in $R$ passes (where to look, decided jointly via 3D self-conditioning), and each knot's hazard increment is read from a shared 3D field at that knot (what is there, decided locally). That gives single-pass-style speed ($R$ sequential network calls, no dense sampling) and NeRF-style cross-ray consistency, without an explicit global primitive set: all scene knowledge stays in the network weights.
5. **Alternative: integrate analytically, with Gaussian hazard primitives.** Hazards add, so there is no sorting and no alpha-compositing approximation: Beer–Lambert holds exactly. Every property you listed is guaranteed, and evaluation needs no MLP. This is probably the fastest consistent option, and you can add view-dependence where it's physically motivated (foliage).

---

## 0. Self-Conditioned Knot CDF (SCK): The Proposed Strategy

**Goal.** Given a sensor origin $\mathbf o$ and ray direction $\mathbf d$, directly output a set of spline knots and associated monotonic return probabilities that define the continuous return $\text{CDF}(t)$ along the ray, without dense coarse-to-fine sampling (like PLiNK/NeRF).

### Network Inputs & Outputs (`DeeperSCKNetwork` in `sck_model.py`)

The network iteratively refines $K$ knots along each ray via **self-conditioning**, paired with a dedicated PLiNK-style ray-drop classification head:

```
                              ┌────────────────────────────────────────────────────────┐
                              │               Purely Geometric Inputs                  │
                              │  • Ray Context: (o, d, m = o x d) in R^9               │
                              │  • K Candidate Knot Locations: x_1..x_K in R^3         │
                              └───────────────────────────┬────────────────────────────┘
                                                          │
                                                          ▼
                                              ┌───────────────────────┐
                                              │   DeeperSCKNetwork    │
                                              │  • Ray PE + MLP       │
                                              │    ├──► ray_drop_head │──► p_hit in [0, 1]
                                              │    └──► Residual MLP  │
                                              │  • Knot PE + MLP ─────┤    (K shared knots)
                                              └───────────┬───────────┘
                                                          │
                                                          ▼
                              ┌────────────────────────────────────────────────────────┐
                              │            Per-Knot Outputs: (B, K, 2)                 │
                              │  • Channel 0: Interior knot shift logit u_k            │
                              │  • Channel 1: Interval return logit v_k (default       │
                              │    cdf_mode="softmax") or density logit (legacy mode)  │
                              └───────────────────────────┬────────────────────────────┘
                                                          │
                                                          ▼
                              ┌────────────────────────────────────────────────────────┐
                              │     Gap-Bounded Knot Flow & Monotonic CDF Construction │
                              │  • Endpoints pinned: s_0 = s_min, s_{K-1} = s_max      │
                              │  • Interior shift: |delta s_k| <= min(0.45*gap, d_max) │
                              │  • Updated Knots: s_k^(r+1) = s_k^(r) + delta s_k      │
                              │  • Interval Softmax + Escape Bin (0.0):                │
                              │      w = softmax([v_1..v_{K-1}, 0.0])[:-1]             │
                              │  • Guaranteed Monotone CDF: C_0 = 0, C_k = sum_{j<=k}w │
                              └────────────────────────────────────────────────────────┘
```

1. **Global Ray Context:** Concatenated origin, direction, and Plücker moment $(\mathbf{o}, \mathbf{d}, \mathbf{m} = \mathbf{o} \times \mathbf{d}) \in \mathbb{R}^9$, encoded once per ray via scene-scaled sinusoidal `PositionalEncoding` (10 frequency bands normalized by $s_{\max}$) and a 2-layer MLP (`ray_in`) into $\mathbf{f}_{\text{ray}} \in \mathbb{R}^{H}$.
2. **Dedicated Ray-Drop Head (PLiNK-style):** Evaluates $\mathbf{f}_{\text{ray}}$ through a 2-layer MLP + sigmoid (`ray_drop_head`, initialized with bias `2.0`, ~88% hit prior) to predict hit probability $p_{\text{hit}} \in [0, 1]$, cleanly separating hitting rays from non-returning sky rays.
3. **$K$ Candidate Knots in World Space:**
   $$\mathbf{x}_k = \mathbf{o} + s_k \mathbf{d} \quad \in \mathbb{R}^3$$
   where $s_k \in [s_{\min}, s_{\max}]$ is the distance along the ray, encoded via 10-band sinusoidal positional encoding and `knot_in`, fused with pre-projected $\mathbf{f}_{\text{ray}}$ via split linear layers (`ray_proj` computed once per ray + `knot_proj` per knot), and passed through a residual MLP trunk (`num_hidden_blocks` residual blocks).

*(Note: Prior CDF values are intentionally **not** passed into the network. Only geometric coordinates $\mathbf{x}_k$ are fed into the refinement loop, preventing feedback error accumulation and keeping self-conditioning purely geometric).*

### Output Signature

For a batch of $B$ rays with $K$ candidate knots, the per-knot head (`out_head`) outputs a 2-channel tensor of shape `(B, K, 2)` alongside the per-ray hit probability `p_hit` of shape `(B, 1)`:
- **Channel 0 (`shift`):** Gap-bounded residual displacement for interior knots $k \in \{1, \dots, K-2\}$, with endpoints pinned at $s_{\min}$ and $s_{\max}$ and maximum displacement capped by `max_displacement` (default $d_{\max} = 1.0\text{m}$).
- **Channel 1 (`cdf_mode`):**
  - **Default (`cdf_mode="softmax"`):** Interval return logits $v_1, \dots, v_{K-1}$ for each segment $[s_{k-1}, s_k]$, normalized via softmax together with a fixed `0.0` escape bin logit to produce probability increments $w_k \ge 0$ ($\sum w_k \le 1$). Avoids exponential density saturation and vanishing gradients.
  - **Legacy fallback (`cdf_mode != "softmax"`):** Volumetric density $\lambda_k = \operatorname{softplus}(v_k) \ge 0$ ($\text{m}^{-1}$, bias initialized to `-4.0`), integrated via Beer–Lambert quadrature $\Delta A_k = \lambda_k \cdot \max(s_k - s_{k-1}, 10^{-4})$ and $C_k = 1 - e^{-\sum_{j \le k} \Delta A_j}$.

### Residual Knot Nudging (Self-Conditioned Flow)

Earlier naive approaches parameterized knot placement globally:
1. **Unbounded Softplus Gaps (Failed):** Predicting absolute gaps $\Delta s_k = \operatorname{softplus}(u_k)$ and summing them via $s_k = s_{\min} + \sum \Delta s$ led knots to drift out to $100\text{m}+$. Because LiDAR supervision ends at the obstacle boundary, the network received zero loss gradient for knots that expanded past the scene.
2. **Global Softmax Partition (Failed):** Normalizing gaps via $\Delta s_k = \operatorname{softmax}(u)_k \cdot (s_{\max} - s_{\min})$ mathematically bounded the knots to $[s_{\min}, s_{\max}]$, but introduced an **exponential competitive squeeze**. Because 3D positional coordinate magnitudes naturally increase along the ray ($0.1\text{m} \to 15\text{m}$), the MLP trunk produced higher logits for outer knots. Softmax turned this into an extreme power law: the final few knots absorbed $90\%$ of the distance budget ($13\text{m}$), starving the first $25+$ knots and crushing them into the lower-left corner ($0 \to 1.5\text{m}$) before training even began.
3. **Broken Self-Conditioning (Failed):** Re-generating absolute knot positions from scratch every round meant the network completely discarded the candidate knot coordinates $s^{(r)}$ rather than refining them.

#### The Gap-Bounded Residual Nudging Solution

True Self-Conditioning models knot dynamics as a **gap-bounded residual displacement field** (analogous to optical flow in RAFT):

1. **Initial State (Round 0):** Knots initialize to a clean, uniform metric grid across $[s_{\min}, s_{\max}]$ (default $[0.1\text{m}, 15.0\text{m}]$):
   $$s_k^{(0)} = \operatorname{linspace}(s_{\min}, s_{\max}, K)$$
2. **Pinned Endpoints & Gap-Bounded Local Nudging:** Endpoints stay fixed at $s_0 = s_{\min}$ and $s_{K-1} = s_{\max}$ ($\delta s_0 = \delta s_{K-1} = 0$). For each interior knot $k \in \{1, \dots, K-2\}$, the network queries 3D scene features at $\mathbf{x}_k = \mathbf{o} + s_k^{(r)}\mathbf{d}$ and predicts a shift bounded by $45\%$ of its distance to its nearest neighbor (and by $d_{\max}$):
   $$\text{room}_k = 0.45 \cdot \min\big(s_k^{(r)} - s_{k-1}^{(r)},\; s_{k+1}^{(r)} - s_k^{(r)}\big)$$
   $$\delta s_k = \tanh(u_k) \cdot \min(\text{room}_k,\, d_{\max})$$
3. **Order-Preserving Update (No Sorting Needed):**
   $$s_k^{(r+1)} = s_k^{(r)} + \delta s_k$$
   - Because two adjacent knots can move toward each other by at most $45\% + 45\% = 90\%$ of the gap between them and the boundary knots are pinned, strict monotonicity ($s_{\min} = s_0 < s_1 < \dots < s_{K-1} = s_{\max}$) holds automatically without sorting or clamping, and knots cannot collapse onto each other or drift away from the boundaries.
   - Knots in empty air stay uniformly spaced because they experience zero gradient pulling them away.
   - Knots adjacent to physical obstacle boundaries feel the continuous Root-CRPS gradient and shift toward the step, bracketing the surface transition tightly.
4. **Iterative Refinement (Stop-Gradient Between Rounds):** Round $r+1$ detaches $s^{(r+1)}$ (`s_knots.detach()`) and re-evaluates the 3D positional features at the refined knot locations, iteratively tightening surface transitions.

### Guaranteed Monotonicity by Construction

Monotonicity is never left to the loss function to learn by trial and error. It is guaranteed mathematically:

1. **Strict Knot Ordering ($s_{\min} = s_0 < s_1 < \dots < s_{K-1} = s_{\max}$):**
   Guaranteed directly by pinned endpoints and the $0.45\times$ nearest-neighbor gap bound—knots can never invert, cross, or escape $[s_{\min}, s_{\max}]$.

2. **CDF Monotonicity ($0 = C_0 \le C_1 \le \dots \le C_{K-1} \le 1.0$):**
   - **Default Interval Softmax Mode (`cdf_mode="softmax"`):**
     $$w_{1 \dots K-1} = \operatorname{softmax}\big([v_1, \dots, v_{K-1},\; 0.0]\big)_{1 \dots K-1}, \qquad C_0 = 0, \quad C_k = \sum_{j=1}^{k} w_j$$
     - **Monotonicity & Bounds:** Because $w_j \ge 0$ and $\sum_{j=1}^{K-1} w_j \le 1$, $C_k$ is strictly non-decreasing and bounded in $[0, 1]$.
     - **Escape Bin for Non-Returns / Partial Transmission:** The fixed `0.0` escape logit absorbs probability mass for rays that transmit past $s_{\max}$ without returning, while the dedicated `ray_drop_head` explicitly predicts $p_{\text{hit}}$.
   - **Legacy Hazard Integration Mode (`cdf_mode != "softmax"`):**
     $$\Delta A_k = \lambda_k \cdot \max(s_k - s_{k-1}, 10^{-4}) \ge 0, \qquad C_k = 1 - e^{-\sum_{j \le k} \Delta A_j}$$
     Preserves Beer–Lambert physical quadrature and avoids double-counting when knots cluster ($\Delta s_k \to 0 \implies \Delta A_k \to 0$).

### Loss, Training & Inference

- **Exact Grid-Free Analytic Loss (`exact_continuous_cdf_loss` / `compute_sck_loss`):**
  - Instead of resampling onto a discrete range grid, the piecewise-linear spline CDF is integrated analytically in closed form against the exact LiDAR step target $\mathbf{1}_{t \ge r^*}$ (inserting $(r^*, F(r^*))$ into the knot list).
  - Computes exact continuous L1 (Wasserstein-1 via trapezoids, logged as a metric) and exact continuous L2 (CRPS via piecewise-quadratic integration).
  - **Root-CRPS Objective:** In grid-free mode, each round optimizes **Root-CRPS** ($\sqrt{\mathcal{L}_{\text{CRPS}} + 10^{-6}}$) masked strictly to hitting rays (`hit_mask > 0`), with geometric round weights $w_r = 0.5^{R - 1 - r}$ (RAFT-style). L1 is intentionally excluded from the gradient because Wasserstein-1 causes the model to skip semi-transparent surfaces.
  - **Ray-Drop Supervision:** Binary cross-entropy on `p_hit` vs. `hit_mask`, weighted by `lambda_raydrop`.
  - *(A discrete-grid fallback mode evaluating weighted L1 + L2 against `gt_cdf` on `eval_grid` is also retained when `hit_range` is not supplied).*
- **Identical Starting State at Train & Render Time:**
  - **Round 0:** Knots always start uniformly spaced on $[s_{\min}, s_{\max}]$.
  - **Rounds $1 \dots R$:** The network refines knot positions and CDF values (default $R = 2$ in `DeeperSCKNetwork`, typically $R = 2\text{--}3$).
- **Point Cloud Synthesis (`generate_point_cloud_from_network`):**
  - Prunes rays whose predicted non-return probability $1 - p_{\text{hit}}$ exceeds `non_return_threshold` (default `0.5`).
  - Inverts the piecewise-linear CDF via `torch.searchsorted` using either `"threshold"` (median/quantile depth where $C(s^*) = \tau$, default `0.5`) or `"sample"` (stochastic inverse-CDF sampling $u \sim \mathcal{U}[0, 1]$, dropping rays with $u > C_{\max}$), then projects $\mathbf{p} = \mathbf{o} + s^*\mathbf{d}$.

### Why Grounding in World XYZ Enforces Multi-View Consistency

- **In Ray-Space:** Two rays from different sensor poses $\mathbf{o}_A$ and $\mathbf{o}_B$ that hit the same obstacle have completely different $(\mathbf{o}, \mathbf{d})$ and different scalar distances $s_A \ne s_B$. Ray space alone provides no coordinate system to recognize they observe the same obstacle.
- **In World XYZ:** Both rays intersect at the **exact same 3D coordinate**:
  $$\mathbf{x} = \mathbf{o}_A + s_A \mathbf{d}_A = \mathbf{o}_B + s_B \mathbf{d}_B \quad \in \mathbb{R}^3$$
- **Consistency by Construction:** By feeding the 3D location $\mathbf{x}_k \in \mathbb{R}^3$ into the self-conditioning loop, all viewpoints query the same shared spatial encoder in world metric space. Furthermore, empty space along one view directly carves false returns from crossing views.

### Origin-Sliding Data Augmentation (`vectorized_gpu_origin_slide`)

Along any hitting ray whose return occurs at distance $r^*$, the line segment $[0, r^*)$ is empty space ($\text{CDF} = 0, T = 1$).

During training (optional via `augment_origin_slide=True`), hitting rays are stochastically augmented (default `prob=0.5`) by sliding the sensor forward along the ray by $\Delta \sim \mathcal{U}[0, \text{max\_slide} \cdot r^*]$ (default `max_slide=0.7`):
$$\mathbf{o}' = \mathbf{o} + \Delta \cdot \mathbf{d}, \qquad \mathbf{d}' = \mathbf{d}, \qquad r' = r^* - \Delta$$

- **Plücker Invariance:** The Plücker coordinates $(\mathbf{d}, \mathbf{m})$ of the infinite line are invariant under this translation because $(\Delta \mathbf{d}) \times \mathbf{d} = 0$.
- **Exact CDF Shift:** The obstacle is now at distance $r' = r^* - \Delta$, and the ground-truth CDF shifts identically:
  $$\text{CDF}_{\mathbf{o}'}(t) = \text{CDF}_{\mathbf{o}}(t + \Delta)$$
- **Near-Field Generalization:** Allows the network to learn near-field, mid-range, and far-field obstacle CDFs from the same physical ray directly on GPU without collecting new scans or running extra collision tests.

### Hash-Grid SCK Implementation (`hash_sck_model.py`)

A second, self-contained Instant-NGP-style implementation (`HashSCKNetwork` + `HashGrid3D`) is provided in `hash_sck_model.py`:
- **Fused Triton 3D Multi-Resolution Hash Grid (`HashGrid3D`):** Moves scene capacity into a 12-level 3D spatial hash table (`~6.3 MB` at `log2_hashmap_size=16`, `n_features=2`), shrinking the per-knot decoder to `hidden_dim=64` (~36k MLP params). Computes exact forward lookups and backward gradients for **both** hash table entries (`dL/dtable`) and 3D coordinates (`dL/dx`) in fused Triton kernels, with automatic fallback to `tinycudann` (if installed) or pure PyTorch.
- **Architectural Refinements:** Uses origin-invariant Plücker ray features $(\mathbf{d}, \mathbf{m})$, evaluates the CDF head at **shifted interval midpoints** (with optional pure-3D readout `local_cdf=True` and $\log(\Delta s_k)$ width bias in softmax mode), grounds `ray_drop_head` in pooled 3D midpoint features, and adds sky empty-space carving (`lambda_sky_cdf`) with a zero-sync GPU training loop (`train_hash_sck_model`).

### Loop-Closure-Ready Keyframe Submaps & Frozen Shared MLP Decoder (`KeyframeRoutedHashGrid`)

A single global hash grid lives in fixed world coordinates and cannot be rigidly deformed when a SLAM backend adjusts trajectory poses after loop closure. Conversely, naive independent submap chunks (`--submap-legacy`) duplicate every 30 m LiDAR ray 2.5–6× across overlapping bounding boxes and introduce Beer–Lambert handoff seams at chunk edges.

To get **global-cube speed & quality**, **multi-return PLiNK volumetric physics**, and **exact rigid SE(3) loop-closure adjustability** simultaneously, LiZARD (`--submap` in `train_live.py`, `KeyframeRoutedHashGrid` in `hash_sck_model.py`) combines two ideas inspired by SHINE-Mapping and PIN-SLAM:

1. **Adjustable Keyframe-Anchored Local Hash Grids (`T_world_from_kf[k]`):**
   - Trajectory keyframes (spaced by `--submap-spawn-dist`, default `18 m`) each own a compact, L2-cache-friendly local `HashGrid3D` (`--submap-hashmap-log2`, default `2^15`, covering `[-bound, +bound]^3` in that keyframe’s local coordinate frame).
   - Instead of clipping and duplicating rays per chunk, **all keyframes train simultaneously by ray** (1× rays/epoch). Along each ray, every 3D knot $\mathbf{x}_{\text{mid}}$ is routed to its nearest keyframe $k = \arg\min_j \|\mathbf{x}_{\text{mid}} - \mathbf{c}_j\|$ (hard Voronoi, or optional smooth Top-2 cosine blending within `--submap-blend` meters of the bisector), transformed into that keyframe’s local frame via $\mathbf{x}_{\text{loc}} = \mathbf{T}_{k \leftarrow w}\,\mathbf{x}_{\text{mid}}$, and looked up in submap $k$’s local hash table.
   - Because all submaps integrate along one continuous Beer–Lambert ray with gradients flowing directly into whichever keyframe grid each knot touches, chunk-boundary seam artifacts disappear.
   - **Rigid Loop Closure (`update_keyframe_pose`):** When pose-graph optimization shifts or rotates keyframe $k$ to $\mathbf{T}_{w \leftarrow k}^{\prime}$, updating `T_world_from_kf[k]` rigidly moves submap $k$’s entire volumetric field with zero retraining.

2. **Pretrained, Frozen, Strictly SE(3)-Invariant Shared MLP Decoder (`--coord-free`, `--load-decoder`, `--freeze-decoder`):**
   - Dropping raw world coordinates $\mathbf{x}_{\text{mid}}$ from `cdf_mlp` (`use_coords_in_cdf=False`) turns the tiny ~27 KB decoder (`cdf_mlp` + `cdf_out` + $\Delta C$-pooled `ray_drop_head`) into a **coordinate-free volumetric LiDAR codec** mapping local hash features directly to physical extinction $\lambda(\mathbf{x}) = \exp(\operatorname{clamp}(z, -10, 5)) \in [4.5\times 10^{-5}, 148.4]\,\text{m}^{-1}$.
   - Because physical extinction $\lambda(\mathbf{x})$ (open air vs. porous foliage/glass vs. solid walls) is strictly invariant to SE(3) rigid transforms and additive under Beer–Lambert integration $C(s) = 1 - \exp(-\int_0^s \lambda(\mathbf{x}(t))\,dt)$, we can **pretrain this single ~27 KB decoder offline on one scene** (e.g., `data/`, ~30 s), discard that scene’s hash grid, and **freeze the MLP 100%** while learning fresh keyframe hash grids on brand-new environments.
   - **Benefits of freezing the shared MLP:**
     - **Exact SE(3) Loop-Closure Invariance:** Verified numerically — rigidly shifting/rotating a keyframe by `58 m + 35°` reproduces identical densities to floating-point precision (`max |Δλ| = 2.85e-5`).
     - **Zero Catastrophic Forgetting & Unified Seam Calibration:** Updating keyframe $k$’s hash table never alters the decoder weights used by earlier keyframes, and adjacent keyframes share the exact same density scale across Voronoi boundaries.
     - **Compact Map Footprint (< Raw Scans):** Combined with `float16` `CoarseUDFGrid` compaction (freeing temporary `hit_counts` after build) and `2^14–2^15` per-keyframe hash tables, the full 6-keyframe loop-closure-ready map takes **`~9.9–14.6 MB` (`fp16`)** — smaller than the `35.7 MB` raw float32 XYZ training points and 8–12× smaller than the `119.4 MB` `.npz` scan file on disk.

#### Empirical Results (`data_forest_trail`, 29 Held-Out Novel Poses, 8 Epochs, GTX 1650 4 GB)

| Mode (all `K_eval=128`, 8 ep) | Loop Closure | Map (`fp16` w/ `udf=384`) | Speed | Peak VRAM | C-l1 (cm ↓) | F@10 (↑) | F@20 (↑) | W1 (cm ↓) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Single Global Cube *(Joint MLP)* | No | ~18 MB | 168k/s | 620 MiB | 18.74 | 46.43% | 72.35% | 218.9 |
| Legacy Chunk-by-Chunk 6-Submap *(Frozen)* | Yes | ~176 MB* | ~58 s/ep | 800 MiB | 22.43 | 39.09% | 69.71% | 266.1 |
| **Ray-Routed 6-KF (`2^17`, Frozen MLP)** | **Yes** | ~43 MB | 103k/s | 752 MiB | **18.52** | **47.13%** | **73.12%** | **213.6** |
| **Ray-Routed 6-KF (`2^16`, Frozen MLP)** | **Yes** | ~24 MB | 135k/s | 571 MiB | **18.84** | **45.92%** | **72.63%** | **214.5** |
| **Ray-Routed 6-KF (`2^15`, Frozen MLP)** *(default)* | **Yes** | **~14.6 MB** | **158k/s** | **482 MiB** | **19.30** | **44.03%** | **71.77%** | **216.9** |
| **Ray-Routed 6-KF (`2^14`, Frozen MLP)** *(ultra-compact)* | **Yes** | **~9.9 MB** | **173k/s** | **438 MiB** | **19.93** | **41.57%** | **70.62%** | **220.2** |

*(\*Legacy `--submap-legacy` used 6 separate dense `fp32+int32` UDF grids; `pretrained_decoder.pt` was trained for 6 epochs on the completely separate `data/` forest scene. A frozen random MLP control degraded to `26.24 cm` C-l1 / `28.45%` F@10, confirming that offline pretraining learns a transferable volumetric LiDAR codec.)*

#### Usage (`train_live.py`)

```bash
# 1. Pretrain a portable SE(3)-invariant MLP decoder (~27 KB) once on any training scene:
python train_live.py --data-dir data --coord-free --epochs 6 --compile \
  --no-browser --exit-on-finish --save-decoder pretrained_decoder.pt

# 2. Train simultaneous ray-routed keyframe submaps with the frozen shared decoder:
python train_live.py --data-dir data_forest_trail --submap \
  --udf-res 384 --load-decoder pretrained_decoder.pt --freeze-decoder \
  --compile --epochs 8 --show-train-scans
```

*(Pass `--submap-hashmap-log2 14` for ultra-compact `~9.9 MB` / `173k rays/s`, or `16` for `18.84 cm` C-l1. Press **`T`** in the viewer to toggle raw training scans, trajectory, and keyframe pose markers.)*

### Unified Map & Ray Queries for Robotics: Free Global Volumetric Map + Fast Ray Queries (Paper Notes)

Because `HashSCKNetwork` (`local_cdf=True`) decouples **Stage A ("where to look" — ray-conditioned knot placement)** from **Stage B ("what is there" — purely 3D-local `hash_grid(x) -> cdf_mlp -> cdf_out`)**, a single trained model provides **two complementary representations out of the box**:

1. **Direct Global Volumetric Map (No LiDAR Projection Model or Viewpoint Stitching Needed):**
   - Query any 3D coordinate $\mathbf{x} \in \mathbb{R}^3$ directly in $O(1)$ without casting rays, synthesizing novel LiDAR scans, or fusing clouds into an OctoMap/TSDF.
   - **Motion Planning & Collision Checking:** Batch-evaluate hazard along candidate robot trajectories or swept footprints in ~1 ms on GPU.
   - **Continuous Soft-Obstacle Traversability:** Distinguishes solid walls ($\lambda \gg 10$), dense trunks/pillars ($\lambda \approx 1$), passable porous foliage/grass ($\lambda \approx 0.1$), and open air ($\lambda \approx 0$).
   - **Instant Global Meshing / Costmaps:** Evaluate the 3D field on a voxel grid and run Marching Cubes (`vtkFlyingEdges3D` in `train_live.py`) in ~20–30 ms for a full view-independent 3D scene mesh.
2. **Fast Sensor-Frame Probabilistic Ray Queries (When a Sensor Model *Is* Needed):**
   - Retains 2-pass self-conditioned ray CDF evaluation (no dense 100+ sample coarse-to-fine marching like PLiNK/NeRF) for **LiDAR localization / pose registration**, **scan likelihood scoring**, and **active exploration / visibility prediction**.
3. **Practical Notes for Downstream Robotics Deployment:**
   - **Calibrated Physical Units:** Use `--cdf-mode hazard` when querying $\lambda(\mathbf{x})$ directly as physical extinction ($\text{m}^{-1}$, so $1 - e^{-\lambda(\mathbf{x})\Delta s}$ is calibrated return/collision probability); in `softmax` mode, raw logits are unnormalized log-ratios relative to the escape bin and require rescaling for visualization/thresholding.
   - **Observed Free vs. Unobserved Space:** Neural hash grids have an unsupervised prior in blind cones and occlusion shadows; pairing the hash grid with a lightweight 3D visitation/ray-count bitmask separates *known-free* (safe) from *unobserved* (explore cautiously).
4. **Knot-Flow-Guided Coarse-to-Fine Surface Extraction (Model-Only $O(R^2)$ Meshing):**
   - **The Density-Field Coarse-to-Fine Problem:** Dense uniform Marching Cubes scales as $O(R^3)$ (intractable at cm-level resolution over 20m+ scenes). Unlike an SDF ($|\nabla f|\le 1$), a density/hazard field gives no distance bound in empty air—so a standard coarse grid (`R=64–96`) can step cleanly over thin structures (`6 cm` window panes, open doors, `12 cm` tree branches) and prune them. Meanwhile, seeding active blocks from training LiDAR points is self-referential (leaking data rather than visualizing the learned representation), and Instant-NGP's keyless colliding hash table cannot directly report which 3D regions are empty.
   - **The SCK-Native Solution (100% Learned-Model-Driven):** Because `HashSCKNetwork` explicitly learns a **self-conditioned knot flow** ("where surfaces live") coupled with a local 3D hazard field ("what is there"), we can use the model's own knot flow to discover occupied blocks before fine meshing:
     1. Cast a lightweight batch of virtual probe rays (~15–30k rays, ~20–50 ms on GPU in `no_grad`) from multiple realistic interior/orbit viewpoints (or bidirectional sweeps) so both sides of walls/trunks are observed and Plücker features $(\mathbf{d}, \mathbf{m})$ remain in-distribution.
     2. Mark coarse blocks active wherever shifted knot intervals carry significant predicted CDF mass ($\Delta C_k = C_k - C_{k-1} > \tau$ at $\mathbf{x}_{\text{mid}} = \mathbf{o} + s_{\text{mid}}\mathbf{d}$), unioned with a cheap coarse 3D field pass (`R=64`, ~15 ms) + 1-block dilation.
     3. Evaluate the fine-resolution 3D field (`R=256–512+`) and run Marching Cubes **only** on the ~1–5% active blocks, reducing meshing time & memory from $O(R^3)$ to $O(R^2)$ without touching training data.
   - **Implementation Details:** Upsample the wide Difference-of-Gaussians blur (`v_wide`) from the coarse grid to avoid large per-block halo padding, and weld shared block-boundary vertices (`vtkCleanPolyData`) before connected-component clump filtering (`vtkPolyDataConnectivityFilter`).

### Synthetic Data Pipeline (`synthetic_data_generation_utils.py`)

A modular simulation utility is implemented in `synthetic_data_generation_utils.py` to evaluate SCK:
- **`LidarProjectionModel`**: Configurable vertical detectors (e.g. 16, 32, 64), elevation/azimuth bounds, and range limits.
- **`Scene` Primitives**: `Box` (axis-aligned or oriented), `Sphere`, and `Cylinder` primitives with user-specified volumetric return density per meter $\lambda$.
- **Volumetric Penetration**: Rays entering porous objects (e.g. tree canopies / low-density spheres) penetrate into the volume with depths sampled from the truncated exponential distribution $s \sim \lambda e^{-\lambda s}$, while solid surfaces ($\lambda \ge 100$) return near the boundary.
- **`generate_point_cloud` & `generate_multiview_dataset`**: Traces rays with exact Beer–Lambert transmittance across multiple surfaces, supports `return_misses=True` for `hit_mask` supervision, and exports rays $(\mathbf{o}, \mathbf{d})$, Plücker vectors $(\mathbf{d}, \mathbf{m})$, point clouds, `sensor_poses`, and optional ground-truth continuous $\text{CDF}(t)$ values (`query_cdf_along_ray`).
---

## 1. What additivity actually gives you

**Prop. 1 (additivity means a per-line potential).** Assume $A\ge 0$ is continuous and additive on ordered collinear triples. For each line $\ell$, pick a reference point $\mathbf r_\ell$ and arc-length coordinate $t$, and set $\Phi(\ell,t)=\pm A(\mathbf r_\ell,\mathbf x(t))$, signed by side. Then

$$A(\mathbf a,\mathbf b)=\big|\Phi(\ell,t_b)-\Phi(\ell,t_a)\big|,$$

with $\Phi(\ell,\cdot)$ nondecreasing. If $\Phi$ is differentiable in $t$, the implied hazard

$$\hat\lambda(\mathbf x,\mathbf d) := \partial_t\Phi(\ell(\mathbf x,\mathbf d),t)\big|_{t=\mathbf x\cdot\mathbf d}$$

gives $A(\mathbf a,\mathbf b)=\int_{\mathbf a}^{\mathbf b}\hat\lambda(\mathbf p,\hat{\mathbf d})\,d\ell$. This is just the fundamental theorem of calculus on each line. More generally $\Phi$ is a monotone function of bounded variation, so $d\Phi$ can include atoms: perfectly sharp partial reflectors.

Consequences:

- **The additive models are exactly the direction-dependent 5D hazard fields $\hat\lambda(\mathbf x,\pm\mathbf d)$ written through their per-line antiderivatives.** Origin-independence is automatic, because the origin only moves along the line. What's missing is direction-independence.
- Your loss $\mathcal L_{\text{add}}$ spends network capacity learning a functional equation that can be built into the architecture for free.
- **Distinct lines share at most one point, so no two segments on different lines overlap.** "Overlapping rays" in the LiDAR sense means nearby lines crossing the same neighbourhood. Consistency between them is a condition on derivatives, not on segments.

AutoInt (Lindell, Martel & Wetzstein, CVPR 2021) is exactly this construction for volume rendering. It trains a ray-conditioned antiderivative network and differentiates it to get the integrand, and it inherits the same lack of consistency across rays. Light Field Networks (Sitzmann et al., NeurIPS 2021) is the single-evaluation, Plücker-coordinate version and notes the same issue.

### Exact intra-line architecture (no seam)

Use Plücker coordinates $(\mathbf d,\mathbf m=\mathbf o\times\mathbf d)$. An unoriented line is the equivalence $(\mathbf d,\mathbf m)\sim(-\mathbf d,-\mathbf m)$, and $t=\mathbf x\cdot\mathbf d$ flips sign with it.

- Don't canonicalize by hemisphere. Any hemisphere boundary is a great circle, which crosses the horizontal plane, and horizontal is where most LiDAR rays are.
- Instead, feed in the invariant features $\mathbf d\mathbf d^\top,\ \mathbf m\mathbf m^\top,\ \mathbf d\mathbf m^\top$. These are continuous and determine the line uniquely.
- Predict invariant weights $w_k\ge0$, widths $\tau_k>0$ and **3D anchors $\mathbf c_k$**, then set $\mu_k=\mathbf c_k\cdot\mathbf d$, which flips sign with the orientation.

$$\Phi(\ell,t)=\sum_{k=1}^K w_k(\ell)\,\sigma\!\Big(\tfrac{t-\mu_k(\ell)}{\tau_k(\ell)}\Big),\qquad A(\mathbf a,\mathbf b)=|\Phi(t_b)-\Phi(t_a)|$$

Because $\sigma(-z)=1-\sigma(z)$, $A$ is exactly invariant under reversal. The rational-quadratic monotone splines of Durkan et al. (2019) are a more flexible alternative to the logistic mixture.

| Property | This architecture | Your $\lvert\mathbf b-\mathbf a\rvert\,\mathrm{softplus}(f)$ with losses |
|---|---|---|
| $A\ge0$ | exact | exact |
| $A(\mathbf a,\mathbf a)=0$ | exact | exact |
| Monotone along a ray | exact | approximate |
| Segment additivity | exact | approximate |
| Reversal symmetry | exact | approximate |
| Multimodal / partial transparency | yes (up to $K$ modes per line) | yes |
| Network evaluations per ray | **1** (all $s$ queries closed-form) | one per query |
| **Cross-ray consistency** | **not guaranteed** | **not guaranteed** |

---

## 2. Cross-ray consistency: the real constraint

**Prop. 2 (consistency means an X-ray transform).** Under Prop. 1, $\hat\lambda(\mathbf x,\mathbf d)$ is independent of $\mathbf d$ for all $\mathbf x,\mathbf d$ **if and only if** $A=\mathcal X\lambda$, the segment X-ray transform of a 3D field $\lambda$. Equivalently, the full-line integrals $u(\ell)$ satisfy **John's ultrahyperbolic equation** (F. John, 1938). Parameterize lines as $\{(x_1+ty_1,\,x_2+ty_2,\,t)\}$; then

$$u_{x_1y_2}-u_{x_2y_1}=0.$$

So "exact additivity, exact consistency, and no integration" is only possible when $\lambda$ comes from a class whose X-ray transform is closed-form. There is no general escape.

**Why this matters more for LiDAR than it looks.** Lines in $\mathbb R^3$ form a 4D manifold. Each scan, with motion ignored, is the 2D bundle of lines through one origin. Training data is therefore a union of 2D sheets in 4D line space, and a novel pose is a different sheet. A ray-space network's prediction there depends entirely on its inductive bias. The 3D-field assumption is exactly the bias that fills in the missing dimensions, and it's what makes novel-pose prediction and registration meaningful.

### No-go for scalar potentials

Suppose $A(\mathbf a,\mathbf b)=F(\mathbf b)-F(\mathbf a)$ for arbitrary $\mathbf a,\mathbf b$. That is path-independent and antisymmetric, so nonnegativity plus symmetry force $A\equiv0$. Taking $|F(\mathbf b)-F(\mathbf a)|$ instead gives $\hat\lambda=|\nabla F\cdot\mathbf d|$, which vanishes in directions orthogonal to $\nabla F$: a sheet-like anisotropic medium, not an isotropic one. An arc-length integral of a scalar field is path-dependent, so no 3D potential exists.

### The tension: additivity vs. nonnegativity

- Additivity needs the integrand to be a **linear** functional of the parameters. For example, a Fourier field with integrated (sinc) encodings, as in mip-NeRF's IPE, plus a *linear* decoder is exactly additive.
- Nonnegativity normally comes from a **nonlinearity** (softplus), and that breaks the closed form.

The way out is a **nonnegative basis with nonnegative coefficients and closed-form line integrals**:

| Basis | Line integral | Cost per ray |
|---|---|---|
| Anisotropic Gaussians | erf (closed form) | $O(K_\text{ray})$ |
| Kaiser–Bessel "blobs" (Lewitt, 1990 CT literature) | closed form, compact support | $O(K_\text{ray})$, easy to cull |
| Trilinear / B-spline grids with nonneg vertex values | piecewise cubic, exact per cell | $O(\text{cells crossed})$ (DDA) |
| $\lambda=\lvert\sum_k c_k e^{i\mathbf k\cdot\mathbf x}\rvert^2$ | closed form | $O(K^2)$ |
| ReLU MLP | exact between breakpoints | $O(\text{linear regions crossed})$, impractical |

A multiresolution hash grid with a linear nonnegative readout also integrates exactly, but the cost scales with the number of finest-level cells crossed. That's no better than quadrature.

### Multi-origin derivative consistency (a soft regularizer for ray-space models)

Consider a point $\mathbf p$ observed from two origins $\mathbf o_1,\mathbf o_2$.

**Reversal symmetry does not couple the rays.** $A(\mathbf o_1,\mathbf p)=A(\mathbf p,\mathbf o_1)$ and $A(\mathbf o_2,\mathbf p)=A(\mathbf p,\mathbf o_2)$ are each intra-line identities. They contain no cross-line information, and the Plücker/mixture architecture already satisfies them exactly.

**The longitudinal derivative does.** For a consistent field, $A(\mathbf o,\mathbf p)=L\int_0^1\lambda(\mathbf o+t(\mathbf p-\mathbf o))\,dt$ with $L=|\mathbf p-\mathbf o|$ and $\hat{\mathbf d}=(\mathbf p-\mathbf o)/L$. Then

$$\nabla_{\mathbf p}A(\mathbf o,\mathbf p)=\hat{\mathbf d}\!\int_0^1\!\lambda\,dt+L\!\int_0^1\! t\,\nabla\lambda\,dt,$$

and integrating by parts gives

$$\hat{\mathbf d}\cdot\nabla_{\mathbf p}A(\mathbf o,\mathbf p)=\lambda(\mathbf p).$$

The longitudinal component is local: it is independent of the origin and of the path. The transverse component is a path-weighted integral of $\nabla\lambda$, so it is not a local constraint. Consistency at $\mathbf p$ therefore requires

$$\hat\lambda(\mathbf p,\hat{\mathbf d}_1)=\hat{\mathbf d}_1\cdot\nabla_{\mathbf p}A(\mathbf o_1,\mathbf p)\;\overset{!}{=}\;\hat{\mathbf d}_2\cdot\nabla_{\mathbf p}A(\mathbf o_2,\mathbf p)=\hat\lambda(\mathbf p,\hat{\mathbf d}_2).$$

This is $\mathcal L_{\text{iso}}$ restricted to directions that come from real sensor origins. With the mixture architecture, $\hat\lambda=\sum_k w_k\,\sigma'(\cdot)/\tau_k$ is closed-form, so no autodiff is needed and each origin costs one network evaluation.

**Loss:**

$$\mathcal L_{\text{pair}}=\mathbb E_{\mathbf x}\,\operatorname{Var}_{j\in\mathcal O(\mathbf x)}\big[\,g(\hat\lambda(\mathbf x,\hat{\mathbf d}_j))\big],\qquad g(\lambda)=1-e^{-\lambda\delta}$$

- **Points $\mathbf x$:** sample along real training rays, in both free space and near returns. Free space is where "ghost" hazard on one ray contradicts a clear view on another.
- **Origins $\mathcal O(\mathbf x)$:** any training sensor origins. The line $\mathbf o_j\to\mathbf x$ need not be a measured ray, because the model can be evaluated on any line.
- **Occlusion-agnostic:** $\hat\lambda(\mathbf x,\cdot)$ is local, so the constraint holds even when $\mathbf x$ is hidden from $\mathbf o_j$. This carries information from scans that see $\mathbf x$ into scans that don't. Equating cumulative $A$ would wrongly require equal occlusion.
- **Bounded comparison:** $g$ compares local opacity over a length $\delta$ rather than raw $\lambda$, so hard surfaces with very large $\lambda$ don't dominate.
- **Cost:** about $|\mathcal O|$ extra cheap network evaluations per regularization point.

**Limits:**

1. It only enforces consistency among the training directions at each point. Directions from novel poses are still unconstrained, so mix in random $\hat{\mathbf d}\sim S^2$ (the E4 trade-off).
2. Exact equality forbids real anisotropy, such as grazing-angle effects or foliage via the G-function. Either allow a low-order even-SH deviation, or weight the penalty so near-parallel directions count more than very different ones.
3. It is a soft constraint that makes a ray-space model approximately a 3D field. The Gaussian field (§3) satisfies it exactly. Evaluate it as rung 2.3 of the model ladder (E2).

### Parameterization matters: Plücker vs. endpoint models

The claim that "lines through the same point from different origins are far apart in input space" holds for the Plücker model $\Phi(\ell,t)$, not for an endpoint model $A_\theta(\mathbf a,\mathbf b)$. In the endpoint model, rays from $\mathbf o_1$ and $\mathbf o_2$ to $\mathbf p$ share half their input ($\mathbf a=\mathbf p$), and a shared 3D hash encoding $h(\mathbf p)$ gives the network a natural place to store what is at $\mathbf p$.

**Reversal symmetry still does not force derivative agreement.** Any even, direction-dependent field $\lambda(\mathbf x,\mathbf d)=\lambda(\mathbf x,-\mathbf d)$ yields $A(\mathbf a,\mathbf b)=\int_{\mathbf a}^{\mathbf b}\lambda(\mathbf x,\hat{\mathbf d})\,d\ell$, which is exactly symmetric, additive, nonnegative and zero on zero-length segments, yet gives arbitrarily different hazards at $\mathbf p$ from different origins. Symmetry only ties $\lambda(\mathbf p,\mathbf d)$ to $\lambda(\mathbf p,-\mathbf d)$, i.e. origins collinear with $\mathbf p$ on opposite sides.

In endpoint form, a consistent field satisfies

$$\hat{\mathbf u}_j\cdot\nabla_{\mathbf a}A(\mathbf p,\mathbf o_j)=-\lambda(\mathbf p),\qquad \hat{\mathbf u}_j=\frac{\mathbf o_j-\mathbf p}{|\mathbf o_j-\mathbf p|}\quad\text{for every } j.$$

The longitudinal component must agree across origins; the transverse component legitimately differs because it depends on the whole path. Nothing in the network makes the longitudinal projection constant in $\mathbf b$, so it must be imposed by a loss.

| Model | Intra-line properties (additivity, monotonicity) | Cross-ray prior |
|---|---|---|
| Plücker $\Phi(\ell,t)$ | exact | poor (no shared point in the input) |
| Endpoint $A_\theta(\mathbf a,\mathbf b)$ + shared hash $h(\cdot)$ | approximate | decent (shares $\mathbf p$ in the input) |
| 3D field (Nerfacto / Gaussians) | exact | exact |

The more a model shares features at $\mathbf x$, the closer it gets to a field, and the closer it gets to needing integration.

### Horizon Endpoint Model: Direct Continuous CDF via Control Points

To eliminate the need for querying $A_\theta(\mathbf a, \mathbf b)$ at many discrete distances $s$, the endpoint formulation can be extended to output the entire **continuous CDF curve** for a ray in a single forward pass.

Instead of outputting a scalar hazard at an arbitrary query point, fix the second endpoint at the sensor horizon / far bounding plane:
$$\mathbf a = \mathbf o, \qquad \mathbf b = \mathbf o + s_{\max}\mathbf d$$

The network takes the ray boundary features (e.g. hash encodings $h(\mathbf o)$ and $h(\mathbf b)$, or ray direction $\mathbf d$) and directly outputs the parameters of a continuous 1D monotonic function:
$$\text{MLP}\big(h(\mathbf o), h(\mathbf b), \mathbf d\big) \longrightarrow \boldsymbol{\theta}_{\text{CDF}} = \big\{(w_k, \tau_k, \mu_k)\big\}_{k=1}^K \quad \text{or spline knots } \big\{(s_k, C_k, \delta_k)\big\}$$

Once parameterized, the return CDF $C(s)$ (or cumulative hazard $A(s) = -\ln(1 - C(s))$) is continuous and closed-form across $s \in [0, s_{\max}]$:
$$C(s) = \sum_{k=1}^K w_k \, \sigma\!\left(\frac{s - \mu_k}{\tau_k}\right) \quad \text{or a monotonic rational-quadratic spline (Durkan et al., 2019)}$$

**Key advantages:**
1. **Single Evaluation at Render Time:** The MLP runs **once per ray**. Any subsequent query along the ray (e.g. survival probability at distance $s$, expected range $\mathbb E[s]$, median depth, or multi-echo returns) is evaluated in closed form or via cheap 1D root-finding without further neural network calls.
2. **Continuous Loss Computation:** The measurement loss $\int_0^{s_{\max}} (C(s) - H_d(s))^2 ds$ can be evaluated analytically or via standard low-order Gauss–Legendre quadrature in a few scalar operations per ray.
3. **Guaranteed Monotonicity:** Enforcing positive spline derivatives or mixture weights $w_k \ge 0$ guarantees strictly non-decreasing CDFs $C(s)$ along each ray by design.

**Avoiding Acausal Hazards (The Horizon Standardization):**
If the second point $\mathbf b$ is allowed to vary freely along the ray ($s_1 < s_2$), the prediction on $[0, s_1]$ under $(\mathbf o, \mathbf b_2)$ must match that under $(\mathbf o, \mathbf b_1)$, but the network receives distinct features $h(\mathbf b_1) \neq h(\mathbf b_2)$. An obstacle at $s_2$ could retroactively change the predicted CDF at $s_1$ (acausal hazard). Standardizing $\mathbf b$ to the maximum ray horizon $\mathbf o + s_{\max}\mathbf d$ resolves this by defining a unique, globally consistent domain for the 1D parameterization.

#### Design notes for the Horizon Endpoint CDF model

1. **Canonical input; vary $s$, not the input.** Feed $(\mathbf o,\mathbf d)$ or $(\mathbf o,\mathbf o+s_{\max}\mathbf d)$. "Varying the endpoint" during training means evaluating the output curve at different $s$, not changing the network input. This makes curves from the same origin agree exactly on overlapping segments; feeding a variable endpoint would reintroduce acausal hazard.
2. **Monotone knots by accumulation.** Map raw outputs through softplus/softmax to positive increments $\Delta x_k,\Delta y_k$ and cumulatively sum them, as in monotone rational-quadratic splines; this mirrors NeRF's accumulation but over output neurons. Accumulate **cumulative hazard** $A$ (unbounded) and set $C=1-e^{-A}$, so no-return and partial transmission remain representable (or add an explicit "no return" bin). Learn the knot spacing $\Delta x_k$ so knots concentrate at surfaces.
3. **Step-function targets.** With $s$ sampled uniformly, the squared CDF error is the CRPS (strictly proper), so conflicting returns converge to the true multimodal distribution, as in PLiNK. Segments ending before the return have target $C\equiv0$: direct free-space supervision. Pooling across "the same look direction" from different origins still relies on network generalization, since those are different lines.
4. **Bidirectional segments supervise intra-line structure, not cross-view consistency.** Segments $\mathbf p'\to\mathbf o$ (with $\mathbf p'$ pulled back by $\epsilon$ from the hit point) and segments starting partway along $\mathbf o\to\mathbf p$ legitimately have target $C\equiv0$. They teach the endpoint model symmetry and additivity from data. Every such segment lies on the measured line, so they do not relate views from different origins; that still requires $\mathcal L_{\text{anchor}}$ or similar. Never create targets behind the hit point (occluded, unobserved).
5. **Free-space carving comes from the loss, not the representation.** The CDF loss on $[0,d)$ supervises emptiness along every observed ray, but a Gaussian hazard field trained with the same loss gets the same benefit (3DGS floaters come from sparse-view photometric losses). The remaining risk is ghosting on **unobserved** lines through the same free voxel.

### Anchor-field consistency (consensus regularizer)

**Why a cross-projection trick can't work.** At $\mathbf p$, $\mathbf g_j=\nabla_{\mathbf a}A(\mathbf p,\mathbf o_j)=-\lambda(\mathbf p)\,\hat{\mathbf u}_j+\mathbf t_j$ with $\mathbf t_j\perp\hat{\mathbf u}_j$. Projecting one ray's gradient onto another's direction gives $\mathbf g_1\cdot\hat{\mathbf u}_2=-\lambda\,(\hat{\mathbf u}_1\cdot\hat{\mathbf u}_2)+\mathbf t_1\cdot\hat{\mathbf u}_2$, which is scaled by a cosine and contaminated by the non-local transverse term. More fundamentally, for any fixed vector $\mathbf v$, $\mathbf v\cdot\hat{\mathbf u}$ is linear and odd in $\hat{\mathbf u}$ and cannot be constant over directions. The shared quantity at $\mathbf p$ must be a **scalar**. Equivalently, $\hat\lambda(\mathbf p,\hat{\mathbf u})$ is even on the sphere and expands in even spherical harmonics ($l=0,2,4,\dots$); consistency means every term except $l=0$ vanishes.

**The anchor.** Introduce a small auxiliary 3D field $\mu_\phi(\mathbf x)\ge0$ (e.g. a cheap hash grid) and tie every ray's implied hazard to it:

$$\mathcal L_{\text{anchor}}=\mathbb E_{\mathbf x,\hat{\mathbf d}}\Big[\big(g(\hat\lambda_\theta(\mathbf x,\hat{\mathbf d}))-g(\mu_\phi(\mathbf x))\big)^2\Big],\qquad g(\lambda)=1-e^{-\lambda\delta}$$

$\mu_\phi$ is **only evaluated pointwise and never integrated**. It acts as a shared scalar consensus that every viewing direction must agree with, in the spirit of consensus ADMM.

Compared with $\mathcal L_{\text{pair}}$:

- **One direction per point suffices.** Comparison is against the anchor, not other origins, so the cost is about one ray-network evaluation plus one grid lookup per sample instead of $|\mathcal O|$ evaluations.
- **Novel directions are cheap.** Random $\hat{\mathbf d}\sim S^2$ costs the same as observed directions, which helps novel-pose generalization.
- **Evidence accumulates.** $\mu_\phi$ pools what every scan says about $\mathbf x$, so a direction seen once is still pulled toward the consensus.
- **Anisotropy is a dial.** Let the anchor carry a few low-order even harmonics to allow physical anisotropy (foliage, grazing incidence).

At the optimum it is equivalent to the variance penalty, but cheaper and lower-variance to train.

**Why there is no exact version.** Exactness would require $\partial_s A(\mathbf o,\mathbf o+s\hat{\mathbf d})=\mu(\mathbf o+s\hat{\mathbf d})$ for all $s$ and all rays. The only solution of that ODE is $A=\int\mu$, which is integration again. The anchor keeps the 3D field as a cheap pointwise regularizer while the fast, exactly additive ray model does the prediction.

---

## 3. Recommended core: an additive Gaussian hazard field

Take $\lambda(\mathbf x)=\sum_k w_k\exp\!\big(-\tfrac12(\mathbf x-\boldsymbol\mu_k)^\top P_k(\mathbf x-\boldsymbol\mu_k)\big)$. Along $\mathbf x=\mathbf o+s\mathbf d$, with $\mathbf r=\mathbf o-\boldsymbol\mu_k$:

$$a=\mathbf d^\top P\mathbf d,\quad b=\mathbf d^\top P\mathbf r,\quad c=\mathbf r^\top P\mathbf r,\quad s^*=-b/a$$

$$\int_{s_1}^{s_2}\lambda_k\,ds=w_k\,e^{-\frac12(c-b^2/a)}\sqrt{\tfrac{\pi}{2a}}\Big[\operatorname{erf}\!\big(\sqrt{a/2}\,(s_2-s^*)\big)-\operatorname{erf}\!\big(\sqrt{a/2}\,(s_1-s^*)\big)\Big]$$

What this gives you:

- **Everything is rigorous:** nonnegativity, monotonicity, additivity, symmetry and consistency.
- **Hazards commute.** Unlike 3DGS alpha blending, there is no depth sort, no popping and no flat-splat approximation.
- **NLL is closed-form too:** $p(d)=\lambda(\mathbf x_d)\,e^{-A(\mathbf o,\mathbf x_d)}$.
- **Anisotropy is free.** $\mathbf d$ is constant along a ray, so per-Gaussian even spherical harmonics $w_k(\mathbf d)$ keep the closed form. This is physically motivated for foliage: canopy extinction is $u_L(\mathbf x)\,G(\mathbf x,\mathbf d)$, where $G$ is the Ross–Nilson G-function from the leaf-angle distribution.
- **Hard surfaces** become thin, high-weight anisotropic Gaussians. Their crossing hazard scales with $1/|\mathbf d\cdot\mathbf n|$, which is the correct geometric behaviour.

```python
import math, torch

def gaussian_cum_hazard(o, d, s, mu, M, logw):
    """o,d:[R,3]  s:[R,S] query distances  mu:[K,3]
    M:[K,3,3] with precision P = M^T M   logw:[K]
    Returns A(o, o+s*d): [R,S]. Brute force over K; use BVH/binning in practice."""
    r  = o[:, None] - mu[None]                         # [R,K,3]
    Md = torch.einsum('kij,rj->rki', M, d)             # M d
    Mr = torch.einsum('kij,rkj->rki', M, r)            # M r
    a  = (Md * Md).sum(-1).clamp_min(1e-12)            # [R,K]
    b  = (Md * Mr).sum(-1)
    sstar = -b / a
    perp2 = ((Mr + sstar[..., None] * Md) ** 2).sum(-1)   # c - b^2/a, stable form
    amp = torch.exp(logw - 0.5 * perp2) * torch.sqrt(math.pi / (2 * a))
    k = torch.sqrt(a / 2)[:, None]                     # [R,1,K]
    e = torch.erf(k * (s[..., None] - sstar[:, None])) - torch.erf(k * (-sstar[:, None]))
    return (amp[:, None] * e).sum(-1)                  # [R,S]
```

On the loss: with $s\sim\mathcal U[0,s_{\max}]$, your CDF loss is the **CRPS**, a strictly proper scoring rule, so it's sound for multimodal targets. Because queries are closed-form you can afford many $s$ per ray. If you importance-sample near $d$, reweight to keep it proper. Rays with no return contribute $e^{-A(\mathbf o,\mathbf o+s_{\max}\mathbf d)}$ as a censored term.

---

## 4. Answers to your research questions

1. **Exact additivity without integration?** Within each line, yes, via the per-line potential in §1. Across lines it's only possible by being a line integral, and then "no integration" means "closed-form integration over a restricted basis."
2. **Can everything be architectural?** Nonnegativity, monotonicity, zero length, additivity and symmetry can all be guaranteed, and spatial consistency can too, but only through 3D-field structure.
3. **Does a shared hash-grid encoder enforce consistency?** No, it only improves interpolation. With $A=\text{MLP}(h(\mathbf a),h(\mathbf b),\ldots)$, the decoder can still combine features arbitrarily. Consistency comes from a readout that is a linear line functional, not from where the features live. It does give an endpoint model a better cross-ray prior than Plücker inputs (see "Parameterization matters" in §2).
4. **Approximate with few samples?**
   - Additivity: you need zero samples, because it's architectural.
   - Consistency: the right regularizer is $\mathcal L_{\text{iso}}=\mathbb E_{\mathbf x}\operatorname{Var}_{\mathbf d\sim S^2}[\hat\lambda(\mathbf x,\mathbf d)]$. It's necessary and sufficient by Prop. 2, and $\hat\lambda$ is closed-form here. But each sampled direction is a new line and a new network evaluation, and coverage has to span 4D line space, especially directions you never observed. I expect this cost to eat most of the speed advantage. Measure it (E4 below).
5. **Relevant frameworks:**
   - AutoInt / neural antiderivatives (with the caveat in §1)
   - Light Field Networks and Plücker ray-space models
   - X-ray-transform range conditions (John; Helgason–Ludwig in 2D)
   - Blob-basis tomography (Lewitt)
   - Integrated positional encoding (mip-NeRF)
   - Monotone networks (UMNN, though it reintroduces 1D quadrature; constrained monotone MLPs; monotone splines)
   - Canopy radiative transfer, for principled anisotropy
6. **Measuring consistency:** see E3 below.
7. **Compared with Gaussians:**

| Method | Work per ray | Consistency | Expected novel-pose generalization |
|---|---|---|---|
| Nerfacto (current) | ~$10^2$ hash lookups + tiny MLPs (proposal + main samples) | exact (field) | good |
| Ray-space $\Phi(\ell,t)$ | 1 MLP on 4D line features, then closed-form queries | none / regularized | weak; ray space has 3D occlusion discontinuities inside a 4D domain |
| Endpoint $A_\theta(\mathbf a,\mathbf b)$ + hash + $\mathcal L_{\text{anchor}}$ | 2 hash lookups + 1 MLP per query | approximate (anchor-regularized) | unknown; better prior than Plücker, to be measured |
| Horizon Endpoint CDF + hash + $\mathcal L_{\text{anchor}}$ | 2 hash lookups + 1 MLP per ray (closed-form continuous CDF) | approximate (anchor-regularized) | unknown; fast inference + 3D hash prior |
| **SCK (§0), local values** | $R$ network calls, $R\cdot K$ parallel hash reads | exact (shared field at knots) | expected good; placement errors cost efficiency only |
| SCK, joint values + $\mathcal L_{\text{pair}}$ | same | approximate (local batching) | unknown; to be measured |
| Gaussian hazard field | $K_\text{ray}$ × ~40 FLOPs + erf, no MLP | exact | good; explicit parameters, fast Adam convergence |

---

## 5. Proposed experiments

- **E0. Profile Nerfacto first.** Check what share of the 2–5 min goes to data loading, proposal sampling, hash lookups and the iteration count needed to converge. Cheap wins: occupancy-grid empty-space skipping, and putting proposal samples near the known range $d$.
- **E1. Synthetic tomography benchmark** with known $\lambda$: thin surfaces, semi-transparent volumes, foliage with G-function anisotropy, and censored no-return rays. Train on $N$ origins and test on held-out origins at increasing distance.
- **E2. Model ladder** (on E1, then real data):
  1. Your unconstrained $A_\theta$ with the three losses
  2. Exact $\Phi(\ell,t)$
  3. Exact $\Phi(\ell,t)$ plus a consistency regularizer ($\mathcal L_{\text{iso}}$, $\mathcal L_{\text{pair}}$ or $\mathcal L_{\text{anchor}}$)
  4. Pointwise Endpoint $A_\theta(\mathbf a,\mathbf b)$ with a shared 3D hash encoding plus $\mathcal L_{\text{anchor}}$
  5. Continuous Horizon Endpoint CDF (spline/mixture control points) plus $\mathcal L_{\text{anchor}}$
     - 5a. **SCK (§0) with local knot values**, the current direction
     - 5b. SCK with joint knot values plus $\mathcal L_{\text{pair}}$ (local batching)
  6. Isotropic Gaussian hazard field
  7. Gaussian field with even-SH anisotropy
  8. Nerfacto

  Report **time-to-accuracy** curves on held-out-pose CRPS/NLL, not time per iteration.
- **E3. Consistency metrics:**
  - Additivity and reversal residuals (relevant for 2.1 and 2.4)
  - $\operatorname{CV}_{\mathbf d}[\hat\lambda(\mathbf x,\mathbf d)]$ at sampled points
  - **Tomographic projection residual:** fit a nonnegative voxel $\lambda^*$ by NNLS to the model's predicted $A$ on random lines, and report $\|A_\theta-\mathcal X\lambda^*\|/\|A_\theta\|$. This measures distance from the consistent set.
  - Cross-trajectory tests: train on one street, test on the perpendicular street or a loop closure.
- **E4. Regularization budget:** sweep $(N_{\mathbf x},N_{\mathbf d})$ for $\mathcal L_{\text{iso}}$, $\mathcal L_{\text{pair}}$ and $\mathcal L_{\text{anchor}}$ against both consistency and wall-clock time. This directly answers whether a few samples are enough.
- **E5. Downstream:** registration accuracy from novel poses using each model's likelihood.

My hypothesis is that 2.1 and 2.2 match the baseline on training poses but degrade on novel poses, 2.3 and 2.4 close part of that gap (2.4 more cheaply, thanks to the shared encoding and anchor), and 2.5/2.6 dominate on both accuracy and time. That's a prediction to test, not a result.

I can prototype the Gaussian hazard field (with culling) and the E1 synthetic benchmark in the LiZARD workspace if you'd like. I'd need read access to the repo to match your existing data format.