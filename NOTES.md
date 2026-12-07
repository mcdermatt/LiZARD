https://en.wikipedia.org/wiki/X-ray_transform 
https://en.wikipedia.org/wiki/Radon_transform

plucker vs ray space model
Ray-space: $\Phi(\ell,t)$ with $\ell$ as input
Plucker space: $\Phi(\mathbf d, \mathbf m, t)$ with $(\mathbf d, \mathbf m)$ as input


use accumulation in x and y to move around control points for CDF 

default strategy (grounded output):
(o, d) -> same as normal NeRF

* output CDF would be [0,1] where 1 is the full size of the world

* output grounded in real world but input is ungrounded

* need to have direction as input for training since we need to be able to query this at arbitrary directions at render time

* Self-Conditioned / Recurrent 3D Point-Transformer?


Alternate strategy (grounded input):
(o, p) -> pass in origin and arbitary point of collision

* output is normalized to [0, p]

* grounds us in 3d geometry for the input, output is not very grounded

* augment training data to get (o, 1.1*p), (o, 1.2*p), etc. with identical CDF output to (o,p), except more time spent at 1 at the end 

* also add training data to get (o, 0.9*p) , etc with all zeros in the CDF

* Shared anchor grid??



Consider local batching for more efficient learning of CDFs?
- do experiment with this

---

### Architectural Note: Shared-Weight Knot Flow (PointNet along a 1D Light Ray)

The SCK knot refinement decoder (`DeeperSCKNetwork` in `sck_model.py`) is structurally identical to a **PointNet evaluated along a 1D ray manifold**, plus a PLiNK-style global ray-drop head:

1. **Global Ray Context (PointNet Global Feature)**:
   - Evaluated once per ray: $(\mathbf{o}, \mathbf{d}, \mathbf{m} = \mathbf{o} \times \mathbf{d}) \xrightarrow{\text{PE (10 freqs) + MLP}} \mathbf{f}_{\text{ray}} \in \mathbb{R}^{\text{hidden\_dim}}$.
   - A dedicated `ray_drop_head` evaluates $\mathbf{f}_{\text{ray}} \to p_{\text{hit}} \in [0, 1]$ to classify hitting vs. sky/non-return rays.
2. **Local Knot Features (PointNet Local Point Feature)**:
   - For every knot $k \in \{0, \dots, K-1\}$, 3D point $\mathbf{x}_k = \mathbf{o} + s_k \mathbf{d} \xrightarrow{\text{PE (10 freqs) + MLP}} \mathbf{f}_{\text{knot}, k} \in \mathbb{R}^{\text{hidden\_dim}}$.
3. **Global + Local Concatenation**:
   - Ray context is broadcast to every candidate knot: $[\mathbf{f}_{\text{ray}}, \mathbf{f}_{\text{knot}, k}] \in \mathbb{R}^{2 \cdot \text{hidden\_dim}}$.
4. **Shared Residual MLP Trunk (PointNet 1x1 Shared Convolution)**:
   - Evaluates all knots simultaneously using the **exact same shared weights** across $K$ (`joint_in` + `num_hidden_blocks` residual ReLU blocks + `out_head`):
     $$(u_k, v_k) = \text{MLP}_{\text{shared}}([\mathbf{f}_{\text{ray}}, \mathbf{f}_{\text{knot}, k}])$$
5. **1D Monotonic Knot Flow & CDF Construction**:
   - **Order-Preserving Gap-Bounded Shifts (No Sorting Needed)**: Endpoints stay pinned at $s_0 = s_{\min}$ and $s_{K-1} = s_{\max}$. Each interior knot shifts by $\delta s_k = \tanh(u_k) \cdot \min(0.45 \min(\Delta s_k^{\text{left}}, \Delta s_k^{\text{right}}), d_{\max})$, guaranteeing strict monotonic ordering and preventing knot bunching without sorting. Refined knot positions are detached (`s_knots.detach()`) between rounds.
   - **Default Interval Softmax CDF (`cdf_mode="softmax"`)**: Predicts probability mass per interval $[s_{k-1}, s_k]$ via softmax over $v_1, \dots, v_{K-1}$ plus a fixed `0.0` escape bin logit, cumulatively summed from $C_0 = 0$ at $s_{\min}$. Avoids exponential density saturation and vanishing gradients.
   - **Legacy Beer–Lambert Mode (`cdf_mode != "softmax"`)**: Integrates $\lambda_k = \operatorname{softplus}(v_k)$ via $C_k = 1 - \exp(-\sum \lambda_j \max(\Delta s_j, 10^{-4}))$.

**Key Advantages**:
- **Knot-Count Agnostic ($K$ is not in the weight matrix)**: Linear layers operate strictly on the trailing feature dimension. The model parameter count is completely independent of $K$.
- **True Continuous Field / Spatial Generalization**: The network never memorizes "knot index #5 at 2.0 meters"; it learns a unified shared per-knot update over world coordinates and ray context.
- **Resolution Flexibility**: Can train efficiently with $K=16$ or $K=32$ knots for fast epoch throughput, and evaluate/render with arbitrary $K$ at test time without altering model weights.

---

### Architectural Note: Exact Grid-Free Analytic Loss (Closed-Form Root-CRPS & Wasserstein-1)

Instead of discretizing space with an artificial evaluation grid (e.g. 64 or 256 ticks), `exact_continuous_cdf_loss` computes the continuous CDF error against a LiDAR return at $r^*$ **analytically in closed form** by inserting $(r^*, F(r^*))$ into the piecewise-linear spline knots:
$$\mathcal{L}_1 = \int_{0}^{s_{\max}} \left| F_{\text{spline}}(t) - \mathbf{1}_{t \ge r^*} \right| dt, \qquad \mathcal{L}_2 = \int_{0}^{s_{\max}} \left( F_{\text{spline}}(t) - \mathbf{1}_{t \ge r^*} \right)^2 dt$$

- **Exact Piecewise Integration**: Because $F_{\text{spline}}$ is piecewise-linear, $\mathcal{L}_1$ (Wasserstein-1) is exact via trapezoids $\frac{e_l + e_r}{2} \Delta s$ and $\mathcal{L}_2$ (CRPS) is exact via piecewise-quadratic integrals $\frac{\Delta s}{3}(e_l^2 + e_l e_r + e_r^2)$.
- **Root-CRPS Training Objective**: In grid-free mode, `compute_sck_loss` optimizes **Root-CRPS** $\sqrt{\mathcal{L}_2 + 10^{-6}}$ per round (masked strictly to hitting rays via `hit_mask`, with geometric round weights $0.5^{R - 1 - r}$) plus BCE ray-drop loss on `p_hit`. L1 is logged as a metric only, because optimizing L1 causes the network to skip semi-transparent surfaces.
- **Zero Discretization Error**: Has infinite effective spatial resolution ($0.0\,\text{mm}$ error), eliminating the surface-snapping blind spots caused by discrete grids.
- **Memory & Compute Efficiency**: Eliminates storing or loading pre-computed $(N, M)$ CDF matrices in VRAM and removes `interpolate_cdf_to_grid` from the inner training loop. Origin sliding simply computes $r^* \leftarrow r^* - \Delta$.

---

### Architectural Note: Training Throughput Optimizations (GPU Batcher & Kernel Fusion)

To maximize training throughput on resource-constrained hardware (e.g. NVIDIA GTX 1650 Mobile with 4GB VRAM):

1. **Epoch-Level Permutation & Zero-Copy Slicing (`GPURayBatcher`)**:
   - Rather than launching indexing/gather kernels every single batch (`tensor[batch_indices]`), rays are permuted once at the start of each epoch (`tensor[perm]`).
   - Batches are yielded as contiguous memory views (`tensor[i : i + B]`), eliminating per-batch CUDA memory allocations and dropping batch iteration overhead from $3.74\,\text{ms}$ to $0.55\,\text{ms}$ ($6.8\times$ faster).

2. **Optimal Batch Sizing ($B=1024$)**:
   - Small batch sizes ($B=256$) severely underutilize CUDA streaming multiprocessors ($33.8\,\text{ms/step}$, $\sim 7,560\,\text{rays/sec}$).
   - Increasing batch size to $B=1024$ takes virtually identical execution time per step ($35.8\,\text{ms/step}$) while shoveling $4\times$ more rays per step, pushing throughput to **$>20,000\,\text{rays/sec}$** ($3.8\times$ real throughput gain).

3. **`torch.compile` CUDA Kernel Fusion**:
   - Compiling `DeeperSCKNetwork` via PyTorch 2.x Inductor fuses positional encodings, linear layers, and MLP activations into unified Triton CUDA kernels.
   - Forward pass latency drops from $15.1\,\text{ms}$ to $8.4\,\text{ms}$ ($1.8\times$ faster).

4. **Precision Considerations (FP32 vs FP16 AMP)**:
   - For compact coordinate MLPs, standard FP32 runs faster than FP16 Automatic Mixed Precision (AMP) on mobile GPUs.
   - The kernel launching overhead of dtype casting and loss scaling (`GradScaler`) outweighs tensor-core savings, and pure FP32 preserves gradient precision for high-frequency positional encodings.

---

### Paper Framing Note: Why Decoupled Hash-SCK Matters for Robotics (vs. PLiNK)

Because `HashSCKNetwork` puts self-conditioned knot placement **in front of** a purely 3D-local readout (`local_cdf=True`: `hash_grid(x) -> cdf_mlp -> cdf_out`), training from raw LiDAR rays automatically carves a **standalone, sensor-model-free 3D volumetric hazard field** alongside the fast ray-CDF predictor:

- **No Multi-View Scan Synthesis & Stitching Required:** Unlike workflows that render novel LiDAR point clouds from multiple viewpoints and merge them into a map, you can query $f(\mathbf{x})$ directly at any $(x, y, z)$ in $O(1)$—enabling instant Marching Cubes meshing (`~20-30 ms` for a 96³ room grid), 3D/2D costmap extraction, and microsecond trajectory collision checking.
- **Continuous Traversability (Hard vs. Porous Media):** Preserves volumetric return density so downstream planners can separate impenetrable walls/pillars from penetrable vegetation/foliage and free space.
- **Retains Fast Sensor-Frame Queries:** Still supports 2-pass ray CDF / likelihood evaluation for PLiNK-style LiDAR pose registration and active visibility planning, without PLiNK's expensive dense coarse-to-fine ray marching (10–50× faster training & inference).
- **Important Caveats to Address in Paper / Robotics Stack:**
  1. **Calibration (`hazard` vs. `softmax`):** `--cdf-mode hazard` directly yields physical extinction $\lambda(\mathbf{x}) \ge 0\,[\text{m}^{-1}]$ (`softplus`), whereas `softmax` logits are relative to the fixed `0.0` escape bin and shift upward on solid walls (`+5` to `+11`).
  2. **Epistemic Uncertainty (Observed vs. Unobserved):** Direct 3D Marching Cubes immediately exposes unsupervised values in sensor blind cones and occlusion shadows behind pillars. Pairing the hash grid with a lightweight 3D ray-visitation/observation mask separates *known-empty* from *unobserved* space for safe motion planning.

---

### Tuning Note: Best & Fastest Single-Cube (`HashSCKNetwork`) Settings

Benchmarked on `data_forest_trail` (116 m × 39 m × 13 m, 115 train poses / 29 held-out novel poses, GTX 1650 Max-Q 4 GB VRAM; full details in `TUNING_LOG.md`).

#### 1. Speed–Accuracy Champion (Attempt 15A — Current `train_live.py` Defaults)
```bash
python train_live.py --data-dir data_forest_trail --compile --show-train-scans
```
- **Architecture:** Single global **isotropic cubic** `HashGrid3D` (`n_levels=12`, `log2_hashmap_size=18`, `base_resolution=16`, `max_resolution=4096` ≈ 2.9 cm voxels) + **1-layer MLP** (`hidden_dim=64`, ~6k params) + `cdf_mode="hazard"` with clamped **`trunc_exp` ($\lambda = \exp(\operatorname{clamp}(x, -10, 5)) \le 148.4\,\text{m}^{-1}$)**.
- **Knot Placement:** `knot_mode="udf"` with `CoarseUDFGrid` (`udf_res=512`, `udf_band_radius=0.32–0.35 m`, `udf_active_frac=0.90`, `udf_max_bands=8`), `num_knots=22–24` + **`hit_refine_knots=8`** (training-only jittered local quadrature around $r^*$), upsampled at test/render time to **`render_knots=128–160`**.
- **Loss & Regularization:** Exact **unified Bayes-proper CRPS** (joint hit + sky L2 under one $\sqrt{\cdot}$), **PLiNK Eq. 14 $\Delta C$-weighted Stieltjes pooling** in `ray_drop_head` (`non_return_threshold=0.5`), fast coarse-to-fine (`ctf_start_levels=4`, `ctf_end_frac=0.15`), light 3D Laplacian curvature (`lambda_curv=0.008`, `curv_samples=2048`, `reg_every=8`), fine-level-only hash L2 (`lambda_hash_l2=0.002`).
- **Optimization & Compute:** **Pure FP32 + `torch.compile`** (skipping compile on curvature), `batch_size=4096`, `lr_hash=3e-2`, `lr_mlp=5e-3`, Adam $\beta_2=0.99$, cosine decay, MLP-only `clip_grad_norm_(5.0)`, **16 epochs**.
- **Measured Performance (GTX 1650):**
  - **Speed / Memory:** **~168k rays/s** steady (**~16 s/epoch**, peak ~196k rays/s; ~330 s total), **~620 MiB** peak VRAM, **~67 MB** fp32 map (`25.2 MB` hash + `42.0 MB` UDF w/ counts; `~23 MB` if saved in fp16 without `hit_counts`).
  - **Held-Out PLiNK (29 novel poses, vs. Oracle `15.21 cm` C-l1 / `19.39 cm` Acc):** **`C-l1 = 17.99 cm`** (down from `41.29 cm` baseline), **`Comp = 15.87 cm`**, **`Acc = 20.10 cm`**, **`F@10cm = 48.26%`**, **`F@20cm = 73.68%`**, solid-surface median error **< 2 cm**.

#### 2. Max-Fidelity Single-Cube Variants (Attempts 18B & 21)
```bash
# Best C-l1 (Attempt 18B: ~109 MB map, ~74k rays/s, ~820 MiB VRAM)
python train_live.py --data-dir data_forest_trail --compile \
  --hidden-dim 96 --n-levels 16 --log2-hashmap-size 19 \
  --udf-band-radius 0.40 --render-knots 160 --show-train-scans
```
- **Attempt 18B (`1L H96, L=16, 2^19`, `br=0.40`):** **`C-l1 = 17.85 cm`**, `Comp = 15.27 cm`, `Acc = 20.43 cm`, `F@10cm = 48.71%`, `F@20cm = 73.72%`.
- **Attempt 21 (`1L H96, L=14, 2^20`, `br=0.40`, `K_eval=192`):** **`Acc = 19.36 cm`** (matches Bayes-optimal Oracle `19.39 cm`), **`F@10cm = 48.84%`**, **`F@20cm = 73.74%`**, **`W1 = 202.6 cm`** (`~159 MB` fp32 map; val curve peaks at **16 epochs**).

#### 3. Key Takeaways & Caveats
- **Why this beat everything else:**
  - **Isotropic cubic > anisotropic AABB:** Faster (L2-cache-hot Z occupancy, peaking >200k rays/s) *and* better generalization (avoids mm-scale Z-slice scanline memorization).
  - **1-layer MLP + clamped `trunc_exp <= 5.0`:** ~35% faster and 100% stable vs. 2-layer ReLU (which diverged under `trunc_exp`), while fixing `softplus`'s ~44 cm solid-wall smear.
  - **Pure FP32 on Turing (cc 7.5):** Avoids both slow emulated BF16 (+32% faster) and FP16 `GradScaler` overflow under `trunc_exp`.
  - **Training-only `hit_refine_knots=8`:** Cuts solid-wall quadrature blur from ~17 cm to < 2 cm with zero test-time leakage.
- **Limitations to remember:**
  - **No rigid loop closure:** A single world-frame cube cannot be rigidly deformed on loop closure; keyframe-anchored `--submap` (6 chunks, Attempt 20) adds ~`+3.2 cm` C-l1 (`21.18 cm`, mostly `+6.1 cm` Acc at chunk seams), ~2.5× epoch time, and ~1.8× memory.
  - **Very sparse scanlines (`>35 cm` gaps):** Tight `udf_band_radius=0.35 m` and weak curvature (`0.008`) are tuned for dense trajectories; under sparse 8-beam scanlines, widening `udf_band_radius` (~0.85 m) with stronger multi-scale curvature (`0.08–0.10`), slower CTF (`0.45–0.50`), and a coarser hash + deeper `2L H128` MLP improves inter-scanline gap interpolation.

---

### Real-World Forest & Vegetated LiDAR Datasets for Benchmarking LiZARD

Candidate public datasets for showcasing LiZARD's probabilistic volumetric hazard field (multi-return foliage, open sky, loop-closable submaps) vs. deterministic SDF baselines (SHINE-Mapping, PIN-SLAM):

| Dataset | Sites & Environment | Scale | LiDAR Sensor | Cloud Format & Ray Fidelity | Ground Truth | LiZARD Pipeline Fit & Notes |
|---|---|---|---|---|---|---|
| **[Oxford Dense Forests](https://ori-drs.github.io/datasets/oxford-forest/)** *(Oh et al., IROS 2024)* | **Wytham Woods** (very dense deciduous + hills/understory), **Evo** (coniferous), **Stein am Rhein** (coniferous), **Forest of Dean** (deciduous) | 4 plots: `40×80 m` to `125×50 m` (`17–24 min` S-shape zigzag surveys; Wytham `100×100 m`) | Hesai QT-64 (`±52°` FoV: Wytham, FoD) & Hesai XT-32 (Evo, Stein) | **Individual undistorted `.pcd` scans** (`slam_clouds/individual_clouds/`) + raw `.bag`s; **exact per-scan `ray_o`** & clean 64-ring sky reconstruction | Loop-closed VILENS-SLAM 6-DoF poses (`slam_poses.csv`); dense S-shape loop closures *(no pre-aligned TLS)* | **Easiest drop-in** — identical VILENS-SLAM + Hesai QT-64 format as `prepare_oxford_spires_nc03.py`; **Wytham Woods** is the best dense-forest stress test with 360° tree coverage. |
| **[Wild-Places v3.0](https://csiro-robotics.github.io/Wild-Places/)** *(Knights et al., ICRA 2023 / Nov 2025)* | Dense unstructured Australian bushland (**Venman** & **Karawatha** reserves), zero buildings | ~33 km across 14 months (`63k+` submaps) | Gimbaled spinning Velodyne VLP-16 (full 3D dome) | **2-second sliding-window aggregated submaps** (intensity added in v3.0); moving-origin points make exact per-point `ray_o` & sky masks harder | **Wildcat SLAM + GPS** 6-DoF poses (`poses.csv`; v2/v3 fixes multi-km Z drift; *no TLS*) | Stronger macro-scale Z-drift control on multi-km loops, but **harder for LiZARD** because 2 s merged submaps lose single-pose ray origins & clean spherical beam grids. |
| **[BotanicGarden](https://github.com/robot-pesg/BotanicGarden)** *(Liu et al., RA-L 2023/24)* | Dense arboretum/woods, heavy canopies, understory, winding trails, riversides | `48,000 m²`, 33 sequences (`17.1 km` total) | Velodyne VLP-16 + Livox Avia (dense non-repetitive canopy returns) | ROS bags (`LIO.bag`, `VLIO.bag`) with individual scans | **Survey-grade TLS 3D prior map + cm-accurate registered 6-DoF poses** | **Best true 3D ground truth** — supports both held-out novel-pose PLiNK metrics and direct TLS mesh/cloud comparison (SHINE/PIN-SLAM protocol). |
| **[DigiForests](https://www.ipb.uni-bonn.de/data/digiforest-dataset/)** *([PRBonn](https://github.com/PRBonn/digiforest-dataset), 2025)* | Dense European forest plots (e.g., Stein am Rhein) across multiple growth seasons | Multi-session forest plots | Backpack mobile 3D LiDAR + UAV aerial laser scans | Raw ROS bags + processed point clouds & trajectories | Refined SLAM poses + **point-wise semantic & instance labels** (`ground`, `shrubs`, `stems`, `crowns`) + DBH | Released by the **same lab as SHINE-Mapping & PIN-SLAM**; semantic labels enable direct error breakdown on solid `stems` vs. porous `crowns/shrubs`. |
| **[FoMo — Forêt Montmorency](https://fomo.norlab.ulaval.ca/)** *(Norlab, AWS Open Data)* | Deep Canadian boreal forest across all 4 seasons (summer canopy to >1 m winter snow) | `64 km` across 12 deployments (6 repeated trajectories) | **RoboSense Ruby Plus (128-beam)** + Leishen 128S1 + radar/cameras | Open-data per-scan clouds & multi-sensor logs | **Triple-antenna GNSS-PPK** trajectories *(no TLS)* | Ultra-dense 128-beam forest LiDAR; great for seasonal/weather volumetric testing (foliage + snow). |
| **[Oxford Spires (`new-college-03`)](https://ori-drs.github.io/oxford-spires/)** *(Tao et al., IJRR 2025)* | Mixed historic Gothic courtyard + Garden Quad + wooded Parkland & Mound loop *(already benchmarked)* | `800 m` closed loop (`271×173×44 m`, 645 poses, 21.8M rays) | Hesai QT-64 (`±52°` FoV) | Individual VILENS-SLAM undistorted `.pcd` scans + `slam-poses.csv` | Loop-closed VILENS-SLAM poses (`0.40 m` loop closure; *other landmarks include Leica TLS*) | Already integrated (`data_oxford_spires_nc03/`); great mixed architecture-vs-foliage benchmark (`C-l1 = 8.13 cm` courtyard vs. `24.09 cm` mound canopy). |
