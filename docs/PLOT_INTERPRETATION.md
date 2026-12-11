# Plot Interpretation Guide — 2D D2Q9 Lattice Boltzmann Project (WI4049TU)

This document explains how to read and interpret every plot, schematic, and benchmark figure in this repository—covering the report figures (`docs/`), presentation visuals (`presentation/assets/`), and earlier exploratory benchmark plots (`1AB_one_cpu/` and `2A_one_GPU/`).

---

## Table of Contents

1. [Quick Reference: Metrics, Formulas & Hardware](#1-quick-reference-metrics-formulas--hardware)
2. [Physical Verification & Flow Visualisation](#2-physical-verification--flow-visualisation)
   - [`velocity_cpu.png` / `velocity.png` & Flow Animation](#21-velocity-magnitude-field-velocity_cpupng)
3. [Architecture & Algorithm Schematics](#3-architecture--algorithm-schematics)
   - [`d2q9_decomposition.png`](#31-d2q9-stencil--1d-slab-decomposition-d2q9_decompositionpng)
   - [`aos_vs_soa.pdf` / `aos_vs_soa.png`](#32-memory-layout-comparison-aos_vs_soapdf--aos_vs_soapng)
   - [`overlap_timeline.pdf` / `overlap_timeline.png`](#33-communicationcomputation-overlap-timeline-overlap_timelinepdf--overlap_timelinepng)
4. [Multi-Core CPU Scaling & Cache/NUMA Plots](#4-multi-core-cpu-scaling--cachenuma-plots)
   - [`cpu_throughput.pdf`](#41-cpu-strong-scaling-throughput--bandwidth-cpu_throughputpdf)
   - [`cpu_speedup.pdf`](#42-cpu-strong-scaling-speedup--efficiency-cpu_speeduppdf)
   - [`cpu_scaling.png`](#43-cpu-strong-vs-weak-scaling-slide-figure-cpu_scalingpng)
   - [`cpu_cache_scaling.pdf`](#44-cpu-cache-residency-numa--perf-stat-counters-cpu_cache_scalingpdf)
5. [GPU Tuning, Ablations & Multi-GPU Scaling Plots](#5-gpu-tuning-ablations--multi-gpu-scaling-plots)
   - [`gpu_block_sweep.pdf`](#51-single-gpu-block-size-tuning-gpu_block_sweeppdf)
   - [`gpu_scaling_a100.pdf` & `gpu_scaling_mig.pdf`](#52-delftblue-multi-gpu-scaling-gpu_scaling_a100pdf--gpu_scaling_migpdf)
   - [`gpu_delftblue.png`](#53-delftblue-cross-platform-summary--kernel-ablations-gpu_delftbluepng)
   - [`gpu_h100_scaling.png`](#54-helma-multi-node-18-h100-scaling-gpu_h100_scalingpng)
6. [Roofline Model Plots (Theory vs. Measurements)](#6-roofline-model-plots-theory-vs-measurements)
   - [`roofline_cpu.pdf` / `roofline_cpu.png`](#61-cpu-node-fp64-roofline-roofline_cpupdf--roofline_cpupng)
   - [`roofline_gpu.pdf` / `roofline_gpu.png`](#62-gpu-fp64-roofline-roofline_gpupdf--roofline_gpupng)
7. [Exploratory / Raw Benchmark Plots](#7-exploratory--raw-benchmark-plots)
8. [Master File Index & One-Line Takeaways](#8-master-file-index--one-line-takeaways)

---

## 1. Quick Reference: Metrics, Formulas & Hardware

Understanding six recurring quantities makes every performance plot in this project easy to read:

| Metric / Term | Formula / Value | How to Interpret It |
| :--- | :--- | :--- |
| **MLUPS / GLUPS** | $\mathrm{MLUPS} = \frac{N_x N_y N_t}{10^6 \, t}$ ($\text{GLUPS} = 10^3\,\text{MLUPS}$) | **Million (or Billion) Lattice Updates Per Second.** Higher is faster; normalises runtime across different grid sizes and step counts. |
| **Algorithmic Bytes / Cell ($B_{\mathrm{alg}}$)** | $2 \times Q \times b = 2 \times 9 \times 8 = \mathbf{144\;\text{B/cell}}$ (FP64) | Minimum memory traffic per cell for a **fused** pull-streaming + collision pass (read 9 doubles from $A$, write 9 doubles to $B$). Unfused code doubles this to 288 B/cell. |
| **Effective Bandwidth ($B_{\mathrm{eff}}$)** | $B_{\mathrm{eff}} = 0.144 \times \mathrm{MLUPS}\;\text{(GB/s)}$ | Useful algorithmic memory throughput sustained by the solver. Compare directly against hardware DRAM/HBM2e peak bandwidth. |
| **Arithmetic Intensity ($I$)** | $I_{\mathrm{alg}} = \frac{F}{B_{\mathrm{alg}}} = \frac{142\;\text{FLOPs}}{144\;\text{B}} \approx \mathbf{0.99\;\text{FLOP/B}}$ | Ratio of floating-point work to memory bytes moved. On CPUs with cache write-allocate (Read-For-Ownership, +72 B/cell), physical intensity shifts left to $I_{\mathrm{RFO}} = 142/216 \approx \mathbf{0.66\;\text{FLOP/B}}$. |
| **Strong Scaling ($S(P), E(P)$)** | $S(P) = \frac{T(1)}{T(P)},\quad E(P) = \frac{S(P)}{P} \times 100\%$ | **Fixed global grid**, increasing workers $P$. Tests how fast a fixed problem can be solved; eventually limited by shrinking work per worker, halo ratio $6bP/N_y$, or shared memory bandwidth. |
| **Weak Scaling ($E_{\mathrm{weak}}$)** | $E_{\mathrm{weak}}(P) = \frac{T(1, N_0)}{T(P, P N_0)} \times 100\%$ | **Fixed work per worker** ($N \propto P$). Ideal scaling keeps runtime flat ($E_{\mathrm{weak}} = 100\%$) and aggregate throughput growing linearly with $P$. Drops reveal shared resource contention (e.g., CPU DRAM saturation) or inter-node communication growth. |

### Hardware Baselines Referenced Across Plots

| Platform | Configuration | FP64 Peak ($\Pi_{\mathrm{peak}}$) | Memory BW ($B_{\mathrm{mem}}$) | Ridge Point $I^* = \Pi_{\mathrm{peak}}/B_{\mathrm{mem}}$ | Roofline Ceiling ($\mathrm{MLUPS}_{\max}$) |
| :--- | :--- | ---: | ---: | ---: | ---: |
| **DelftBlue `compute-p1` (1 socket)** | 1× Xeon Gold 6248R (24 cores, 35.75 MB L3, 6 DDR4 ch.) | 1,920 GF/s | 132 GB/s | 14.5 FLOP/B | 917 MLUPS |
| **DelftBlue `compute-p1` (1 node)** | 2× Xeon Gold 6248R (48 cores, 71.5 MB L3, 12 DDR4 ch.) | 3,840 GF/s | 264 GB/s | 14.5 FLOP/B | 1,833 MLUPS |
| **DelftBlue `gpu-a100-small`** | 1× A100 MIG `1g.10gb` (14 SMs, 1/8 HBM2e) | 1,257 GF/s | 241.9 GB/s (213.1 STREAM) | 5.2 FLOP/B | 1,680 MLUPS |
| **DelftBlue `gpu-a100`** | 1× Full A100 80GB PCIe (108 SMs) | 9,700 GF/s | 1,935 GB/s | 5.0 FLOP/B | 13,438 MLUPS |
| **Helma `h100`** | 1× / 8× H100 94GB HBM2e (up to 2 nodes × 4 GPUs) | 30 / 240 TF/s | 2.40 / 19.2 TB/s | 12.5 FLOP/B | 16,667 / 133,333 MLUPS |

> **Core takeaway behind almost every plot:** Because $I_{\mathrm{alg}} \approx 0.99\;\text{FLOP/B}$ is **$5\times$ to $15\times$ below** every platform's ridge point $I^*$, every solver in this project is **strictly memory-bandwidth bound**. Performance scales with effective memory bandwidth, not peak FLOP/s.

---

## 2. Physical Verification & Flow Visualisation

### 2.1 Velocity Magnitude Field (`velocity_cpu.png`)
- **Files:** `docs/velocity_cpu.png`, `1AB_one_cpu/velocity.png`, `presentation/assets/velocity_cpu.png` (generated by `plot_velocity.py`; animated companion: `docs/Streaming and animation gif.gif`)
- **What it shows:** A 2D heatmap of local flow speed $|\mathbf{u}(x,y)|$ in lattice units across an $800\times 200$ channel at $\mathrm{Re}=100$ and inlet velocity $u_{\mathrm{in}}=0.05$ ($\mathrm{Ma}\approx 0.087$).
- **Axes & colour scale:**
  - $x$ (0–800 cells): streamwise direction, flow enters from the left ($x=0$) and exits to the right ($x=799$).
  - $y$ (0–200 cells): channel height between solid top and bottom no-slip walls.
  - Colourbar (`viridis`): speed $|\mathbf{u}|$ from dark purple ($0$) to bright yellow ($\approx 0.075$). Solid obstacle cells are masked in flat grey.
- **How to interpret the physics:**
  1. **Grey circle at $(x,y) = (160, 100)$ ($D = 40$ cells):** The solid circular cylinder. Its interior and boundary have $|\mathbf{u}| = 0$, verifying bounce-back no-slip conditions.
  2. **Dark purple bands along $y=0$ and $y=199$:** Viscous boundary layers growing from the inlet along both no-slip channel walls.
  3. **Bright yellow lobes above and below the cylinder ($|\mathbf{u}| \approx 0.075$):** Flow acceleration through the narrower gap between the cylinder flanks and the channel walls (mass conservation / Venturi effect, $\sim 1.5\times u_{\mathrm{in}}$).
  4. **Dark purple region immediately behind the cylinder ($x \approx 180\text{--}290$):** Low-speed recirculation wake (twin counter-rotating vortices developing behind the bluff body at $\mathrm{Re}=100$).
  5. **Smooth green-to-teal field at the right edge ($x=799$):** Confirms the zero-gradient Neumann outlet lets the flow exit cleanly without unphysical pressure reflections.
- **Verification link:** Parallel CPU ($P=48$) and GPU (1-GPU and 2-GPU SoA/AoS/host-staged) runs reproduce the $P=1$ CPU `velocity.dat` identically to every printed digit ($\epsilon_{2,|\mathbf{u}|} = \epsilon_{\infty,|\mathbf{u}|} = 0$ at `%.5e` precision), so this single field visually represents all solver variants.

---

## 3. Architecture & Algorithm Schematics

### 3.1 D2Q9 Stencil & 1D Slab Decomposition (`d2q9_decomposition.png`)
- **File:** `presentation/assets/d2q9_decomposition.png` (generated by `presentation/generate_slide_assets.py`)
- **Left panel — D2Q9 Discrete Velocities:**
  - Shows the 9 lattice velocity directions $c_0$–$c_8$ originating from a cell.
  - **Colour coding explains halo selectivity:**
    - **Green arrows ($f_2, f_5, f_6$):** The only 3 populations moving **upward** ($c_{iy}=+1$) that cross a horizontal top slab interface.
    - **Coral arrows ($f_4, f_7, f_8$):** The only 3 populations moving **downward** ($c_{iy}=-1$) that cross a horizontal bottom slab interface.
    - **Blue arrows ($f_1, f_3$) & centre dot ($c_0$):** Stay within the same row ($c_{iy}=0$) and **never** need to be sent across horizontal MPI boundaries.
- **Right panel — 1D Horizontal Slab Decomposition:**
  - Shows the channel partitioned along $y$ into $P$ horizontal strips (`Rank 0` at bottom, interior slabs, `Rank P-1` at top), with shaded top/bottom **ghost rows** on each slab.
  - Top and bottom domain boundaries act as solid no-slip bounce-back ghost rows (`MPI_PROC_NULL` neighbours).
  - Green and coral arrows on the right show the selective 3-population halo exchange between neighbouring ranks: only $3 N_x b$ bytes move in each direction instead of $9 N_x b$, cutting GPU MPI message volume **$3\times$**.
  - **Scaling implication:** Because each rank owns $N_x (N_y/P)$ cells while exchanging $6 N_x b$ bytes, the communication-to-computation ratio is $6bP / N_y$. Taller grids (larger $N_y$) dilute communication overhead; large $P$ on thin slabs increases it.

### 3.2 Memory Layout Comparison (`aos_vs_soa.pdf` / `aos_vs_soa.png`)
- **Files:** `docs/aos_vs_soa.pdf`, `presentation/assets/aos_vs_soa.png` (generated by `benchmarks/generate_aos_soa_diagram.py`)
- **What it shows:** How the 9 FP64 populations $f_0 \dots f_8$ of neighbouring cells along $x$ sit in linear memory, and which addresses consecutive GPU threads `T0, T1, T2, T3` in a 32-thread warp access when loading $f_0$.
- **Top panel — Array-of-Structures (AoS), `f[(y*nx + x)*9 + i]`:**
  - All 9 directions of cell 0 sit together, followed by all 9 of cell 1, etc.
  - **Red arrows (`T0`–`T3`):** Adjacent GPU threads jump by **9 doubles = 72 bytes** to read $f_0(0), f_0(1), f_0(2), f_0(3)$. This non-coalesced stride wastes memory transactions and stalls GPU throughput.
  - **Why AoS is still used on CPU (`lbm_mpi.c`):** A single CPU core processes one cell at a time (all 9 directions fit in ~1–2 cache lines), and a full horizontal row is contiguous in memory for pack-free `MPI_Sendrecv`.
- **Bottom panel — Structure-of-Arrays (SoA), `f[(i*nrows + y)*nx + x]`:**
  - Each direction $i$ occupies its own contiguous plane: $f_0(0), f_0(1), f_0(2), f_0(3), \dots$ followed by the $f_1$ plane, etc.
  - **Teal arrows (`T0`–`T3`):** Adjacent GPU threads read consecutive **8-byte** addresses, merging into fully coalesced 32-thread warp transactions.
  - **Measured impact:** **$1.71\text{--}1.75\times$ faster** on A100 MIG (`1,351` vs `771 MLUPS`). (The speedup is $1.75\times$ rather than the naive $9\times$ stride ratio because A100's L2 cache sectors partially reuse neighbouring AoS elements fetched into cache.)

### 3.3 Communication–Computation Overlap Timeline (`overlap_timeline.pdf` / `overlap_timeline.png`)
- **Files:** `docs/overlap_timeline.pdf` (from `docs/overlap_timeline.tex`), `presentation/assets/overlap_timeline.png`
- **What it shows:** An illustrative single-step execution timeline on one GPU rank comparing sequential halo exchange (`overlap = 0`, top) against dual-stream asynchronous overlap (`overlap = 1`, bottom).
- **Lanes / colours:**
  - `s_comp` (blue / teal): GPU compute stream running `lbm_step` and the small `outlet` kernel.
  - `s_halo` (orange / coral): Dedicated non-blocking GPU stream for halo `pack` and `unpack`.
  - `host (MPI)` (grey / red): CPU-driven MPI halo transfer.
- **How to read the two rows:**
  - **Top (`overlap = 0`):** Everything runs sequentially on one stream: `pack` $\to$ blocking `MPI_Sendrecv` $\to$ `unpack` $\to$ `lbm_step` (all rows) $\to$ `outlet`. Total step time is $T_{\mathrm{halo}} + T_{\mathrm{int}} + T_{\mathrm{edge}} + T_{\mathrm{bc}}$.
  - **Bottom (`overlap = 1`):** Immediately after launching `pack` on `s_halo`, `s_comp` begins updating all **interior rows** ($2 \dots n_{y,\mathrm{loc}}-1$), which do not read ghost rows. Meanwhile, the host executes non-blocking `MPI_Irecv`/`MPI_Isend` + `MPI_Waitall` and launches `unpack` on `s_halo`.
  - **Synchronisation arrow (`e_halo`):** A CUDA event ensures `s_comp` waits for `unpack` to finish *only* before computing the 2 **edge rows** (row $1$ and row $n_{y,\mathrm{loc}}$) that depend on ghost values.
  - **Bottom bracket ("time saved"):** Visually shows the ideal hiding gain $\min(T_{\mathrm{halo}}, T_{\mathrm{int}})$, reducing step time to $\max(T_{\mathrm{halo}}, T_{\mathrm{int}}) + T_{\mathrm{edge}} + T_{\mathrm{bc}}$.
  - **Important caveat:** Block widths are **illustrative** (not to scale). On real runs, if $T_{\mathrm{halo}} \ll T_{\mathrm{int}}$ (e.g., 1 GPU or intra-node MIG), overlap gives tiny gains or slight launch overhead ($-0.3\%$ to $-2.4\%$ at $P=1$); on 2-node 8-H100 strong scaling where inter-node latency is significant, it recovers up to **$+4.27\%$**.

---

## 4. Multi-Core CPU Scaling & Cache/NUMA Plots

### 4.1 CPU Strong Scaling: Throughput & Bandwidth (`cpu_throughput.pdf`)
- **File:** `docs/cpu_throughput.pdf` (Report Figure `fig:cpu-throughput`)
- **Experiment:** DelftBlue `compute-p1` (2× Xeon Gold 6248R, 48 cores), fixed grid $1600\times 400$, 5,000 steps, mean of 5 runs.
- **How to read the dual y-axes:**
  - **Left axis:** Aggregate throughput in **MLUPS**.
  - **Right axis:** Effective algorithmic memory bandwidth $B_{\mathrm{eff}} = 0.144 \times \mathrm{MLUPS}$ in **GB/s**. Because the two axes are strictly proportional, every data point can be read simultaneously in lattice updates and memory bandwidth.
- **Key features to point out:**
  - **Linear regime ($P = 1 \to 16$):** Throughput climbs nearly straight from $29.3\;\text{MLUPS}$ ($4.2\;\text{GB/s}$) to $418\;\text{MLUPS}$ ($60\;\text{GB/s}$). Single-socket DDR4 channels are not yet saturated.
  - **Sub-linear bending ($P = 16 \to 32 \to 48$):** The slope flattens between 16 and 48 cores, reaching $699\;\text{MLUPS}$ ($101\;\text{GB/s}$) at $P=32$ and $966\;\text{MLUPS}$ ($139\;\text{GB/s}$) at $P=48$.
  - **Why it bends:** Not compute limits, but shared DDR4 memory-controller saturation across the two sockets (plus growing halo overhead as slabs thin from 400 rows down to ~8.3 rows/rank). Note that $139\;\text{GB/s}$ algorithmic corresponds to $\sim 209\;\text{GB/s}$ physical DRAM traffic once CPU cache write-allocate ($1.5\times$) is included—approaching the $264\;\text{GB/s}$ node ceiling.

### 4.2 CPU Strong Scaling: Speedup & Efficiency (`cpu_speedup.pdf`)
- **File:** `docs/cpu_speedup.pdf` (Report Figure `fig:cpu-speedup`)
- **Experiment:** Same dataset as `cpu_throughput.pdf` ($1600\times 400$, $P=1\text{--}48$).
- **Curves:**
  - **Dashed grey diagonal:** Ideal linear speedup ($S(P) = P$, i.e., 100% parallel efficiency).
  - **Solid blue line:** Measured speedup $S(P) = T(1)/T(P)$, annotated with exact speedup and parallel efficiency $E(P) = S(P)/P$.
- **How to interpret:**
  - Up to $P=16$, the blue curve tracks closely beneath the ideal diagonal ($7.6\times$ / 95% at $P=8$; $14.3\times$ / 89% at $P=16$).
  - Beyond $P=16$, the vertical gap between measured and ideal widens ($23.8\times$ / 75% at $P=32$; $33.0\times$ / 69% at $P=48$). That gap represents the combined cost of shared DDR4 bandwidth contention and thinner-slab MPI halo synchronisation.

### 4.3 CPU Strong vs. Weak Scaling Slide Figure (`cpu_scaling.png`)
- **File:** `presentation/assets/cpu_scaling.png` (generated by `presentation/generate_slide_assets.py`)
- **Left panel:** Strong-scaling speedup on $1600\times 400$ (same interpretation as `cpu_speedup.pdf`).
- **Right panel — Strong Efficiency vs. Weak Efficiency:**
  - **Blue circles (`Strong eff. E(P)`):** Fixed $1600\times 400$ grid (ends at **68.7%** at $P=48$).
  - **Coral squares (`Weak eff. E_weak`):** Problem grows proportionally with ranks ($1600 \times 100P$, constant 160k cells/rank and constant halo size per rank; ends at **59.6%** / 847 MLUPS at $P=48$).
  - **Vertical dotted line at $P=24$:** Marks the 1-socket $\to$ 2-socket boundary.
- **Why weak efficiency is *lower* than strong efficiency at $P=32, 48$ (a classic HPC diagnostic!):**
  - If MPI halo latency on shrinking slabs were the main bottleneck, weak scaling (which keeps local work and halo size constant) would stay near 100% while strong scaling would drop.
  - Instead, weak efficiency drops *more* sharply (to 59.6%). Why? In strong scaling ($1600\times 400 = 92\;\text{MB}$), shrinking per-rank slabs benefit from partial L3 cache residency (71.5 MB total L3). In weak scaling ($1600\times 4800 = 1.11\;\text{GB}$ at $P=48$), the working set completely overflows L3 into pure DRAM, exposing raw DDR4 channel saturation across all 48 cores.

### 4.4 CPU Cache Residency, NUMA & `perf stat` Counters (`cpu_cache_scaling.pdf`)
- **File:** `docs/cpu_cache_scaling.pdf` (Report Figure `fig:cpu-cache-scaling`, generated by `benchmarks/generate_cpu_cache_plot.py`, DelftBlue Job 1729839 with `--cpu-bind=cores`)
- **Left panel — Strong-Scaling Efficiency vs. Memory Footprint:**
  - Compares $E(P)$ across $P=1\text{--}48$ for three grid footprints deliberately chosen to straddle the node's L3 cache hierarchy (**35.75 MB on 1 socket**, **71.5 MB on 2 sockets**).
  - The shaded right region ($P > 24$) indicates when Socket 2 becomes active (doubling both L3 cache to 71.5 MB and DDR4 channels from 6 to 12).
  - **Three distinct architectural signatures to read:**
    1. **Teal curve — $800\times 200$ (23 MB, fits 1-socket L3):** Peaks **above the 100% dashed line** at $P=4$ (**$S=4.02\times$, $E=100.61\%$** — genuine cache-induced **superlinear speedup** as per-rank working sets shrink from 23 MB to 5.8 MB across private L2/L3 slices). At $P=48$, it drops lowest (61.9%) because each rank holds only ~4 rows, so halo overhead dominates.
    2. **Coral curve — $1200\times 300$ (52 MB, exceeds 1-socket L3 but fits 2-socket L3):** Stays completely **flat at 79.5%** from $P=24$ to $P=32$ because bringing Socket 2 online raises combined L3 capacity to 71.5 MB, suddenly fitting the entire 52 MB domain in L3.
    3. **Navy curve — $1600\times 400$ (92 MB, exceeds total node L3):** Dips to **70.9%** at $P=24$ when Socket 0's 6 DDR4 channels saturate, then **jumps upward to 74.5%** at $P=32$ as Socket 1 unlocks 6 additional DDR4 memory channels (**NUMA bandwidth recovery**).
- **Right panel — Hardware `perf stat` Counters on $800\times 200$ (1,000 steps):**
  - **Bars (left axis):** Hardware cache-miss rate (%) with error bars across sampled ranks.
  - **Dashed navy diamonds (right axis):** Instructions per cycle (IPC).
  - **How it proves the left panel:** Moving from $P=1$ to $P=8$, the cache-miss rate plunges **$\sim 5\times$** (from **23.3%** down to **5.0%**) while IPC stays high ($\approx 1.34$), directly proving cache-residency gains. At $P=48$, cache misses rebound to **27.8%** and IPC falls to **0.90** as MPI boundary traffic and synchronisation dominate 4-row slabs.

---

## 5. GPU Tuning, Ablations & Multi-GPU Scaling Plots

### 5.1 Single-GPU Block-Size Tuning (`gpu_block_sweep.pdf`)
- **File:** `docs/gpu_block_sweep.pdf` (Report Figure `fig:gpu-block`)
- **Experiment:** `2A_one_GPU/lbm_cuda_1gpu.cu` on A100 MIG `1g.10gb`, grid $1600\times 400$, 5,000 steps, sweeping 1D CUDA block size `block` $\in \{32, 64, 128, 256, 512\}$.
- **How to read the plot:**
  - Dual y-axes: throughput in **MLUPS** (left) and effective bandwidth $B_{\mathrm{eff}}$ in **GB/s** (right). The darkest bar (`64`) marks the peak.
  - **Flat plateau (`32, 64, 128`):** Throughput is virtually identical at 881, **887** (peak, 128 GB/s), and 878 MLUPS. Any of these sizes achieves full warp coalescing (multiples of 32) and high SM occupancy.
  - **Sharp drop (`256, 512`):** Throughput falls by **$-12.9\%$** at 256 (772 MLUPS) and **$-23.0\%$** at 512 (683 MLUPS).
- **Why performance drops at large block sizes:** Each thread holds `double f[9]` plus velocity/equilibrium temporaries in registers. Large thread blocks multiply per-block register consumption, hitting the SM register-file cap and forcing fewer concurrent blocks/warps per SM (**occupancy drop**), which reduces memory-latency hiding. (Confirmed on $8000\times 2000$, where tail-block padding waste is only 4% yet `block=512` still drops 17.1%.)

### 5.2 DelftBlue Multi-GPU Scaling (`gpu_scaling_a100.pdf` & `gpu_scaling_mig.pdf`)
- **Files:** `docs/gpu_scaling_a100.pdf` (Report Fig. `fig:gpu-scaling-a100`) and `docs/gpu_scaling_mig.pdf` (Report Fig. `fig:gpu-scaling-mig`), generated by `benchmarks/generate_gpu_scaling_plots.py` from `2B2_cuda_aware_MPI/bench_1565618.csv` and `bench_1565640.csv`.
- **What both plots show:** Grouped bar charts comparing **1 GPU** (lighter bar, annotated with MLUPS and $B_{\mathrm{eff}}$) vs. **2 GPUs with CUDA-aware MPI** (darker bar, annotated with MLUPS, speedup $S(2)$, and strong efficiency $E(2)$) across two large grids: $4000\times 1000$ (20k steps) and $8000\times 2000$ (10k steps), with `block=128` and tiny $\pm\text{SD}$ error bars over 3 repeats.
- **Reading `gpu_scaling_a100.pdf` (Full NVIDIA A100 80GB PCIe):**
  - On $4000\times 1000$: 1 GPU reaches **9,304 MLUPS** (1,340 GB/s); 2 GPUs reach **14,429 MLUPS** (**$1.55\times$, 78% efficiency**).
  - On $8000\times 2000$: 1 GPU reaches **9,858 MLUPS** (1,420 GB/s, 73.4% HBM2e peak); 2 GPUs reach **18,081 MLUPS** (**$1.83\times$, 92% efficiency**).
  - **Why efficiency jumps from 78% to 92% on the larger grid:** Doubling both $N_x$ and $N_y$ **quadruples** compute work per step ($0.43\;\text{ms} \to 1.62\;\text{ms}$ on 1 GPU) while only **doubling** halo volume ($96\;\text{kB} \to 192\;\text{kB}$, keeping unoverlapped halo overhead around $62\text{--}73\;\mu\text{s/step}$). This directly validates the communication-to-computation ratio $6bP/N_y$.
- **Reading `gpu_scaling_mig.pdf` (Fractional A100 MIG `1g.10gb` Slices):**
  - Notice the y-axis scale is roughly **$7\times$ smaller** (~3,750 max vs. ~24,500 max on full A100) because a `1g.10gb` MIG slice has 1/8 of the A100's HBM2e bandwidth (242 vs. 1,935 GB/s).
  - On $4000\times 1000$: **1,335 $\to$ 2,557 MLUPS** (**$1.92\times$, 96% efficiency**).
  - On $8000\times 2000$: **1,352 $\to$ 2,673 MLUPS** (**$1.98\times$, 99% efficiency**).
  - **Why MIG shows *higher* scaling efficiency (96–99%) than full A100 (78–92%):** A subtle and important HPC insight! Higher parallel efficiency does *not* mean MIG is faster—it means each MIG compute step takes $\sim 7\times$ longer ($3.0\text{--}11.8\;\text{ms}$), so the same sub-$100\;\mu\text{s}$ MPI halo overhead is only 1–4% of total step time.

### 5.3 DelftBlue Cross-Platform Summary & Kernel Ablations (`gpu_delftblue.png`)
- **File:** `presentation/assets/gpu_delftblue.png` (generated by `presentation/generate_slide_assets.py`)
- **Left panel — DelftBlue Throughput (CPU vs. MIG vs. A100):**
  - Bars progress left-to-right from `CPU 48c (4k×1k)` (**683 MLUPS**) $\to$ `1× MIG` (**1,335**) $\to$ `2× MIG` (**2,673**) $\to$ `1× A100 (4k×1k)` (**9,304**) $\to$ `1× A100 (8k×2k)` (**9,858**) $\to$ `2× A100 (8k×2k)` (**18,081**).
  - **Apples-to-apples headline:** On the identical DRAM-bound $4000\times 1000$ grid, **1 full A100 beats a 48-core CPU node by $13.6\times$** (and even a single fractional `1g.10gb` MIG slice beats 48 CPU cores by $1.96\times$).
- **Right panel — GPU Kernel Ablations on MIG `1g.10gb` ($8000\times 2000$):**
  - Isolates three specific GPU engineering optimisations, step by step:
    1. **Block-size register pressure (`b=512` vs `b=128` on 1-GPU no-ghost):** 753 $\to$ 908 MLUPS (+20.6% by avoiding occupancy loss).
    2. **Ghost-row branch elimination (`1-GPU no-ghost b=128` vs `Modular SoA 1 MIG`):** 908 $\to$ 1,351 MLUPS (**$+48.7\%$**!). Padding top and bottom solid ghost rows in `lbm_mpi_cuda` removes the per-direction `ys < 0 || ys >= ny` bounds checks from the inner 9-direction streaming loop.
    3. **Memory layout coalescing (`Modular AoS` coral vs `Modular SoA` teal):** 771 $\to$ 1,351 MLUPS on 1 MIG and 1,527 $\to$ 2,670 MLUPS on 2 MIGs (**$1.75\times$ speedup**).

### 5.4 Helma Multi-Node 1–8 H100 Scaling (`gpu_h100_scaling.png`)
- **File:** `presentation/assets/gpu_h100_scaling.png` (generated by `presentation/generate_slide_assets.py`, data from 96 runs across 2 nodes × 4 NVIDIA H100 94GB GPUs)
- **Vertical dotted line at $P = 4.5$:** Separates single-node runs ($P = 1, 2, 4$, fast intra-node interconnect) from multi-node runs ($P = 8$, 2 nodes communicating over the inter-node network).
- **Left panel — Strong Scaling ($8000\times 2000$, throughput in GLUPS):**
  - Compares dashed ideal linear scaling against three algorithmic configurations:
    - `split=y, ovl=0` (coral squares, horizontal slabs, no overlap): **75.4 GLUPS** (73.1% eff. at $P=8$).
    - `split=x, ovl=0` (blue triangles, vertical slabs, no overlap): **77.6 GLUPS** (75.2% eff. at $P=8$).
    - `split=y, ovl=1` (teal circles, horizontal slabs + dual-stream overlap): **78.6 GLUPS** (11.3 TB/s, $6.10\times$, **76.3% eff.** at $P=8$).
  - **How to interpret the split-axis vs. overlap trade-off:**
    - Without overlap (`ovl=0`), cutting the 4:1 channel vertically (`split=x`) shrinks the inter-node halo **$4\times$** (48 kB instead of 192 kB), beating `split=y` by **+2.87%**.
    - Once dual-stream overlap (`ovl=1`) hides that 192 kB inter-node transfer behind interior row updates, `split=y` gains **+4.27%** and takes the lead—because horizontal slabs preserve contiguous row packing and full $N_x$-wide coalesced warps.
- **Right panel — Weak Scaling (4M cells/GPU, up to $11314\times 2828$ at $P=8$):**
  - Both curves track closely below the ideal linear line across the 1-node $\to$ 2-node boundary.
  - With overlap (`split=y, ovl=1`), throughput climbs from 12.1 GLUPS ($P=1$) to **87.5 GLUPS (12.6 TB/s)** at $P=8$—retaining **90.7% weak efficiency** across 2 nodes (vs. 89.2% without overlap).

---

## 6. Roofline Model Plots (Theory vs. Measurements)

> **How to read any Roofline plot (log–log axes):**
> - **X-axis:** Arithmetic Intensity $I$ (FLOP/byte). Moving right means doing more math per byte transferred.
> - **Y-axis:** Attainable / Measured FP64 performance (GFLOP/s), computed from throughput as $\Pi = \mathrm{MLUPS} \times 142 / 1000$.
> - **Slanted left roof:** Memory-bandwidth ceiling ($\Pi = B_{\mathrm{mem}} \cdot I$). Because the axes are log–log, every platform's bandwidth limit is a parallel diagonal line of slope 1.
> - **Flat right roof:** Peak FP64 compute ceiling ($\Pi = \Pi_{\mathrm{peak}}$).
> - **Ridge point ($I^*$):** The "knee" where the diagonal and flat ceilings meet. Any kernel plotting **to the left of $I^*$** is **memory-bandwidth bound**; any kernel to the right is compute bound.
> - **Vertical distance to the roof:** How close the implementation gets to the theoretical hardware limit at its arithmetic intensity.

### 6.1 CPU Node FP64 Roofline (`roofline_cpu.pdf` / `roofline_cpu.png`)
- **Files:** `docs/roofline_cpu.pdf`, `presentation/assets/roofline_cpu.png` (generated by `benchmarks/generate_rooflines.py`)
- **Ceilings shown:**
  - Dark navy solid line: Full 48-core node (264 GB/s, 3.84 TFLOP/s, ridge $I^* = 14.5\;\text{FLOP/B}$).
  - Light blue dashed line: 1 socket / 24 cores (132 GB/s, 1.92 TFLOP/s).
- **Vertical intensity lines:**
  - Dotted grey line at $I_{\mathrm{alg}} = 0.99\;\text{FLOP/B}$: Ideal fused algorithmic fig:cpu-cache-scalingintensity (node bandwidth roof here is **260 GFLOP/s**, well below the 3,840 GFLOP/s compute peak).
  - Dash-dotted rose line at $I_{\mathrm{RFO}} = 0.66\;\text{FLOP/B}$: Effective physical intensity after accounting for x86 cache **write-allocate (Read-For-Ownership)**, which reads cache lines of output array $B$ before overwriting them (+72 B/cell $\implies 216\;\text{B/cell}$ total).
- **Data points & how to read them:**
  - **Coloured circles climbing up $I_{\mathrm{alg}}$ ($P = 1, 4, 8, 16, 32, 48$ on $1600\times 400$):** Performance climbs from 4.2 GF/s ($P=1$) to **137.2 GF/s** at $P=48$ (**52.7%** of the 260 GF/s algorithmic roof). Notice that $P=1$ sits very low because one scalar core cannot saturate 12 DDR4 channels (and AoS + modulo indexing inhibit AVX-512 vectorisation).
  - **Dashed rose arrow shifting $P=48$ left to the hollow rose circle at $I_{\mathrm{RFO}} = 0.66$:** Crucial physical explanation! Once write-allocate traffic is included, the exact same 137.2 GF/s measurement sits at **79% of the physical DRAM bandwidth roof**—proving the 48-core CPU solver is nearly saturating physical memory bandwidth.
  - **Orange diamond (`P=48, 4000×1000, DRAM`, 96.9 GF/s, 37.2% alg.):** Sits noticeably below $1600\times 400$ because a 576 MB grid completely overflows the 71.5 MB L3 cache, removing the partial L3 reuse enjoyed by $1600\times 400$ (92 MB).

### 6.2 GPU FP64 Roofline (`roofline_gpu.pdf` / `roofline_gpu.png`)
- **Files:** `docs/roofline_gpu.pdf`, `presentation/assets/roofline_gpu.png` (generated by `benchmarks/generate_rooflines.py`)
- **Ceilings shown (bottom to top):**
  - Orange (solid / dashed / dotted): 1× MIG `1g.10gb` (242 GB/s), 2× MIG (484 GB/s), and **1× MIG empirical STREAM Triad (213 GB/s)**—the realistic achievable bandwidth limit measured directly on the hardware.
  - Blue (solid / dashed): 1× A100 80GB PCIe (1.94 TB/s, ridge $I^*=5.0$) and 2× A100 (3.87 TB/s).
  - Teal (solid / dashed): 1× H100 94GB (2.40 TB/s, ridge $I^*=12.5$) and 8× H100 across 2 nodes (19.2 TB/s, 240 TF/s).
- **How to read the vertical stack of markers at $I_{\mathrm{alg}} = 0.99\;\text{FLOP/B}$:**
  - Every GPU point sits **far left** of both the A100 ridge ($5.0$) and H100 ridge ($12.5$), proving memory bandwidth—not FP64 Tensor/CUDA cores—governs every single GPU run.
  - **SoA vs. AoS gap (bottom two orange/red markers):** `1× MIG AoS` (red downward triangle, 109 GF/s, 45.9%) sits well below the orange ceiling, whereas `1× MIG SoA` (orange circle, 192 GF/s) jumps **$1.75\times$** to **80.5% of theoretical MIG peak** and **91.3% of the dotted empirical STREAM Triad roof**—demonstrating near-optimal kernel efficiency.
  - **Scaling up the hardware ladder:**
    - `2× MIG weak`: 385 GF/s (80.6% of 2× MIG ceiling).
    - `1× A100` / `2× A100`: 1,400 GF/s (73.4%) and 2,568 GF/s (67.3%).
    - `1× H100` / `4× H100` / `8× H100 strong` / `8× H100 weak`: 1,830 GF/s (77.3%), 6,377 GF/s (67.4%), 11,163 GF/s (59.0%), and **12,431 GF/s (65.7% of the 19.2 TB/s 8-GPU aggregate roof)**.
  - **What the gap above the top markers tells you:** Single-GPU runs sit right near the empirical HBM2e ceiling (~73–81% datasheet, ~91% STREAM). Multi-GPU points sit slightly lower beneath their aggregate dashed ceilings because of MPI halo communication overhead. To beat these ceilings further, one must move **right** on the Roofline (higher $I$) or reduce bytes per cell via **FP32** ($2\times$ higher MLUPS roof) or **in-place AA-pattern** streaming.

---

## 7. Exploratory / Raw Benchmark Plots

These earlier diagnostic plots were generated directly by the SLURM benchmark scripts during development and sit alongside their raw CSV logs. They were superseded in the report by the cleaner vector PDFs in `docs/`, but provide useful historical context:

| File | Grid & Settings | What It Shows & How to Interpret It |
| :--- | :--- | :--- |
| `1AB_one_cpu/benchmark_results/cpu_1553491/benchmark_cpu.png` | $800\times 200$, 5k steps, $P\in\{1,2,4,8,16\}$, $n=5$ | Two-panel plot (left: mean MLUPS vs. ranks; right: measured vs. ideal speedup). Shows near-ideal scaling up to $P=8$ ($\approx 8\times$) and slight drop at $P=16$ ($\approx 14.5\times$, ~400 MLUPS). |
| `1AB_one_cpu/benchmark_results/cpu_1553709/benchmark_cpu.png` | $800\times 200$, 5k steps, finer sweep $P\in\{1,2,4,6,8,10,12,14,16\}$, $n=5$ | Same two-panel layout with finer rank granularity. **Notable feature:** measured speedup sits slightly *above* the dashed ideal line around $P=4\text{--}10$ (slight superlinearity on the 23 MB grid), which motivated the controlled core-pinned L3/`perf stat` investigation in `docs/cpu_cache_scaling.pdf`. |
| `1AB_one_cpu/benchmark_results/cpu_1554034/benchmark_cpu.png` | $1600\times 400$, 5k steps, partial sweep $P\in\{1,2,4\}$ | Early verification run on $1600\times 400$ showing near-linear scaling ($3.92\times$ at $P=4$, 115 MLUPS) before the complete 48-core run (`cpu_1565605`) used in `docs/cpu_throughput.pdf` and `docs/cpu_speedup.pdf`. |
| `2A_one_GPU/benchmark_results/gpu_1565417/benchmark_gpu.png` | $1600\times 400$, 5k steps, MIG `1g.10gb`, `block` $\in\{32..512\}$, $n=5$ | Raw two-panel version of `docs/gpu_block_sweep.pdf`. Left panel plots mean MLUPS vs. block size; right panel plots **relative speedup normalised to `block=32`** (dashed baseline at $1.00\times$), making the slight peak at `64` ($1.006\times$) and register-pressure drops at `256` ($0.876\times$) and `512` ($0.774\times$) immediately visible. |

---

## 8. Master File Index & One-Line Takeaways

| Plot File | Used In | One-Line Takeaway |
| :--- | :--- | :--- |
| `docs/velocity_cpu.png` (`presentation/assets/velocity_cpu.png`, `1AB_one_cpu/velocity.png`) | Report Fig. 2, Slide 1 | Physically valid $\mathrm{Re}=100$ channel flow: zero speed on solid walls/cylinder, flank acceleration ($\sim 0.075$), clean wake, reflection-free outlet. |
| `presentation/assets/d2q9_decomposition.png` | Slide 3 | Only 3 of 9 D2Q9 populations cross each horizontal slab boundary ($f_{2,5,6}$ up, $f_{4,7,8}$ down), cutting GPU halo traffic $3\times$. |
| `docs/aos_vs_soa.pdf` (`presentation/assets/aos_vs_soa.png`) | Report Fig. 1, Slide 4 | SoA eliminates AoS's 72 B GPU warp stride in favour of 8 B coalesced accesses, delivering a $1.71\text{--}1.75\times$ speedup. |
| `docs/overlap_timeline.pdf` (`presentation/assets/overlap_timeline.png`) | Report App. Fig., Slide B2 | Dual-stream overlap hides halo pack/MPI/unpack on `s_halo` behind interior row updates on `s_comp` via CUDA event `e_halo`. |
| `docs/cpu_throughput.pdf` | Report Fig. 3 | CPU throughput scales linearly to $P=16$ (418 MLUPS) then bends to 966 MLUPS (139 GB/s) at $P=48$ as DDR4 channels saturate. |
| `docs/cpu_speedup.pdf` | Report Fig. 4 | CPU strong scaling achieves $33.0\times$ speedup (69% efficiency) at $P=48$, maintaining $\ge 89\%$ efficiency through $P=16$. |
| `presentation/assets/cpu_scaling.png` | Slide 6 | CPU weak efficiency drops to 59.6% at $P=48$ (lower than strong scaling's 68.7%), proving shared DDR4 saturation—not halo size—is the bottleneck. |
| `docs/cpu_cache_scaling.pdf` | Report Fig. 5 | Three L3-straddling grids + `perf stat` prove 100.6% cache-induced superlinearity at $P=4$ (5× fewer cache misses), L3 plateau on $1200\times 300$, and Socket-2 NUMA recovery ($70.9\% \to 74.5\%$) on $1600\times 400$. |
| `docs/gpu_block_sweep.pdf` (`gpu_1565417/benchmark_gpu.png`) | Report Fig. 6 | Block sizes 32–128 are optimal (peak at 64: 887 MLUPS); blocks of 256–512 lose 13–23% due to `double f[9]` register pressure lowering SM occupancy. |
| `docs/gpu_scaling_a100.pdf` | Report Fig. 7 | Full A100 hits 9,858 MLUPS (1 GPU) and 18,081 MLUPS (2 GPUs, 92% eff. on $8000\times 2000$ vs. 78% on $4000\times 1000$ as halo overhead amortises). |
| `docs/gpu_scaling_mig.pdf` | Report Fig. 8 | Fractional MIG `1g.10gb` achieves ~1/7 full-A100 speed (1,352 $\to$ 2,673 MLUPS) with 96–99% 2-GPU efficiency because slower compute hides sub-$100\;\mu\text{s}$ halos. |
| `presentation/assets/gpu_delftblue.png` | Slide 7 | 1 A100 beats 48 CPU cores by $13.6\times$ on $4000\times 1000$; MIG ablations quantify $+48.7\%$ from ghost-row branch elimination and $1.75\times$ from SoA. |
| `presentation/assets/gpu_h100_scaling.png` | Slide 8 | Multi-node 8× H100 reaches 78.6 GLUPS strong (76.3% eff.) and 87.5 GLUPS weak (90.7% eff., 12.6 TB/s); overlap (+4.3%) lets contiguous `split=y` edge out `split=x`. |
| `docs/roofline_cpu.pdf` (`presentation/assets/roofline_cpu.png`) | Report Fig. 9, Slide 10 | CPU $P=48$ hits 52.7% algorithmic roof, which shifts to **79% of physical DRAM roof** after write-allocate ($I_{\mathrm{RFO}}=0.66$); pure-DRAM $4000\times 1000$ drops to 37.2% alg. |
| `docs/roofline_gpu.pdf` (`presentation/assets/roofline_gpu.png`) | Report Fig. 10, Slide 10 | All GPUs are strictly bandwidth-bound at $I=0.99$; SoA reaches **91.3% of empirical MIG STREAM Triad**, 73.4% A100 peak, 77.3% 1× H100 peak, and 12.6 TB/s across 8× H100. |
