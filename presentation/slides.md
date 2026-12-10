---
marp: true
theme: default
paginate: true
size: 16:9
math: katex
header: 'WI4049TU Final Project — High-Performance 2D D2Q9 Lattice Boltzmann'
footer: 'Duke Bouwer & Chris Vogelaar  |  TU Delft  |  DelftBlue & Helma'
style: |
  :root {
    --navy: #0c2d48;
    --blue: #1b4965;
    --cyan: #00a6d6;
    --teal: #006d77;
    --coral: #e76f51;
    --bg: #ffffff;
    --surface: #f4f7fa;
    --ink: #1e293b;
    --muted: #64748b;
  }
  section {
    font-family: 'Segoe UI', 'Helvetica Neue', Arial, sans-serif;
    color: var(--ink);
    background: var(--bg);
    padding: 44px 52px 44px 52px;
    font-size: 19.5px;
    line-height: 1.32;
  }
  section::after {
    font-size: 12.5px;
    color: var(--muted);
  }
  header, footer {
    font-size: 11.5px;
    color: var(--muted);
  }
  h1 {
    color: var(--navy);
    font-size: 30px;
    margin: 0 0 12px 0;
    padding-bottom: 5px;
    border-bottom: 3px solid var(--cyan);
  }
  h2 {
    color: var(--teal);
    font-size: 19.5px;
    margin: 6px 0 5px 0;
  }
  ul, ol {
    margin: 4px 0 0 0;
    padding-left: 20px;
  }
  li {
    margin-bottom: 5px;
  }
  code {
    background: #eaf1f8;
    color: var(--navy);
    padding: 1px 4px;
    border-radius: 4px;
    font-size: 0.86em;
  }
  table {
    width: 100%;
    border-collapse: collapse;
    font-size: 15.5px;
    margin: 6px 0;
  }
  th {
    background: var(--navy);
    color: #ffffff;
    padding: 5px 8px;
    text-align: left;
  }
  td {
    padding: 4.5px 8px;
    border-bottom: 1px solid #dbe4ee;
  }
  tr:nth-child(even) td {
    background: var(--surface);
  }
  .cols {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 20px;
    align-items: center;
  }
  .cols-wide-l {
    display: grid;
    grid-template-columns: 1.24fr 0.94fr;
    gap: 20px;
    align-items: center;
  }
  .card {
    background: var(--surface);
    border-left: 4px solid var(--cyan);
    border-radius: 6px;
    padding: 9px 13px;
    margin: 6px 0;
    font-size: 16.2px;
    line-height: 1.32;
  }
  .card-teal {
    border-left-color: var(--teal);
  }
  .card-coral {
    border-left-color: var(--coral);
  }
  .kpi-row {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 10px;
    margin: 8px 0 0 0;
  }
  .kpi {
    background: var(--surface);
    border-top: 3.5px solid var(--cyan);
    border-radius: 6px;
    padding: 7px 9px;
    text-align: center;
  }
  .kpi .num {
    font-size: 23px;
    font-weight: 800;
    color: var(--navy);
    display: block;
    line-height: 1.15;
  }
  .kpi .lbl {
    font-size: 12.5px;
    color: var(--muted);
    line-height: 1.2;
  }
  .caption {
    font-size: 13.5px;
    color: var(--muted);
    text-align: center;
    margin-top: 4px;
  }
  img {
    max-width: 100%;
    display: block;
    margin: 0 auto;
  }
  section.lead {
    background: linear-gradient(135deg, #0c2d48 0%, #1b4965 60%, #006d77 100%);
    color: #ffffff;
    display: flex;
    flex-direction: column;
    justify-content: center;
    padding: 58px 70px;
  }
  section.lead h1 {
    color: #ffffff;
    border-bottom: 4px solid var(--cyan);
    font-size: 40px;
    padding-bottom: 14px;
    margin-bottom: 16px;
  }
  section.lead p {
    color: #dbeafe;
    font-size: 21px;
    margin: 5px 0;
  }
  section.lead .badge {
    display: inline-block;
    margin-top: 20px;
    padding: 10px 18px;
    background: rgba(0, 166, 214, 0.22);
    border: 1px solid #38bdf8;
    border-radius: 8px;
    font-size: 17.5px;
    font-weight: 600;
    color: #e0f2fe;
  }
  section.lead header, section.lead footer, section.lead::after {
    color: rgba(255,255,255,0.65);
  }
  section.backup h1 {
    border-bottom-color: var(--coral);
  }
---

<!-- _class: lead -->
<!-- _paginate: false -->

# High-Performance Lattice Boltzmann Simulation of Two-Dimensional Flow

**WI4049TU — Introduction to High Performance Computing**

Duke Bouwer &amp; Chris Vogelaar  |  TU Delft  |  December 2026

<div class="badge">
  48-core CPU (0.97 GLUPS) &rarr; A100 MIG &amp; PCIe (18.1 GLUPS) &rarr; 8&times; H100 across 2 nodes (87.5 GLUPS / 12.6 TB/s)
</div>

<!--
PACING TARGET: 11.5 min total (+ 3 min Q&A) | Speaker 1: Slides 1-6 (~5.5 min) | Speaker 2: Slides 7-12 (~6.0 min)
Slide 1 (~30s): Introduce project goal: designing, verifying, and scaling FP64 2D D2Q9 LBM from 1 CPU core up to 8 GPUs across 2 nodes.
-->

---

# 1. Motivation &amp; Physical Problem

<div class="cols-wide-l">
<div>

- **Why Lattice Boltzmann (LBM)?**
  - Evolves 9 discrete velocity populations $f_i(\mathbf{x}, t)$ via local **BGK collision** + nearest-neighbour **streaming**.
  - Regular grid + heavy memory traffic per FLOP $\implies$ classic **memory-bandwidth benchmark** for CPU vs. GPU.
- **Test Case ($\mathrm{Re}=100$, $\mathrm{Ma}=0.087$, FP64):**
  - 2D channel flow past a circular cylinder ($D = N_y/5$).
  - Grids up to **$11314 \times 2828$** ($3.2 \times 10^7$ cells, $4\times 10^4$ steps).
- **Core Questions:**
  1. Do parallel CPU &amp; GPU solvers match $P=1$?
  2. How do strong/weak scaling behave on CPUs &amp; GPUs?
  3. Do Roofline &amp; halo models explain the measurements?
  4. Effect of **fusion, SoA/AoS, halo mode, split axis &amp; overlap**?

</div>
<div>

![Channel flow wake velocity magnitude](assets/velocity_cpu.png)
<div class="caption">Velocity magnitude |<b>u</b>| on 800&times;200 at Re = 100 (no-slip walls &amp; cylinder, equilibrium inlet, Neumann outlet).</div>

</div>
</div>

<!--
Slide 2 (~55s): Motivate D2Q9 LBM (Dapena-Garcia & Perez-Munuzuri 2026), fixed constant-tau BGK in FP64 so every implementation executes identical physics.
-->

---

# 2. Fused D2Q9 Algorithm &amp; Roofline Bounds

<div class="cols">
<div>

## Key Algorithmic Choices
- **Fused pull-streaming + BGK collision:**
  - Read 9 populations from $A$ into registers, collide, write 9 to thread's own cell in $B$.
  - Halves DRAM traffic: $4Qb \to 2Qb = \mathbf{144\;\text{B/cell}}$ (FP64).
- **Double buffering ($A \leftrightarrow B$):** $O(1)$ pointer swap; $8000\times 2000$ uses $2.30\;\text{GB}$ (fits in 10 GB MIG).
- **Arithmetic intensity:**
  $$I_{\mathrm{FP64}} = \frac{F}{B} = \frac{142\;\text{FLOPs}}{144\;\text{bytes}} \approx \mathbf{0.99\;\text{FLOP/byte}}$$

<div class="card card-coral">
  <strong>Strictly memory-bandwidth bound:</strong> <i>I</i><sub>FP64</sub> = 0.99 sits <strong>5&times;&ndash;15&times; below</strong> every hardware ridge point (<i>I</i><sup>*</sup> = 5.0&ndash;14.5).
</div>

</div>
<div>

## Platform FP64 Roofline Ceilings

| Platform | $\Pi_{\text{peak}}$ (TF/s) | $B_{\text{mem}}$ (GB/s) | Ridge $I^*$ | $\text{MLUPS}_{\max}$ |
| --- | ---: | ---: | ---: | ---: |
| Xeon 6248R (48c node) | 3.84 | 264 | 14.5 | 1,833 |
| 1&times; A100 MIG `1g.10gb` | 1.26 | 242 | 5.2 | 1,680 |
| 1&times; A100 80GB PCIe | 9.70 | 1,935 | 5.0 | 13,438 |
| 2&times; A100 80GB PCIe | 19.4 | 3,870 | 5.0 | 26,875 |
| 1&times; H100 94GB HBM2e | 30.0 | 2,400 | 12.5 | 16,667 |
| 8&times; H100 (2 nodes) | 240 | 19,200 | 12.5 | 133,333 |

<div class="card">
  Bandwidth ceiling: <b>MLUPS<sub>max</sub> = <i>B</i><sub>mem</sub> / (144 &times; 10<sup>6</sup>)</b>.
  One full A100 offers <strong>7.3&times;</strong> the bandwidth of a 48-core CPU node.
</div>

</div>
</div>

<!--
Slide 3 (~60s): Kernel fusion cuts traffic 2x to 144 B/cell. Arithmetic intensity ~0.99 FLOP/B is far below every ridge point -> memory-bandwidth bound everywhere.
-->

---

# 3. Parallelization Strategy &amp; 1D Slab Decomposition

![h:315px](assets/d2q9_decomposition.png)

<div class="cols" style="margin-top: 8px;">
<div class="card">
  <strong>Selective 3-population halos:</strong> Only <i>f</i><sub>2,5,6</sub> cross upward and <i>f</i><sub>4,7,8</sub> downward &rarr; cuts GPU MPI message volume <strong>3&times;</strong> (3<i>N<sub>x</sub>b</i> vs. 9<i>N<sub>x</sub>b</i>), comm/comp ratio <strong>6<i>bP</i> / <i>N<sub>y</sub></i></strong>.
</div>
<div class="card card-teal">
  <strong>Solver progression:</strong> <code>1AB</code> CPU MPI &rarr; <code>2A</code> 1-GPU CUDA &rarr; <code>2B/2B2</code> MPI+CUDA (host-staged &amp; <code>-DCUDA_AWARE</code>) &rarr; <code>2B3</code> templated SoA/AoS &rarr; extended <code>split=y/x</code> &amp; dual-stream <code>overlap=0/1</code>.
</div>
</div>

<!--
Slide 4 (~55s): 1D horizontal slabs with top/bottom ghost rows; selective 3-population packing cuts GPU halo traffic 3x. Never mix CPU and GPU compute concurrently.
-->

---

# 4. Memory Layout: AoS vs. SoA

![h:295px](assets/aos_vs_soa.png)

<div class="cols" style="margin-top: 8px;">
<div>

- **CPU (`lbm_mpi.c` — AoS):** All 9 populations per cell are contiguous; full rows send via `MPI_Sendrecv` without packing.
- **GPU (`lbm_mpi_cuda_modular` — `template <bool AOS>`):** Zero-overhead compile-time switch between `soa` and `aos`.

</div>
<div class="card card-teal">
  <strong>Measured on MIG 1g.10gb (8000&times;2000):</strong><br>
  SoA = <strong>1,351 MLUPS</strong> vs. AoS = <strong>771 MLUPS</strong> &rarr; <strong>1.75&times; speedup</strong>.<br>
  <em>Why 1.75&times; instead of 9&times;?</em> A100 L2 cache sectors partially coalesce neighbouring 72-byte AoS loads.
</div>
</div>

<!--
Slide 5 (~50s): AoS causes 72 B strided accesses across a 32-thread GPU warp; SoA aligns adjacent x-threads at 8 B stride for coalesced transactions -> 1.71-1.75x faster on MIG.
-->

---

# 5. Correctness &amp; Pointwise Verification

<div class="cols-wide-l">
<div>

| Grid | Implementations Tested | Steps | Final Mass / Error |
| --- | --- | ---: | --- |
| `1600×400` | CPU $P=1..48$, 1-GPU SoA, 2-GPU `soa`/`aos`/`host` | 5k | `636,850.674196` (**identical**) |
| `4000×1000` | 1 &amp; 2 GPUs (full A100 &amp; MIG) | 20k | `3,982,478.049619` (**identical**) |
| `8000×2000` | 1 vs. 2 A100 / MIG | 10k | $\Delta_{\mathrm{rel}} = 6.3 \times 10^{-14}$ |
| `8000×2000` | 1&ndash;8 H100 (`split=y/x`, `ovl=0/1`) | 10k&ndash;80k | $\Delta_{\mathrm{rel}} \le 6.3 \times 10^{-14}$ |

<div class="card card-teal" style="margin-top: 10px;">
  <strong>Pointwise field check (<code>1600&times;400</code>, 634,975 fluid &amp; 5,025 solid cells):</strong><br>
  All 5 parallel variants (<code>CPU P=48</code>, <code>1-GPU SoA</code>, <code>2-GPU aware SoA/AoS</code>, <code>2-GPU host SoA</code>) match <code>CPU P=1</code> with <strong>&epsilon;<sub>2,|u|</sub> = &epsilon;<sub>&infin;,|u|</sub> = 0</strong> (to <code>%.5e</code>) and <strong>max<sub>solid</sub>|u| = 0</strong>.
</div>

</div>
<div>

<div class="kpi" style="margin-bottom: 10px;">
  <span class="num">0.00e+00</span>
  <span class="lbl">Pointwise <i>L</i><sup>2</sup> &amp; <i>L</i><sup>&infin;</sup> error vs. <i>P</i> = 1<br>(5 CPU &amp; GPU variants, <code>%.5e</code>)</span>
</div>
<div class="kpi" style="border-top-color: var(--teal); margin-bottom: 10px;">
  <span class="num">&le; 6.3&times;10<sup>&minus;14</sup></span>
  <span class="lbl">Max relative mass difference<br>across 1&ndash;8 GPUs (FP64 rounding)</span>
</div>
<div class="kpi" style="border-top-color: var(--coral);">
  <span class="num">0.0</span>
  <span class="lbl">Max velocity inside solid cylinder<br>(no-slip bounce-back verified)</span>
</div>

</div>
</div>

<!--
Slide 6 (~45s, end of Speaker 1): Every parallel CPU and GPU variant matches the sequential P=1 reference identically to printed precision. Handoff to Speaker 2 for performance results!
-->

---

# 6. Multi-Core CPU Scaling &amp; Cache Effects (`compute-p1`)

![h:305px](assets/cpu_scaling.png)

<div class="cols" style="margin-top: 6px;">
<div>

- **Strong (`1600×400`):** $32.97\times$ (**68.7%**, **966 MLUPS**) at $P=48$; efficiency jumps **70.9% &rarr; 74.5%** at $P=24\to 32$ when Socket 2 doubles DRAM channels.
- **Weak (`1600×100P`):** Drops to **59.6%** at $P=48$ despite constant local work &rarr; isolates **DDR4 saturation**.

</div>
<div class="card card-coral">
  <strong>Cache &amp; <code>perf stat</code> proof (job 1729839):</strong><br>
  &bull; <code>800&times;200</code> (23 MB) hits <strong>100.6% superlinear eff. at <i>P</i>=4</strong> as <code>perf</code> cache misses drop <strong>23.3% &rarr; 4.3%</strong> (<i>P</i>=1&rarr;8).<br>
  &bull; Pure-DRAM <code>4000&times;1000</code> (576 MB) settles at <strong>682.5 MLUPS</strong>.
</div>
</div>

<!--
Slide 7 (~60s, Speaker 2): Strong scaling reaches 33x (966 MLUPS); weak scaling drops to 59.6% proving DDR4 saturation. Controlled 3-grid + perf stat study confirmed real 100.6% cache-induced superlinearity at P=4 on 800x200 (cache misses drop 5x from 23.3% to 4.3%) and a Socket 2 bandwidth jump between P=24 and P=32 on 1600x400.
-->

---

# 7. DelftBlue GPU Performance &amp; Kernel Ablations

![h:315px](assets/gpu_delftblue.png)

<div class="kpi-row">
  <div class="kpi"><span class="num">13.6&times;</span><span class="lbl">1 A100 vs. 48 CPU cores<br>(same <code>4000&times;1000</code> grid)</span></div>
  <div class="kpi" style="border-top-color: var(--teal);"><span class="num">18.1 GLUPS</span><span class="lbl">2&times; A100 PCIe (<code>8000&times;2000</code>)<br>91.7% strong efficiency</span></div>
  <div class="kpi" style="border-top-color: var(--coral);"><span class="num">+48.7%</span><span class="lbl">Ghost-row branch elim.<br>(<code>909 &rarr; 1,351</code> MLUPS)</span></div>
  <div class="kpi" style="border-top-color: var(--navy);"><span class="num">&minus;17&ndash;23%</span><span class="lbl">Register pressure loss<br>at <code>block=512</code> vs. <code>64&ndash;128</code></span></div>
</div>

<!--
Slide 8 (~55s): Apples-to-apples on 4000x1000, 1 A100 beats 48 CPU cores by 13.6x and 1 MIG slice beats 48 cores by 1.96x. Ghost-row padding eliminated inner-loop bounds checks for +48.7%, while block=512 loses 17-23% from register pressure on double f[9].
-->

---

# 8. Multi-Node 1&ndash;8 GPU Scaling, Overlap &amp; Split Axis (Helma H100)

![h:305px](assets/gpu_h100_scaling.png)

<div class="cols" style="margin-top: 6px;">
<div>

- **Beyond DelftBlue's 2-GPU cap:** 96 runs across **2 nodes &times; 4 H100 94GB** (Helma, with lecturer J. Thies).
- **Peak at $P=8$ (2 nodes):**
  - Strong (`8000×2000`): **78.6 GLUPS** (**11.3 TB/s**, **76.3% eff.**)
  - Weak (`11314×2828`): **87.5 GLUPS** (**12.6 TB/s**, **90.7% eff.**)

</div>
<div class="card card-teal">
  <strong>Overlap &amp; Split-Axis Trade-off (<i>P</i> = 8, 2 nodes):</strong><br>
  &bull; <code>split=x</code> cuts halo 4&times; (48 vs. 192 kB) &rarr; <strong>+2.87%</strong> unoverlapped.<br>
  &bull; Dual-stream <code>overlap=1</code> hides inter-node halo &rarr; <strong>+4.27%</strong> on <code>split=y</code> (contiguous coalesced rows edge out <code>split=x</code>!).<br>
  &bull; At <i>P</i> = 1, <code>overlap=1</code> adds slight launch overhead (&minus;0.3% to &minus;2.4%).
</div>
</div>

<!--
Slide 9 (~65s): Multi-node H100 scales to 87.5 GLUPS (12.6 TB/s) at 90.7% weak efficiency. Without overlap, vertical split=x wins by +2.9% via 4x smaller halo; with dual-stream overlap (+4.3%), contiguous split=y catches up and leads.
-->

---

# 9. Profiling (`nsys`) &amp; Halo Mode (CUDA-Aware vs. Host-Staged)

<div class="cols">
<div>

## Nsight Systems 2-GPU MIG (`4000×1000`, 50 steps)

| Kernel / API (rank 0) | CUDA-Aware | Host-Staged | Share |
| --- | ---: | ---: | ---: |
| `lbm_step` (avg) | **1,519.4 &mu;s** | **1,517.5 &mu;s** | **96.2%** |
| `outlet_kernel` (avg) | 11.3 &mu;s | 11.2 &mu;s | 0.7% |
| `pack_kernel` (avg) | 5.8 &mu;s | 5.8 &mu;s | 0.4% |
| `unpack_kernel` (avg) | 2.2 &mu;s | 2.3 &mu;s | 0.1% |
| `cudaMemcpy` (med.) | 2.2 &mu;s (D2D) | 6.3 + 7.6 &mu;s | &mdash; |
| `MPI_Sendrecv` (med.) | 11.7 &mu;s | 3.9 &mu;s | &mdash; |

</div>
<div>

## Why Aware &approx; Host on Intra-GPU MIG

- **Large grids (`4000×1000`, `8000×2000`):**
  - Host staging ($6.3+7.6+3.9 \approx 17.8\;\mu\text{s}$) vs. UCX/IPC aware ($11.7\;\mu\text{s}$) differs by only **~5 &mu;s/step** (**+0.3&ndash;0.4%** for aware).
- **Small grid (`1600×400`, 38.4 kB halo):**
  - Host-staged pinned MPI is **2.0% faster** (`302.5` vs. `308.6 μs/step`) due to CUDA-aware IPC/UCX setup overhead.
- **Profiler note:** `ncu` hardware counters are restricted on shared DelftBlue nodes (`ERR_NVGPUCTRPERM`), so we paired `nsys` with empirical STREAM/D2D ceilings.

</div>
</div>

<!--
Slide 10 (~55s): nsys proves 96.2% of GPU time is inside lbm_step, and breaks down the ~5 microsecond difference between CUDA-aware IPC and pinned host staging on intra-GPU MIG slices.
-->

---

# 10. Roofline Synthesis: Theory vs. Measurements

<div class="cols">
<div>

![h:320px](assets/roofline_cpu.png)
<div class="caption"><strong>CPU:</strong> 52.7% algorithmic &rarr; <strong>~79% physical DRAM roof</strong> after 1.5&times; write-allocate (<code>I_RFO = 0.66</code>); pure-DRAM <code>4000&times;1000</code> at 37.2%.</div>

</div>
<div>

![h:320px](assets/roofline_gpu.png)
<div class="caption"><strong>GPU:</strong> <strong>91.3%</strong> empirical MIG STREAM (213 GB/s), <strong>73.4%</strong> A100 peak, <strong>77.3%</strong> 1&times; H100 peak, scaling to <strong>12.6 TB/s</strong> on 8&times; H100.</div>

</div>
</div>

<!--
Slide 11 (~65s): Tie theory directly to measurements: CPU hits ~79% physical DRAM with write-allocate; GPU hits 91.3% of empirical MIG STREAM Triad and 73-77% of A100/H100 datasheet peaks.
-->

---

# 11. Conclusions &amp; Key Takeaways

<div class="cols">
<div>

## Answers to Research Questions
1. **Correctness (RQ1):** Exact pointwise match ($\epsilon_{2,|\mathbf{u}|}=\epsilon_{\infty,|\mathbf{u}|}=0$) across CPU &amp; GPU variants; mass agrees to $\le 6.3\times 10^{-14}$ up to 8 GPUs.
2. **CPU vs. GPU (RQ2):** 1 A100 beats 1 CPU core by **~336&times;** and a 48-core node by **13.6&times;** on `4000×1000`.
3. **Scaling (RQ3):** CPU: 68.7% strong / 59.6% weak (DRAM saturation); 8&times; H100: **76.3% strong / 90.7% weak (87.5 GLUPS)**.
4. **Theory &amp; Tuning (RQ4&ndash;5):** Roofline ($I=0.99$) explains **91% empirical GPU utilization**; fusion (2&times;), SoA (1.75&times;), ghost rows (+49%), and overlap (+4.3%) drive performance.

</div>
<div>

## Engineering Lessons &amp; Next Steps
- **Design for bandwidth first:** Fusion, coalesced SoA, and minimal 3-population halos capture ~90% of achievable bandwidth with clean code.
- **Audit hardware allocations:** Separating full A100s from fractional MIG `1g.10gb` slices turned a 7&times; mystery into a Roofline confirmation.
- **To break the current Roofline:** Cut bytes/cell via **FP32** ($2\times$ ceiling) or **in-place AA-pattern** streaming, and use **2D decomposition** for $P \ge 16$ GPUs.

<div class="card card-teal" style="text-align: center; font-size: 21px; margin-top: 12px;">
  <strong>Thank you! Questions?</strong>
</div>

</div>
</div>

<!--
Slide 12 (~45s, total ~11.5 min): Wrap up cleanly with 30s buffer before the 12-min mark, leaving 3 minutes for Q&A (3 backup slides ready below!).
-->

---
<!-- _class: backup -->

# Backup B1: Exact FLOP/Byte Derivation ($I_{\mathrm{FP64}} \approx 0.99$)

<div class="cols">
<div>

## Source-Level Operations per Fluid Cell

| Step | Formula | FLOPs |
| --- | --- | ---: |
| Density | $\rho = \sum_{i=0}^8 f_i$ | 8 |
| Momentum | $\rho\mathbf{u} = \sum \mathbf{c}_i f_i$ (sparse $\pm 1$) | 10 |
| Normalisation | $u_x, u_y \gets (\rho\mathbf{u})/\rho$ | 2 |
| Common term | $a = 1 - \frac{3}{2}(u_x^2 + u_y^2)$ | 5 |
| Equilibrium | $9 \times [w_i\rho(a + 3d_i + \frac{9}{2}d_i^2)]$ | 90 |
| BGK collision | $9 \times [f_i - (f_i - f_i^{\mathrm{eq}})/\tau]$ | 27 |
| **Total ($F$)** | | **142** |

</div>
<div>

## Ideal Fused Memory Traffic (FP64)
- **Read** 9 doubles from buffer $A$: $9 \times 8 = 72\;\text{B}$
- **Write** 9 doubles to buffer $B$: $9 \times 8 = 72\;\text{B}$
- **Total:** $B = 2Qb = 144\;\text{B/cell}$ (unfused $= 288\;\text{B}$)

$$I_{\mathrm{FP64}} = \frac{142\;\text{FLOPs}}{144\;\text{B}} = \mathbf{0.986 \approx 0.99\;\text{FLOP/B}}$$

<div class="card">
  <strong>Compiler note:</strong> <code>-O3</code> simplifies zero-velocity terms (<i>c</i><sub>0</sub> = 0) to ~90&ndash;120 compiled FLOPs/cell, shifting <i>I</i> even further left. Because the kernel is memory-bound, <b>MLUPS<sub>max</sub> = <i>B</i><sub>mem</sub> / (144 &times; 10<sup>6</sup>)</b> does not depend on <i>F</i>.
</div>

</div>
</div>

---
<!-- _class: backup -->

# Backup B2: Dual-Stream Overlap Mechanism (Algorithm 4)

![h:265px](assets/overlap_timeline.png)

<div class="cols" style="margin-top: 10px;">
<div class="card">
  <strong>Critical-path model:</strong><br>
  <i>T</i><sub>step</sub><sup>no ovl</sup> = <i>T</i><sub>halo</sub> + <i>T</i><sub>int</sub> + <i>T</i><sub>edge</sub> + <i>T</i><sub>bc</sub><br>
  <i>T</i><sub>step</sub><sup>ovl</sup> = max(<i>T</i><sub>halo</sub>, <i>T</i><sub>int</sub>) + <i>T</i><sub>edge</sub> + <i>T</i><sub>bc</sub>
</div>
<div class="card card-teal">
  <strong>Empirical Helma H100 confirmation:</strong><br>
  &bull; <i>P</i> = 1: &minus;0.3% to &minus;2.4% (pure stream/launch overhead)<br>
  &bull; <i>P</i> = 2, 4 (1 node): +1.3% to +2.3%<br>
  &bull; <i>P</i> = 8 (2 nodes, <code>split=y</code>): <strong>+4.27%</strong> (75.4 &rarr; 78.6 GLUPS)
</div>
</div>

---
<!-- _class: backup -->

# Backup B3: Complete Multi-Platform Benchmark Summary

| Platform &amp; Config | Grid (Steps) | $P$ | MLUPS | $B_{\mathrm{eff}}$ (GB/s) | Scaling Eff. | Roofline Eff. |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| CPU Xeon 6248R (strong) | `1600×400` (5k) | 48 | 966 | 139.1 | 68.7% | 52.7% alg. (~79% RFO) |
| CPU Xeon 6248R (weak) | `1600×4800` (2k) | 48 | 847 | 121.9 | 59.6% | 46.2% alg. |
| CPU Xeon 6248R (DRAM) | `4000×1000` (1k) | 48 | 683 | 98.3 | &mdash; | 37.2% alg. |
| MIG `1g.10gb` SoA / AoS | `8000×2000` (5k) | 1 | 1,351 / 771 | 195 / 111 | 1.75&times; SoA | **91.3% STREAM** / 45.9% |
| MIG `1g.10gb` weak | `8000×4000` (5k) | 2 | 2,709 | 390 | **100.3%** | 80.6% peak |
| Full A100 80GB PCIe | `8000×2000` (10k) | 1 / 2 | 9,858 / 18,081 | 1,420 / 2,604 | **91.7%** | 73.4% / 67.3% |
| Helma H100 94GB (strong) | `8000×2000` (80k) | 8 (2n) | **78,613** | **11,320** | **76.3%** | 59.0% (1&times;: 77.3%) |
| Helma H100 94GB (weak) | `11314×2828` (40k) | 8 (2n) | **87,544** | **12,606** | **90.7%** | 65.7% |
