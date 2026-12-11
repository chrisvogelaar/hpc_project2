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
    font-size: 29.5px;
    margin: 0 0 11px 0;
    padding-bottom: 5px;
    border-bottom: 3px solid var(--cyan);
  }
  h2 {
    color: var(--teal);
    font-size: 19px;
    margin: 6px 0 5px 0;
  }
  ul, ol {
    margin: 4px 0 0 0;
    padding-left: 20px;
  }
  li {
    margin-bottom: 4.5px;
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
    font-size: 15.2px;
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
  .cols-top {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 18px;
    align-items: start;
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
    padding: 8px 12px;
    margin: 5px 0;
    font-size: 15.6px;
    line-height: 1.3;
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
  48-core CPU (0.97 GLUPS) &rarr; A100 GPUs (18.1 GLUPS) &rarr; 8&times; H100 across 2 nodes (87.5 GLUPS / 12.6 TB/s)
</div>

<!--
PACING TARGET: ~11.5 min total (+ 3 min Q&A) | Speaker 1: Slides 1-6 (~5.5 min) | Speaker 2: Slides 7-11 (~6.0 min)
Slide 0 (~25s): Introduce project: scaling a 2D fluid-flow stencil (Lattice Boltzmann) in double precision (FP64) from 1 CPU core to 48 cores, DelftBlue A100s, and 8 H100 GPUs across 2 nodes.
-->

---

# 1. Motivation &amp; Problem: Fluid Flow as a 2D Stencil

<div class="cols-wide-l">
<div>

- **What is Lattice Boltzmann (LBM) in HPC terms?**
  - Like the **2D Jacobi PDE stencil** from our MPI lab, but each grid cell stores **9 directional values** $f_0 \dots f_8$ instead of 1 scalar.
  - Every time step: **pull** 9 values from nearest neighbours (*streaming*) + **update** locally (*collision*).
  - Regular grid + heavy memory traffic per FLOP $\implies$ textbook **memory-bandwidth benchmark** for CPU vs. GPU.
- **Test Case (FP64):** 2D channel flow past a cylinder ($\mathrm{Re}=100$), grids up to **$11314 \times 2828$** ($3.2 \times 10^7$ cells).
- **Throughput unit:** **MLUPS / GLUPS** = Million / Billion grid cells updated per second.

</div>
<div>

![Channel flow wake velocity magnitude](assets/velocity_cpu.png)
<div class="caption">Flow speed |<b>u</b>| on 800&times;200: zero velocity on walls &amp; cylinder (bounce-back), wake behind cylinder.</div>

</div>
</div>

<!--
Slide 1 (~55s): Ground LBM directly in what peers know from WI4049TU: it's an explicit 2D nearest-neighbour stencil with 9 doubles per cell. Define MLUPS/GLUPS right away so every later chart is immediately clear.
-->

---

# 2. Fused Algorithm &amp; Roofline Bounds

<div class="cols">
<div>

## Making the Stencil Memory-Efficient
- **Kernel fusion (pull-streaming + collision):**
  - Read 9 doubles from $A$ into registers, update, write 9 doubles to cell's own slot in $B$.
  - Halves memory traffic vs. separate passes: $4Qb \to 2Qb = \mathbf{144\;\text{B/cell}}$ (FP64).
- **Double buffering ($A \leftrightarrow B$):** $O(1)$ pointer swap; $8000\times 2000$ uses $2.30\;\text{GB}$.
- **Arithmetic intensity (Roofline x-axis):**
  $$I_{\mathrm{FP64}} = \frac{F}{B} = \frac{142\;\text{FLOPs}}{144\;\text{bytes}} \approx \mathbf{0.99\;\text{FLOP/byte}}$$

<div class="card card-coral">
  <strong>Strictly memory-bandwidth bound:</strong> <i>I</i> = 0.99 sits <strong>5&times;&ndash;15&times; left</strong> of every hardware ridge point (<i>I</i><sup>*</sup> = 5.0&ndash;14.5). Peak FLOPs do not matter here!
</div>

</div>
<div>

## Hardware Roofline Ceilings (FP64)

| Platform | $\Pi_{\text{peak}}$ (TF/s) | $B_{\text{mem}}$ (GB/s) | Ridge $I^*$ | $\text{MLUPS}_{\max}$ |
| --- | ---: | ---: | ---: | ---: |
| Xeon 6248R (48c node) | 3.84 | 264 | 14.5 | 1,833 |
| 1&times; A100 MIG (`1/8` GPU) | 1.26 | 242 | 5.2 | 1,680 |
| 1&times; A100 80GB PCIe | 9.70 | 1,935 | 5.0 | 13,438 |
| 2&times; A100 80GB PCIe | 19.4 | 3,870 | 5.0 | 26,875 |
| 1&times; H100 94GB HBM2e | 30.0 | 2,400 | 12.5 | 16,667 |
| 8&times; H100 (2 nodes) | 240 | 19,200 | 12.5 | 133,333 |

<div class="card">
  Bandwidth ceiling: <b>MLUPS<sub>max</sub> = <i>B</i><sub>mem</sub> / (144 &times; 10<sup>6</sup>)</b>.<br>
  1 full A100 has <strong>7.3&times;</strong> the memory bandwidth of a 48-core CPU node; 1 MIG slice (<code>1/8</code> A100) matches a full CPU node.
</div>

</div>
</div>

<!--
Slide 2 (~55s): Direct application of WI4049TU's Roofline model. Kernel fusion cuts bytes/cell in half to 144 B. At I = 0.99 FLOP/B, every platform is deeply bandwidth-bound, so MLUPS_max scales purely with memory bandwidth.
-->

---

# 3. Parallelization: 1D Slabs, Ghost Cells &amp; Selective Halos

![h:315px](assets/d2q9_decomposition.png)

<div class="cols" style="margin-top: 8px;">
<div class="card">
  <strong>Selective 3-population halos:</strong> Just like our MPI PDE solver, each rank owns a 1D slab + 2 ghost rows. Only <strong>3 of 9</strong> directions cross each cut (<i>f</i><sub>2,5,6</sub> up, <i>f</i><sub>4,7,8</sub> down) &rarr; <strong>3&times; smaller</strong> GPU messages, comm/comp ratio <strong>6<i>bP</i> / <i>N<sub>y</sub></i></strong>.
</div>
<div class="card card-teal">
  <strong>Modular progression:</strong> <code>1AB</code> CPU MPI &rarr; <code>2A</code> 1-GPU CUDA &rarr; <code>2B/2B2</code> multi-GPU MPI+CUDA &rarr; <code>2B3</code> unified modular solver (<code>soa/aos</code>, <code>split=y/x</code>, non-blocking <code>overlap=0/1</code>).
</div>
</div>

<!--
Slide 3 (~50s): Connect directly to the WI4049TU MPI PDE Solver assignment. Same 1D slab + ghost-row idea, except packing only the 3 crossing populations cuts GPU MPI traffic 3x. Never split lattice updates concurrently between CPU and GPU.
-->

---

# 4. GPU Memory Coalescing: AoS vs. SoA

![h:295px](assets/aos_vs_soa.png)

<div class="cols" style="margin-top: 8px;">
<div>

- **CPU (`lbm_mpi.c` — AoS):** 1 core updates 1 cell at a time $\implies$ all 9 values sit in 1–2 cache lines, and full rows send via `MPI_Sendrecv` without packing.
- **GPU (`2B3_optimization/lbm_mpi_cuda.cu` — SoA):** 32 threads in a warp read adjacent $x$-cells at once $\implies$ **8 B stride** (coalesced) instead of **72 B stride** (AoS).

</div>
<div class="card card-teal">
  <strong>Compile-time switch (<code>template &lt;bool AOS&gt;</code>) on 1 MIG slice (8000&times;2000):</strong><br>
  SoA = <strong>1,351 MLUPS</strong> vs. AoS = <strong>771 MLUPS</strong> &rarr; <strong>1.75&times; speedup</strong>.<br>
  <em>Why 1.75&times; and not 9&times;?</em> The GPU's L2 cache reuses neighbouring values pulled in by the 72 B AoS loads.
</div>
</div>

<!--
Slide 4 (~50s): Direct connection to WI4049TU CUDA lectures on warp coalescing. Same physics, zero-overhead C++ template switch: SoA wins by 1.75x because adjacent warp threads access contiguous 8-byte addresses.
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
  <strong>Cell-by-cell velocity check (<code>1600&times;400</code>, 634,975 fluid &amp; 5,025 solid cells):</strong><br>
  All 5 parallel variants (<code>CPU P=48</code>, <code>1-GPU</code>, <code>2-GPU SoA/AoS/host</code>) match the sequential <code>P=1</code> CPU reference with <strong>&epsilon;<sub>2</sub> = &epsilon;<sub>&infin;</sub> = 0</strong> (at 5-digit output) and <strong>max<sub>solid</sub>|u| = 0</strong>.
</div>

</div>
<div>

<div class="kpi" style="margin-bottom: 10px;">
  <span class="num">0.00e+00</span>
  <span class="lbl">Pointwise <i>L</i><sup>2</sup> &amp; <i>L</i><sup>&infin;</sup> error vs. <i>P</i> = 1<br>(all 5 CPU &amp; GPU variants)</span>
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
Slide 5 (~40s): Before benchmarking, verify every parallel CPU and GPU variant reproduces the sequential P=1 reference identically (within FP64 reduction rounding ~1e-14).
-->

---

# 6. Multi-Core CPU Scaling: Strong vs. Weak (`compute-p1`)

![h:305px](assets/cpu_scaling.png)

<div class="cols" style="margin-top: 6px;">
<div>

- **Strong (`1600×400`, fixed 92 MB grid):** $32.97\times$ (**68.7%**, **966 MLUPS**) at $P=48$; near-linear up to $P=16$ (89%).
- **Weak (`1600×100P`, fixed work &amp; halo/rank):** Drops *lower* to **59.6%** at $P=48$!

</div>
<div class="card card-coral">
  <strong>Classic HPC diagnostic:</strong> If MPI halos were the bottleneck, weak scaling would stay ~100%. Instead, weak efficiency drops <em>more</em> because <strong>1.11 GB</strong> overflows the <strong>71.5 MB L3 cache</strong>, exposing shared <strong>DDR4 memory saturation</strong> across 48 cores.
</div>
</div>

<!--
Slide 6 (~50s, end of Speaker 1): Strong scaling hits 33x, but weak scaling drops lower (59.6%) -> proves shared DRAM bandwidth, not MPI halo size, is the bottleneck. Handoff to Speaker 2: "Now let's zoom in on what happens when grids cross the L2/L3 cache boundaries — our most interesting result!"
-->

---

# 7. Deep Dive (Fig. 5): Cache Residency, Superlinearity &amp; L3 Misses

![h:275px](assets/cpu_cache_scaling.png)

<div class="cols-top" style="margin-top: 4px;">
<div class="card card-teal" style="font-size: 14.4px;">
  <strong>Left — 3 Cache / NUMA Regimes (Xeon 6248R: 1 MB L2/core, 35.75 MB L3/socket):</strong><br>
  &bull; <strong><code>800&times;200</code> (23 MB):</strong> Reproducible <strong>superlinear speedup</strong> at <i>P</i>=4 (<strong><i>S</i>=4.02&times;, <i>E</i>=100.6%</strong>); <code>perf stat</code> L3 misses plunge <strong>5&times;</strong> (23.3% &rarr; 5.0% at <i>P</i>=8) as per-rank slabs fit in L3.<br>
  &bull; <strong><code>1200&times;300</code> (52 MB):</strong> Flat <strong>79.5%</strong> across <i>P</i>=24&rarr;32 once Socket 2 doubles L3 to 71.5 MB.<br>
  &bull; <strong><code>1600&times;400</code> (92 MB &gt; L3):</strong> Dips to 70.9% at <i>P</i>=24 (Socket 1 DDR4 saturated), then <strong>jumps to 74.5%</strong> at <i>P</i>=32 (+6 DDR4 channels on Socket 2).
</div>
<div class="card card-coral" style="font-size: 14.4px;">
  <strong>Right — Expert Paradox: Why do L3 misses rebound to 27.8% at <i>P</i>=48 when 0.70&ndash;0.81 MB/rank fits in 1 MB L2?</strong><br>
  <strong>1. L2-hit denominator effect:</strong> <code>perf</code> measures <em>L3 misses / L3 refs</em>. Hitting in L2 removes L3 hits from the denominator!<br>
  <strong>2. 50%/step halo coherency:</strong> 2 full AoS rows/step on 4-row slabs cause cross-core/socket snoops on Cascade Lake's <strong>non-inclusive victim L3</strong> + spin-wait drops IPC (1.35 &rarr; 0.90).<br>
  <strong>3. Short 1k-step window:</strong> Loop shrinks to <strong>~0.18 s</strong> at <i>P</i>=48, so fixed <code>MPI_Init/Finalize</code> cold misses dominate.
</div>
</div>

<!--
Slide 7 (~85s, Speaker 2 — EXPERT DEEP DIVE on Figure 5!):
Walk peers through both panels slowly:
1. Left panel: 3 grids chosen to straddle 1-socket L3 (35.75 MB) and 2-socket L3 (71.5 MB). Point out superlinear E(4)=100.61% on 800x200, flat 79.5% L3 plateau on 1200x300, and non-monotonic Socket-2 DDR4 recovery (70.9 -> 74.5%) on 1600x400.
2. Right panel: perf stat on 800x200 proves L3 misses drop 5x (23.3% -> 5.0%) from P=1 to P=8.
3. Now hit the expert paradox: At P=48, 200/48 = 4 own rows + 2 ghosts = 6 rows -> A+B is only 0.70-0.81 MB, which FITS in each core's 1 MB private L2! Why did L3 miss rate jump to 27.8%?!
   - (1) Denominator effect: L2 hits never reach L3, so L3 hits vanish from cache-references!
   - (2) Halo coherency: 4-row slabs exchange 2 full AoS rows (230 kB/step = 50% of local data!) every step across private L2s via shared-memory MPI; Cascade Lake has a non-inclusive victim L3, so neighbour-modified lines trigger snoops/L3 misses, and MPI spin-waiting drops IPC from 1.35 to 0.90.
   - (3) Measurement window: perf wraps the full process for 1,000 steps; at P=48 the loop is only ~0.18s vs 5.4s at P=1, so MPI_Init/Finalize cold misses across 48 ranks weigh much heavier.
-->

---

# 8. DelftBlue GPUs: CPU vs. MIG vs. A100 &amp; Kernel Tuning

![h:305px](assets/gpu_delftblue.png)

<div class="kpi-row">
  <div class="kpi"><span class="num">13.6&times;</span><span class="lbl">1 A100 vs. 48 CPU cores<br>(same <code>4000&times;1000</code> grid)</span></div>
  <div class="kpi" style="border-top-color: var(--teal);"><span class="num">18.1 GLUPS</span><span class="lbl">2&times; A100 PCIe (<code>8000&times;2000</code>)<br>91.7% strong efficiency</span></div>
  <div class="kpi" style="border-top-color: var(--coral);"><span class="num">+48.7%</span><span class="lbl">Ghost-row padding<br>(cuts inner bounds checks)</span></div>
  <div class="kpi" style="border-top-color: var(--navy);"><span class="num">&minus;17&ndash;23%</span><span class="lbl">Register pressure at<br><code>block=512</code> vs. <code>64&ndash;128</code></span></div>
</div>

<div class="caption" style="margin-top: 6px;"><strong>GPU timeline profiler (<code>nsys</code>):</strong> <strong>96.2%</strong> of GPU time is inside <code>lbm_step</code>; direct GPU-to-GPU MPI vs. CPU-staged MPI differs by &lt;0.4% on large grids (Backup B3).</div>

<!--
Slide 8 (~55s): Apples-to-apples on 4000x1000, 1 A100 beats 48 CPU cores by 13.6x (and even 1/8 MIG slice beats 48 cores by 1.96x). Three key CUDA tuning lessons: SoA (+75%), solid ghost-row padding removing inner-loop if-checks (+49%), and keeping block=64-128 to avoid register-file occupancy drops from double f[9].
-->

---

# 9. Multi-Node Scaling (1&ndash;8 H100s): Overlap &amp; Split Axis

![h:305px](assets/gpu_h100_scaling.png)

<div class="cols" style="margin-top: 6px;">
<div>

- **Beyond DelftBlue's 2-GPU cap:** 2 nodes &times; 4 H100 94GB GPUs (Helma cluster, run with J. Thies).
- **Peak at $P=8$ (2 nodes):**
  - Strong (`8000×2000`): **78.6 GLUPS** (**11.3 TB/s**, **76.3% eff.**)
  - Weak (`11314×2828`): **87.5 GLUPS** (**12.6 TB/s**, **90.7% eff.**)

</div>
<div class="card card-teal">
  <strong>Overlap &amp; Split-Axis Trade-off (<i>P</i> = 8, 2 nodes):</strong><br>
  &bull; <code>split=x</code> (vertical cuts) shrinks inter-node halo 4&times; (48 vs. 192 kB) &rarr; <strong>+2.87%</strong> without overlap.<br>
  &bull; Non-blocking dual-stream <code>overlap=1</code> hides the halo behind interior updates &rarr; <strong>+4.27%</strong> on <code>split=y</code>, letting contiguous coalesced rows take the lead!
</div>
</div>

<!--
Slide 9 (~60s): Direct parallel to the WI4049TU MPI PDE lab's overlap exercise! Without overlap, vertical split=x wins (+2.9%) by cutting inter-node message size 4x. Once non-blocking MPI + two CUDA streams hide that transfer behind interior cells (+4.3%), horizontal split=y catches up and leads.
-->

---

# 10. Roofline Synthesis: Theory vs. Measurements

<div class="cols">
<div>

![h:315px](assets/roofline_cpu.png)
<div class="caption"><strong>CPU:</strong> 52.7% algorithmic &rarr; <strong>~79% physical DRAM roof</strong> once CPU <em>write-allocate</em> (reading output cache lines before overwriting, 1.5&times; traffic) is included.</div>

</div>
<div>

![h:315px](assets/roofline_gpu.png)
<div class="caption"><strong>GPU:</strong> Reaches <strong>91.3%</strong> of measured memory copy speed (MIG STREAM Triad, 213 GB/s), <strong>73.4%</strong> A100 peak, <strong>77.3%</strong> 1&times; H100, up to <strong>12.6 TB/s</strong> on 8&times; H100.</div>

</div>
</div>

<!--
Slide 10 (~55s): Tie theory to measurements using WI4049TU's Roofline model. On CPU, write-allocate adds 72 B/cell -> shifting P=48 left to I=0.66 shows we actually saturate ~79% of physical DRAM bandwidth. On GPU, we hit 91.3% of empirical STREAM Triad bandwidth!
-->

---

# 11. Conclusions &amp; Key Takeaways

<div class="cols">
<div>

## Main Findings
1. **Verified physics:** Exact pointwise match ($\epsilon_2=\epsilon_\infty=0$) across CPU &amp; GPU solvers; mass agrees to $\le 6.3\times 10^{-14}$ up to 8 GPUs.
2. **Cache &amp; NUMA (Fig. 5):** Reproducible **100.6% superlinear speedup** (5&times; fewer L3 misses), Socket-2 NUMA recovery, and **L2-hit filtering + halo coherency** explaining the $P=48$ L3-miss rebound.
3. **CPU vs. GPU:** 1 A100 beats 48 CPU cores by **13.6&times;**; 8 H100s reach **87.5 GLUPS (12.6 TB/s, 90.7% weak eff.)**.
4. **Roofline-guided tuning:** Fusion (2&times;), SoA (1.75&times;), ghost rows (+49%), and overlap (+4.3%) capture **91% of achievable GPU bandwidth**.

</div>
<div>

## Engineering Lessons &amp; Next Steps
- **Optimize memory movement first:** For $I \approx 0.99$, bandwidth ceilings govern everything — hardware counters and Roofline explain every anomaly.
- **Check hardware allocations:** Separating full A100s from `1/8` MIG slices turned a 7&times; surprise into a textbook Roofline confirmation.
- **Breaking the current Roofline:** Cut bytes/cell via **FP32** ($2\times$ ceiling) or **in-place AA-pattern** streaming; add **2D decomposition** for $P \ge 16$ GPUs.

<div class="card card-teal" style="text-align: center; font-size: 21px; margin-top: 12px;">
  <strong>Thank you! Questions?</strong>
</div>

</div>
</div>

<!--
Slide 11 (~45s, total ~11.5 min): Crisp wrap-up with ~30s buffer before 12 min, leaving 3 full minutes for Q&A (4 backup slides ready below!).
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

# Backup B3: `nsys` Profiling &amp; CUDA-Aware vs. Host-Staged MPI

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
  - Pinned host staging ($6.3+7.6+3.9 \approx 17.8\;\mu\text{s}$) vs. direct GPU-to-GPU MPI ($11.7\;\mu\text{s}$) differs by only **~5 &mu;s/step** (**+0.3&ndash;0.4%** for CUDA-aware).
- **Small grid (`1600×400`, 38.4 kB halo):**
  - Host-staged pinned MPI is **2.0% faster** (`302.5` vs. `308.6 μs/step`) due to CUDA-aware IPC setup overhead.
- **Profiler note:** Hardware counter replay (`ncu`) is restricted on shared DelftBlue nodes, so we paired `nsys` timelines with empirical STREAM/D2D bandwidth measurements.

</div>
</div>

---
<!-- _class: backup -->

# Backup B4: Complete Multi-Platform Benchmark Summary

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
