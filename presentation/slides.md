---
marp: true
theme: default
paginate: true
size: 16:9
math: katex
header: 'WI4049TU Final Project — High-Performance 2D D2Q9 Lattice Boltzmann'
footer: 'Duke Bouwer & Chris Vogelaar  |  TU Delft'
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
  section.top {
    justify-content: flex-start;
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
  48-core CPU (0.97 GLUPS) &rarr; A100 GPUs (18.1 GLUPS) &rarr; 8&times; H100 across 2 nodes
</div>

<!--
PACING TARGET: ~11.5 min total (+ 3 min Q&A) | Chris: Slides 1-4 (~4 min) | Duke: Slides 5-11 (~7.5 min)
Slide 0 (~25s): Introduce project: scaling a 2D fluid-flow stencil (Lattice Boltzmann) in double precision (FP64) from 1 CPU core to 48 cores, DelftBlue A100s, and 8 H100 GPUs across 2 nodes.
-->

---

<!-- _class: top -->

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

![h:190px](assets/streaming_collision.gif)
<div class="caption" style="margin-bottom: 8px;">One time step: <b>streaming</b> (pull from 8 neighbours) then <b>collision</b> (local update).</div>

![Channel flow wake velocity magnitude](assets/velocity_cpu.png)
<div class="caption">Flow speed |<b>u</b>| on 800&times;200: zero velocity on walls &amp; cylinder (bounce-back), wake behind cylinder.</div>

</div>
</div>

<!--
Slide 1 (~55s): Ground LBM directly in what peers know from WI4049TU: it's an explicit 2D nearest-neighbour stencil with 9 doubles per cell. Define MLUPS/GLUPS right away so every later chart is immediately clear.
-->

---

# 2. Method: Fused Stream&ndash;Collide Kernel &amp; Code Progression

<div class="cols-top">
<div>

## One Time Step, One Pass Over Memory
- **Fused pull-streaming + collision:** each cell reads its 9 incoming values from buffer $A$, collides in registers, and writes 9 values to its own slot in $B$.
- **Memory traffic halved:** $9 \times 8\,\text{B}$ read $+$ $9 \times 8\,\text{B}$ written $= \mathbf{144\;\text{B/cell}}$, vs. 288 B with separate stream and collide passes.
- **Double buffering ($A \leftrightarrow B$):** swap two pointers after each step, no copying. The $8000\times 2000$ grid needs $2.30\;\text{GB}$.
- **Boundaries:** bounce-back on walls and cylinder, fixed inflow, zero-gradient outflow.

</div>
<div>

## Implementation Progression
1. `1AB` &mdash; sequential C, then MPI on CPU cores (1D slabs)
2. `2A` &mdash; single-GPU CUDA port
3. `2B` / `2B2` &mdash; multi-GPU MPI+CUDA (host-staged and CUDA-aware)
4. `2B3` &mdash; one modular solver with compile/run-time switches:
   - memory layout `soa` / `aos`
   - decomposition axis `split=y` / `x`
   - halo overlap `overlap=0` / `1`

Every variant uses the same physics, so we can compare them like for like.

</div>
</div>

<!--
Slide 2 (~50s, Chris): Explain the method: one fused kernel per time step, 144 B of memory traffic per cell, double buffering. Then the code progression: each step in the assignment builds on the previous one, ending in the modular 2B3 solver we use for most measurements. The roofline numbers come later (slide 9).
-->

---

# 3. Parallelization: 1D Slabs, Ghost Cells &amp; Selective Halos

![h:340px](assets/d2q9_decomposition.png)

- Each rank owns a horizontal slab plus **one ghost row above and below**, as in the MPI PDE solver from the lab.
- Only **3 of the 9** directions cross a cut ($f_{2,5,6}$ up, $f_{4,7,8}$ down), so the GPU code packs just those: **3&times; smaller** messages.

<!--
Slide 3 (~45s, Chris): Same 1D slab + ghost-row idea as the WI4049TU MPI PDE solver. On the GPU we pack only the 3 populations that actually cross each cut, which cuts halo traffic 3x.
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
Slide 4 (~50s, Chris): Start from AoS, the natural CPU layout, and show why it breaks coalescing on the GPU. Direct connection to WI4049TU CUDA lectures on warp coalescing. Same physics, zero-overhead C++ template switch: SoA wins by 1.75x because adjacent warp threads access contiguous 8-byte addresses.
-->

---

# 5. Correctness &amp; Pointwise Verification

<div class="cols-top">
<div>

## Velocity field: identical to the sequential run
- Reference: sequential CPU run ($P=1$), `1600×400`, 5,000 steps.
- Compared cell by cell against CPU $P=48$, 1 GPU, and 2 GPUs (SoA, AoS, host-staged MPI).
- Result: $\epsilon_2 = \epsilon_\infty = 0$ at the 5 significant digits we write to file.

## Total mass: differs only in the last digits
- Up to 8 GPUs, total mass matches the 1-GPU run to a relative $\le 6.3\times10^{-14}$.

</div>
<div>

## Why not exactly zero for the mass?
- Every cell update does the same arithmetic in the same order, so the per-cell values agree.
- The **total mass** is a sum over up to $9 \times 16$ million doubles. With $P$ ranks, each rank sums its own slab and `MPI_Reduce` adds the partial sums.
- Changing $P$ changes the **order of the additions**, and FP64 addition is not associative: $(a+b)+c \ne a+(b+c)$ in the last bits.
- $10^{-14}$ is a few hundred machine epsilons ($2.2\times10^{-16}$), which is expected for a sum this long, so this is rounding, not a bug.

</div>
</div>

<!--
Slide 5 (~45s, Duke): Before benchmarking, check that every parallel variant reproduces the sequential result. The velocity field matches exactly at output precision. The tiny mass difference comes from summation order in the reduction, not from the solver.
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
  In weak scaling the halo per rank stays constant, so MPI is not what limits it. At <i>P</i>=48 the grid is <strong>1.11 GB</strong>, far larger than the <strong>71.5 MB L3</strong>, so all 48 cores compete for the same DDR4 bandwidth.
</div>
</div>

<!--
Slide 6 (~50s, Duke): Strong scaling hits 33x, but weak scaling drops lower (59.6%) -> shared DRAM bandwidth, not MPI halo size, is the bottleneck. Lead-in: "Next, what happens when the grid fits in cache?"
-->

---

# 7. Cache Effects on the CPU: Superlinear Speedup &amp; L3 Misses

![h:262px](assets/cpu_cache_scaling.png)

<div class="caption" style="margin-top: 2px; margin-bottom: 4px;"><b><code>perf stat</code></b> = Linux tool that reads the CPU's hardware counters during a run. We use <code>cache-references</code> and <code>cache-misses</code>, which on this CPU count L3 accesses and L3 misses. <b>L3 miss rate</b> = misses / references.</div>

<div class="cols-top">
<div class="card card-teal" style="font-size: 15px;">
  <strong>Superlinear speedup (<code>800&times;200</code>, 23 MB):</strong><br>
  At <i>P</i>=4, <i>S</i> = 4.02&times; (<i>E</i> = 100.6%). Each rank's slab is smaller, so more of the working set stays in cache: the L3 miss rate drops from 23.3% (<i>P</i>=1) to 5.0% (<i>P</i>=8). Fewer trips to DRAM make each core faster than in the 1-core run.
</div>
<div class="card card-coral" style="font-size: 15px;">
  <strong>Why does the L3 miss rate go back up to 27.8% at <i>P</i>=48?</strong><br>
  Each rank now has about 0.8 MB, which fits in its 1 MB private L2.<br>
  <strong>1.</strong> L2 hits never reach L3, so the L3 <em>hits</em> leave the denominator. The remaining L3 accesses are mostly misses.<br>
  <strong>2.</strong> With 4-row slabs, the 2 halo rows are 50% of each rank's data. They are written by a neighbouring core every step and have to be fetched again.
</div>
</div>

<!--
Slide 7 (~85s, Duke, Figure 5):
1. Explain perf stat first: hardware counters, L3 references vs. misses.
2. Superlinear: 800x200 at P=4 gives E=100.6%; L3 miss rate drops 23.3% -> 5.0% (P=1 -> 8) as slabs fit in cache.
3. P=48 rebound: 200/48 ~ 4 own rows + 2 ghosts -> ~0.7-0.8 MB per rank, fits in the 1 MB L2. (1) L2 absorbs the hits, so the L3 counters see mostly misses. (2) Halo rows are half the data and are modified by the neighbour core each step -> coherency misses. If asked: the 1k-step loop is only ~0.18 s at P=48, so start-up cold misses also weigh more.
Other two grids (only if time): 1200x300 stays flat at 79.5% once both sockets' L3 is used; 1600x400 recovers 70.9% -> 74.5% from P=24 to 32 because the second socket adds DDR4 channels.
-->

---

# 8. DelftBlue GPUs: CPU vs. MIG vs. A100 &amp; Kernel Tuning

![h:305px](assets/gpu_delftblue.png)

<div class="cols-top" style="margin-top: 6px;">
<div>

- **Same `4000×1000` grid:** 1 A100 is **13.6&times;** faster than all 48 CPU cores.
- **2&times; A100 (`8000×2000`):** **18.1 GLUPS**, 91.7% strong-scaling efficiency.
- **`nsys` profile:** 96.2% of GPU time is in the `lbm_step` kernel; CUDA-aware vs. host-staged MPI differs by &lt;0.4% (Backup B3).

</div>
<div>

- **SoA layout:** 1.75&times; faster than AoS (slide 4).
- **Ghost-row padding (SoA):** +48.7%, because the inner loop no longer needs bounds checks.
- **Block size:** 128 threads per block was fastest; 512 is 17&ndash;23% slower due to register pressure.
- &rArr; All further GPU runs use **SoA with 128 threads per block**.

</div>
</div>

<!--
Slide 8 (~55s, Duke): Like for like on 4000x1000, 1 A100 beats 48 CPU cores by 13.6x (even a 1/8 MIG slice beats them by 1.96x). Tuning: SoA (+75%), ghost-row padding removes inner-loop if-checks (+49%), block size 128 avoids register pressure from double f[9]. SoA + 128 threads is the configuration used from here on.
-->

---

# 9. Roofline Model: Bandwidth Sets the Ceiling

<div class="cols-top">
<div>

## Arithmetic intensity per cell update
- **FLOPs:** density, momentum, equilibrium and BGK collision &rArr; $F = 142$ FLOPs (Backup B1).
- **Bytes:** read 9 doubles + write 9 doubles &rArr; $B = 2 \cdot 9 \cdot 8 = 144$ B.

$$I_{\mathrm{FP64}} = \frac{F}{B} = \frac{142\;\text{FLOPs}}{144\;\text{bytes}} \approx \mathbf{0.99\;\text{FLOP/byte}}$$

- Every ridge point lies at $I^* = 5.0$&ndash;$14.5$, so we are **5&ndash;15&times; to the left**: the kernel is memory-bandwidth bound on every machine.
- Maximum throughput is then $\text{MLUPS}_{\max} = B_{\text{mem}} / 144\,\text{B}$.

</div>
<div>

## Hardware ceilings (FP64)

| Platform | $\Pi_{\text{peak}}$ (TF/s) | $B_{\text{mem}}$ (GB/s) | Ridge $I^*$ | $\text{MLUPS}_{\max}$ |
| --- | ---: | ---: | ---: | ---: |
| Xeon 6248R (48c node) | 3.84 | 264 | 14.5 | 1,833 |
| 1&times; A100 MIG (`1/8` GPU) | 1.26 | 242 | 5.2 | 1,680 |
| 1&times; A100 80GB PCIe | 9.70 | 1,935 | 5.0 | 13,438 |
| 2&times; A100 80GB PCIe | 19.4 | 3,870 | 5.0 | 26,875 |
| 1&times; H100 94GB HBM2e | 30.0 | 2,400 | 12.5 | 16,667 |
| 8&times; H100 (2 nodes) | 240 | 19,200 | 12.5 | 133,333 |

</div>
</div>

<!--
Slide 9 (~50s, Duke): Derive I = 142/144 = 0.99 FLOP/B. All ridge points are far to the right, so only memory bandwidth matters; MLUPS_max = B_mem / 144 B. One full A100 has 7.3x the bandwidth of a 48-core node; one MIG slice roughly matches the CPU node.
-->

---

# 10. Roofline Synthesis: Theory vs. Measurements

<div class="cols">
<div>

![h:315px](assets/roofline_cpu.png)
<div class="caption"><strong>CPU, strong scaling:</strong> on the largest grid (<code>4000&times;1000</code>, 576 MB, all from DRAM), <i>P</i>=48 reaches 37.2% of the algorithmic roof. Including <em>write-allocate</em> (the CPU reads each output cache line before writing it, 216 instead of 144 B/cell) moves it to <i>I</i> = 0.66 and <strong>56% of the physical DRAM roof</strong>.</div>

</div>
<div>

![h:315px](assets/roofline_gpu.png)
<div class="caption"><strong>GPU, strong scaling (<code>8000&times;2000</code>):</strong> 1 MIG slice reaches <strong>91.3%</strong> of its measured STREAM Triad bandwidth (213 GB/s); 1&times; A100 <strong>73.4%</strong> and 1&times; H100 <strong>77.3%</strong> of peak; 8&times; H100 <strong>78.6 GLUPS</strong> (59.0%).</div>

</div>
</div>

<!--
Slide 10 (~55s, Duke): Only strong-scaling points. CPU: on the largest, purely DRAM-bound grid, write-allocate adds 72 B/cell; shifting P=48 to I=0.66 shows ~56% of physical DRAM bandwidth (the cache-assisted 1600x400 grid reaches ~79%, see the label). GPU: 91.3% of measured STREAM Triad bandwidth on a MIG slice.
-->

---

# 11. Conclusions &amp; Key Takeaways

<div class="cols">
<div>

## Main Findings
1. **Correct:** all parallel variants match the sequential run cell by cell ($\epsilon_2=\epsilon_\infty=0$); total mass agrees to $\le 6.3\times 10^{-14}$.
2. **CPU caches matter:** superlinear speedup at $P=4$ (5&times; fewer L3 misses); at $P=48$ the data fits in L2 and halo traffic dominates the L3 counters.
3. **CPU vs. GPU:** 1 A100 beats 48 CPU cores by **13.6&times;**; 8 H100s reach **78.6 GLUPS** in strong scaling.
4. **Tuning:** fusion (2&times; less traffic), SoA (1.75&times;), ghost rows (+49%) and overlap (+4.3%) reach **91% of measured GPU bandwidth**.

</div>
<div>

## Lessons &amp; Next Steps
- **Optimize memory movement first:** at $I \approx 0.99$ bandwidth limits everything; the Roofline model and hardware counters explain the measurements.
- **Raise the ceiling:** fewer bytes per cell via **FP32** (2&times; higher ceiling) or **in-place AA-pattern** streaming.

<div class="card card-teal" style="text-align: center; font-size: 21px; margin-top: 12px;">
  <strong>Thank you! Questions?</strong>
</div>

</div>
</div>

<!--
Slide 11 (~45s, Duke, total ~11.5 min): Short wrap-up with ~30s buffer before 12 min, leaving 3 minutes for Q&A (5 backup slides below, incl. multi-node H100 in B5).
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

---
<!-- _class: backup -->

# Backup B5: Multi-Node Scaling (1&ndash;8 H100s): Overlap &amp; Split Axis

![h:305px](assets/gpu_h100_scaling.png)

<div class="cols" style="margin-top: 6px;">
<div>

- **2 nodes &times; 4 H100 94GB GPUs** (Helma cluster, run with J. Thies).
- **$P=8$ (2 nodes):**
  - Strong (`8000×2000`): **78.6 GLUPS** (11.3 TB/s, 76.3% eff.)
  - Weak (`11314×2828`): **87.5 GLUPS** (12.6 TB/s, 90.7% eff.)

</div>
<div>

- **`split=x`** (vertical cuts) makes the inter-node halo 4&times; smaller (48 vs. 192 kB): **+2.87%** without overlap.
- **`overlap=1`** (non-blocking MPI + 2 CUDA streams) hides the halo behind interior updates: **+4.27%** on `split=y`, which then is fastest.

</div>
</div>
