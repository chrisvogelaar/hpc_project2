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
    padding: 48px 56px 46px 56px;
    font-size: 21px;
    line-height: 1.35;
  }
  section::after {
    font-size: 13px;
    color: var(--muted);
  }
  header, footer {
    font-size: 12px;
    color: var(--muted);
  }
  h1 {
    color: var(--navy);
    font-size: 32px;
    margin: 0 0 14px 0;
    padding-bottom: 6px;
    border-bottom: 3px solid var(--cyan);
  }
  h2 {
    color: var(--teal);
    font-size: 21px;
    margin: 8px 0 6px 0;
  }
  ul, ol {
    margin: 6px 0 0 0;
    padding-left: 22px;
  }
  li {
    margin-bottom: 6px;
  }
  code {
    background: #eaf1f8;
    color: var(--navy);
    padding: 1px 5px;
    border-radius: 4px;
    font-size: 0.88em;
  }
  table {
    width: 100%;
    border-collapse: collapse;
    font-size: 16.5px;
    margin: 8px 0;
  }
  th {
    background: var(--navy);
    color: #ffffff;
    padding: 6px 9px;
    text-align: left;
  }
  td {
    padding: 5px 9px;
    border-bottom: 1px solid #dbe4ee;
  }
  tr:nth-child(even) td {
    background: var(--surface);
  }
  .cols {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 24px;
    align-items: center;
  }
  .cols-wide-r {
    display: grid;
    grid-template-columns: 0.92fr 1.28fr;
    gap: 22px;
    align-items: center;
  }
  .cols-wide-l {
    display: grid;
    grid-template-columns: 1.22fr 0.95fr;
    gap: 22px;
    align-items: center;
  }
  .card {
    background: var(--surface);
    border-left: 4px solid var(--cyan);
    border-radius: 6px;
    padding: 12px 15px;
    margin: 8px 0;
    font-size: 18px;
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
    gap: 12px;
    margin: 12px 0;
  }
  .kpi {
    background: var(--surface);
    border-top: 4px solid var(--cyan);
    border-radius: 6px;
    padding: 10px 12px;
    text-align: center;
  }
  .kpi .num {
    font-size: 27px;
    font-weight: 800;
    color: var(--navy);
    display: block;
  }
  .kpi .lbl {
    font-size: 13.5px;
    color: var(--muted);
  }
  .caption {
    font-size: 14px;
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
    padding: 60px 72px;
  }
  section.lead h1 {
    color: #ffffff;
    border-bottom: 4px solid var(--cyan);
    font-size: 42px;
    padding-bottom: 14px;
    margin-bottom: 18px;
  }
  section.lead p {
    color: #dbeafe;
    font-size: 22px;
    margin: 6px 0;
  }
  section.lead .badge {
    display: inline-block;
    margin-top: 22px;
    padding: 10px 18px;
    background: rgba(0, 166, 214, 0.22);
    border: 1px solid #38bdf8;
    border-radius: 8px;
    font-size: 18px;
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

Duke Bouwer & Chris Vogelaar  |  TU Delft  |  December 2026

<div class="badge">
  48-core CPU (0.97 GLUPS) &rarr; A100 MIG &amp; PCIe (18.1 GLUPS) &rarr; 8&times; H100 across 2 nodes (87.5 GLUPS / 12.6 TB/s)
</div>

<!--
SPEAKER NOTES (0:00 - 0:35, ~30s):
- Welcome everyone. Today we present our WI4049TU final project: designing, verifying, and scaling a double-precision 2D D2Q9 Lattice Boltzmann flow solver from a single CPU core up to 8 GPUs across 2 nodes.
- We'll walk through the physics & memory-bound theory, parallelization choices (SoA vs AoS, selective halos, overlap), empirical scaling & profiling results, and how closely our code reaches the hardware Roofline.
-->

---

# 1. Motivation & Physical Problem

<div class="cols-wide-l">
<div>

- **Why Lattice Boltzmann (LBM)?**
  - Evolves 9 discrete velocity populations $f_i(\mathbf{x}, t)$ via local **BGK collision** + nearest-neighbour **streaming**.
  - Regular grid + high memory traffic per FLOP $\implies$ textbook **memory-bandwidth benchmark** for CPU vs. GPU.
- **Test Case ($\mathrm{Re}=100$, $\mathrm{Ma}=0.087$, FP64):**
  - 2D channel flow past a circular cylinder ($D = N_y/5$).
  - Grids up to **$11314 \times 2828$** ($3.2 \times 10^7$ cells, $4\times 10^4$ steps).
- **Research Questions:**
  1. Do parallel CPU & GPU solvers match the $P=1$ reference?
  2. How do strong/weak scaling behave on CPUs & GPUs?
  3. Do Roofline & halo models explain the measurements?
  4. Impact of **fusion, SoA/AoS, halo mode, split axis & overlap**?

</div>
<div>

![Channel flow wake velocity magnitude](assets/velocity_cpu.png)
<div class="caption">Velocity magnitude |u| on 800&times;200 at Re = 100 (no-slip walls &amp; cylinder, equilibrium inlet, Neumann outlet).</div>

</div>
</div>

<!--
SPEAKER NOTES (0:35 - 1:35, ~60s):
- Motivated by Dapena-Garcia & Perez-Munuzuri (2026), we fix constant-tau BGK in FP64 so every implementation executes identical physics and arithmetic.
- Advancing 16M-32M cells for tens of thousands of steps moves hundreds of terabytes of data, making bandwidth efficiency the primary design driver.
-->

---

# 2. Fused D2Q9 Algorithm & Roofline Bounds

<div class="cols">
<div>

## Key Algorithmic Choices
- **Fused pull-streaming + BGK collision:**
  - Read 9 populations from $A$ into registers, collide, write 9 to thread's own cell in $B$.
  - Cuts memory traffic **$2\times$**: $4Qb \to 2Qb = \mathbf{144\;\text{B/cell}}$ (FP64).
- **Double buffering ($A \leftrightarrow B$):** $O(1)$ pointer swap; $8000\times 2000$ uses $2.30\;\text{GB}$ (fits in 10 GB MIG).
- **Arithmetic intensity:**
  $$I_{\mathrm{FP64}} = \frac{F}{B} = \frac{142\;\text{FLOPs}}{144\;\text{bytes}} \approx \mathbf{0.99\;\text{FLOP/byte}}$$

<div class="card card-coral">
  <strong>Strictly memory-bandwidth bound:</strong> $I_{\mathrm{FP64}} = 0.99$ sits <strong>5&times;&ndash;15&times; below</strong> every hardware ridge point ($I^* = 5.0\text{--}14.5$).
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
  Bandwidth ceiling: $\mathrm{MLUPS}_{\max} = B_{\mathrm{mem}} / (144 \times 10^6)$.
  One full A100 offers <strong>7.3&times;</strong> the bandwidth of a 48-core CPU node.
</div>

</div>
</div>

<!--
SPEAKER NOTES (1:35 - 2:35, ~60s):
- Fusing pull-streaming and collision immediately doubles our attainable Roofline performance by halving DRAM traffic to 144 bytes per cell update.
- Because arithmetic intensity is ~1 FLOP/byte while every CPU and GPU ridge point is 5 to 14.5 FLOP/byte, all platforms are completely memory-bandwidth bound.
-->

---

# 3. Parallelization Strategy & 1D Slab Decomposition

![D2Q9 velocity stencil and 1D horizontal slab halo exchange](assets/d2q9_decomposition.png)

<div class="cols" style="margin-top: 8px;">
<div class="card">
  <strong>Selective 3-population halos:</strong> Only $f_{2,5,6}$ cross upward and $f_{4,7,8}$ downward &rarr; cuts GPU MPI message volume <strong>3&times;</strong> ($3N_x b$ vs. $9N_x b$), with communication-to-computation ratio $6bP / N_y$.
</div>
<div class="card card-teal">
  <strong>Solver progression:</strong> <code>1AB</code> CPU MPI &rarr; <code>2A</code> 1-GPU CUDA &rarr; <code>2B/2B2</code> MPI+CUDA (host-staged &amp; <code>-DCUDA_AWARE</code>) &rarr; <code>2B3</code> templated SoA/AoS &rarr; extended <code>split=y/x</code> &amp; dual-stream <code>overlap=0/1</code>.
</div>
</div>

<!--
SPEAKER NOTES (2:35 - 3:35, ~60s):
- On CPU we decompose along y into P horizontal slabs with two ghost rows; on GPU we map 1 MPI rank per GPU and pack only the 3 crossing populations per side, cutting halo traffic 3x.
- Notice we never mix CPU and GPU compute concurrently because a single A100 has >7x the bandwidth of an entire 48-core CPU node.
-->

---

# 4. Memory Layout: AoS vs. SoA

![AoS vs SoA memory ordering and GPU warp coalescing](assets/aos_vs_soa.png)

<div class="cols" style="margin-top: 10px;">
<div>

- **CPU (`lbm_mpi.c` — AoS):** All 9 populations of one cell are contiguous; full rows send via `MPI_Sendrecv` without packing.
- **GPU (`lbm_mpi_cuda_modular` — `template <bool AOS>`):** Zero-overhead compile-time switch between `soa` and `aos`.

</div>
<div class="card card-teal">
  <strong>Measured on MIG 1g.10gb (8000&times;2000):</strong><br>
  SoA = <strong>1,351 MLUPS</strong> vs. AoS = <strong>771 MLUPS</strong> &rarr; <strong>1.75&times; speedup</strong>.<br>
  <em>Why 1.75&times; instead of 9&times;?</em> A100 L2 cache sectors partially coalesce neighbouring 72-byte AoS loads!
</div>
</div>

<!--
SPEAKER NOTES (3:35 - 4:30, ~55s):
- Memory layout is one of the biggest levers in bandwidth-bound LBM.
- In AoS, adjacent GPU warp threads read 72 bytes apart; in SoA, they read consecutive 8-byte doubles in one coalesced transaction.
- Using a C++ template parameter we benchmarked both layouts with identical code: SoA consistently wins by 1.71-1.75x across 1 and 2 GPUs, with L2 cache sectors preventing the worst-case 9x penalty.
-->

---

# 5. Correctness & Pointwise Verification

<div class="cols-wide-l">
<div>

| Grid | Implementations Tested | Steps | Final Mass / Pointwise Error |
| --- | --- | ---: | --- |
| `1600×400` | CPU $P=1..48$, 1-GPU SoA, 2-GPU `soa`/`aos`/`host` | 5k | `636,850.674196` (**identical**) |
| `4000×1000` | 1 &amp; 2 GPUs (full A100 &amp; MIG) | 20k | `3,982,478.049619` (**identical**) |
| `8000×2000` | 1 vs. 2 A100 / MIG | 10k | $\Delta_{\mathrm{rel}} = 6.3 \times 10^{-14}$ |
| `8000×2000` | 1&ndash;8 H100 (`split=y/x`, `ovl=0/1`) | 10k&ndash;80k | $\Delta_{\mathrm{rel}} \le 6.3 \times 10^{-14}$ |

<div class="card card-teal" style="margin-top: 12px;">
  <strong>Pointwise field check (<code>1600&times;400</code>, 634,975 fluid &amp; 5,025 solid cells):</strong><br>
  All 5 parallel solvers (<code>CPU P=48</code>, <code>1-GPU SoA</code>, <code>2-GPU aware SoA/AoS</code>, <code>2-GPU host SoA</code>) match <code>CPU P=1</code> with <strong>$\epsilon_{2,|\mathbf{u}|} = \epsilon_{\infty,|\mathbf{u}|} = 0$</strong> (to <code>%.5e</code>) and <strong>$\max_{\text{solid}}|\mathbf{u}| = 0$</strong>.
</div>

</div>
<div>

<div class="kpi" style="margin-bottom: 12px;">
  <span class="num">0.00e+00</span>
  <span class="lbl">Pointwise $L^2$ &amp; $L^\infty$ error vs. $P=1$<br>(5 CPU &amp; GPU variants, <code>%.5e</code>)</span>
</div>
<div class="kpi" style="border-top-color: var(--teal); margin-bottom: 12px;">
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
SPEAKER NOTES (4:30 - 5:15, ~45s):
- Before comparing speeds, we verified that every parallelization, memory layout, halo mode, and overlap variant preserves the exact same physics.
- Across 634,975 fluid cells on 1600x400, all 5 parallel CPU and GPU configurations match the sequential P=1 reference to all printed digits, and total fluid mass agrees to ~10^-14 up to 8 GPUs.
-->

---

# 6. Multi-Core CPU Scaling (DelftBlue `compute-p1`)

![CPU strong and weak scaling on 48-core compute-p1 node](assets/cpu_scaling.png)

<div class="cols" style="margin-top: 6px;">
<div>

- **Strong scaling (`1600×400`):** $32.97\times$ speedup (**68.7% eff.**, **966 MLUPS** / 139 GB/s) on 48 cores; $>89\%$ eff. up to $P=16$.
- **Weak scaling (`1600×100P`):** Constant work &amp; halo per rank, yet $E_{\mathrm{weak}}$ drops from **95.2%** ($P=8$) to **59.6%** ($P=48$).

</div>
<div class="card card-coral">
  <strong>Cache &amp; DRAM insight:</strong> Weak-scaling drop directly isolates <strong>12-channel DDR4 saturation &amp; 71.5 MB L3 eviction</strong>. On pure-DRAM <code>4000&times;1000</code> (576 MB), 48-core throughput drops from 966 to <strong>682.5 MLUPS</strong> (98.3 GB/s).
</div>
</div>

<!--
SPEAKER NOTES (5:15 - 6:15, ~60s):
- On a 48-core compute-p1 node, strong scaling reaches 33x speedup and 966 MLUPS.
- Our weak scaling experiment (holding local work and halo constant) still rolls off to 59.6% at P=48, directly proving that shared DDR4 memory-controller saturation—not shrinking slabs—causes the knee above P=16.
- Also note: on smaller 800x200 grids (23 MB), L2/L3 cache residency can briefly create superlinear efficiency around P=4-10, whereas larger 4000x1000 grids spill L3 completely and settle at 682.5 MLUPS.
-->

---

# 7. DelftBlue GPU Performance & Kernel Ablations

![DelftBlue cross-platform GPU throughput and MIG kernel ablations](assets/gpu_delftblue.png)

<div class="kpi-row" style="margin-top: 8px;">
  <div class="kpi"><span class="num">13.6&times;</span><span class="lbl">1 A100 vs. 48 CPU cores<br>(same <code>4000&times;1000</code> grid)</span></div>
  <div class="kpi" style="border-top-color: var(--teal);"><span class="num">18.1 GLUPS</span><span class="lbl">2&times; A100 PCIe (<code>8000&times;2000</code>)<br>91.7% strong efficiency</span></div>
  <div class="kpi" style="border-top-color: var(--coral);"><span class="num">+48.7%</span><span class="lbl">Ghost-row branch elim.<br>(<code>909 &rarr; 1,351</code> MLUPS on MIG)</span></div>
  <div class="kpi" style="border-top-color: var(--navy);"><span class="num">&minus;17&ndash;23%</span><span class="lbl">Register pressure loss<br>at <code>block=512</code> vs. <code>64&ndash;128</code></span></div>
</div>

<!--
SPEAKER NOTES (6:15 - 7:15, ~60s):
- Apples-to-apples on 4000x1000, a single full A100 is 13.6x faster than all 48 CPU cores—and even a 1/8th MIG slice beats the 48-core CPU node by nearly 2x!
- Two notable CUDA findings: padding solid top/bottom ghost rows eliminated per-direction bounds checks inside the 9-way unrolled pull loop (+48.7% speedup on MIG!), and block=256/512 loses 13-23% from register pressure on double f[9] even on 8000x2000 where tail waste is only 4%.
-->

---

# 8. Multi-Node 1&ndash;8 GPU Scaling, Overlap & Split Axis (Helma H100)

![Helma 1-8 H100 strong and weak scaling across 2 nodes](assets/gpu_h100_scaling.png)

<div class="cols" style="margin-top: 6px;">
<div>

- **Why Helma?** DelftBlue education accounts cap jobs at 2 GPUs; course lecturer J. Thies ran 96 jobs on **2 nodes &times; 4 H100 94GB**.
- **Peak performance ($P=8$, 2 nodes):**
  - Strong (`8000×2000`): **78.6 GLUPS** (**11.3 TB/s**, **76.3% eff.**)
  - Weak (`11314×2828`): **87.5 GLUPS** (**12.6 TB/s**, **90.7% eff.**)

</div>
<div class="card card-teal">
  <strong>Overlap &amp; Split-Axis Trade-off (at $P=8$, 2 nodes):</strong><br>
  &bull; <code>split=x</code> cuts halo 4&times; ($48$ vs. $192\;\text{kB}$) &rarr; <strong>+2.87%</strong> without overlap.<br>
  &bull; Dual-stream <code>overlap=1</code> hides inter-node transfer &rarr; <strong>+4.27%</strong> on <code>split=y</code> (matching/beating <code>split=x</code> via contiguous row coalescing!).<br>
  &bull; At $P=1$, <code>overlap=1</code> adds slight kernel-split overhead (&minus;0.3% to &minus;2.4%).
</div>
</div>

<!--
SPEAKER NOTES (7:15 - 8:30, ~75s):
- Moving beyond DelftBlue's 2-GPU cap onto 2 nodes of 4 H100 GPUs on Helma, we scale to 78.6 GLUPS strong and 87.5 GLUPS (12.6 TB/s) weak at 90.7% efficiency!
- Notice the subtle trade-off: without overlap, cutting vertically (split=x) wins by +2.9% because it shrinks the inter-node halo 4x. Once dual-stream overlap hides the 192 kB transfer behind interior updates (+4.3% gain!), horizontal split=y catches up and edges ahead because its rows stay contiguous and fully coalesced.
-->

---

# 9. Profiling (`nsys`) & Halo Mode (CUDA-Aware vs. Host-Staged)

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
  - Host-staged pinned MPI is **2.0% faster** (`302.5` vs. `308.6 &mu;s/step`) due to CUDA-aware IPC/UCX setup overhead.
- **Profiler note:** `ncu` hardware counters are blocked on shared DelftBlue nodes (`ERR_NVGPUCTRPERM`), so we paired `nsys` with empirical `cudaMemcpy`/STREAM ceilings.

</div>
</div>

<!--
SPEAKER NOTES (8:30 - 9:30, ~60s):
- Nsight Systems confirms that 96.2% of GPU time is spent inside our fused lbm_step kernel, with pack, unpack, and outlet totaling under 1.3%.
- It also explains why CUDA-aware and host-staged MPI are within 0.4% on MIG: pinned PCIe staging plus shared-memory MPI takes ~18 microseconds vs ~12 microseconds for CUDA-aware IPC—and on tiny 38 kB messages, host-staged actually wins by 2%!
-->

---

# 10. Roofline Synthesis: Theory vs. Measurements

<div class="cols">
<div>

![CPU FP64 Roofline](assets/roofline_cpu.png)
<div class="caption"><strong>CPU:</strong> 52.7% algorithmic &rarr; <strong>~79% physical DRAM roof</strong> after 1.5&times; write-allocate (<code>I_RFO = 0.66</code>); pure-DRAM <code>4000&times;1000</code> at 37.2%.</div>

</div>
<div>

![GPU FP64 Roofline](assets/roofline_gpu.png)
<div class="caption"><strong>GPU:</strong> <strong>91.3%</strong> of empirical MIG STREAM (213 GB/s), <strong>73.4%</strong> A100 peak, <strong>77.3%</strong> 1&times; H100 peak, scaling to <strong>12.6 TB/s</strong> on 8&times; H100.</div>

</div>
</div>

<!--
SPEAKER NOTES (9:30 - 10:45, ~75s):
- Putting every measurement onto our FP64 Roofline models ties the entire project together.
- On CPU (left), write-allocate shifts physical intensity left to 0.66 FLOP/B, showing our 48-core run already moves ~79% of theoretical DRAM bandwidth.
- On GPU (right), measuring MIG's actual STREAM Triad ceiling (213 GB/s) proves our fused SoA kernel hits 91.3% of empirical achievable bandwidth, while A100 hits 73.4% and 1x H100 hits 77.3% of datasheet peaks—essentially right against the hardware memory wall.
-->

---

# 11. Conclusions & Key Takeaways

<div class="cols">
<div>

## Answers to Research Questions
1. **Correctness (RQ1):** Exact pointwise match ($\epsilon_{2,|\mathbf{u}|}=\epsilon_{\infty,|\mathbf{u}|}=0$) across CPU &amp; GPU variants; mass agrees to $\le 6.3\times 10^{-14}$ up to 8 GPUs.
2. **CPU vs. GPU (RQ2):** 1 A100 outperforms 1 CPU core by **~336&times;** and a 48-core node by **13.6&times;** on `4000×1000`.
3. **Scaling (RQ3):** CPU: 68.7% strong / 59.6% weak (DRAM saturation); 8&times; H100: **76.3% strong / 90.7% weak (87.5 GLUPS)**.
4. **Theory (RQ4) &amp; Tuning (RQ5):** Roofline ($I=0.99$) explains **91% empirical GPU utilization**; fusion (2&times;), SoA (1.75&times;), ghost rows (+49%), and overlap (+4.3%) drive performance.

</div>
<div>

## Engineering Lessons & Next Steps
- **Design for bandwidth first:** Kernel fusion, coalesced SoA, and minimal 3-population halos capture nearly the entire hardware ceiling with clean, portable code.
- **Audit allocations carefully:** Separating full A100s from fractional MIG `1g.10gb` slices turned a 7&times; mystery into a clear Roofline confirmation.
- **To push past the current Roofline:** Reduce bytes/cell via **FP32** ($2\times$ bandwidth ceiling) or **in-place AA-pattern** streaming, and adopt **2D decomposition** for $P \ge 16$ GPUs.

<div class="card card-teal" style="text-align: center; font-size: 22px; margin-top: 14px;">
  <strong>Thank you! Questions?</strong>
</div>

</div>
</div>

<!--
SPEAKER NOTES (10:45 - 11:45, ~60s):
- Summarize the four core findings cleanly and invite questions.
- We have 3 backup slides ready for Q&A covering the exact 142/144 FLOP/byte count, the dual-stream overlap timeline, and full benchmark tables.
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
  <strong>Compiler note:</strong> <code>-O3</code> simplifies zero-velocity terms ($c_0 = 0$) to ~90&ndash;120 compiled FLOPs/cell, shifting $I$ even further left. Because the kernel is strictly memory-bound, $\mathrm{MLUPS}_{\max} = B_{\mathrm{mem}} / (144 \times 10^6)$ is independent of $F$.
</div>

</div>
</div>

---
<!-- _class: backup -->

# Backup B2: Dual-Stream Overlap Mechanism (Algorithm 4)

![Dual-stream overlap timeline](assets/overlap_timeline.png)

<div class="cols" style="margin-top: 10px;">
<div class="card">
  <strong>Critical-path model:</strong><br>
  $T_{\mathrm{step}}^{\mathrm{no\,ovl}} = T_{\mathrm{halo}} + T_{\mathrm{int}} + T_{\mathrm{edge}} + T_{\mathrm{bc}}$<br>
  $T_{\mathrm{step}}^{\mathrm{ovl}} = \max(T_{\mathrm{halo}}, T_{\mathrm{int}}) + T_{\mathrm{edge}} + T_{\mathrm{bc}}$
</div>
<div class="card card-teal">
  <strong>Empirical Helma H100 confirmation:</strong><br>
  &bull; $P=1$: &minus;0.3% to &minus;2.4% (pure stream/launch overhead)<br>
  &bull; $P=2,4$ (1 node): +1.3% to +2.3%<br>
  &bull; $P=8$ (2 nodes, <code>split=y</code>): <strong>+4.27%</strong> ($75.4 \to 78.6$ GLUPS)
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
