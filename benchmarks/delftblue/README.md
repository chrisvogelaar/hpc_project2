# DelftBlue Follow-Up Benchmark Suite

Ready-to-submit SLURM scripts and analysis utilities for the remaining WI4049TU benchmarks on DelftBlue (all GPU jobs use **at most 2 GPUs** to stay within DelftBlue allocation permissions).

> **Branch note:** The C/CUDA solver directories (`1AB_one_cpu/`, `2A_one_GPU/`, `2B2_cuda_aware_MPI/`, `2B3_aos_soa/`) currently live on the `Benchmark` branch (while `main` holds the Overleaf report). On DelftBlue, copy or merge this `benchmarks/` folder onto your branch containing the solver code before submitting.

## Jobs Overview

| Script | Partition & Resources | Est. Time | What It Measures |
| --- | --- | --- | --- |
| `bench_gpu_ablations.sbatch` | `gpu-a100`, 2 GPUs | ~20–30 min | 1) **SoA vs. AoS** (1 & 2 GPUs, `4000x1000` & `8000x2000`)<br>2) **CUDA-aware vs. host-staged MPI** (2 GPUs, `1600x400`, `4000x1000`, `8000x2000`)<br>3) **Full A100 apples-to-apples grid sweep** (`800x200`..`8000x2000`) + `8000x2000` block-size sweep<br>4) Saves GPU `velocity_*.dat` snapshots at `1600x400` (5k steps) |
| `bench_weak_scaling_cpu.sbatch` | `compute-p1`, 48 cores | ~15–20 min | 1) **Empirical CPU STREAM Triad** bandwidth ($P=1..48$)<br>2) **CPU weak scaling** ($N_x=1600, N_y=100\cdot P$, $P=1..48$)<br>3) **48-core grid sweep** (`400x100` L3-resident vs. `4000x1000` DRAM)<br>4) Saves CPU `velocity_cpu_p1.dat` and `velocity_cpu_p48.dat` at `1600x400` |
| `bench_weak_scaling_gpu.sbatch` | `gpu-a100`, 2 GPUs | ~10–15 min | 1) **Empirical GPU HBM2e bandwidth** (`cudaMemcpy` D2D + FP64 STREAM Triad)<br>2) **GPU weak scaling** ($P=1,2$ at 4M and 16M cells/GPU: `4000x1000->2000`, `8000x2000->4000`) |
| `bench_profile_gpu.sbatch` | `gpu-a100`, 2 GPUs | ~5–10 min | 1) **Nsight Compute (`ncu`)** Roofline, memory coalescing & occupancy (`soa` vs. `aos`; `block=64,128,512`)<br>2) **Nsight Systems (`nsys`)** 2-GPU CUDA+MPI timeline (`aware` vs. `host`) with CSV stats |

## Quick Start on DelftBlue

From the repository root (on the branch that has `1AB_one_cpu/`, `2A_one_GPU/`, `2B2_cuda_aware_MPI/`, `2B3_aos_soa/`):

```bash
sbatch benchmarks/delftblue/bench_gpu_ablations.sbatch
sbatch benchmarks/delftblue/bench_weak_scaling_cpu.sbatch
sbatch benchmarks/delftblue/bench_weak_scaling_gpu.sbatch
sbatch benchmarks/delftblue/bench_profile_gpu.sbatch

# Optional: also measure empirical MIG 1g.10gb bandwidth + MIG weak scaling
sbatch --partition=gpu-a100-small benchmarks/delftblue/bench_weak_scaling_gpu.sbatch
```

All outputs are written under `benchmark_results/<job_name>_<jobid>/`.

## Parsing & Verification After Jobs Finish

1. **Summarize all benchmark CSVs (mean +/- SD, $B_{\mathrm{eff}}$, speedups, weak efficiency):**
   ```bash
   python3 benchmarks/delftblue/summarize_benchmarks.py benchmark_results/
   ```

2. **Compute pointwise $\epsilon_{2,|\mathbf{u}|}$ and $\epsilon_{\infty,|\mathbf{u}|}$ against CPU $P=1$:**
   ```bash
   python3 benchmarks/delftblue/verify_velocity.py \
       benchmark_results/cpu_weak_bw_*/verify_1600x400/velocity_cpu_p1.dat \
       benchmark_results/cpu_weak_bw_*/verify_1600x400/velocity_cpu_p48.dat \
       benchmark_results/gpu_ablations_*/verify_1600x400/velocity_gpu_*.dat \
       --latex
   ```
