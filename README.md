# Parallel D2Q9 Lattice-Boltzmann Solvers (WI4049TU final project)

Duke Bouwer and Chris Vogelaar

Two-dimensional channel flow past a circular cylinder (Re = 100), simulated
with the D2Q9 lattice-Boltzmann method (BGK collision, FP64). All solvers run the
same physics on the same grid and print the same output, so their results can be
compared one-to-one. The work runs from a sequential CPU version to a multi-node,
multi-GPU MPI+CUDA solver:

| Part | Source | What it is |
| --- | --- | --- |
| 1A/1B | `1AB_one_cpu/lbm_mpi.c` | C + MPI, 1D horizontal slabs, AoS layout. `P = 1` is the **sequential reference**. |
| 2A | `2A_one_GPU/lbm_cuda_1gpu.cu` | Single GPU, fused pull-stream + collide, SoA layout, tunable block size. |
| 2A | `2A_one_GPU/test_gpu.cu` | Sanity check of the CUDA setup (vector add + rough bandwidth). |
| 2B/2B2 | `2B2_cuda_aware_MPI/lbm_mpi_cuda.cu` | Multi-GPU MPI + CUDA, 1 rank per GPU, 3-population halos. `-DCUDA_AWARE` switches from host-staged to GPU-direct MPI. (`2B_multiple_gpus/lbm_mpi_cuda.cu` is the identical file, built host-staged.) |
| 2B3 | `2B3_optimization/lbm_mpi_cuda_soa_aos.cu` | Multi-GPU solver with run-time SoA/AoS layout (used for the layout and aware/host ablations and `nsys` profiling). |
| 2B3 | `2B3_optimization/lbm_mpi_cuda_overlap.cu` | Adds dual-stream overlap of halo exchange with interior updates. |
| 2B3 | `2B3_optimization/lbm_mpi_cuda.cu` | Final unified solver: SoA/AoS, overlap on/off, split in y (horizontal) or x (vertical) slabs. |

## Dependencies

- C compiler + MPI (OpenMPI), for the CPU solver
- CUDA toolkit (`nvcc`, tested with CUDA 12.5, `sm_80` / A100) + MPI with a C++
  wrapper (`mpicxx`) for the GPU solvers; a CUDA-aware MPI for the `-DCUDA_AWARE` builds
- Python 3 with `numpy` and `matplotlib` for plotting
  (`benchmarks/delftblue/verify_velocity.py` needs only the standard library)

On DelftBlue:

```bash
module load 2026 cpu openmpi              # CPU solver
module load 2026 gpu cuda/12.5 openmpi    # GPU solvers
```

## Building

From the repository root, `make` puts all binaries in `bin/`:

```bash
make cpu              # bin/lbm_mpi
make gpu              # bin/lbm_cuda_1gpu, bin/test_gpu, and host/aware builds of every MPI+CUDA solver
make gpu ARCH=sm_90   # build for H100 instead of A100
make clean
```

Or build a single solver by hand, e.g.

```bash
mpicc -O3 -march=native -o lbm_mpi 1AB_one_cpu/lbm_mpi.c -lm
nvcc -O3 -arch=sm_80 -o lbm_cuda_1gpu 2A_one_GPU/lbm_cuda_1gpu.cu
nvcc -O3 -arch=sm_80 -ccbin mpicxx -DCUDA_AWARE -o lbm_aware 2B3_optimization/lbm_mpi_cuda.cu   # CUDA-aware
nvcc -O3 -arch=sm_80 -ccbin mpicxx              -o lbm_host  2B3_optimization/lbm_mpi_cuda.cu   # host-staged
```

## Running

All arguments are optional and positional; no input files are needed.

```bash
srun -n <P> bin/lbm_mpi        [nx] [ny] [steps] [Re]                        # CPU, P ranks
srun -n 1 --gpus=1 bin/lbm_cuda_1gpu [nx] [ny] [steps] [Re] [block]          # 1 GPU
srun --ntasks=<P> --gpus-per-task=1 bin/lbm_2b2_aware [nx] [ny] [steps] [Re] [block]
srun --ntasks=<P> --gpus-per-task=1 bin/lbm_aware \
     [nx] [ny] [steps] [Re] [block] [soa|aos] [overlap 0|1] [split y|x]
```

Defaults: `400 100 20000 100 128 soa 1 y`. Example: `srun --ntasks=2 --gpus-per-task=1 bin/lbm_aware 4000 1000 20000 100 128 soa 1 x`.

Each run prints the parameters, the runtime of the time-stepping loop, the
throughput in MLUPS and the **total fluid mass**, and writes `velocity.dat`
(|u| per cell, `ny` lines of `nx` values). Set `LBM_NO_OUTPUT=1` to skip the file
(the 2B3 solvers; used in benchmarks). Plot a field with

```bash
python3 plot_velocity.py velocity.dat velocity.png
```

Minimal SLURM examples: `1AB_one_cpu/run_mpi.sh`, `2A_one_GPU/run_cuda_1gpu.sh`,
`2B_multiple_gpus/run_mpi_cuda.sh` (host-staged), `2B2_cuda_aware_MPI/run_mpi_cuda.sh` (CUDA-aware).
Set `--account` to your own allocation before submitting.

## Correctness check

Each parallel solver is checked against the sequential run (`lbm_mpi`, `P = 1`) in two ways:

1. **Total mass:** printed by every run. For the same grid and number of steps it
   must match the `P = 1` value to (almost) all printed digits. Only the order of the
   global sum changes, so differences are at round-off level (≤ 1e-13 relative).
2. **Pointwise velocity field:** run the same grid with each solver, keep the
   `velocity.dat` files, and compare them with the sequential one:

   ```bash
   python3 benchmarks/delftblue/verify_velocity.py velocity_cpu_p1.dat velocity_*.dat [--latex]
   ```

   It prints the relative L2 error and the max error of |u| over fluid cells, and
   checks that |u| = 0 inside the cylinder. All our solvers give 0 to printed precision.

`benchmarks/delftblue/bench_weak_scaling_cpu.sbatch` and `bench_gpu_ablations.sbatch`
write these reference files automatically (`1600x400`, 5000 steps).

## Reproducing the experiments

Submit from the repository root unless noted. Results go to `benchmark_results/<job>_<jobid>/`.

| Report result | Job script | Notes |
| --- | --- | --- |
| CPU strong scaling (1600×400, P = 1–48) | `1AB_one_cpu/bench_cpu.sbatch` | `compute-p1`; submit from the repository root or `1AB_one_cpu/` |
| CPU weak scaling, grid sweep, STREAM Triad, CPU verification files | `benchmarks/delftblue/bench_weak_scaling_cpu.sbatch` | `compute-p1`, 48 cores |
| CPU cache study + `perf stat` | `benchmarks/delftblue/bench_cpu_cache_scaling.sbatch` | core-pinned |
| 1-GPU block-size sweep | `2A_one_GPU/bench_gpu.sbatch` | MIG `1g.10gb` |
| 1 vs 2 GPUs, full A100 and MIG | `2B2_cuda_aware_MPI/bench_1vs2gpu.sh` | submit from inside `2B2_cuda_aware_MPI/`; use `--partition=gpu-a100` for full A100s |
| GPU weak scaling, D2D/STREAM bandwidth | `benchmarks/delftblue/bench_weak_scaling_gpu.sbatch` | |
| SoA vs AoS, aware vs host, GPU verification files | `benchmarks/delftblue/bench_gpu_ablations.sbatch` | |
| `nsys` timelines (`ncu` is blocked on DelftBlue) | `benchmarks/delftblue/bench_profile_gpu.sbatch` | |
| Unified solver block/layout sweep | `2B3_optimization/bench_blocksize.sh` | submit from inside `2B3_optimization/` |
| Multi-node scaling, 1–8 GPUs | `2B3_optimization/bench_scaling.sh` | see note below |

Summarise CSVs (mean ± SD, effective bandwidth, speed-up, efficiency):

```bash
python3 benchmarks/delftblue/summarize_benchmarks.py benchmark_results/
```

**Multi-node runs (Helma, 8× H100).** DelftBlue student accounts are limited to 2 GPUs.
The 1–8 H100 results in the report were run on the Helma cluster by the course
lecturer, J. Thies, with a job script he wrote himself. That script is not part of
this repository. It ran `2B3_optimization/lbm_mpi_cuda.cu`, and its raw output is in
`Jonas/bench_scaling_1525929.out.txt`. `2B3_optimization/bench_scaling.sh` is our own
script for the same experiment (strong 8000×2000, weak ~4M cells/GPU, split × overlap,
3 repeats) on any SLURM cluster with 4 GPUs per node. Plot its CSV with
`python3 2B3_optimization/plot_scaling.py scaling_<jobid>.csv`.

### Figures

Run from the repository root; output goes to `docs/` (report) or `presentation/assets/` (slides).

```bash
python3 benchmarks/generate_rooflines.py          # docs/roofline_cpu.pdf, docs/roofline_gpu.pdf
python3 benchmarks/generate_gpu_scaling_plots.py  # docs/gpu_scaling_a100.pdf, docs/gpu_scaling_mig.pdf
python3 benchmarks/generate_cpu_cache_plot.py     # docs/cpu_cache_scaling.pdf
python3 benchmarks/generate_aos_soa_diagram.py    # docs/aos_vs_soa.pdf
python3 presentation/generate_slide_assets.py     # presentation/assets/*.png
```

## Repository layout

```
1AB_one_cpu/          CPU MPI solver, job scripts, CPU benchmark output
2A_one_GPU/           single-GPU solver, CUDA test, job scripts, output
2B_multiple_gpus/     multi-GPU solver (host-staged build)
2B2_cuda_aware_MPI/   multi-GPU solver (CUDA-aware build), 1 vs 2 GPU job + CSVs
2B3_optimization/     SoA/AoS, overlap and unified multi-GPU solvers, sweep/scaling jobs
benchmarks/           DelftBlue job scripts, verification, summary and plotting scripts
Jonas/                raw output of the Helma 1-8 GPU runs (run by J. Thies)
docs/                 figures used in the report
Overleaf/             LaTeX source of the report (compile from the repository root)
presentation/         slides (Marp source + PDF) and their figures
Makefile              builds every solver into bin/
```

## Packaging the submission

After committing, `git archive --format=zip -o lbm_code.zip HEAD` creates the code
archive from the tracked files only (binaries, `benchmark_results/` and the files
marked `export-ignore` in `.gitattributes` are left out).
