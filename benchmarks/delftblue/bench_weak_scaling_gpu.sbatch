#!/bin/bash
#SBATCH --job-name=lbm_gpu_weak_bw
#SBATCH --account=Education-EEMCS-Courses-WI4049TU
#SBATCH --partition=gpu-a100
#SBATCH --time=00:25:00
#SBATCH --nodes=1
#SBATCH --ntasks=2
#SBATCH --cpus-per-task=1
#SBATCH --gpus-per-task=1
#SBATCH --mem-per-cpu=7G
#SBATCH --output=lbm_gpu_weak_bw_%j.out

# DelftBlue GPU weak scaling (P=1,2; Ny scales with P at fixed Nx)
# + empirical Device-to-Device HBM2e bandwidth microbenchmark for Roofline.
# Tip: Also submit a second copy with:
#   sbatch --partition=gpu-a100-small benchmarks/delftblue/bench_weak_scaling_gpu.sbatch
# to measure MIG 1g.10gb weak scaling + empirical MIG bandwidth ceiling.

set -euo pipefail

START_DIR="${SLURM_SUBMIT_DIR:-$PWD}"
REPO_ROOT="$START_DIR"
for candidate in "$START_DIR" "$START_DIR/.." "$START_DIR/../.."; do
    if [[ -d "$candidate/2B2_cuda_aware_MPI" ]]; then
        REPO_ROOT="$(cd "$candidate" && pwd)"
        break
    fi
done

if [[ ! -d "$REPO_ROOT/2B2_cuda_aware_MPI" ]]; then
    echo "ERROR: Could not find 2B2_cuda_aware_MPI/ relative to $START_DIR." >&2
    exit 1
fi

SRC="$REPO_ROOT/2B2_cuda_aware_MPI/lbm_mpi_cuda.cu"
PART="${SLURM_JOB_PARTITION:-unknown}"
OUTDIR="$REPO_ROOT/benchmark_results/gpu_weak_bw_${PART}_${SLURM_JOB_ID:-manual}"
BINDIR="$OUTDIR/bin"
mkdir -p "$BINDIR"
cd "$OUTDIR"

module load 2026 gpu cuda/12.5 openmpi

echo "=== Hardware (partition=$PART) ==="
nvidia-smi --query-gpu=name,memory.total --format=csv

# ---------------- Build LBM + D2D Bandwidth Microbenchmark ----------------
nvcc -O3 -arch=sm_80 -ccbin mpicxx -DCUDA_AWARE -o "$BINDIR/lbm_aware" "$SRC"

cat << 'EOF' > "$BINDIR/gpu_bw_bench.cu"
#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>

__global__ void stream_triad(double *__restrict__ a,
                             const double *__restrict__ b,
                             const double *__restrict__ c,
                             double s, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) a[i] = b[i] + s * c[i];
}

int main() {
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, 0);
    printf("device,%s\n", prop.name);

    // 1. cudaMemcpy D2D (1 GB buffer -> 2 GB read+write traffic)
    size_t bytes = (size_t)1024 * 1024 * 1024;
    void *d_src = NULL, *d_dst = NULL;
    cudaMalloc(&d_src, bytes);
    cudaMalloc(&d_dst, bytes);
    cudaMemset(d_src, 1, bytes);
    cudaMemset(d_dst, 2, bytes);

    cudaEvent_t t0, t1;
    cudaEventCreate(&t0);
    cudaEventCreate(&t1);

    // Warmup
    for (int i = 0; i < 5; i++) cudaMemcpy(d_dst, d_src, bytes, cudaMemcpyDeviceToDevice);
    cudaDeviceSynchronize();

    int iters = 30;
    cudaEventRecord(t0);
    for (int i = 0; i < iters; i++) cudaMemcpy(d_dst, d_src, bytes, cudaMemcpyDeviceToDevice);
    cudaEventRecord(t1);
    cudaEventSynchronize(t1);
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, t0, t1);
    double gbps_d2d = (2.0 * (double)bytes * iters) / (ms * 1e-3) / 1e9;
    printf("cudaMemcpy_D2D_GBps,%.2f\n", gbps_d2d);

    cudaFree(d_src);
    cudaFree(d_dst);

    // 2. FP64 STREAM Triad (3 arrays x 512 MB = 1.5 GB total footprint; 24 B/elem traffic)
    size_t n = (size_t)64 * 1024 * 1024; // 64M doubles = 512 MB per array
    double *da = NULL, *db = NULL, *dc = NULL;
    cudaMalloc(&da, n * sizeof(double));
    cudaMalloc(&db, n * sizeof(double));
    cudaMalloc(&dc, n * sizeof(double));
    cudaMemset(da, 0, n * sizeof(double));
    cudaMemset(db, 1, n * sizeof(double));
    cudaMemset(dc, 2, n * sizeof(double));

    int blk = 256;
    int grd = (int)((n + blk - 1) / blk);
    for (int i = 0; i < 5; i++) stream_triad<<<grd, blk>>>(da, db, dc, 3.0, n);
    cudaDeviceSynchronize();

    cudaEventRecord(t0);
    for (int i = 0; i < iters; i++) stream_triad<<<grd, blk>>>(da, db, dc, 3.0, n);
    cudaEventRecord(t1);
    cudaEventSynchronize(t1);
    cudaEventElapsedTime(&ms, t0, t1);
    double gbps_triad = (3.0 * (double)n * sizeof(double) * iters) / (ms * 1e-3) / 1e9;
    printf("STREAM_Triad_FP64_GBps,%.2f\n", gbps_triad);

    cudaFree(da); cudaFree(db); cudaFree(dc);
    return 0;
}
EOF
nvcc -O3 -arch=sm_80 -o "$BINDIR/gpu_bw_bench" "$BINDIR/gpu_bw_bench.cu"

echo "=== 1. Empirical GPU HBM2e Bandwidth ==="
srun --ntasks=1 --gpus-per-task=1 "$BINDIR/gpu_bw_bench" | tee "$OUTDIR/gpu_bandwidth.csv"

# ==============================================================================
# 2. GPU Weak Scaling (Ny = base_ny * P at fixed Nx)
# ==============================================================================
CSV="$OUTDIR/gpu_weak_scaling.csv"
echo "case,nx,ny,steps,gpus,rep,time_s,mlups,total_mass" > "$CSV"

RE=100
BLOCK=128
REPS=3
WARMUP=500

parse_line() {
    awk '
        /^time / {
            t=$2
            for (i=1; i<=NF; i++) {
                if ($i == "MLUPS") m=$(i-1)
                if ($i == "mass")  mass=$(i+1)
            }
        }
        END {
            if (t == "" || m == "" || mass == "") exit 1
            printf "%s,%s,%s", t, m, mass
        }
    '
}

echo "=== 2. GPU Weak Scaling (P=1, 2) ==="
# Case A: 4M cells/GPU (4000x1000 -> 4000x2000)
# Case B: 16M cells/GPU (8000x2000 -> 8000x4000)
CASES=("4M_per_gpu 4000 1000 10000" "16M_per_gpu 8000 2000 5000")
for c in "${CASES[@]}"; do
    read -r LABEL NX BASE_NY STEPS <<< "$c"
    for P in 1 2; do
        NY=$((BASE_NY * P))
        echo "--- Warmup: $LABEL ${NX}x${NY} P=$P ---"
        srun --mpi=pmix --ntasks="$P" --gpus-per-task=1 \
            "$BINDIR/lbm_aware" "$NX" "$NY" "$WARMUP" "$RE" "$BLOCK" > /dev/null
        for r in $(seq 1 "$REPS"); do
            echo "Run weak: $LABEL ${NX}x${NY} steps=$STEPS P=$P rep=$r/$REPS"
            OUT=$(srun --mpi=pmix --ntasks="$P" --gpus-per-task=1 \
                "$BINDIR/lbm_aware" "$NX" "$NY" "$STEPS" "$RE" "$BLOCK")
            echo "$OUT"
            VALS=$(echo "$OUT" | parse_line)
            echo "${LABEL},${NX},${NY},${STEPS},${P},${r},${VALS}" >> "$CSV"
        done
    done
done

rm -f velocity.dat
echo "=== Done! Outputs in $OUTDIR ==="
