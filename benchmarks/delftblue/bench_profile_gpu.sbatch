#!/bin/bash
#SBATCH --job-name=lbm_gpu_profile
#SBATCH --account=Education-EEMCS-Courses-WI4049TU
#SBATCH --partition=gpu-a100
#SBATCH --time=00:20:00
#SBATCH --nodes=1
#SBATCH --ntasks=2
#SBATCH --cpus-per-task=1
#SBATCH --gpus-per-task=1
#SBATCH --mem-per-cpu=7G
#SBATCH --output=lbm_gpu_profile_%j.out

# DelftBlue GPU profiling (max 2 GPUs):
#   1. Nsight Compute (ncu): Roofline, MemoryWorkloadAnalysis, Occupancy for
#      SoA vs AoS and block=64, 128, 512 on 4000x1000 (short 10-step runs)
#   2. Nsight Systems (nsys): 2-GPU CUDA+MPI timeline for CUDA-aware vs host-staged
#      MPI on 4000x1000 (50 steps), measuring exact us/step halo breakdown

set -euo pipefail

START_DIR="${SLURM_SUBMIT_DIR:-$PWD}"
REPO_ROOT="$START_DIR"
for candidate in "$START_DIR" "$START_DIR/.." "$START_DIR/../.."; do
    if [[ -d "$candidate/2B3_aos_soa" ]]; then
        REPO_ROOT="$(cd "$candidate" && pwd)"
        break
    fi
done

if [[ ! -d "$REPO_ROOT/2B3_aos_soa" ]]; then
    echo "ERROR: Could not find 2B3_aos_soa/ relative to $START_DIR." >&2
    exit 1
fi

MOD_SRC="$REPO_ROOT/2B3_aos_soa/lbm_mpi_cuda_modular"
[[ -f "${MOD_SRC}.cu" ]] && MOD_SRC="${MOD_SRC}.cu"

OUTDIR="$REPO_ROOT/benchmark_results/gpu_profile_${SLURM_JOB_ID:-manual}"
BINDIR="$OUTDIR/bin"
mkdir -p "$BINDIR" "$OUTDIR/ncu" "$OUTDIR/nsys"
cd "$OUTDIR"

module load 2026 gpu cuda/12.5 openmpi

echo "=== Hardware & Profiler Versions ==="
nvidia-smi --query-gpu=name,driver_version --format=csv
command -v ncu  && ncu  --version || echo "WARNING: ncu not found in PATH"
command -v nsys && nsys --version || echo "WARNING: nsys not found in PATH"

# Build with -lineinfo for source-correlated profiling
nvcc -O3 -lineinfo -arch=sm_80 -ccbin mpicxx -DCUDA_AWARE -x cu -o "$BINDIR/lbm_mod_aware" "$MOD_SRC"
nvcc -O3 -lineinfo -arch=sm_80 -ccbin mpicxx             -x cu -o "$BINDIR/lbm_mod_host"  "$MOD_SRC"

# ==============================================================================
# 1. Nsight Compute (ncu) — 1 GPU, 4000x1000, 10 steps (profile 2 lbm_step calls)
# ==============================================================================
echo "=== 1. Nsight Compute (ncu) Kernel Profiling ==="
if command -v ncu >/dev/null 2>&1; then
    NCU_CASES=(
        "soa_b64  soa 64"
        "soa_b128 soa 128"
        "soa_b512 soa 512"
        "aos_b128 aos 128"
    )
    for c in "${NCU_CASES[@]}"; do
        read -r TAG LAYOUT BLK <<< "$c"
        echo "--- ncu: $TAG (4000x1000, layout=$LAYOUT, block=$BLK) ---"
        # Note: ncu can fail with ERR_NVGPUCTRPERM on restricted nodes; keep going if so.
        if srun --mpi=pmix --ntasks=1 --gpus-per-task=1 \
            ncu --set roofline \
                --section MemoryWorkloadAnalysis \
                --section Occupancy \
                --kernel-name-base demangled \
                --kernel-name regex:lbm_step \
                --launch-skip 2 --launch-count 2 \
                --force-overwrite \
                -o "$OUTDIR/ncu/${TAG}" \
                "$BINDIR/lbm_mod_aware" 4000 1000 10 100 "$BLK" "$LAYOUT" \
                > "$OUTDIR/ncu/${TAG}.log" 2>&1; then
            # Export a readable CSV summary of the collected report
            ncu --import "$OUTDIR/ncu/${TAG}.ncu-rep" --csv --page raw \
                > "$OUTDIR/ncu/${TAG}_raw.csv" 2>/dev/null || true
            ncu --import "$OUTDIR/ncu/${TAG}.ncu-rep" --csv --page details \
                > "$OUTDIR/ncu/${TAG}_details.csv" 2>/dev/null || true
            echo "Saved $OUTDIR/ncu/${TAG}.ncu-rep and CSV summaries."
        else
            echo "WARNING: ncu failed for $TAG (check $OUTDIR/ncu/${TAG}.log; may need hardware counter permissions)."
            tail -n 15 "$OUTDIR/ncu/${TAG}.log" || true
        fi
    done
else
    echo "Skipping ncu (binary not available)."
fi

# ==============================================================================
# 2. Nsight Systems (nsys) — 2 GPUs, 4000x1000, 50 steps (aware vs host-staged)
# ==============================================================================
echo "=== 2. Nsight Systems (nsys) 2-GPU Timeline ==="
if command -v nsys >/dev/null 2>&1; then
    for MODE in aware host; do
        BIN="$BINDIR/lbm_mod_${MODE}"
        echo "--- nsys: 2 GPUs, mode=$MODE (4000x1000, 50 steps) ---"
        # Wrap per-rank so each rank writes its own .nsys-rep cleanly
        srun --mpi=pmix --ntasks=2 --gpus-per-task=1 bash -c \
            "nsys profile --trace=cuda,mpi,osrt --mpi-impl=openmpi --force-overwrite=true \
                -o '${OUTDIR}/nsys/mgpu_${MODE}_r%q{SLURM_PROCID}' \
                '${BIN}' 4000 1000 50 100 128 soa" \
            > "$OUTDIR/nsys/mgpu_${MODE}.log" 2>&1 || {
                echo "WARNING: nsys failed for mode=$MODE; check $OUTDIR/nsys/mgpu_${MODE}.log"
                tail -n 15 "$OUTDIR/nsys/mgpu_${MODE}.log" || true
                continue
            }

        # Export kernel, memcpy, and MPI timing stats for rank 0
        REP="$OUTDIR/nsys/mgpu_${MODE}_r0.nsys-rep"
        if [[ -f "$REP" ]]; then
            nsys stats --report cuda_gpu_kern_sum,cuda_gpu_mem_time_sum,mpi_event_sum \
                --format csv --output "$OUTDIR/nsys/stats_${MODE}_r0" "$REP" \
                > "$OUTDIR/nsys/stats_${MODE}_r0.txt" 2>&1 || true
            echo "Exported nsys stats for $MODE (rank 0)."
        fi
    done
else
    echo "Skipping nsys (binary not available)."
fi

rm -f velocity.dat
echo "=== Done! Outputs in $OUTDIR ==="
