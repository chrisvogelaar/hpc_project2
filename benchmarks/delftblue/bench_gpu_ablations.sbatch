#!/bin/bash
#SBATCH --job-name=lbm_gpu_ablations
#SBATCH --account=Education-EEMCS-Courses-WI4049TU
#SBATCH --partition=gpu-a100
#SBATCH --time=00:40:00
#SBATCH --nodes=1
#SBATCH --ntasks=2
#SBATCH --cpus-per-task=1
#SBATCH --gpus-per-task=1
#SBATCH --mem-per-cpu=7G
#SBATCH --output=lbm_gpu_ablations_%j.out

# DelftBlue GPU ablations (max 2 GPUs):
#   1. SoA vs AoS layout (1 and 2 GPUs, CUDA-aware MPI)
#   2. CUDA-aware MPI vs host-staged pinned MPI (2 GPUs, SoA)
#   3. Apples-to-apples full-A100 1600x400 + 8000x2000 block-size sweep
#   4. Saved velocity.dat snapshots at 1600x400 (5000 steps) for pointwise verification

set -euo pipefail

# Locate repository root containing 2A_one_GPU/ and 2B3_aos_soa/
START_DIR="${SLURM_SUBMIT_DIR:-$PWD}"
REPO_ROOT="$START_DIR"
for candidate in "$START_DIR" "$START_DIR/.." "$START_DIR/../.."; do
    if [[ -d "$candidate/2B3_aos_soa" && -d "$candidate/2A_one_GPU" ]]; then
        REPO_ROOT="$(cd "$candidate" && pwd)"
        break
    fi
done

if [[ ! -d "$REPO_ROOT/2B3_aos_soa" || ! -d "$REPO_ROOT/2A_one_GPU" ]]; then
    echo "ERROR: Could not find 2B3_aos_soa/ and 2A_one_GPU/ relative to $START_DIR." >&2
    echo "Make sure you are on the branch containing the solver folders (e.g. Benchmark)." >&2
    exit 1
fi

MOD_SRC="$REPO_ROOT/2B3_aos_soa/lbm_mpi_cuda_modular"
[[ -f "${MOD_SRC}.cu" ]] && MOD_SRC="${MOD_SRC}.cu"
ONEGPU_SRC="$REPO_ROOT/2A_one_GPU/lbm_cuda_1gpu.cu"

OUTDIR="$REPO_ROOT/benchmark_results/gpu_ablations_${SLURM_JOB_ID:-manual}"
BINDIR="$OUTDIR/bin"
VERDIR="$OUTDIR/verify_1600x400"
mkdir -p "$BINDIR" "$VERDIR"
cd "$OUTDIR"

module load 2026 gpu cuda/12.5 openmpi

echo "=== Hardware ==="
nvidia-smi --query-gpu=name,memory.total --format=csv
echo "Results directory: $OUTDIR"

# ---------------- Build ----------------
echo "=== Building binaries ==="
# Note: -x cu handles lbm_mpi_cuda_modular having no .cu file extension
nvcc -O3 -arch=sm_80 -ccbin mpicxx -DCUDA_AWARE -x cu -o "$BINDIR/lbm_mod_aware" "$MOD_SRC"
nvcc -O3 -arch=sm_80 -ccbin mpicxx             -x cu -o "$BINDIR/lbm_mod_host"  "$MOD_SRC"
nvcc -O3 -arch=sm_80                                 -o "$BINDIR/lbm_1gpu"      "$ONEGPU_SRC"

RE=100
REPS=3
WARMUP=500

parse_line() {
    # Parses: "time 8.584 s   9319.5 MLUPS ... total mass 3982478.049619"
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

# ==============================================================================
# 1. SoA vs AoS ablation (CUDA-aware MPI, block=128)
# ==============================================================================
CSV_LAYOUT="$OUTDIR/ablation_aos_soa.csv"
echo "grid,nx,ny,steps,gpus,layout,block,rep,time_s,mlups,total_mass" > "$CSV_LAYOUT"

echo "=== 1. SoA vs AoS Ablation ==="
LAYOUT_GRIDS=("4000 1000 10000" "8000 2000 5000")
for g in "${LAYOUT_GRIDS[@]}"; do
    read -r NX NY STEPS <<< "$g"
    for P in 1 2; do
        for LAYOUT in soa aos; do
            echo "--- Warmup: ${NX}x${NY} P=$P layout=$LAYOUT ---"
            srun --mpi=pmix --ntasks="$P" --gpus-per-task=1 \
                "$BINDIR/lbm_mod_aware" "$NX" "$NY" "$WARMUP" "$RE" 128 "$LAYOUT" > /dev/null
            for r in $(seq 1 "$REPS"); do
                echo "Run: ${NX}x${NY} steps=$STEPS P=$P layout=$LAYOUT rep=$r/$REPS"
                OUT=$(srun --mpi=pmix --ntasks="$P" --gpus-per-task=1 \
                    "$BINDIR/lbm_mod_aware" "$NX" "$NY" "$STEPS" "$RE" 128 "$LAYOUT")
                echo "$OUT"
                VALS=$(echo "$OUT" | parse_line)
                echo "${NX}x${NY},${NX},${NY},${STEPS},${P},${LAYOUT},128,${r},${VALS}" >> "$CSV_LAYOUT"
            done
        done
    done
done

# ==============================================================================
# 2. CUDA-aware MPI vs Host-staged pinned MPI (2 GPUs, SoA, block=128)
# ==============================================================================
CSV_HALO="$OUTDIR/ablation_halo_mode.csv"
echo "grid,nx,ny,steps,gpus,halo_mode,block,rep,time_s,mlups,total_mass" > "$CSV_HALO"

echo "=== 2. CUDA-Aware vs Host-Staged Halo Ablation ==="
HALO_GRIDS=("1600 400 5000" "4000 1000 20000" "8000 2000 10000")
for g in "${HALO_GRIDS[@]}"; do
    read -r NX NY STEPS <<< "$g"
    for MODE in aware host; do
        BIN="$BINDIR/lbm_mod_${MODE}"
        echo "--- Warmup: ${NX}x${NY} P=2 mode=$MODE ---"
        srun --mpi=pmix --ntasks=2 --gpus-per-task=1 \
            "$BIN" "$NX" "$NY" "$WARMUP" "$RE" 128 soa > /dev/null
        for r in $(seq 1 "$REPS"); do
            echo "Run: ${NX}x${NY} steps=$STEPS P=2 mode=$MODE rep=$r/$REPS"
            OUT=$(srun --mpi=pmix --ntasks=2 --gpus-per-task=1 \
                "$BIN" "$NX" "$NY" "$STEPS" "$RE" 128 soa)
            echo "$OUT"
            VALS=$(echo "$OUT" | parse_line)
            echo "${NX}x${NY},${NX},${NY},${STEPS},2,${MODE},128,${r},${VALS}" >> "$CSV_HALO"
        done
    done
done

# ==============================================================================
# 3. Apples-to-apples 1-GPU A100 grid sweep + 8000x2000 block-size sweep
# ==============================================================================
CSV_1GPU="$OUTDIR/a100_1gpu_sweep.csv"
echo "grid,nx,ny,steps,block,rep,time_s,mlups,total_mass" > "$CSV_1GPU"

echo "=== 3a. 1-GPU Full A100 Grid Sweep (block=128) ==="
ONEGPU_GRIDS=("800 200 5000" "1600 400 5000" "4000 1000 20000" "8000 2000 10000")
for g in "${ONEGPU_GRIDS[@]}"; do
    read -r NX NY STEPS <<< "$g"
    srun --ntasks=1 --gpus-per-task=1 "$BINDIR/lbm_1gpu" "$NX" "$NY" "$WARMUP" "$RE" 128 > /dev/null
    for r in $(seq 1 "$REPS"); do
        echo "Run 1GPU: ${NX}x${NY} steps=$STEPS block=128 rep=$r/$REPS"
        OUT=$(srun --ntasks=1 --gpus-per-task=1 "$BINDIR/lbm_1gpu" "$NX" "$NY" "$STEPS" "$RE" 128)
        echo "$OUT"
        VALS=$(echo "$OUT" | parse_line)
        echo "${NX}x${NY},${NX},${NY},${STEPS},128,${r},${VALS}" >> "$CSV_1GPU"
    done
done

echo "=== 3b. 1-GPU Full A100 Block-Size Sweep (8000x2000, 5000 steps) ==="
for BLK in 32 64 128 256 512; do
    srun --ntasks=1 --gpus-per-task=1 "$BINDIR/lbm_1gpu" 8000 2000 "$WARMUP" "$RE" "$BLK" > /dev/null
    for r in $(seq 1 "$REPS"); do
        echo "Run 1GPU block sweep: 8000x2000 block=$BLK rep=$r/$REPS"
        OUT=$(srun --ntasks=1 --gpus-per-task=1 "$BINDIR/lbm_1gpu" 8000 2000 5000 "$RE" "$BLK")
        echo "$OUT"
        VALS=$(echo "$OUT" | parse_line)
        echo "8000x2000,8000,2000,5000,${BLK},${r},${VALS}" >> "$CSV_1GPU"
    done
done

# ==============================================================================
# 4. Pointwise verification snapshots at 1600x400, 5000 steps
# ==============================================================================
echo "=== 4. Saving GPU velocity.dat snapshots (1600x400, 5000 steps) ==="
srun --ntasks=1 --gpus-per-task=1 "$BINDIR/lbm_1gpu" 1600 400 5000 "$RE" 128 > "$VERDIR/gpu_1gpu_soa.log"
mv velocity.dat "$VERDIR/velocity_gpu_1gpu_soa.dat"

srun --mpi=pmix --ntasks=2 --gpus-per-task=1 "$BINDIR/lbm_mod_aware" 1600 400 5000 "$RE" 128 soa > "$VERDIR/gpu_2gpu_aware_soa.log"
mv velocity.dat "$VERDIR/velocity_gpu_2gpu_aware_soa.dat"

srun --mpi=pmix --ntasks=2 --gpus-per-task=1 "$BINDIR/lbm_mod_aware" 1600 400 5000 "$RE" 128 aos > "$VERDIR/gpu_2gpu_aware_aos.log"
mv velocity.dat "$VERDIR/velocity_gpu_2gpu_aware_aos.dat"

srun --mpi=pmix --ntasks=2 --gpus-per-task=1 "$BINDIR/lbm_mod_host"  1600 400 5000 "$RE" 128 soa > "$VERDIR/gpu_2gpu_host_soa.log"
mv velocity.dat "$VERDIR/velocity_gpu_2gpu_host_soa.dat"

rm -f velocity.dat
echo "=== Done! Outputs in $OUTDIR ==="
