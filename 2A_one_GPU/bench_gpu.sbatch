#!/bin/bash
#SBATCH --job-name=lbm_gpu_bench
#SBATCH --partition=gpu-a100
#SBATCH --account=Education-EEMCS-Courses-WI4049TU
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gpus-per-task=1
#SBATCH --mem-per-cpu=4G
#SBATCH --time=00:30:00
#SBATCH --output=lbm_gpu_bench_%j.out

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

module load 2026
module load cuda
nvcc -O3 -arch=sm_80 -o lbm_cuda_1gpu lbm_cuda_1gpu.cu
nvidia-smi --query-gpu=name --format=csv

# Fixed problem size for the A100 block-size sweep.
NX=1600
NY=400
STEPS=5000
WARMUP_STEPS=500
RE=100
REPEATS=5
BLOCK_SIZES=(32 64 128 256 512)

OUTDIR="$SCRIPT_DIR/benchmark_results/gpu_${SLURM_JOB_ID:-manual}"
mkdir -p "$OUTDIR"
CSV="$OUTDIR/summary.csv"
printf 'block_size,repeat,seconds,MLUPS,effective_GBps,total_mass\n' > "$CSV"

echo "GPU block-size benchmark: ${NX}x${NY}, ${STEPS} steps, ${REPEATS} repetitions"
echo "Results: $OUTDIR"

for block in "${BLOCK_SIZES[@]}"; do
    echo "Warmup: block=$block"
    ./lbm_cuda_1gpu "$NX" "$NY" "$WARMUP_STEPS" "$RE" "$block" \
        > "$OUTDIR/warmup_b${block}.log" 2>&1

    for ((rep=1; rep<=REPEATS; rep++)); do
        log="$OUTDIR/b${block}_rep${rep}.log"
        echo "Run: block=$block repeat=$rep/$REPEATS"
        ./lbm_cuda_1gpu "$NX" "$NY" "$STEPS" "$RE" "$block" > "$log" 2>&1

        awk -v b="$block" -v r="$rep" '
            /^time / {
                seconds=$2
                for (i=1; i<=NF; i++) {
                    if ($i == "MLUPS") mlups=$(i-1)
                    if ($i == "effective") gbps=$(i-2)
                    if ($i == "mass") mass=$(i+1)
                }
            }
            END {
                if (seconds == "" || mlups == "" || gbps == "" || mass == "") exit 1
                gsub(/^~/, "", gbps)
                printf "%s,%s,%s,%s,%s,%s\n", b, r, seconds, mlups, gbps, mass
            }
        ' "$log" >> "$CSV"
    done
done

echo "Benchmark complete. CSV summary: $CSV"
