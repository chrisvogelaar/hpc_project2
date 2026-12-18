#!/bin/bash
#SBATCH --job-name=lbm_cpu_bench
#SBATCH --partition=compute-p1
#SBATCH --account=Education-EEMCS-Courses-WI4049TU
#SBATCH --nodes=1
#SBATCH --ntasks=48
#SBATCH --cpus-per-task=1
#SBATCH --mem-per-cpu=1G
#SBATCH --time=01:00:00
#SBATCH --output=lbm_cpu_bench_%j.out

set -euo pipefail

SCRIPT_DIR="${SLURM_SUBMIT_DIR:-$PWD}"

if [[ ! -f "$SCRIPT_DIR/lbm_mpi.c" && -f "$SCRIPT_DIR/1AB_one_cpu/lbm_mpi.c" ]]; then
    SCRIPT_DIR="$SCRIPT_DIR/1AB_one_cpu"
fi

if [[ ! -f "$SCRIPT_DIR/lbm_mpi.c" ]]; then
    echo "Cannot find lbm_mpi.c under $SCRIPT_DIR" >&2
    exit 1
fi

cd "$SCRIPT_DIR"

module load 2026 cpu
module load openmpi
mpicc -O3 -march=native -o lbm_mpi lbm_mpi.c -lm

# Fixed problem size for strong scaling.
NX=1600
NY=400
STEPS=5000
WARMUP_STEPS=500
RE=100
REPEATS=5
RANK_COUNTS=(1 2 4 6 8 10 12 14 16 32 48)

OUTDIR="$SCRIPT_DIR/benchmark_results/cpu_${SLURM_JOB_ID:-manual}"
mkdir -p "$OUTDIR"
CSV="$OUTDIR/summary.csv"
printf 'ranks,repeat,seconds,MLUPS,total_mass\n' > "$CSV"

echo "CPU strong-scaling benchmark: ${NX}x${NY}, ${STEPS} steps, ${REPEATS} repetitions"
echo "Results: $OUTDIR"

for ranks in "${RANK_COUNTS[@]}"; do
    echo "Warmup: ranks=$ranks"
    srun --nodes=1 --ntasks="$ranks" --cpus-per-task=1 --cpu-bind=cores \
        ./lbm_mpi "$NX" "$NY" "$WARMUP_STEPS" "$RE" \
        > "$OUTDIR/warmup_p${ranks}.log" 2>&1

    for ((rep=1; rep<=REPEATS; rep++)); do
        log="$OUTDIR/p${ranks}_rep${rep}.log"
        echo "Run: ranks=$ranks repeat=$rep/$REPEATS"
        srun --nodes=1 --ntasks="$ranks" --cpus-per-task=1 --cpu-bind=cores \
            ./lbm_mpi "$NX" "$NY" "$STEPS" "$RE" > "$log" 2>&1

        awk -v p="$ranks" -v r="$rep" '
            /^time / {
                seconds=$2
                for (i=1; i<=NF; i++) {
                    if ($i == "MLUPS") mlups=$(i-1)
                    if ($i == "mass") mass=$(i+1)
                }
            }
            END {
                if (seconds == "" || mlups == "" || mass == "") exit 1
                printf "%s,%s,%s,%s,%s\n", p, r, seconds, mlups, mass
            }
        ' "$log" >> "$CSV"
    done
done

echo "Benchmark complete. CSV summary: $CSV"

