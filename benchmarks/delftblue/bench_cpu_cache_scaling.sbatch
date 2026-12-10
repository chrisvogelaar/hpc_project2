#!/bin/bash
#SBATCH --job-name=lbm_cpu_cache_scale
#SBATCH --account=Education-EEMCS-Courses-WI4049TU
#SBATCH --partition=compute-p1
#SBATCH --time=00:35:00
#SBATCH --nodes=1
#SBATCH --ntasks=48
#SBATCH --cpus-per-task=1
#SBATCH --mem-per-cpu=1G
#SBATCH --output=lbm_cpu_cache_scale_%j.out

# Controlled CPU strong-scaling study on one 48-core compute-p1 node
# (2x Xeon Gold 6248R: 1 MB private L2/core, 35.75 MB L3/socket = 71.5 MB/node)
# to isolate L2/L3 cache-induced superlinear speedup across three memory footprints:
#   1)  800x200  (23.0 MB total -> fits in 1-socket L3; crosses into 1 MB/core L2 at P=12..24)
#   2) 1200x300  (51.8 MB total -> exceeds 1-socket L3, fits in 2-socket L3 at P>24)
#   3) 1600x400  (92.2 MB total -> exceeds full-node L3, DRAM-streaming baseline)

set -euo pipefail

START_DIR="${SLURM_SUBMIT_DIR:-$PWD}"
REPO_ROOT="$START_DIR"
for candidate in "$START_DIR" "$START_DIR/.." "$START_DIR/../.."; do
    if [[ -d "$candidate/1AB_one_cpu" ]]; then
        REPO_ROOT="$(cd "$candidate" && pwd)"
        break
    fi
done

if [[ ! -d "$REPO_ROOT/1AB_one_cpu" ]]; then
    echo "ERROR: Could not find 1AB_one_cpu/ relative to $START_DIR." >&2
    exit 1
fi

SRC="$REPO_ROOT/1AB_one_cpu/lbm_mpi.c"
OUTDIR="$REPO_ROOT/benchmark_results/cpu_cache_scale_${SLURM_JOB_ID:-manual}"
BINDIR="$OUTDIR/bin"
mkdir -p "$BINDIR"
cd "$OUTDIR"

module load 2026 cpu openmpi

echo "=== Hardware & CPU Topology ==="
hostname
lscpu | grep -E "Model name|Socket|Core\(s\)|CPU\(s\)|L1d|L2|L3|MHz|NUMA" || true
echo "Results directory: $OUTDIR"

mpicc -O3 -march=native -o "$BINDIR/lbm_mpi" "$SRC" -lm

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

CSV="$OUTDIR/cpu_cache_strong_scaling.csv"
echo "grid,nx,ny,mem_mb,steps,ranks,rep,time_s,mlups,total_mass" > "$CSV"

RE=100
RANK_COUNTS=(1 2 4 6 8 10 12 16 24 32 48)

# Format: "nx ny mem_mb steps warmup reps"
CONFIGS=(
    "800 200 23.04 5000 500 5"
    "1200 300 51.84 4000 400 3"
    "1600 400 92.16 2500 300 3"
)

for cfg in "${CONFIGS[@]}"; do
    read -r NX NY MEM_MB STEPS WARMUP REPS <<< "$cfg"
    echo "================================================================"
    echo "Grid ${NX}x${NY} (${MEM_MB} MB total), steps=${STEPS}, reps=${REPS}"
    echo "================================================================"
    for P in "${RANK_COUNTS[@]}"; do
        echo "--- Warmup: ${NX}x${NY} P=${P} ---"
        srun --nodes=1 --ntasks="$P" --cpus-per-task=1 --cpu-bind=cores \
            "$BINDIR/lbm_mpi" "$NX" "$NY" "$WARMUP" "$RE" > /dev/null
        for r in $(seq 1 "$REPS"); do
            OUT=$(srun --nodes=1 --ntasks="$P" --cpus-per-task=1 --cpu-bind=cores \
                "$BINDIR/lbm_mpi" "$NX" "$NY" "$STEPS" "$RE")
            VALS=$(echo "$OUT" | parse_line)
            echo "  ${NX}x${NY} P=${P} rep=${r}/${REPS}: ${VALS}"
            echo "${NX}x${NY},${NX},${NY},${MEM_MB},${STEPS},${P},${r},${VALS}" >> "$CSV"
        done
    done
done

# Optional hardware cache-miss check via perf stat (best-effort; skipped if restricted)
echo "=== Optional perf stat cache check (800x200, 1000 steps) ==="
if command -v perf >/dev/null 2>&1; then
    for P in 1 8 16 48; do
        echo "--- perf stat: 800x200 P=${P} ---"
        srun --nodes=1 --ntasks="$P" --cpus-per-task=1 --cpu-bind=cores \
            perf stat -e cycles,instructions,cache-references,cache-misses,LLC-loads,LLC-load-misses \
            "$BINDIR/lbm_mpi" 800 200 1000 "$RE" \
            > "$OUTDIR/perf_800x200_p${P}.out" 2> "$OUTDIR/perf_800x200_p${P}.err" || \
            echo "  (perf stat unavailable/restricted for P=${P})"
    done
else
    echo "perf binary not available on compute node."
fi

rm -f velocity.dat
echo "=== Done! CSV saved to $CSV ==="
