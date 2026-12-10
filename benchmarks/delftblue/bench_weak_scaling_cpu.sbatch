#!/bin/bash
#SBATCH --job-name=lbm_cpu_weak_bw
#SBATCH --account=Education-EEMCS-Courses-WI4049TU
#SBATCH --partition=compute-p1
#SBATCH --time=00:35:00
#SBATCH --nodes=1
#SBATCH --ntasks=48
#SBATCH --cpus-per-task=1
#SBATCH --mem-per-cpu=1G
#SBATCH --output=lbm_cpu_weak_bw_%j.out

# DelftBlue CPU benchmark suite (48-core compute-p1 node):
#   1. Empirical STREAM Triad DRAM bandwidth vs ranks P (for empirical Roofline)
#   2. CPU weak scaling: fixed Nx=1600, Ny=100*P for P in {1,2,4,8,12,16,32,48}
#   3. Apples-to-apples 48-core CPU on 4000x1000 + L3-cache-resident 400x100
#   4. Saved velocity.dat snapshots at 1600x400 (5000 steps) for P=1 and P=48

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
    echo "Make sure you are on the branch containing 1AB_one_cpu/ (e.g. Benchmark)." >&2
    exit 1
fi

SRC="$REPO_ROOT/1AB_one_cpu/lbm_mpi.c"
OUTDIR="$REPO_ROOT/benchmark_results/cpu_weak_bw_${SLURM_JOB_ID:-manual}"
BINDIR="$OUTDIR/bin"
VERDIR="$OUTDIR/verify_1600x400"
mkdir -p "$BINDIR" "$VERDIR"
cd "$OUTDIR"

module load 2026 cpu openmpi

echo "=== Hardware ==="
lscpu | grep -E "Model name|Socket|Core\(s\)|CPU\(s\)|L3 cache" || true
echo "Results directory: $OUTDIR"

# ---------------- Build LBM + MPI STREAM Triad ----------------
mpicc -O3 -march=native -o "$BINDIR/lbm_mpi" "$SRC" -lm

cat << 'EOF' > "$BINDIR/mpi_stream_triad.c"
#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>

/* Simple MPI FP64 STREAM Triad: a[i] = b[i] + scalar * c[i]
 * Total footprint = 3 * N_total * 8 B = 480 MB (> 71.5 MB dual-Xeon L3 cache).
 */
int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int rank = 0, P = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &P);

    size_t n_total = (size_t)20 * 1024 * 1024; // 20M doubles/array -> 480 MB total
    size_t n_loc = n_total / (size_t)P + ((size_t)rank < (n_total % (size_t)P) ? 1 : 0);

    double *a = (double *)malloc(n_loc * sizeof(double));
    double *b = (double *)malloc(n_loc * sizeof(double));
    double *c = (double *)malloc(n_loc * sizeof(double));
    if (!a || !b || !c) {
        fprintf(stderr, "malloc failed on rank %d\n", rank);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    for (size_t i = 0; i < n_loc; i++) {
        a[i] = 0.0;
        b[i] = 1.0;
        c[i] = 2.0;
    }

    const double scalar = 3.0;
    const int warmup = 5;
    const int iters = 30;

    for (int it = 0; it < warmup; it++) {
        for (size_t i = 0; i < n_loc; i++) a[i] = b[i] + scalar * c[i];
        __asm__ __volatile__("" : : "r"(a), "r"(b), "r"(c) : "memory");
    }

    MPI_Barrier(MPI_COMM_WORLD);
    double t0 = MPI_Wtime();
    for (int it = 0; it < iters; it++) {
        for (size_t i = 0; i < n_loc; i++) a[i] = b[i] + scalar * c[i];
        __asm__ __volatile__("" : : "r"(a), "r"(b), "r"(c) : "memory");
    }
    double t_loc = MPI_Wtime() - t0;
    double t_max = 0.0;
    MPI_Reduce(&t_loc, &t_max, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    double check = a[n_loc > 0 ? n_loc / 2 : 0];
    if (rank == 0) {
        /* 24 B algorithmic (2 reads + 1 write); 32 B physical with write-allocate */
        double gbps_alg  = (3.0 * (double)n_total * sizeof(double) * iters) / t_max / 1e9;
        double gbps_phys = (4.0 * (double)n_total * sizeof(double) * iters) / t_max / 1e9;
        printf("%d,%.6f,%.2f,%.2f,%.1f\n", P, t_max, gbps_alg, gbps_phys, check);
    }

    free(a); free(b); free(c);
    MPI_Finalize();
    return 0;
}
EOF
mpicc -O3 -march=native -o "$BINDIR/mpi_stream_triad" "$BINDIR/mpi_stream_triad.c"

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

RANK_COUNTS=(1 2 4 8 12 16 32 48)

# ==============================================================================
# 1. Empirical CPU STREAM Triad Bandwidth
# ==============================================================================
CSV_BW="$OUTDIR/cpu_stream_bandwidth.csv"
echo "ranks,time_s,triad_alg_GBps,triad_phys_rfo_GBps,check" > "$CSV_BW"

echo "=== 1. Empirical CPU STREAM Triad Bandwidth ==="
for P in "${RANK_COUNTS[@]}"; do
    OUT=$(srun --nodes=1 --ntasks="$P" --cpus-per-task=1 --cpu-bind=cores \
        "$BINDIR/mpi_stream_triad")
    echo "P=$P -> $OUT"
    echo "$OUT" >> "$CSV_BW"
done

# ==============================================================================
# 2. CPU Weak Scaling (fixed Nx=1600, Ny=100*P, 2000 steps)
# ==============================================================================
CSV_WEAK="$OUTDIR/cpu_weak_scaling.csv"
echo "ranks,nx,ny,steps,rep,time_s,mlups,total_mass" > "$CSV_WEAK"

NX=1600
BASE_NY=100
STEPS=2000
WARMUP=300
RE=100
REPS=3

echo "=== 2. CPU Weak Scaling (Nx=$NX, Ny=${BASE_NY}*P, steps=$STEPS) ==="
for P in "${RANK_COUNTS[@]}"; do
    NY=$((BASE_NY * P))
    echo "--- Warmup: P=$P grid=${NX}x${NY} ---"
    srun --nodes=1 --ntasks="$P" --cpus-per-task=1 --cpu-bind=cores \
        "$BINDIR/lbm_mpi" "$NX" "$NY" "$WARMUP" "$RE" > /dev/null
    for r in $(seq 1 "$REPS"); do
        echo "Run weak: P=$P grid=${NX}x${NY} rep=$r/$REPS"
        OUT=$(srun --nodes=1 --ntasks="$P" --cpus-per-task=1 --cpu-bind=cores \
            "$BINDIR/lbm_mpi" "$NX" "$NY" "$STEPS" "$RE")
        echo "$OUT"
        VALS=$(echo "$OUT" | parse_line)
        echo "${P},${NX},${NY},${STEPS},${r},${VALS}" >> "$CSV_WEAK"
    done
done

# ==============================================================================
# 3. Apples-to-apples 48-core CPU grid check (L3-resident vs DRAM 4000x1000)
# ==============================================================================
CSV_GRID="$OUTDIR/cpu_48c_grid_sweep.csv"
echo "grid,nx,ny,steps,ranks,rep,time_s,mlups,total_mass" > "$CSV_GRID"

echo "=== 3. 48-Core CPU Grid Sweep (L3 vs DRAM & Apples-to-Apples 4000x1000) ==="
CPU_GRIDS=("400 100 5000" "800 200 5000" "1600 400 5000" "4000 1000 1000")
for g in "${CPU_GRIDS[@]}"; do
    read -r GX GY GSTEPS <<< "$g"
    srun --nodes=1 --ntasks=48 --cpus-per-task=1 --cpu-bind=cores \
        "$BINDIR/lbm_mpi" "$GX" "$GY" 200 "$RE" > /dev/null
    for r in $(seq 1 "$REPS"); do
        echo "Run 48c: ${GX}x${GY} steps=$GSTEPS rep=$r/$REPS"
        OUT=$(srun --nodes=1 --ntasks=48 --cpus-per-task=1 --cpu-bind=cores \
            "$BINDIR/lbm_mpi" "$GX" "$GY" "$GSTEPS" "$RE")
        echo "$OUT"
        VALS=$(echo "$OUT" | parse_line)
        echo "${GX}x${GY},${GX},${GY},${GSTEPS},48,${r},${VALS}" >> "$CSV_GRID"
    done
done

# ==============================================================================
# 4. Pointwise verification snapshots at 1600x400, 5000 steps (P=1 ref & P=48)
# ==============================================================================
echo "=== 4. Saving CPU velocity.dat snapshots (1600x400, 5000 steps) ==="
srun --nodes=1 --ntasks=1 --cpus-per-task=1 --cpu-bind=cores \
    "$BINDIR/lbm_mpi" 1600 400 5000 "$RE" > "$VERDIR/cpu_p1.log"
mv velocity.dat "$VERDIR/velocity_cpu_p1.dat"

srun --nodes=1 --ntasks=48 --cpus-per-task=1 --cpu-bind=cores \
    "$BINDIR/lbm_mpi" 1600 400 5000 "$RE" > "$VERDIR/cpu_p48.log"
mv velocity.dat "$VERDIR/velocity_cpu_p48.dat"

rm -f velocity.dat
echo "=== Done! Outputs in $OUTDIR ==="
