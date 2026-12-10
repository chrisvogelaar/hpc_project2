#!/bin/bash
#SBATCH --job-name=bench_1vs2gpu
#SBATCH --account="Education-EEMCS-Courses-WI4049TU"    # see `sshare -U`, e.g. education-...
#SBATCH --partition=gpu-a100-small                  # whole A100 GPUs (not MIG slices)
#SBATCH --time=00:30:00
#SBATCH --nodes=1
#SBATCH --ntasks=2                             # 2 MPI ranks = 2 GPUs
#SBATCH --cpus-per-task=1
#SBATCH --gpus-per-task=1
#SBATCH --mem-per-cpu=7G
#SBATCH --output=bench_1vs2gpu_%j.out
#
# Speed comparison 1 GPU vs 2 GPUs, CUDA-aware MPI variant of lbm_mpi_cuda.cu.
#
# Submit:   sbatch bench_1vs2gpu.sh
# Output:   bench_1vs2gpu_<jobid>.out   full log
#           bench_<jobid>.csv           one line per run
#           summary at the end of the log: mean time, MLUPS, speed-up, efficiency

module load 2026
module load gpu
module load cuda/12.5
module load openmpi

# ---------------- settings ----------------
EXE=lbm_aware
GRIDS=("4000 1000 20000" "8000 2000 10000")   # "nx ny steps"
GPUS=(1 2)
REPS=3                                         # repeats per configuration
RE=100
BLOCK=128
CSV=bench_${SLURM_JOB_ID}.csv

# ---------------- build ----------------
nvcc -O3 -arch=sm_80 -ccbin mpicxx -DCUDA_AWARE -o $EXE lbm_mpi_cuda.cu || exit 1
# if -ccbin mpicxx fails, use instead:
# nvcc -O3 -arch=sm_80 -DCUDA_AWARE $(mpicxx --showme:compile) $(mpicxx --showme:link) -o $EXE lbm_mpi_cuda.cu

nvidia-smi --query-gpu=name --format=csv,noheader
echo "nx,ny,steps,gpus,rep,time_s,mlups" > $CSV

# ---------------- runs ----------------
for g in "${GRIDS[@]}"; do
    read NX NY STEPS <<< "$g"
    for P in "${GPUS[@]}"; do
        for r in $(seq 1 $REPS); do
            echo "=== nx=$NX ny=$NY steps=$STEPS gpus=$P rep=$r ==="
            OUT=$(srun --mpi=pmix --ntasks=$P ./$EXE $NX $NY $STEPS $RE $BLOCK)
            echo "$OUT"
            # line: "time 31.311 s   2555.0 MLUPS (...)"
            echo "$OUT" | awk -v nx=$NX -v ny=$NY -v st=$STEPS -v p=$P -v r=$r \
                '/^time/ {print nx","ny","st","p","r","$2","$4}' >> $CSV
        done
    done
done
rm -f velocity.dat

# ---------------- summary ----------------
echo
echo "===== summary (mean over $REPS runs) ====="
awk -F, 'NR > 1 {
            key = $1 "x" $2 SUBSEP $4
            t[key] += $6;  m[key] += $7;  n[key]++
            grid[$1 "x" $2] = 1
         }
         END {
            printf "%-10s %5s %10s %10s %9s %11s\n",
                   "grid", "GPUs", "time [s]", "MLUPS", "speed-up", "efficiency"
            for (g in grid) {
                t1 = t[g SUBSEP 1] / n[g SUBSEP 1]
                for (p = 1; p <= 2; p++) {
                    k = g SUBSEP p
                    if (!(k in n)) continue
                    tp = t[k] / n[k]
                    printf "%-10s %5d %10.3f %10.1f %9.2f %10.0f%%\n",
                           g, p, tp, m[k] / n[k], t1 / tp, 100 * t1 / tp / p
                }
            }
         }' $CSV