#!/bin/bash
#SBATCH --job-name=bench_blocksize
#SBATCH --account="Education-EEMCS-Courses-WI4049TU"       # the account with multi-node GPU access
#SBATCH --partition=gpu-a100                   # whole A100 GPU (not MIG slices)
#SBATCH --time=00:45:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --gpus-per-task=1
#SBATCH --mem-per-cpu=6G
#SBATCH --output=bench_blocksize_%j.out
#
# Threads-per-block sweep on 1 GPU, SoA and AoS, CUDA-aware build.
# Run this FIRST; use the best block size in bench_scaling.sh (variable BLOCK).
#
# Output: blocksize_<jobid>.csv  (layout,block,rep,time_s,mlups)
# Plot:   python3 plot_scaling.py --blocksize blocksize_<jobid>.csv

module load 2026
module load gpu
module load cuda/12.5
module load openmpi

EXE=lbm_aware
nvcc -O3 -arch=sm_80 -ccbin mpicxx -DCUDA_AWARE -o $EXE lbm_mpi_cuda.cu || exit 1
nvidia-smi --query-gpu=name --format=csv,noheader

export LBM_NO_OUTPUT=1                          # no velocity.dat during benchmarks

NX=8000; NY=2000; STEPS=10000; RE=100
BLOCKS="64 128 256 512 1024"
REPS=3
CSV=blocksize_${SLURM_JOB_ID}.csv
echo "layout,block,rep,time_s,mlups" > $CSV

for L in soa aos; do
  for B in $BLOCKS; do
    for r in $(seq 1 $REPS); do
      echo "=== layout=$L block=$B rep=$r ==="
      OUT=$(srun --mpi=pmix --ntasks=1 ./$EXE $NX $NY $STEPS $RE $B $L 0 y)
      echo "$OUT" | grep -E "^time"
      echo "$OUT" | awk -v l=$L -v b=$B -v r=$r \
          '/^time/ {print l","b","r","$2","$4}' >> $CSV
    done
  done
done

echo
echo "===== mean MLUPS per layout and block size ====="
awk -F, 'NR>1 {k=$1" "$2; s[k]+=$5; n[k]++}
         END {for (k in s) printf "%-12s %8.1f MLUPS\n", k, s[k]/n[k]}' $CSV | sort