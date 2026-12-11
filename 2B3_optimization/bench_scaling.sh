#!/bin/bash
#SBATCH --job-name=bench_scaling
#SBATCH --account=REPLACE_WITH_YOUR_ACCOUNT    # the account with multi-node GPU access
#SBATCH --partition=gpu-a100                   # whole A100 GPUs, 4 per node
#SBATCH --time=02:00:00
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=4                    # 8 MPI ranks = 8 GPUs in total
#SBATCH --cpus-per-task=1
#SBATCH --gpus-per-task=1
#SBATCH --mem-per-cpu=4G
#SBATCH --output=bench_scaling_%j.out
#
# Strong and weak scaling of lbm_mpi_cuda.cu (CUDA-aware build) on 1, 2, 4, 8 GPUs
# (1, 2, 4 GPUs on one node; 8 GPUs on two nodes), SoA layout, for every
# combination of split (y/x) x overlap (0/1), 3 repeats each.
# (AoS vs SoA is measured separately on 1 GPU in bench_blocksize.sh;
#  add aos to LAYOUTS below to include it here as well.)
#
#   strong: fixed grid 8000 x 2000; steps = 10000 * P (about the same run time
#           for every P; MLUPS is per cell update, so steps don't bias it)
#   weak:   whole setup scaled by sqrt(P) in x and y, cylinder included
#           (radius = ny/10), so the cells per GPU stay ~4M:
#           P=1 4000x1000, P=2 5657x1414, P=4 8000x2000, P=8 11314x2828
#
# Output: scaling_<jobid>.csv
#         (scaling,P,nodes,nx,ny,steps,layout,split,overlap,rep,time_s,mlups)
# Plot:   python3 plot_scaling.py scaling_<jobid>.csv
#
# Optional, to save GPU hours: run P = 1, 2, 4 on one node and P = 8 separately:
#   sbatch --nodes=1 --ntasks-per-node=4 --export=ALL,GPUS="1 2 4" bench_scaling.sh
#   sbatch --export=ALL,GPUS="8" bench_scaling.sh
# then concatenate the CSV files (keep one header line).

module load 2026
module load gpu
module load cuda/12.5
module load openmpi

EXE=lbm_aware
nvcc -O3 -arch=sm_80 -ccbin mpicxx -DCUDA_AWARE -o $EXE lbm_mpi_cuda.cu || exit 1
nvidia-smi --query-gpu=name --format=csv,noheader

export LBM_NO_OUTPUT=1                          # no velocity.dat during benchmarks

# ---------------- settings ----------------
GPUS=${GPUS:-"1 2 4 8"}
BLOCK=128               # best value from bench_blocksize.sh (64 and 128 tie)
LAYOUTS=${LAYOUTS:-"soa"}
RE=100
REPS=3
STRONG_NX=8000; STRONG_NY=2000; STRONG_STEPS_PER_GPU=10000
WEAK_STEPS=40000
CSV=scaling_${SLURM_JOB_ID}.csv
echo "scaling,P,nodes,nx,ny,steps,layout,split,overlap,rep,time_s,mlups" > $CSV

weak_grid() {           # whole setup scaled by sqrt(P), base 4000 x 1000
    case $1 in
        1) echo "4000 1000"  ;;
        2) echo "5657 1414"  ;;
        4) echo "8000 2000"  ;;
        8) echo "11314 2828" ;;
        *) echo "unsupported P=$1" >&2; exit 1 ;;
    esac
}

run() {                 # run <scaling> <P> <nx> <ny> <steps> <layout> <split> <overlap> <rep>
    local SC=$1 P=$2 NX=$3 NY=$4 ST=$5 L=$6 S=$7 O=$8 R=$9
    local N=$(( P > 4 ? 2 : 1 ))                       # nodes
    local PPN=$(( P > 4 ? 4 : P ))                     # ranks per node
    echo "=== $SC P=$P nodes=$N ${NX}x${NY} steps=$ST layout=$L split=$S overlap=$O rep=$R ==="
    local OUT
    OUT=$(srun --mpi=pmix --nodes=$N --ntasks=$P --ntasks-per-node=$PPN \
               ./$EXE $NX $NY $ST $RE $BLOCK $L $O $S)
    if [ $? -ne 0 ]; then echo "!!! run failed"; return; fi
    echo "$OUT" | grep -E "^(rank|time)"
    echo "$OUT" | awk -v sc=$SC -v p=$P -v n=$N -v nx=$NX -v ny=$NY -v st=$ST \
                      -v l=$L -v s=$S -v o=$O -v r=$R \
        '/^time/ {print sc","p","n","nx","ny","st","l","s","o","r","$2","$4}' >> $CSV
}

# ---------------- runs ----------------
for P in $GPUS; do
  read WNX WNY <<< "$(weak_grid $P)"
  for L in $LAYOUTS; do
    for S in y x; do
      for O in 0 1; do
        for R in $(seq 1 $REPS); do
          run strong $P $STRONG_NX $STRONG_NY $((STRONG_STEPS_PER_GPU * P)) $L $S $O $R
          run weak   $P $WNX $WNY $WEAK_STEPS $L $S $O $R
        done
      done
    done
  done
done

echo
echo "done: $(($(wc -l < $CSV) - 1)) runs in $CSV"