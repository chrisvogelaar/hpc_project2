#!/bin/bash
#SBATCH --job-name=lbm_mpi_cuda
#SBATCH --partition=gpu-a100
#SBATCH --time=00:15:00
#SBATCH --nodes=1
#SBATCH --ntasks=4                 # = number of GPUs (one MPI rank per GPU)
#SBATCH --cpus-per-task=1
#SBATCH --gpus-per-task=1
#SBATCH --mem-per-cpu=4G
#SBATCH --account="Education-EEMCS-Courses-WI4049TU"

module load 2026
module load cuda
module load openmpi

EXE=lbm_mpi_cuda
nvcc -O3 -arch=sm_80 -ccbin mpicxx -o $EXE $EXE.cu            # host-staged halo
# nvcc -O3 -arch=sm_80 -ccbin mpicxx -DCUDA_AWARE -o $EXE $EXE.cu   # CUDA-aware MPI

srun --mpi=pmix ./$EXE 4000 1000 20000 100 128
mv velocity.dat velocity_mpi_cuda_${SLURM_JOB_ID}.dat