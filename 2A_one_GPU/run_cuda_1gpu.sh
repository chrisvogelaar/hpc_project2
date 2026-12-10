#!/bin/bash
#SBATCH --job-name=lbm_cuda_1gpu
#SBATCH --partition=gpu-a100
#SBATCH --time=00:15:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gpus-per-task=1
#SBATCH --mem-per-cpu=4G

module load 2026
module load cuda

nvidia-smi --query-gpu=name --format=csv
nvcc -O3 -arch=sm_80 -o lbm_cuda_1gpu lbm_cuda_1gpu.cu
./lbm_cuda_1gpu 400 100 20000 100 128