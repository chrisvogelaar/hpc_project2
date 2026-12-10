#!/bin/bash
#SBATCH --job-name=lbm
#SBATCH --partition=compute-p1
#SBATCH --time=00:10:00
#SBATCH --ntasks=4
#SBATCH --cpus-per-task=1
#SBATCH --mem-per-cpu=1G
#SBATCH --account="Education-EEMCS-Courses-WI4049TU"

module load 2026 cpu
module load openmpi

srun ./lbm_mpi 400 100 4000 100