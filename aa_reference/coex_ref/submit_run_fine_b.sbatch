#!/bin/bash
# 1 K refinement: 100 ns coexistence runs, two seeds at 274 K (QoS 78cores; starts when cores free up)
#SBATCH --job-name=coex_fine_b
#SBATCH --partition=cpu8358
#SBATCH --qos=78cores
#SBATCH --cpus-per-task=8
#SBATCH --time=2-00:00:00
#SBATCH --array=0-1
#SBATCH --output=logs/run_fine_b_%A_%a.out
module load gromacs/2023.2-gcc-9.5.0-jzxesel
JOBS=(274:1 274:2)
IFS=: read T SEED <<< "${JOBS[$SLURM_ARRAY_TASK_ID]}"
NS_PROD=50000000 bash run_coex.sh run $T $SEED
