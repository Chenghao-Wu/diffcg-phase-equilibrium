#!/bin/bash
# 1 K refinement: 100 ns coexistence runs, two seeds at 271/272/273 K (QoS 52cores, 6 x 8 cores)
#SBATCH --job-name=coex_fine_a
#SBATCH --partition=cpu8358
#SBATCH --qos=52cores
#SBATCH --cpus-per-task=8
#SBATCH --time=3-00:00:00
#SBATCH --array=0-5
#SBATCH --output=logs/run_fine_%A_%a.out
module load gromacs/2023.2-gcc-9.5.0-jzxesel
JOBS=(271:1 271:2 272:1 272:2 273:1 273:2)
IFS=: read T SEED <<< "${JOBS[$SLURM_ARRAY_TASK_ID]}"
NS_PROD=50000000 bash run_coex.sh run $T $SEED
