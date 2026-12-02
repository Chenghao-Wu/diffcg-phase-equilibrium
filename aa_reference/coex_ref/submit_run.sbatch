#!/bin/bash
# Coexistence production, 50 ns each: two velocity seeds at 265/270/275 K, one at 260/280 K
#SBATCH --job-name=coex_run
#SBATCH --partition=cpu8358
#SBATCH --qos=78cores
#SBATCH --cpus-per-task=8
#SBATCH --time=2-00:00:00
#SBATCH --array=0-7
#SBATCH --output=logs/run_%A_%a.out
module load gromacs/2023.2-gcc-9.5.0-jzxesel
JOBS=(260:1 265:1 265:2 270:1 270:2 275:1 275:2 280:1)
IFS=: read T SEED <<< "${JOBS[$SLURM_ARRAY_TASK_ID]}"
bash run_coex.sh run $T $SEED
