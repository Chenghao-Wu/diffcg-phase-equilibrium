#!/bin/bash
# 1 K refinement of the TIP4P/Ice T* bracket: per-temperature preparation at 271-274 K
#SBATCH --job-name=coex_prep_fine
#SBATCH --partition=cpu8358
#SBATCH --qos=52cores
#SBATCH --cpus-per-task=8
#SBATCH --time=04:00:00
#SBATCH --array=0-3
#SBATCH --output=logs/prep_fine_%A_%a.out
module load gromacs/2023.2-gcc-9.5.0-jzxesel
TEMPS=(271 272 273 274)
bash run_coex.sh prep ${TEMPS[$SLURM_ARRAY_TASK_ID]}
