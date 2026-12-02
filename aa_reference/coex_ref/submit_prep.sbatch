#!/bin/bash
# Per-temperature preparation: ice block NPT 1 ns, liquid block (melt + NPzT 1 ns), stacking, EM
#SBATCH --job-name=coex_prep
#SBATCH --partition=cpu8358
#SBATCH --qos=78cores
#SBATCH --cpus-per-task=8
#SBATCH --time=04:00:00
#SBATCH --array=0-4
#SBATCH --output=logs/prep_%A_%a.out
module load gromacs/2023.2-gcc-9.5.0-jzxesel
TEMPS=(260 265 270 275 280)
bash run_coex.sh prep ${TEMPS[$SLURM_ARRAY_TASK_ID]}
