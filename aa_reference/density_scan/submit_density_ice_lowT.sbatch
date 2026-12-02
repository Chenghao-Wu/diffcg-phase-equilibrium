#!/bin/bash
# TIP4P/Ice ice Ih density at 210 and 220 K (extends the scan; same protocol as run_density.sh ice)
#SBATCH --job-name=aa_rho_iceLT
#SBATCH --partition=cpu8358
#SBATCH --qos=78cores
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --time=12:00:00
#SBATCH --array=0-1
#SBATCH --output=logs/slurm_iceLT_%A_%a.out

module load gromacs/2023.2-gcc-9.5.0-jzxesel
JOBS=(ice:210 ice:220)
J=${JOBS[$SLURM_ARRAY_TASK_ID]}
echo "task $SLURM_ARRAY_TASK_ID -> ${J%%:*} T${J##*:} on $(hostname)"
bash run_density.sh ${J%%:*} ${J##*:}
