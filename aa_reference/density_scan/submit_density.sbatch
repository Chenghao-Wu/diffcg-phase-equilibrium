#!/bin/bash
# TIP4P/Ice 1-bar density scan: liquid 240-330 K (10 K), ice Ih 230/240/250/290 K (255-280 K from ice_ref).
#SBATCH --job-name=aa_rho
#SBATCH --partition=cpu8358
#SBATCH --qos=78cores
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --time=12:00:00
#SBATCH --array=0-13
#SBATCH --output=logs/slurm_%A_%a.out

module load gromacs/2023.2-gcc-9.5.0-jzxesel
JOBS=(liq:240 liq:250 liq:260 liq:270 liq:280 liq:290 liq:300 liq:310 liq:320 liq:330 ice:230 ice:240 ice:250 ice:290)
J=${JOBS[$SLURM_ARRAY_TASK_ID]}
echo "task $SLURM_ARRAY_TASK_ID -> ${J%%:*} T${J##*:} on $(hostname)"
bash run_density.sh ${J%%:*} ${J##*:}
