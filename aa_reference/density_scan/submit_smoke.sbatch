#!/bin/bash
#SBATCH --job-name=aa_rho_smoke
#SBATCH --partition=cpu8358
#SBATCH --qos=cpudebug
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=00:30:00
#SBATCH --output=logs/smoke_%j.out
module load gromacs/2023.2-gcc-9.5.0-jzxesel
for J in liq:300 ice:290; do
  RUN_DIR=$PWD/smoke/${J%%:*} NSTEPS_EQ=1000 NSTEPS_PROD=2000 bash run_density.sh ${J%%:*} ${J##*:} 2>&1 | tail -3
done
