#!/bin/bash
# Smoke test: whole pipeline on one state with 20/50/50 ps stages, no grompp warnings allowed.
#SBATCH --job-name=ice_ref_smoke
#SBATCH --partition=cpudebug
#SBATCH --qos=cpudebug
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=00:50:00
#SBATCH --output=logs/smoke_%j.out

module load gromacs/2023.2-gcc-9.5.0-jzxesel
export RUNS_DIR=$PWD/smoke NSTEPS_EQ=10000 NSTEPS_NPT=25000 NSTEPS_NVT=25000 DISCARD_PS=10 MAXWARN=0
bash run_state.sh 0 270
