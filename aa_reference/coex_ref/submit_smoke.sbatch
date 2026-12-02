#!/bin/bash
# Pipeline smoke test on cpudebug (4 CPUs max): prep + 50 ps coexistence at 270 K into smoke/
#SBATCH --job-name=coex_smoke
#SBATCH --partition=cpudebug
#SBATCH --qos=cpudebug
#SBATCH --cpus-per-task=4
#SBATCH --time=00:55:00
#SBATCH --output=logs/smoke_%j.out
module load gromacs/2023.2-gcc-9.5.0-jzxesel
export RUNS_DIR=$PWD/smoke NS_ICE=5000 NS_MELT=10000 NS_LIQ=5000 NS_EQ=1000 NS_PROD=25000 NSTXTC=500 SKIP_PS=10 MAXWARN=0
bash run_coex.sh prep 270 && bash run_coex.sh run 270 1
