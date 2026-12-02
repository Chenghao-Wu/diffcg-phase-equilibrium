#!/bin/bash
# Production: 3 independent proton arrangements x 6 temperatures (T* = 270 K provisional).
# Task order puts the training (255 K) and T* (270 K) states first. 78cores QoS: 9 tasks at a time.
#SBATCH --job-name=ice_ref
#SBATCH --partition=cpu8358
#SBATCH --qos=78cores
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --time=12:00:00
#SBATCH --array=0-17
#SBATCH --output=logs/slurm_%A_%a.out

module load gromacs/2023.2-gcc-9.5.0-jzxesel
TEMPS=(255 270 265 260 275 280)
i=$SLURM_ARRAY_TASK_ID
T=${TEMPS[$((i / 3))]}; PREP=$((i % 3))
echo "task $i -> p$PREP T$T on $(hostname)"
bash run_state.sh $PREP $T
