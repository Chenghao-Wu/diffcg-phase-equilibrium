#!/bin/bash
# Analysis only (no MD) of the 18 finished runs with a given CG map:  sbatch submit_analysis.sbatch [o|com]
#SBATCH --job-name=ice_ref_ana
#SBATCH --partition=cpu8358
#SBATCH --qos=78cores
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --time=03:00:00
#SBATCH --array=0-17
#SBATCH --output=logs/analysis_%A_%a.out

MAP=${1:-o}
TEMPS=(255 270 265 260 275 280)
i=$SLURM_ARRAY_TASK_ID
T=${TEMPS[$((i / 3))]}; PREP=$((i % 3))
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
cd runs/p$PREP/T$T
echo "task $i -> p$PREP T$T map $MAP on $(hostname)"
/gpfs/work/che/zhenghaowu/miniconda3/bin/python3 ../../../postprocess/analyze_run.py \
    --dir . --temp $T --prep $PREP --discard_ps 1000 --map $MAP
echo "$(date '+%F %T') analysis --map $MAP done (job ${SLURM_JOB_ID})" >> provenance.txt
