#!/bin/bash
# Extend the supercooled TIP4P/Ice liquid NPT runs (240, 250 K) by 20 ns: the 10-ns production of 250 K was still drifting.
#SBATCH --job-name=aa_rho_ext
#SBATCH --partition=cpu8358
#SBATCH --qos=78cores
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --time=06:00:00
#SBATCH --array=0-1
#SBATCH --output=logs/ext_%A_%a.out
module load gromacs/2023.2-gcc-9.5.0-jzxesel
if command -v gmx >/dev/null 2>&1; then GMX=gmx; else GMX=gmx_mpi; fi
TS=(240 250); T=${TS[$SLURM_ARRAY_TASK_ID]}
cd runs/liq/T$T
[ -s npt_ext.tpr ] || $GMX convert-tpr -s npt.tpr -extend 20000 -o npt_ext.tpr
$GMX mdrun -s npt_ext.tpr -cpi npt.cpt -deffnm npt_ext -noappend -ntomp $SLURM_CPUS_PER_TASK
echo "$(date "+%F %T") extension +20 ns done (job $SLURM_JOB_ID)" >> provenance.txt
printf "Density\n\n" | $GMX energy -f $(ls npt_ext*.edr | head -1) -o ext_density.xvg > ext_energy.txt 2>&1
