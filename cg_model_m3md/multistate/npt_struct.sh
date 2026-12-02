#!/bin/bash
#SBATCH --job-name=npt_struct
#SBATCH --partition=gpu40901t
#SBATCH --qos=8gpus
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=/gpfs/home/che/zhenghaowu/diffcg_phase/cg_model_m3md/multistate/logs/npt_struct_%j.out
# G4: 1-bar NPT density + structure (RDF/ADF/q/CN/CHILL+ vs AA targets) of a trained model: RUN_DIR, PARAMS, OUTDIR
source /gpfs/home/che/zhenghaowu/diffcg_phase/cg_model_m3md/multistate/common.sh
I=../aa_reference/ice_ref/targets; L=../aa_reference/liq_ref/targets
$PY npt_validate_m3md.py --run_dir $RUN_DIR --params $PARAMS --out_dir $OUTDIR --length 500 --t_equil 100 --structure \
  --case name=ice255,start=$I/tip4pice_ice_T255_osite.npz,T=255,mode=semiiso \
  --case name=ice270,start=$I/tip4pice_ice_T270_osite.npz,T=270,mode=semiiso \
  --case name=liq300,start=$L/tip4pice_liq_T300_osite.npz,T=300,mode=iso \
  --case name=liq280,start=$L/tip4pice_liq_T280_osite.npz,T=280,mode=iso \
  --case name=liq260,start=$L/tip4pice_liq_T260_osite.npz,T=260,mode=iso
echo "end $(date) exit $?"
