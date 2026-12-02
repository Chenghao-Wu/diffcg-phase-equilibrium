#!/bin/bash
#SBATCH --job-name=cells_T271
#SBATCH --partition=gpu40901t
#SBATCH --qos=8gpus
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=/gpfs/home/che/zhenghaowu/diffcg_phase/cg_model_m3md/multistate/logs/cells_T271_%j.out
# Plan 6.2: baseline (B, seed 11) 1-bar NPT mean cells at T* = 271 K for the DiffTTC phases (ice semi-iso, liquid iso)
source /gpfs/home/che/zhenghaowu/diffcg_phase/cg_model_m3md/multistate/common.sh
$PY npt_validate_m3md.py --run_dir output/ms_ice255_liq300_rc0.6_c128_nr24_lr5e-3 --out_dir output/cells_T271_s11 \
  --length 1000 --t_equil 100 \
  --case name=ice,start=../aa_reference/ice_ref/targets/tip4pice_ice_T270_osite.npz,T=271,mode=semiiso,target=none \
  --case name=liq,start=../aa_reference/liq_ref/targets/tip4pice_liq_T280_osite.npz,T=271,mode=iso,target=none
echo "end $(date) exit $?"
