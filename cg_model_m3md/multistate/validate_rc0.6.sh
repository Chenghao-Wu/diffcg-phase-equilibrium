#!/bin/bash
#SBATCH --job-name=val_ms_rc0.6
#SBATCH --partition=gpu40901t
#SBATCH --qos=8gpus
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=/gpfs/home/che/zhenghaowu/diffcg_phase/cg_model_m3md/multistate/logs/validate_rc0.6_%j.out
# Plan 5.2 gate items 1-3 for the rc0.6 ice255+liq300 model: fresh 1 ns NVT per state, no reweighting
source /gpfs/home/che/zhenghaowu/diffcg_phase/cg_model_m3md/multistate/common.sh
I=../aa_reference/ice_ref/targets; L=../aa_reference/liq_ref/targets
$PY validate_bulk_m3md.py --run_dir output/ms_ice255_liq300_rc0.6_c128_nr24_lr5e-3 --out_dir output/validate_ms_rc0.6 --length 1000 \
  --case name=ice255,start=$I/tip4pice_ice_T255_osite.npz,T=255 \
  --case name=ice270,start=$I/tip4pice_ice_T270_osite.npz,T=270 \
  --case name=ice280,start=$I/tip4pice_ice_T280_osite.npz,T=280 \
  --case name=liq300,start=$L/tip4pice_liq_T300_osite.npz,T=300 \
  --case name=liq280,start=$L/tip4pice_liq_T280_osite.npz,T=280 \
  --case name=liq260,start=$L/tip4pice_liq_T260_osite.npz,T=260 \
  --case name=liq255,start=$L/tip4pice_liq_T260_osite.npz,T=255,target=none
echo "end $(date) exit $?"
