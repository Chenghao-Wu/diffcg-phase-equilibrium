#!/bin/bash
#SBATCH --job-name=npt_ms_rc0.6
#SBATCH --partition=gpu40901t
#SBATCH --qos=8gpus
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=/gpfs/home/che/zhenghaowu/diffcg_phase/cg_model_m3md/multistate/logs/npt_rc0.6_%j.out
# Plan 5.2 item 4 / 6.2: C-rescale barostat test, then 1-bar densities and ice cell shape for the rc0.6 model
source /gpfs/home/che/zhenghaowu/diffcg_phase/cg_model_m3md/multistate/common.sh
I=../aa_reference/ice_ref/targets; L=../aa_reference/liq_ref/targets
$PY npt_validate_m3md.py --run_dir output/ms_ice255_liq300_rc0.6_c128_nr24_lr5e-3 --out_dir output/npt_ms_rc0.6 --test \
  --length 1000 --t_equil 100 \
  --case name=ice255,start=$I/tip4pice_ice_T255_osite.npz,T=255,mode=semiiso \
  --case name=ice270,start=$I/tip4pice_ice_T270_osite.npz,T=270,mode=semiiso \
  --case name=liq300,start=$L/tip4pice_liq_T300_osite.npz,T=300,mode=iso \
  --case name=liq280,start=$L/tip4pice_liq_T280_osite.npz,T=280,mode=iso \
  --case name=liq260,start=$L/tip4pice_liq_T260_osite.npz,T=260,mode=iso
echo "end $(date) exit $?"
