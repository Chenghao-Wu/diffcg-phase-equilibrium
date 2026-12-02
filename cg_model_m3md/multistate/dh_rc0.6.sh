#!/bin/bash
#SBATCH --job-name=dh_ms_rc0.6
#SBATCH --partition=gpu40901t
#SBATCH --qos=8gpus
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=/gpfs/home/che/zhenghaowu/diffcg_phase/cg_model_m3md/multistate/logs/dh_rc0.6_%j.out
# Plan 6.1 step 2: pure-phase NPT (1 bar) of CG ice (semi-iso) and liquid (iso) at 200-270 K -> Dh(T) = h_liq - h_ice
source /gpfs/home/che/zhenghaowu/diffcg_phase/cg_model_m3md/multistate/common.sh
I=../aa_reference/ice_ref/targets/tip4pice_ice_T255_osite.npz; L=../aa_reference/liq_ref/targets/tip4pice_liq_T260_osite.npz
CASES=()
for T in 200 210 220 230 240 250 260 270; do
  CASES+=(--case name=ice$T,start=$I,T=$T,mode=semiiso,target=none --case name=liq$T,start=$L,T=$T,mode=iso,target=none)
done
$PY npt_validate_m3md.py --run_dir output/ms_ice255_liq300_rc0.6_c128_nr24_lr5e-3 --out_dir output/dh_ms_rc0.6 \
  --length 500 --t_equil 100 "${CASES[@]}"
echo "end $(date) exit $?"
