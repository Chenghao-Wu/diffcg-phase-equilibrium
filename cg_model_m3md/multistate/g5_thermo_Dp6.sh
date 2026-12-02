#!/bin/bash
#SBATCH --job-name=g5thermo_Dp6
#SBATCH --partition=gpu40901t
#SBATCH --qos=4gpus
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=/gpfs/home/che/zhenghaowu/diffcg_phase/cg_model_m3md/multistate/logs/g5thermo_Dp6_%j.out
# G5 held-out thermodynamics of Dp6 (final, update 399), fresh MD seed: (1) 1-bar NPT ice + liquid on a T grid around
# T_m -> Delta h(T), Delta v(T), Delta mu(T), Clausius-Clapeyron slope (same protocol as dh_rc0.6.sh for B);
# (2) density + structure at the npt_struct.sh states with the final parameters
source /gpfs/home/che/zhenghaowu/diffcg_phase/cg_model_m3md/multistate/common.sh
RUN=output/diffttc_Dp6_s11; P=diffttc_params.pkl
I=../aa_reference/ice_ref/targets; L=../aa_reference/liq_ref/targets
CASES=()
for T in 250 260 265 270 275 280 290; do
  CASES+=(--case name=ice$T,start=$I/tip4pice_ice_T255_osite.npz,T=$T,mode=semiiso,target=none
          --case name=liq$T,start=$L/tip4pice_liq_T260_osite.npz,T=$T,mode=iso,target=none)
done
$PY npt_validate_m3md.py --run_dir $RUN --params $P --out_dir output/g5_thermo_Dp6 --length 500 --t_equil 100 --seed 5151 "${CASES[@]}"
$PY npt_validate_m3md.py --run_dir $RUN --params $P --out_dir output/g5_npt_struct_Dp6 --length 500 --t_equil 100 --seed 5151 --structure \
  --case name=ice255,start=$I/tip4pice_ice_T255_osite.npz,T=255,mode=semiiso \
  --case name=ice270,start=$I/tip4pice_ice_T270_osite.npz,T=270,mode=semiiso \
  --case name=liq300,start=$L/tip4pice_liq_T300_osite.npz,T=300,mode=iso \
  --case name=liq280,start=$L/tip4pice_liq_T280_osite.npz,T=280,mode=iso \
  --case name=liq260,start=$L/tip4pice_liq_T260_osite.npz,T=260,mode=iso
echo "end $(date)"
