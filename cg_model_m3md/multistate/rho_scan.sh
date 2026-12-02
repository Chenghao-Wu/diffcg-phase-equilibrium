#!/bin/bash
#SBATCH --job-name=rho_scan
#SBATCH --partition=gpu40901t
#SBATCH --qos=8gpus
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=/gpfs/home/che/zhenghaowu/diffcg_phase/cg_model_m3md/multistate/logs/rho_scan_%j.out
# 1-bar density vs temperature of a CG model (CGMODEL = B | Dp6): ice Ih 230-290 K and liquid 240-330 K every 10 K,
# 200 ps equilibration + 1 ns production per state, fresh MD seed; compared with the TIP4P/Ice density scan.
# CGMODEL is read before common.sh, which defines its own MODEL array (network hyperparameters).
M=${CGMODEL:?CGMODEL=B|Dp6}
# optional: ICE_TS / LIQ_TS temperature lists (space- or colon-separated; empty LIQ_TS skips the liquid), TAG = suffix
# of the output folders; defaults reproduce the original scan
ICE_TS=${ICE_TS-230 240 250 260 270 280 290}; ICE_TS=${ICE_TS//:/ }
LIQ_TS=${LIQ_TS-240 250 260 270 280 290 300 310 320 330}; LIQ_TS=${LIQ_TS//:/ }
TAG=${TAG:-}
source /gpfs/home/che/zhenghaowu/diffcg_phase/cg_model_m3md/multistate/common.sh
case $M in
  B)   RUN=output/ms_ice255_liq300_rc0.6_c128_nr24_lr5e-3; P=multistate_difftre_params.pkl ;;
  Dp6) RUN=output/diffttc_Dp6_s11; P=diffttc_params.pkl ;;
esac
I=../aa_reference/ice_ref/targets/tip4pice_ice_T255_osite.npz; L=../aa_reference/liq_ref/targets
ICE=(); LIQ=()
for T in $ICE_TS; do ICE+=(--case name=ice$T,start=$I,T=$T,mode=semiiso,target=none); done
for T in $LIQ_TS; do
  S=$L/tip4pice_liq_T260_osite.npz; [ $T -ge 280 ] && S=$L/tip4pice_liq_T300_osite.npz
  LIQ+=(--case name=liq$T,start=$S,T=$T,mode=iso,target=none)
done
[ ${#ICE[@]} -gt 0 ] && $PY npt_validate_m3md.py --run_dir $RUN --params $P --out_dir output/rho_scan_${M}_ice$TAG --length 1000 --t_equil 200 --seed 6161 "${ICE[@]}"
[ ${#LIQ[@]} -gt 0 ] && $PY npt_validate_m3md.py --run_dir $RUN --params $P --out_dir output/rho_scan_${M}_liq$TAG --length 1000 --t_equil 200 --seed 6161 "${LIQ[@]}"
echo "end $(date)"
