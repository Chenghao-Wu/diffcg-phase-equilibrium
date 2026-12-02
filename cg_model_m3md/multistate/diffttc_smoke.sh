#!/bin/bash
#SBATCH --job-name=diffttc_smoke
#SBATCH --partition=gpu40901t
#SBATCH --qos=8gpus
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --output=/gpfs/home/che/zhenghaowu/diffcg_phase/cg_model_m3md/multistate/logs/diffttc_smoke_%j.out
# End-to-end DiffTTC smoke (not a production run): B -> 4 updates with forced phase resampling, then restart to 6
source /gpfs/home/che/zhenghaowu/diffcg_phase/cg_model_m3md/multistate/common.sh
B=output/ms_ice255_liq300_rc0.6_c128_nr24_lr5e-3
ARGS=(--system name=ice255,data=../aa_reference/ice_ref/targets,statepoint=tip4pice_ice_T255_osite,pressure=axes,reset=1
      --system name=liq300,data=../aa_reference/liq_ref/targets,statepoint=tip4pice_liq_T300_osite,pressure=scalar,reset=0
      --phase name=iceTs,data=output/cells_T271_s11,statepoint=ice_cell,pressure=axes,reset=1,kind=ice
      --phase name=liqTs,data=output/cells_T271_s11,statepoint=liq_cell,pressure=scalar,reset=0,kind=liq
      --init_params $B/multistate_difftre_params.pkl --descriptor_stats $B/descriptor_stats.npz
      --anchor_dmu -1.0782 --anchor_se 0.0143 --T_star 271 --s_mu 0.0377 --lambda_mu 1e-3 --mu_warmup 2
      --initial_lr 1e-3 --lr_decay 0.5 --dt 0.004 --reweight_ratio 0.999
      --total_time 12 --t_equilib 2 --print_every 0.1 --phase_total_time 30 --phase_t_equilib 5 --phase_print_every 0.5
      --out_dir output/diffttc_smoke)
rm -rf output/diffttc_smoke
echo "=== part 1: 4 updates"; $PY train_diffttc_m3md.py "${ARGS[@]}" --num_updates 4
echo "=== part 2: restart to 6 updates"; $PY train_diffttc_m3md.py "${ARGS[@]}" --num_updates 6
echo "end $(date) exit $?"
