#!/bin/bash
#SBATCH --job-name=coexcg_rc0.6
#SBATCH --partition=gpu40901t
#SBATCH --qos=8gpus
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=2-00:00:00
#SBATCH --output=/gpfs/home/che/zhenghaowu/diffcg_phase/cg_model_m3md/multistate/logs/coexcg_rc0.6_%j.out
# CG direct coexistence (model B rc0.6) at the temperatures given as arguments: sbatch coex_cg_rc0.6.sh 260 280 ...
# EXTRA env passes extra args (e.g. EXTRA="--t_prod 200 --out_dir output/coexcg_smoke" for a smoke test)
source /gpfs/home/che/zhenghaowu/diffcg_phase/cg_model_m3md/multistate/common.sh
for T in "$@"; do
  $PY coex_cg_m3md.py --run_dir output/ms_ice255_liq300_rc0.6_c128_nr24_lr5e-3 \
      --ice_block ../aa_reference/coex_ref/ice_slab_osite.npz --T $T --out_dir output/coexcg_ms_rc0.6 $EXTRA
done
echo "end $(date) exit $?"
