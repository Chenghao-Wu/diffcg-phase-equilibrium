#!/bin/bash
#SBATCH --job-name=coexcg_g4
#SBATCH --partition=gpu40901t
#SBATCH --qos=8gpus
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=1-00:00:00
#SBATCH --output=/gpfs/home/che/zhenghaowu/diffcg_phase/cg_model_m3md/multistate/logs/coexcg_g4_%j.out
# CG direct coexistence of any trained model: RUN_DIR (with descriptor_stats.npz), PARAMS (file in RUN_DIR), OUTDIR, args = temperatures
source /gpfs/home/che/zhenghaowu/diffcg_phase/cg_model_m3md/multistate/common.sh
for T in "$@"; do
  $PY coex_cg_m3md.py --run_dir $RUN_DIR --params $PARAMS --ice_block ../aa_reference/coex_ref/ice_slab_osite.npz \
      --T $T --out_dir $OUTDIR --t_prod ${TPROD:-3000}
done
echo "end $(date) exit $?"
