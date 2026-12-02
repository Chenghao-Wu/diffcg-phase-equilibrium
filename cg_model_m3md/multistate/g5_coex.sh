#!/bin/bash
#SBATCH --job-name=g5coex
#SBATCH --partition=gpu40901t
#SBATCH --qos=8gpus
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=1-00:00:00
#SBATCH --output=/gpfs/home/che/zhenghaowu/diffcg_phase/cg_model_m3md/multistate/logs/g5coex_%j.out
# G5 fresh CG coexistence (plan 9.2): RUN_DIR, PARAMS (file in RUN_DIR), OUTDIR, SEED, TPROD (ps); args = temperatures
source /gpfs/home/che/zhenghaowu/diffcg_phase/cg_model_m3md/multistate/common.sh
for T in "$@"; do
  $PY coex_cg_m3md.py --run_dir $RUN_DIR --params $PARAMS --ice_block ../aa_reference/coex_ref/ice_slab_osite.npz \
      --T $T --out_dir $OUTDIR --t_prod ${TPROD:-3000} --seed ${SEED:?SEED required}
done
echo "end $(date)"
