#!/bin/bash
#SBATCH --job-name=diffttc_Bcont_s11
#SBATCH --partition=gpu40901t
#SBATCH --qos=4gpus
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=4-00:00:00
#SBATCH --output=/gpfs/home/che/zhenghaowu/diffcg_phase/cg_model_m3md/multistate/logs/diffttc_Bcont_%j.out
# Step 4 DiffTTC branch Bcont from B seed 11 (restart-safe: resubmit to continue from the last checkpoint)
source /gpfs/home/che/zhenghaowu/diffcg_phase/cg_model_m3md/multistate/diffttc_common.sh
OUT=output/diffttc_Bcont_s11
$PY train_diffttc_m3md.py "${STRUCT[@]}" "${PHASES[@]}" --lambda_mu 0 "${COMMON[@]}" --out_dir $OUT >> $OUT.log 2>&1
echo "end $(date) exit $?"
