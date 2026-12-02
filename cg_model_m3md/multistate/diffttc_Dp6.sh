#!/bin/bash
#SBATCH --job-name=diffttc_Dp6_s11
#SBATCH --partition=gpu40901t
#SBATCH --qos=4gpus
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=4-00:00:00
#SBATCH --output=/gpfs/home/che/zhenghaowu/diffcg_phase/cg_model_m3md/multistate/logs/diffttc_Dp6_%j.out
# D variant with 10x tighter pressure terms (gamma_P 1e-6 structural + phase, README next step 1); otherwise identical to diffttc_D.sh
# (restart-safe: resubmit to continue from the last checkpoint)
source /gpfs/home/che/zhenghaowu/diffcg_phase/cg_model_m3md/multistate/diffttc_common.sh
OUT=output/diffttc_Dp6_s11
$PY train_diffttc_m3md.py "${STRUCT[@]}" "${PHASES[@]}" --lambda_mu 1e-3 "${COMMON[@]}" \
    --pressure_gamma 1e-6 --phase_pressure_gamma 1e-6 --out_dir $OUT >> $OUT.log 2>&1
echo "end $(date) exit $?"
