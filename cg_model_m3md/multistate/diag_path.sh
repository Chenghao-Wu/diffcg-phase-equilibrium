#!/bin/bash
#SBATCH --job-name=diag_path
#SBATCH --partition=gpu40901t
#SBATCH --qos=8gpus
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=/gpfs/home/che/zhenghaowu/diffcg_phase/cg_model_m3md/multistate/logs/diag_path_%j.out
# DiffTTC estimator verification (energy shift, offset bookkeeping, FD gradient, BAR vs TI audit)
source /gpfs/home/che/zhenghaowu/diffcg_phase/cg_model_m3md/multistate/common.sh
$PY diag_param_path.py
echo "end $(date) exit $?"
