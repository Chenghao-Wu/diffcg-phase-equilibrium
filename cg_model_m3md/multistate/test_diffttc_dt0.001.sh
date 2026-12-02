#!/bin/bash
#SBATCH --job-name=test_diffttc_dt0.001
#SBATCH --partition=gpu40901t
#SBATCH --qos=8gpus
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=/gpfs/home/che/zhenghaowu/diffcg_phase/cg_model_m3md/multistate/logs/test_diffttc_dt0.001_%j.out
# DiffTTC estimator verification (energy shift, offset bookkeeping, FD gradient, BAR vs TI audit)
source /gpfs/home/che/zhenghaowu/diffcg_phase/cg_model_m3md/multistate/common.sh
$PY test_diffttc_m3md.py --dt 0.001 --out output/diffttc_tests_dt0.001
echo "end $(date) exit $?"
