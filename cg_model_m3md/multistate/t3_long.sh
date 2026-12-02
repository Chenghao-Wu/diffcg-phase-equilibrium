#!/bin/bash
#SBATCH --job-name=t3_long
#SBATCH --partition=gpu40901t
#SBATCH --qos=8gpus
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=/gpfs/home/che/zhenghaowu/diffcg_phase/cg_model_m3md/multistate/logs/t3_long_%j.out
# DiffTTC estimator verification (energy shift, offset bookkeeping, FD gradient, BAR vs TI audit)
source /gpfs/home/che/zhenghaowu/diffcg_phase/cg_model_m3md/multistate/common.sh
$PY test_diffttc_m3md.py --only_t3 --equil 200 --n_frames 400 --frame_every 0.5 --out output/diffttc_t3_long
echo "end $(date) exit $?"
