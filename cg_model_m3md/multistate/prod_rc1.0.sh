#!/bin/bash
#SBATCH --job-name=ms_ice255_liq300_rc1.0_c128_nr24
#SBATCH --partition=gpu40901t
#SBATCH --qos=8gpus
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=4-00:00:00
#SBATCH --output=/gpfs/home/che/zhenghaowu/diffcg_phase/cg_model_m3md/multistate/logs/prod_rc1.0_%j.out
# Restart-safe: resubmitting continues from the last checkpoint in out_dir.
source /gpfs/home/che/zhenghaowu/diffcg_phase/cg_model_m3md/multistate/common.sh
OUT=output/ms_ice255_liq300_rc1.0_c128_nr24_lr5e-3
$PY train_multistate_m3md.py "${SYSTEMS[@]}" "${MODEL[@]}" --total_time 70 --t_equilib 10 --print_every 0.1 \
    --num_updates 300 --r_max 1.0 --out_dir $OUT >> $OUT.log 2>&1
echo "end $(date) exit $?"
