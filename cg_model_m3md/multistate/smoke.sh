#!/bin/bash
#SBATCH --job-name=ms_smoke
#SBATCH --partition=gpu40901t
#SBATCH --qos=8gpus
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --output=/gpfs/home/che/zhenghaowu/diffcg_phase/cg_model_m3md/multistate/logs/smoke_%j.out
source /gpfs/home/che/zhenghaowu/diffcg_phase/cg_model_m3md/multistate/common.sh
echo "=== pressure correctness test (float64)"
$PY test_multistate_pressure.py || { echo "TEST FAILED"; exit 1; }
echo "=== 3-update smoke run (8 ps trajectories, 60 frames)"
rm -rf output/ms_smoke
$PY train_multistate_m3md.py "${SYSTEMS[@]}" "${MODEL[@]}" --total_time 8 --t_equilib 2 --num_updates 3 \
    --out_dir output/ms_smoke
echo "end $(date) exit $?"
