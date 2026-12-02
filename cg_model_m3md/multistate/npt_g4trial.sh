#!/bin/bash
#SBATCH --job-name=g4_npt
#SBATCH --partition=gpu40901t
#SBATCH --qos=4gpus
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --output=/gpfs/home/che/zhenghaowu/diffcg_phase/cg_model_m3md/multistate/logs/g4_npt_%j.out
# Trial G4: 1-bar NPT densities / ice cell of C (final) and D (epoch 139) at T* = 271 K and the structural states
source /gpfs/home/che/zhenghaowu/diffcg_phase/cg_model_m3md/multistate/common.sh
I=../aa_reference/ice_ref/targets; L=../aa_reference/liq_ref/targets
for M in C:diffttc_params.pkl D:trial_g4_params_epoch139.pkl; do
  BR=${M%%:*}; P=${M##*:}
  $PY npt_validate_m3md.py --run_dir output/diffttc_${BR}_s11 --params $P --out_dir output/g4trial_npt_$BR --length 500 --t_equil 100 \
    --case name=ice271,start=$I/tip4pice_ice_T270_osite.npz,T=271,mode=semiiso,target=none \
    --case name=liq271,start=$L/tip4pice_liq_T280_osite.npz,T=271,mode=iso,target=none \
    --case name=ice255,start=$I/tip4pice_ice_T255_osite.npz,T=255,mode=semiiso \
    --case name=liq300,start=$L/tip4pice_liq_T300_osite.npz,T=300,mode=iso
done
echo "end $(date) exit $?"
