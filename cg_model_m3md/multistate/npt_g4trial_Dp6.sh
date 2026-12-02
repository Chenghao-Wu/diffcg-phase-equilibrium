#!/bin/bash
#SBATCH --job-name=g4npt_Dp6
#SBATCH --partition=gpu40901t
#SBATCH --qos=4gpus
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --output=/gpfs/home/che/zhenghaowu/diffcg_phase/cg_model_m3md/multistate/logs/g4npt_Dp6_%j.out
# Trial G4 of Dp6 (gamma_P 1e-6, frozen at update 169): 1-bar NPT density + structure at the npt_struct.sh states,
# and the 271 K (T*) ice/liquid densities of npt_g4trial.sh
source /gpfs/home/che/zhenghaowu/diffcg_phase/cg_model_m3md/multistate/common.sh
I=../aa_reference/ice_ref/targets; L=../aa_reference/liq_ref/targets
RUN=output/diffttc_Dp6_s11; P=trial_g4_params_epoch169.pkl
$PY npt_validate_m3md.py --run_dir $RUN --params $P --out_dir output/g4trial_npt_struct_Dp6 --length 500 --t_equil 100 --structure \
  --case name=ice255,start=$I/tip4pice_ice_T255_osite.npz,T=255,mode=semiiso \
  --case name=ice270,start=$I/tip4pice_ice_T270_osite.npz,T=270,mode=semiiso \
  --case name=liq300,start=$L/tip4pice_liq_T300_osite.npz,T=300,mode=iso \
  --case name=liq280,start=$L/tip4pice_liq_T280_osite.npz,T=280,mode=iso \
  --case name=liq260,start=$L/tip4pice_liq_T260_osite.npz,T=260,mode=iso
$PY npt_validate_m3md.py --run_dir $RUN --params $P --out_dir output/g4trial_npt_Dp6 --length 500 --t_equil 100 \
  --case name=ice271,start=$I/tip4pice_ice_T270_osite.npz,T=271,mode=semiiso,target=none \
  --case name=liq271,start=$L/tip4pice_liq_T280_osite.npz,T=271,mode=iso,target=none
echo "end $(date) exit $?"
