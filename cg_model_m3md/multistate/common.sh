# shared setup + system/model arguments for the multi-state ice(255 K) + liquid(300 K) training
export MPLBACKEND=Agg XLA_PYTHON_CLIENT_MEM_FRACTION=0.85 XLA_FLAGS=--xla_gpu_enable_command_buffer=
export PYTHONPATH=/gpfs/home/che/zhenghaowu/m3md/src
PY=/gpfs/home/che/zhenghaowu/venvs/diffcg/bin/python
cd /gpfs/home/che/zhenghaowu/diffcg_phase/cg_model_m3md
SYSTEMS=(--system name=ice,data=../aa_reference/ice_ref/targets,statepoint=tip4pice_ice_T255_osite,pressure=axes,reset=1
         --system name=liq,data=../aa_reference/liq_ref/targets,statepoint=tip4pice_liq_T300_osite,pressure=scalar,reset=0)
MODEL=(--r_max 0.6 --dpa4c_channels 128 --dpa4c_n_radial 24 --dpa4c_lmax 2 --dpa4c_neuron 64 64 64
       --dpa4c_calibrate standardize --adam_b1 0.9 --adam_b2 0.999 --initial_lr 0.005 --lr_decay 0.002
       --pressure_gamma 1e-7 --rdf_gamma 1.0 --dt 0.004 --capacity_margin 1.3 --eval_batch 2 --seed 11)
echo "host $(hostname) job $SLURM_JOB_ID start $(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
