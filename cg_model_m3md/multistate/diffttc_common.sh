# shared settings of the step-4 DiffTTC branches (plan experiments C, D and the B-continued control), from B seed 11
source /gpfs/home/che/zhenghaowu/diffcg_phase/cg_model_m3md/multistate/common.sh
B=output/ms_ice255_liq300_rc0.6_c128_nr24_lr5e-3
STRUCT=(--system name=ice255,data=../aa_reference/ice_ref/targets,statepoint=tip4pice_ice_T255_osite,pressure=axes,reset=1
        --system name=liq300,data=../aa_reference/liq_ref/targets,statepoint=tip4pice_liq_T300_osite,pressure=scalar,reset=0)
PHASES=(--phase name=iceTs,data=output/cells_T271_s11,statepoint=ice_cell,pressure=axes,reset=1,kind=ice
        --phase name=liqTs,data=output/cells_T271_s11,statepoint=liq_cell,pressure=scalar,reset=0,kind=liq)
COMMON=(--init_params $B/multistate_difftre_params.pkl --descriptor_stats $B/descriptor_stats.npz
        --anchor_dmu -1.0782 --anchor_se 0.0143 --T_star 271 --s_mu 0.0377 --mu_warmup 20 --dh_monitor 3.77
        --num_updates 400 --initial_lr 5e-5 --lr_decay 0.1 --adam_b1 0.9 --adam_b2 0.99 --decay_to_init 1e-2
        --dt 0.004 --reweight_ratio 0.9 --seed 21
        --total_time 70 --t_equilib 10 --print_every 0.1
        --phase_total_time 120 --phase_t_equilib 20 --phase_print_every 0.5
        --pressure_gamma 1e-7 --phase_pressure_gamma 1e-7)
