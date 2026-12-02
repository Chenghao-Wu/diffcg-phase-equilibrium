# TIP4P/Ice liquid targets, O-site map (re-analysis, no new MD)

O-site, trainer-kernel liquid targets consistent with `../ice_ref` (same analysis code and conventions), made by
re-analysing the existing TIP4P/Ice liquid runs of `../runs/tip4pice/liq/T{260,280,300}` (1000 molecules; GROMACS
2023.2, same physics block; 10 ns Parrinello–Rahman NPT, NVT 10 ns at the mean box). Those runs used the older
protocol of `../README.md` (NVT started from the last NPT frame, isotropic PR); for a liquid this gives NVT
pressures within a few tens of bar of 1 bar.

- `runs/p0/T<T>/`: symlinks to the original `nvtbox.gro`/`nvt.xtc`, energies extracted with `gmx energy`
  (NPT averaged over its second half, -b 5000), `analysis_o.npz` from `../ice_ref/postprocess/analyze_run.py
  --map o --discard_ps 1000` (9 ns, 10 blocks). Jobs: `analyze_liq.sbatch` (300 K), `analyze_liq_array.sbatch`
  (260, 280 K).
- `targets/tip4pice_liq_T<T>_osite.npz` via `../ice_ref/postprocess/assemble_targets.py --phase liq --root ../liq_ref
  --map o --t_star 270` (phase gate: crystalline CHILL+ fraction ≤ 0.05 in every frame). Keys as the ice targets
  (`rdf` = trainer kernel, 311 points; `rdf_hist`, `adf`, `pressure_bar`, `box`, `r_init`, ...).

| T (K) | ρ NPT (kg/m³) | H NPT (kJ/mol) | P NVT (bar) | q (O-site) |
|---|---|---|---|---|
| 260 | 980.77 ± 0.54 | −50.290 | 19.5 ± 11.3 | 0.765 |
| 280 | 990.56 ± 0.23 | −48.342 | 5.6 ± 5.4 | 0.730 |
| 300 | 992.64 ± 0.19 | −46.516 | 7.8 ± 2.3 | 0.699 |

Used by the CG training: `tip4pice_liq_T300_osite` (training liquid of the multistate model B and DiffTTC D),
260/280 K as held-out validation states. Copies are on XEC under `~/diffcg_phase/aa_reference/liq_ref/targets/`.
