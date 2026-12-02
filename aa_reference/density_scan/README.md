# TIP4P/Ice 1-bar density scan (AA reference for ρ(T) of the CG models)

`run_density.sh PHASE T` → EM → NPT equilibration (liquid 4 ns from the equilibrated 300 K liquid
`../runs/tip4pice/liq/T300/npt.gro`, 1000 molecules, isotropic C-rescale; ice Ih 2 ns from `../ice_ref/configs/ice_ih_p0.gro`,
1024 molecules, semi-isotropic C-rescale) → 10 ns NPT production → `runs/<phase>/T<T>/density.json` (mean, 10-block SE).
Physics identical to `../ice_ref` (PME, 0.9 nm cut-offs, DispCorr EnerPres, v-rescale 0.5 ps, 2 fs). GROMACS 2023.2,
8 cores per run (`submit_density.sbatch`, array 3045493, 2026-10-12). The 240/250 K liquids were extended by 20 ns
(`extend_cold.sbatch`, 3045618; `npt_ext.part0002.*`, `ext_density.xvg`) because the 10-ns 250 K mean still drifted.
Phase check (`aa_phase_check.py`): no crystallisation (CHILL+ hexagonal + cubic ≤ 7 of 1000 O sites).

| T (K) | liquid ρ (kg/m³) | ice Ih ρ (kg/m³) |
|---|---|---|
| 210 | — | 914.02 ± 0.03 |
| 220 | — | 912.73 ± 0.06 |
| 230 | — | 911.23 ± 0.04 |
| 240 | 953.0 ± 1.3 (20-ns extension; 10 ns: 954.3) | 909.98 ± 0.03 |
| 250 | 968.5 ± 0.6 (20-ns extension; 10 ns: 968.3) | 908.51 ± 0.06 |
| 260 | 979.6 ± 0.3 | 907.1 (ice_ref) |
| 270 | 986.6 ± 0.5 | 905.7 (ice_ref) |
| 280 | 990.0 ± 0.4 | 904.3 (ice_ref) |
| 290 | 992.4 ± 0.2 | 902.92 ± 0.05 |
| 300 | 992.6 ± 0.2 | — |
| 310 | 991.7 ± 0.2 | — |
| 320 | 989.7 ± 0.1 | — |
| 330 | 986.9 ± 0.2 | — |

Liquid TMD ≈ 299 K (quadratic fit), ρ_max ≈ 992.7 kg/m³; the re-run 260/280/300 K agree with the older
`liq_ref` runs within 1.2 / 0.6 / 0.05 kg/m³. Ice α ≈ 15.3e-5 /K (210–290 K; 210/220 K added with `submit_density_ice_lowT.sbatch`, array 3046231). CG comparison:
`cg_model_m3md/output/density_vs_T/` on XEC.
