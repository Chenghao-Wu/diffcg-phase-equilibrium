# G5 analysis

## Fresh coexistence

| T (K) | seed | ns | ice beads start → end | rate (/ns) | Δn | verdict | rate 0–3 ns | Δn 0–3 ns | verdict 3 ns |
|---|---|---|---|---|---|---|---|---|---|
| 268 | 2 | 3 | 2084 → 2302 | +94 | +218 | grows | +94 | +218 | grows |
| 268 | 3 | 3 | 2021 → 2718 | +289 | +696 | grows | +289 | +696 | grows |
| 269 | 2 | 6 | 2023 → 2607 | +124 | +584 | grows | -4 | -23 | undecided |
| 269 | 3 | 6 | 2054 → 2972 | +163 | +918 | grows | +175 | +572 | grows |
| 270 | 2 | 6 | 1788 → 1593 | -27 | -195 | melts | -200 | -774 | melts |
| 270 | 3 | 6 | 1962 → 2425 | +94 | +463 | grows | +69 | +243 | grows |
| 271 | 2 | 6 | 1779 → 857 | -195 | -922 | melts | -215 | -670 | melts |
| 271 | 3 | 6 | 1839 → 1568 | -62 | -271 | melts | -155 | -327 | melts |
| 272 | 2 | 6 | 1809 → 126 | -301 | -1683 | melts | -735 | -1776 | melts |
| 272 | 3 | 6 | 1710 → 211 | -177 | -1500 | melts | -137 | -527 | melts |
| 273 | 2 | 3 | 1927 → 125 | -739 | -1802 | melts | -739 | -1802 | melts |
| 273 | 3 | 3 | 1967 → 1367 | -229 | -600 | melts | -229 | -600 | melts |

Consensus bracket (all seeds grow at and below / melt at and above): **[269.0, 271.0] K**. T_m from a linear fit of rate vs T (8 runs within ±2.5 K of 270.0 K, phase-exhausted runs excluded) = **270.06 ± 0.29 K** (bootstrap over runs, 68 % half-width; 95 % 269.58–271.30; 100 % of resamples with a falling rate); first 3 ns only: 269.55 K; rate slope -107 /ns/K. AA T* = 271.0 ± 0.5 K → ΔT_m = -0.94 ± 0.58 K.

## Held-out thermodynamics (1-bar NPT, Gibbs–Helmholtz from T_m = 270.06 K)

| T (K) | ρ ice | ρ liquid (kg/m³) | Δh (kJ/mol/bead) | Δv (nm³) | Δμ CG (kJ/mol) | Δμ AA (kJ/mol) | phases ok |
|---|---|---|---|---|---|---|---|
| 250 | 906.5 | 995.4 | 4.437 ± 0.009 | -0.00295 | +0.3373 | +0.3984 | yes |
| 260 | 906.5 | 995.9 | 4.553 ± 0.008 | -0.00296 | +0.1708 | +0.2087 | yes |
| 265 | 906.7 | 997.9 | 4.602 ± 0.012 | -0.00302 | +0.0863 | +0.1138 | yes |
| 270 | 906.6 | 995.5 | 4.640 ± 0.012 | -0.00294 | +0.0010 | +0.0190 | yes |
| 275 | 905.9 | 994.3 | 4.675 ± 0.015 | -0.00293 | -0.0850 | -0.0759 | yes |
| 280 | 906.0 | 992.6 | 4.714 ± 0.008 | -0.00288 | -0.1719 | -0.1707 | yes |
| 290 | 906.2 | 991.8 | 4.765 ± 0.014 | -0.00285 | -0.3478 | -0.3604 | yes |

At T_m: Δh_fus 4.628 kJ/mol (AA 5.141, ratio 0.90); Δs_fus 17.14 J/mol/K (AA 18.97); Δv -0.00293 nm³ (AA -0.00270); Clausius–Clapeyron dT_m/dP -10.3 K/kbar (AA -8.6). AA Δμ(T) = Δh_fus (T* − T)/T* (constant Δh).

## Parameter-path audit (plan §10)

Δμ(T* = 271.0 K): coexistence + Δh -0.0161 ± 0.0051 kJ/mol/bead vs trainer residual (accumulated BAR, update 399) -0.0065 ± 0.0143 → difference +0.0096 ± 0.0152 kJ/mol/bead = +0.25 ± 0.40 s_μ.

