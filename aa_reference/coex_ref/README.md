# TIP4P/Ice melting point of this implementation (basal ice|liquid direct coexistence)

Plan §3.1 / §9.2 / first-ten-days item 5: the reference coexistence temperature T* of *this* atomistic
implementation (same physics block as `../ice_ref`: GROMACS 2023.2, PME 0.9 nm, LJ 0.9 nm potential-shift,
DispCorr EnerPres, SETTLE, dt 2 fs, v-rescale 0.5 ps).

**Result (2026-10-07): T* = 271.0 ± 0.5 K** (zero crossing of the mean ice growth rate: 271.02 K).

## Set-up

- Ice block: GenIce2 `1h --rep 4 8 4 --seed 201 --depol strict` (2048 molecules), rotated so c ∥ z
  (basal plane = interface), in-plane ratio 2/√3 (`tools/make_slab_config.py`, `configs/ice_slab.gro`).
- Per temperature (`run_coex.sh prep T`): ice block NPT 1 ns (C-rescale semi-isotropic, xy | z); liquid block =
  copy of the ice block melted at 400 K (100 ps NVT) then NP_zT 1 ns at T with the ice lateral cell fixed;
  stacked along z with 0.15 nm gaps (`tools/stack_slab.py`), 4096 molecules, ≈ 3.63 × 3.14 × 11.4 nm; EM.
- Production (`run_coex.sh run T SEED`): 20 ps NVT start (new velocities), then NP_xy,P_zT C-rescale
  semi-isotropic (xy β 1e-5, z β 4.5e-5 bar⁻¹, τ_p 5 ps) at 1 bar; 50 ns (260–280 K) or 100 ns (271–274 K).
- Analysis (`analysis/analyze_coex.py`): CHILL+ ice-like molecules (hexagonal + cubic + interfacial ice, O
  positions, same implementation as `../ice_ref`) every frame, potential energy and Lz from the edr; slopes after
  1 ns; verdict grows / melts / undecided (±100 molecules with matching energy trend). `analysis/collect_coex.py`
  → `runs/SUMMARY.md`, `runs/summary.json`, `runs/coex_overview.png`.

## Results

| T (K) | seeds | length | ice-like molecules (start → end) | dn/dt (/ns) | verdict |
|---|---|---|---|---|---|
| 260 | 1 | 50 ns | 2203 → 4072 | +40.3 | grows (complete) |
| 265 | 2 | 50 ns | 2310 → 4093; 2199 → 3836 | +37.2; +35.1 | grows |
| 270 | 2 | 50 ns | 2225 → 2758; 2053 → 2417 | +9.2; +10.6 | grows |
| 271 | 2 | 100 ns | 2289 → 2036; 2255 → 2388 | −0.5; +1.3 | straddles (coexistence) |
| 272 | 2 | 100 ns | 2110 → 1405; 2121 → 817 | −7.0; −12.4 | melts |
| 273 | 2 | 100 ns | 2062 → 163; 2115 → 167 | −21.9; −22.3 | melts (≈ complete) |
| 274 | 2 | 100 ns | 2104 → 165; 2098 → 163 | −22.4; −25.3 | melts (≈ complete) |
| 275 | 2 | 50 ns | 2073 → 157; 2087 → 157 | −50.9; −47.3 | melts |
| 280 | 1 | 50 ns | 1759 → 145 | −20.5 | melts |

(≈ 150 "ice-like" molecules remain in a fully melted box: the CHILL+ interfacial-ice baseline of liquid water.)
`collect_coex.py` flags 271 K as "inconsistent" only because one seed grows and the other melts — the expected
signature at coexistence. Linear fit of the seed-mean rate at 270/271/272 K (+9.9, +0.4, −9.7 /ns) crosses zero at
271.02 K; T* = 271.0 ± 0.5 K is quoted (half the 1 K grid). Literature: 270 ± 3 K (Conde et al. 2017), 272.2 K
(Abascal et al. 2005).

## Caveats / open

- One cell size (4096 molecules, lateral 3.6 × 3.1 nm) and one face (basal); plan §9.2 asks for a second size and
  a second crystal face to bound systematic errors. The ± 0.5 K is statistical/grid resolution only.
- This T* is the DiffTTC target (`../../cg_model_m3md` on XEC: anchor Δμ_θ0(T*) = −1.0782 ± 0.0143 kJ/mol/bead).

## Reproduce

```bash
sbatch submit_smoke.sbatch                                        # 50 ps pipeline check (cpudebug, 4 CPUs)
P=$(sbatch --parsable submit_prep.sbatch); sbatch --dependency=afterok:$P submit_run.sbatch            # 260-280 K, 50 ns
P=$(sbatch --parsable submit_prep_fine.sbatch); sbatch --dependency=afterok:$P submit_run_fine_a.sbatch  # 271-273 K, 100 ns
sbatch --dependency=afterok:$P submit_run_fine_b.sbatch                                                 # 274 K, 100 ns
python analysis/collect_coex.py
```
