# TIP4P/Ice ice Ih reference for CG training (O-site-mapped)

Atomistic crystal reference for the DiffTTC CG-water study
(`DiffTTC_Coarse_Grained_Water_Research_Plan.md`, §3.1, §3.2, §4, §5.1, §10).
Self-contained: the older `aa_reference/` runs (O-site bead, ice at 200–240 K, one proton
arrangement, Parrinello–Rahman cells with NVT offsets of −240 to −626 bar) are left untouched
and are **not** inputs here.

**CG map: one bead per molecule on the oxygen site (`o-site-v1`).** Decided by the user on 2026-10-05,
consistent with the September decision (`agent.md`) and the existing O–O liquid targets. This is a
deliberate deviation from plan §3.2, which specifies the centre of mass. Phase thermodynamics (Δμ, the
DiffTTC target) and the mean pressure do not depend on the map; the structural targets do (O-site and COM
g(r) of ice differ by up to 0.08). A force-matching comparator (plan experiment E) would need a force map
consistent with the O-site map rather than the net molecular force, and the momentum-consistent bead mass
would be m_O = 15.9994 (the trainer uses 18.0154, which only affects dynamics, not configurational
targets). A COM-mapped set built first, from the same trajectories, is kept in `targets/com_archive/`.
Liquid and ice targets must use the same map.

## What differs from `aa_reference/` and why

| item | `aa_reference/` (Sep 2025) | `ice_ref/` (this) | plan section |
|---|---|---|---|
| CG map | bead on O | bead on O (`o-site-v1`); COM (`com-v1`) set archived | §3.2 (deviation, see above) |
| ice temperatures | 200, 220, 240 K | T* −15 … +10 K with T* = 270 K (provisional) | §4 |
| proton disorder | one GenIce2 configuration | 3 independent GenIce2 configurations, zero net polarization | §3.1, §4 |
| barostat | Parrinello–Rahman aniso, τ_p 5 ps, started from EM; NVT started from the last NPT frame | C-rescale semi-isotropic (basal plane xy, c axis z), τ_p 2 ps; NVT started from the NPT frame closest to the mean cell | §6.2, §10 |
| targets | O–O g(r) (raw histogram), pressure | O–O g(r) in the trainer's kernel, chemtrain ADF, pressure + tensor, density, enthalpy, q, CN, CHILL+, per-frame O coordinates | §4, §5.1 |

## Reference implementation (record of the physics that defines the target)

- Model: TIP4P/Ice (Abascal et al., JCP 122, 234511 (2005)), `tip4pice.itp`: rigid (SETTLE,
  d_OH 0.09572 nm, d_HH 0.15139 nm), massless M site as `virtual_sites3` a = b = 0.134583
  (d_OM = 0.01577 nm), q_H = +0.5897 e, σ_O = 0.31668 nm, ε_O = 0.8822 kJ/mol; masses O 15.9994, H 1.008.
- Engine: GROMACS 2023.2 (`module load gromacs/2023.2-gcc-9.5.0-jzxesel`, `gmx_mpi`), single rank, 8 OpenMP threads.
- Non-bonded: Verlet buffer tolerance 0.005; PME r_c 0.9 nm, Fourier spacing 0.12 nm, order 4,
  ewald-rtol 1e-5; LJ cut-off 0.9 nm with potential shift; `DispCorr = EnerPres`.
  Identical to the TIP4P/Ice liquid runs in `aa_reference/` (their defaults are written out explicitly).
- Integration: leap-frog, dt 2 fs; v-rescale thermostat τ_T 0.5 ps.
- Pressure: 1 bar, C-rescale (stochastic cell rescaling, correct NPT ensemble), **semi-isotropic**:
  x and y (basal plane) scaled together, z (c axis) independently; τ_p 2 ps, compressibility 1e-5 bar⁻¹.
  Hexagonal ice is transversely isotropic, so this is the symmetry-adapted coupling. Fully anisotropic
  C-rescale is not available in GROMACS 2023.2 or 2025.1 (grompp: "not supported yet"); Parrinello–Rahman
  was avoided because the old `aa_reference` ice cells drifted by up to 0.3 % between 1-ns blocks and
  ended the NPT run in a strongly distorted cell. Residual stress is checked via the NVT pressure tensor.
- Cell: GenIce2 `1h --rep 4 4 4`, 1024 molecules, orthorhombic, rotated so that x ∥ 2a, y ∥ a√3,
  z ∥ c (≈ 3.61 × 3.13 × 2.94 nm); in-plane ratio x/y = 2/√3 exactly (GenIce2's lattice is off by 4e-4,
  which semi-isotropic coupling would otherwise freeze in as ~±15 bar of in-plane stress).

## Proton-disordered configurations (`configs/`, `tools/make_configs.py`)

`genice2 1h --rep 4 4 4 --seed {101,102,103} --depol strict --water tip4p --format gromacs`
(GenIce2 2.2.13.3). Checked for each: Bernal–Fowler rules (2048 bonds, exactly one H per O–O bond,
two donors per O); TIP4P/Ice cell dipole |M|/(Nμ) ≈ 7e-4 (less than one molecular dipole for the
cell); pairwise fraction of molecules with identical orientation 0.15–0.16 (independent random
arrangements give 1/6). The cell is then rotated (proper cyclic axis permutation, c → z) and the
in-plane ratio set to 2/√3 with rigid molecules. Details: `configs/genice_manifest.json`.

## State grid (T* = 270 K provisional; measured T* = 271.0 ± 0.5 K)

The grid was anchored to the literature TIP4P/Ice melting point (≈ 270 K; 272.2 K in the original paper)
before this implementation's own value existed; every target records `t_star_provisional` = 270.
**Measured 2026-10-07** by basal-plane direct coexistence with the identical physics block
(`../coex_ref/README.md`): **T* = 271.0 ± 0.5 K** (270 K grows in two seeds, 272 K melts in two, 271 K straddles).
The 1 K shift is below the plan's 3 K re-run threshold, so the targets stand (255 K = T* − 16 K); only the
role labels are offset by 1 K.

| T (K) | T − T* | role (plan §4) |
|---|---|---|
| 255 | −15 | training: stable ice structure |
| 260 | −10 | held-out: free-energy transfer |
| 265 | −5 | held-out: intermediate-temperature structure |
| 270 | 0 | retention, density, DiffTTC sampling at T* |
| 275 | +5 | held-out: free-energy transfer (superheated, metastable bulk ice) |
| 280 | +10 | held-out: free-energy transfer (superheated, metastable bulk ice) |

Every temperature is run with all 3 preparations (18 runs).

## Protocol (`run_state.sh PREP TEMP`, array `submit.sbatch`)

1. Steepest-descent minimisation.
2. NPT equilibration 2 ns (new velocities, seed recorded).
3. NPT production 10 ns: density, enthalpy, potential energy, mean cell (energies every 0.2 ps,
   frames every 10 ps).
4. NVT start: the NPT frame whose cell is closest to the mean cell; molecules translated rigidly
   with their COM to the mean cell (`tools/pick_nvt_start.py`).
5. NVT production 11 ns at the mean cell, all atoms every 1 ps; the first 1 ns is discarded
   (`DISCARD_PS`), leaving 10 000 frames.
6. `postprocess/analyze_run.py --map o`: bead mapping and observables, 10 × 1 ns block errors
   (`MAP=com` selects the centre of mass; `submit_analysis.sbatch [o|com]` re-analyses finished runs
   without new MD).

Seeds: `SEED = 100000·(PREP+1) + 10·T`; NPT-eq/NPT/NVT use SEED+1/+2/+3 (gen-seed and ld-seed).
Each run directory has `provenance.txt` (host, job, GROMACS version, seeds, lengths, chosen NVT
start frame). Stages are restartable (`-cpi`); finished stages are skipped.

## Observables (fixed before any model comparison)

All on the selected bead (O site for the delivered targets) unless stated (`postprocess/analyze_run.py`
docstring is the definition):

- `rdf`: bead g(r) in the **trainer's own discretisation and kernel** (`cg_model` `frame_rdf` =
  chemtrain `init_rdf`: 300 bins on [0, 1.0] nm, per-pair Gaussian σ = bin width, normalised by N/V),
  built from a 0.0002 nm pair histogram (agrees with a direct port of `frame_rdf` to < 0.5 %). The DiffTRe
  loss compares a smoothed prediction with this target, so smoothing the target identically makes the
  atomistic g(r) itself the minimiser; a raw-histogram target would push the CG model to over-sharpen the
  narrow ice peaks. Rebuild with `assemble_targets.py --rdf_cut --rdf_nbins` if the trainer changes.
- `rdf_hist`: bead g(r), hard histogram 0–1.2 nm, dr 0.002 nm, N(N−1)/V (literature-comparable).
  `rdf_hist_o` and `rdf_hist_com`: the same for both maps, for comparison.
- `adf`: chemtrain `init_adf_nbrs` definition — angle at the centre bead for neighbour pairs with
  both distances < r_outer, Gaussian kernel σ = π/150 at the 150 chemtrain bin centres,
  trapezoid-normalised. `adf` = r_outer 0.318 nm (chemtrain default); `adf_r0335` = 0.335 nm.
- `q_mean`, `q_hist`: Errington–Debenedetti tetrahedral order over the 4 nearest beads.
- `cn_hist`: neighbours within 0.335 nm.
- `chill_frac_o`, `chill_frac_com`: CHILL+ fractions (hexagonal, cubic, interfacial ice, clathrate,
  interfacial clathrate, liquid) on O and on COM beads, every 10 ps. On ideal Ih / Ic test
  crystals the implementation returns 100 % hexagonal / 100 % cubic.
- Thermodynamics: NVT ⟨P⟩ and ⟨P_xx⟩, ⟨P_yy⟩, ⟨P_zz⟩ (bar); NPT ρ (kg/m³), H and U per molecule
  (kJ/mol; H is GROMACS `Enthalpy` = E_kin + E_pot + PV, kinetic part cancels in phase differences at
  equal T), volume per molecule.

## Targets (`targets/`, `postprocess/assemble_targets.py`)

`targets/tip4pice_ice_T<T>_osite.npz`, one per temperature, pooled over preparations that pass the
phase gate. Keys read by `cg_model/train_*`: `rdf` (311, 2) [nm, g] (r = 0, then the 300 trainer bin
centres and 10 more beyond 1.0 nm, because the trainer's float32 centres overshoot a float64 grid ending at
0.99833 nm and its cubic interpolation does not extrapolate), `box` (3,) nm, `r_init` (1024, 3)
nm (O positions), `pressure_bar`. Also: `rdf_err`, `rdf_hist`, `rdf_hist_o`, `rdf_hist_com`, `adf` (150, 2)
[rad, P], `adf_err`, `adf_r0335`, `pressure_tensor_bar`, `density_npt_kg_m3`, `enthalpy_npt_kj_mol`, `epot_*`, `q_*`,
`cn_hist`, `chill_frac_*`, `box_preps`, `r_init_preps`, `role`, `t_star_provisional`, `mapping`.
Uncertainty of a pooled mean = max(between-preparation SE, pooled 1-ns-block SE).

Use with the existing trainer: `--data_dir <...>/ice_ref/targets --statepoint tip4pice_ice_T255_osite`.
`targets/com_archive/tip4pice_ice_T<T>_com.npz` hold the same targets for the COM map (not for training
alongside O-site liquid targets).

Per-run data stay in `runs/p<k>/T<T>/`: `analysis_o.npz` / `analysis.npz` (block-resolved observables,
O-site / COM), `o_frames.npz` / `com_frames.npz` (bead coordinates every 10 ps, float32), `nvt.xtc` (all
atoms, 1 ps), energies.

Gates: a preparation enters a pooled target only if its O-based CHILL+ ice-like fraction stays
≥ 0.90 in every sampled frame. Mean pressure deviations from 1 bar or tensor anisotropy above
50 bar are flagged in `targets/SUMMARY.md`; the pressure target is always the measured NVT mean.

## Results (2026-10-05: MD array 3005424, 18/18 runs, 1.2–1.6 h each; O-site analysis array 3005850)

Pooled over the three preparations (`targets/SUMMARY.md`; ± = pooled SE):

| T (K) | ρ NPT (kg/m³) | H NPT (kJ/mol) | U NVT (kJ/mol) | ⟨P⟩ NVT (bar) | P_xx / P_yy / P_zz (bar) | q (O-site) |
|---|---|---|---|---|---|---|
| 255 | 907.83 ± 0.03 | −55.331 | −61.696 | −2.1 ± 1.9 | −18 / 6 / 6 | 0.952 |
| 260 | 907.14 ± 0.04 | −55.043 | −61.529 | −4.9 ± 3.3 | −13 / 3 / −5 | 0.951 |
| 265 | 906.42 ± 0.04 | −54.749 | −61.366 | 2.8 ± 4.0 | −9 / 18 / 0 | 0.950 |
| 270 | 905.71 ± 0.04 | −54.457 | −61.197 | −2.3 ± 2.7 | −11 / 10 / −6 | 0.949 |
| 275 | 905.02 ± 0.05 | −54.165 | −61.026 | −0.4 ± 4.5 | −12 / 13 / −2 | 0.948 |
| 280 | 904.31 ± 0.03 | −53.865 | −60.857 | 5.5 ± 4.9 | −12 / 14 / 14 | 0.946 |

- Phase identity: all 18 runs pass the gate (lowest ice-like fraction anywhere 0.984, p1/275 K; ≥ 99 %
  hexagonal on average). No drift in the superheated states either: ice-like fraction ≥ 0.997 in both the
  first and last 2 ns of every run, |ΔU| ≤ 0.017 kJ/mol between them, and g(r) of the first and last 1-ns
  blocks agree to within 0.03 (block noise).
- Cell at 1 bar: per-run NVT ⟨P⟩ lies between −10 and +15 bar (SE 2–5 bar), compared with −240 to −626 bar
  for the old `aa_reference` ice cells. The three preparations agree to 0.1 kg/m³ in density and 0.01 kJ/mol
  in energy. The 270 K density (905.7 kg/m³) matches the literature TIP4P/Ice ice Ih value near T_m (≈ 906).
- Residual stress: c axis |P_zz − ⟨P⟩| ≤ 22 bar. In the basal plane P_xx and P_yy split by ±20–55 bar with
  a sign set by the preparation (p1 opposite to p0 and p2) and independent of T. This is the finite-cell
  anisotropy of each proton arrangement, which the symmetry-adapted semi-isotropic coupling cannot relax;
  it corresponds to an in-plane strain ≤ 6e-4 and largely cancels on pooling (pooled split ≤ 18 bar).
  One preparation exceeds the 50 bar flag (p2/275 K, 54 bar); it is flagged and kept.
- Target conventions matter at the level of the training signal: at 255 K the O–O first peak is 4.98 with
  the trainer kernel and 5.32 as a raw histogram (6.4 %).
- O-site vs COM map (same trajectories): thermodynamic targets are identical; g_OO − g_COM reaches
  0.083 (255 K) to 0.066 (280 K) on the peak flanks while the first-peak height barely changes (4.98 vs
  4.99); the O-site ADF is ~4 % broader (peak 2.57 vs 2.68 at 108.6°); q is lower by 0.003; bead positions
  differ by 0.0065 nm (the O–COM offset of rigid TIP4P water).
- Figure: `targets/ice_reference_overview.png`.

## Reproduce

```bash
# configurations (needs genice2; already generated and committed in configs/)
python tools/make_configs.py --genice $(which genice2) --seeds 101 102 103
sbatch submit_smoke.sbatch        # 20/50/50 ps pipeline check on cpudebug, writes smoke/
sbatch submit.sbatch              # 18 runs, ~1.5 h each on 8 cores of cpu8358 (QoS 78cores: 9 at a time)
python postprocess/assemble_targets.py --map o --t_star 270   # --rdf_cut 1.0 --rdf_nbins 300 = trainer defaults
python postprocess/plot_targets.py --map o                 # targets/ice_reference_overview.png
python postprocess/assemble_targets.py --map com --out targets/com_archive   # archived COM set
```

## Open items

- Done 2026-10-07: T* = 271.0 ± 0.5 K (`../coex_ref`). Still open: the plan's second cell size and second
  crystal face for T* (§9.2 systematics).
- Liquid: O-site, trainer-kernel targets at 260, 280 and 300 K now exist in `../liq_ref/` (re-analysis of the
  existing TIP4P/Ice liquid runs, no new MD). The plan's full liquid grid (T* + 15, + 35, T*, T* − 10, T* + 5 K)
  would still need new runs with this pipeline.
