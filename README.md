# DiffCG-water

Code and data for

> Z. Wu, *Differentiable Coarse-Graining of Phase Equilibria: Learning a Crystallizable Water Model*, ChemRxiv
> (2026). DOI: [10.26434/chemrxiv.15012906/v1](https://doi.org/10.26434/chemrxiv.15012906/v1)

A one-bead coarse-grained (CG) model of TIP4P/Ice water, with one bead per molecule at the oxygen site and a
many-body neural-network potential (DPA4C descriptor, cutoff 0.6 nm). The potential is trained with differentiable
coarse-graining (DiffCG) in two stages:

1. **STR**: multistate structural training on the mapped radial distribution functions and pressures of ice Ih at
   255 K and liquid water at 300 K.
2. **STR+FE**: refinement of STR with an additional phase-equilibrium objective, the ice–liquid chemical-potential
   difference at the reference melting temperature T* = 271.0 K, while the structural and pressure objectives are
   retained (pressure weight γ_P = 10⁻⁶).

| | STR | STR+FE | TIP4P/Ice |
|---|---|---|---|
| Melting temperature, direct coexistence at 1 bar (K) | 208.5 ± 0.5 | 270.06 ± 0.29 | 271.0 ± 0.5 |
| Enthalpy of fusion (kJ/mol) | 3.46 | 4.63 | 5.14 |

## Model labels

Directory and script names use the internal labels of the project. They correspond to the models of the paper as
follows (all directories under `cg_model_m3md/output/`):

| Paper | Internal | Training output | Job script (`cg_model_m3md/multistate/`) |
|---|---|---|---|
| STR | B | `ms_ice255_liq300_rc0.6_c128_nr24_lr5e-3/` | `prod.sh` |
| STR-cont | B-cont | `diffttc_Bcont_s11/` | `diffttc_Bcont.sh` |
| FE | C | `diffttc_C_s11/` | `diffttc_C.sh` |
| STR+FE | Dp6 | `diffttc_Dp6_s11/` | `diffttc_Dp6.sh` |
| STR+FE-wP (SI) | D | `diffttc_D_s11/` | `diffttc_D.sh` |
| Cutoff 1.0 nm variant of STR (SI) | — | `ms_ice255_liq300_rc1.0_c128_nr24_lr5e-3/` | `prod_rc1.0.sh` |

The final parameters are `multistate_difftre_params.pkl` (STR) and `diffttc_params.pkl` (refined models), each with
the `descriptor_stats.npz` of its run directory. `history.txt` holds the training history.

## Layout

| Path | Contents |
|---|---|
| `aa_reference/ice_ref`, `aa_reference/liq_ref` | TIP4P/Ice reference simulations of ice Ih and liquid water: GROMACS inputs, Slurm scripts, post-processing and the mapped structural targets (`targets/*_osite.npz`) |
| `aa_reference/coex_ref` | Direct-coexistence determination of the reference melting temperature T* (`runs/SUMMARY.md`); `ice_slab_osite.npz` is the ice block used for the CG coexistence slabs |
| `aa_reference/density_scan` | Additional 1-bar density scan of TIP4P/Ice versus temperature (not used in the paper) |
| `cg_model_m3md/*.py` | CG potential (`dpa4c_m3md.py`, `dpa4c_energy.py`), structural training (`train_multistate_m3md.py`), phase-equilibrium refinement (`train_diffttc_m3md.py`, `diffttc_core.py`), simulation and validation (`npt_m3md.py`, `npt_validate_m3md.py`, `coex_cg_m3md.py`), analysis (`g5_analysis.py`) and tests |
| `cg_model_m3md/multistate/` | Slurm job scripts for every stage |
| `cg_model_m3md/output/` | Training histories, final parameters and all validation results (see below) |
| `environment/` | Software versions and hardware (`ENVIRONMENT.txt`) and the frozen Python environment (`requirements-freeze.txt`) |

Validation results in `cg_model_m3md/output/`:

| Directory | Contents |
|---|---|
| `validate_ms_rc0.6/`, `npt_ms_rc0.6/` | Constant-volume and constant-pressure validation of STR |
| `coexcg_ms_rc0.6/` | Direct coexistence of STR (melting temperature T_m⁰) |
| `dh_ms_rc0.6/` | Enthalpy differences of STR and the free-energy anchor (`anchor_final.json`) |
| `cells_T271_s11/` | Fixed ice and liquid cells at T* used in the refinement |
| `diffttc_tests*/`, `diffttc_t3_*/` | Verification of the free-energy estimators |
| `g4_npt_struct_*/`, `g5_npt_struct_Dp6/` | Independent constant-pressure simulations of all models (structure and density) |
| `g4trial_coex_*/`, `g4_coex_D_final/` | Single-seed direct-coexistence scans |
| `g5_coex_Dp6_s2/`, `g5_coex_Dp6_s3/` | Two-seed direct-coexistence scan of STR+FE |
| `g5_thermo_Dp6/` | Bulk simulations of STR+FE at 250–290 K (enthalpy and volume of fusion, held-out thermodynamics) |
| `g5_Dp6/` | Analysis summary of the STR+FE validation |
| `density_vs_T/`, `rho_scan_*/` | Additional 1-bar density scans of STR and STR+FE (not used in the paper) |

Atomistic trajectories and intermediate training checkpoints are not included.

## Reproducing the results

Environment: Python 3.11 with `environment/requirements-freeze.txt` (JAX with CUDA, optax, flax and chemtrain 0.3.0,
which provides `jax_md_mod`). The CG simulations use the JAX molecular-dynamics engine m3md, which is not included in
this repository. With its `src/` directory available, set

```bash
export PYTHONPATH=/path/to/m3md/src:$PWD/cg_model_m3md
```

and run everything from `cg_model_m3md/`. The job scripts contain the paths of the original cluster; edit the
`cd`, `PY` and `PYTHONPATH` lines of `multistate/common.sh` (and the `#SBATCH` log paths) before use. All GPU work
used one NVIDIA RTX 4090 per job in single precision.

| Stage | Job script(s) | Output |
|---|---|---|
| Atomistic references | `aa_reference/*/submit*.sbatch` (GROMACS 2023.2) | `aa_reference/*/targets`, `aa_reference/coex_ref/runs` |
| STR | `multistate/prod.sh` | `output/ms_ice255_liq300_rc0.6_c128_nr24_lr5e-3/` |
| Validation of STR | `multistate/validate_rc0.6.sh`, `npt_rc0.6.sh`, `coex_cg_rc0.6.sh` | `validate_ms_rc0.6/`, `npt_ms_rc0.6/`, `coexcg_ms_rc0.6/` |
| Anchor and phase cells | `multistate/dh_rc0.6.sh`, `cells_T271.sh` | `dh_ms_rc0.6/`, `cells_T271_s11/` |
| Estimator tests | `multistate/test_diffttc*.sh`, `t3_*.sh` | `diffttc_tests*/`, `diffttc_t3_*/` |
| Refinements | `multistate/diffttc_{Dp6,D,C,Bcont}.sh` with `diffttc_common.sh` | `output/diffttc_*_s11/` |
| Structure and density of all models | `multistate/npt_struct.sh`, `npt_g4trial*.sh` | `g4_npt_struct_*/`, `g5_npt_struct_Dp6/`, `g4trial_npt_*/` |
| Direct coexistence | `multistate/coex_cg_model.sh`, `g5_coex.sh` (seeds 2 and 3, 268–273 K) | `g4trial_coex_*/`, `g4_coex_D_final/`, `g5_coex_Dp6_s*/` |
| Held-out thermodynamics | `multistate/g5_thermo_Dp6.sh` | `g5_thermo_Dp6/` |
| Analysis | `python g5_analysis.py --coex output/g5_coex_Dp6_s2 output/g5_coex_Dp6_s3 --thermo output/g5_thermo_Dp6 --run output/diffttc_Dp6_s11 --out output/g5_Dp6` | `g5_Dp6/` |

The validation runs need only a parameter file and the `descriptor_stats.npz` of the run directory, so every
validation can be repeated from the committed parameters without retraining. Single-precision GPU sums are not
bit-reproducible: repeated runs agree statistically, not bitwise.

## Citation

If you use this code or data, please cite:

```bibtex
@article{Wu2026DiffCGPhase,
  title   = {Differentiable Coarse-Graining of Phase Equilibria: Learning a Crystallizable Water Model},
  author  = {Wu, Zhenghao},
  journal = {ChemRxiv},
  year    = {2026},
  doi     = {10.26434/chemrxiv.15012906/v1}
}
```
