#!/bin/bash
# usage: run_state.sh PREP TEMP
#   PREP = 0,1,2 -> configs/ice_ih_p<PREP>.gro (independent GenIce2 proton arrangements)
#   TEMP = temperature / K
# EM -> NPT eq (2 ns) -> NPT prod (10 ns) -> NVT at mean cell (11 ns) -> analysis.
# Restartable: finished stages are skipped, interrupted mdrun stages resume from .cpt.
set -euo pipefail
PREP=$1; TEMP=$2
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DIR=${RUNS_DIR:-$ROOT/runs}/p$PREP/T$TEMP
mkdir -p "$DIR" && cd "$DIR"
NTOMP=${SLURM_CPUS_PER_TASK:-8}
PY=${PY:-/gpfs/work/che/zhenghaowu/miniconda3/bin/python3}
if command -v gmx >/dev/null 2>&1; then GMX=gmx; else GMX=gmx_mpi; fi
TOP=$ROOT/topol.top

# run lengths in 2 fs steps (override for smoke tests)
NSTEPS_EQ=${NSTEPS_EQ:-1000000}     # 2 ns
NSTEPS_NPT=${NSTEPS_NPT:-5000000}   # 10 ns
NSTEPS_NVT=${NSTEPS_NVT:-5500000}   # 11 ns
DISCARD_PS=${DISCARD_PS:-1000}      # NVT equilibration excluded from analysis
MAXWARN=${MAXWARN:-0}
SEED=$((100000 * (PREP + 1) + 10 * TEMP))   # stage seeds SEED+1..3, recorded below

done_md() { [ -s "$1.gro" ] && grep -q "Finished mdrun" "$1.log" 2>/dev/null; }
mkmdp() {  # template seed nsteps out
  sed -e "s/@REF_T@/$TEMP/g" -e "s/@SEED@/$2/g" -e "s/@NSTEPS@/$3/g" "$ROOT/mdp/$1.mdp" > "$4"
}
log() { echo "$(date '+%F %T') $*" | tee -a provenance.txt; }

if [ ! -s provenance.txt ]; then
  log "state p$PREP T$TEMP | config configs/ice_ih_p$PREP.gro | host $(hostname) | job ${SLURM_JOB_ID:-none}"
  log "$($GMX --version 2>/dev/null | grep -m1 'GROMACS version') | ntomp $NTOMP"
  log "nsteps eq/npt/nvt $NSTEPS_EQ/$NSTEPS_NPT/$NSTEPS_NVT | seeds $((SEED+1))/$((SEED+2))/$((SEED+3)) | discard $DISCARD_PS ps"
fi

# 1. energy minimisation
if ! done_md em; then
  cp "$ROOT/configs/ice_ih_p$PREP.gro" box.gro
  mkmdp em 0 0 em.mdp
  $GMX grompp -f em.mdp -c box.gro -p "$TOP" -o em.tpr -maxwarn "$MAXWARN"
  $GMX mdrun -deffnm em -ntomp "$NTOMP"
  log "EM done"
fi

# 2. NPT equilibration (C-rescale, anisotropic)
if ! done_md npt_eq; then
  mkmdp npt_eq $((SEED + 1)) "$NSTEPS_EQ" npt_eq.mdp
  [ -s npt_eq.tpr ] || $GMX grompp -f npt_eq.mdp -c em.gro -p "$TOP" -o npt_eq.tpr -maxwarn "$MAXWARN"
  $GMX mdrun -deffnm npt_eq -ntomp "$NTOMP" -cpi npt_eq.cpt
  log "NPT eq done"
fi

# 3. NPT production
if ! done_md npt; then
  mkmdp npt_prod $((SEED + 2)) "$NSTEPS_NPT" npt.mdp
  [ -s npt.tpr ] || $GMX grompp -f npt.mdp -c npt_eq.gro -t npt_eq.cpt -p "$TOP" -o npt.tpr -maxwarn "$MAXWARN"
  $GMX mdrun -deffnm npt -ntomp "$NTOMP" -cpi npt.cpt
  log "NPT prod done"
fi

# 4. mean cell -> NVT start: NPT frame whose cell is closest to the mean, molecules shifted rigidly
if [ ! -s nvtbox.gro ]; then
  printf "Box-X\nBox-Y\nBox-Z\nVolume\nDensity\nEnthalpy\nPotential\nPres-XX\nPres-YY\nPres-ZZ\nPressure\nTemperature\n\n" \
    | $GMX energy -f npt.edr -o npt_energy.xvg > npt_energy.txt 2>&1
  $PY "$ROOT/tools/pick_nvt_start.py" --xvg npt_energy.xvg --gro npt.gro --xtc npt.xtc --out nvtbox.gro | tee -a provenance.txt
fi

# 5. NVT production at the mean cell
if ! done_md nvt; then
  mkmdp nvt $((SEED + 3)) "$NSTEPS_NVT" nvt.mdp
  [ -s nvt.tpr ] || $GMX grompp -f nvt.mdp -c nvtbox.gro -p "$TOP" -o nvt.tpr -maxwarn "$MAXWARN"
  $GMX mdrun -deffnm nvt -ntomp "$NTOMP" -cpi nvt.cpt
  log "NVT done"
fi

# 6. energies + structural analysis (CG bead: MAP=o oxygen site [default], MAP=com centre of mass)
printf "Potential\nPres-XX\nPres-YY\nPres-ZZ\nPressure\nTemperature\n\n" \
  | $GMX energy -f nvt.edr -o nvt_energy.xvg > nvt_energy.txt 2>&1
$PY "$ROOT/postprocess/analyze_run.py" --dir . --temp "$TEMP" --prep "$PREP" --discard_ps "$DISCARD_PS" --map "${MAP:-o}"
log "analysis done"
echo "[p$PREP/T$TEMP] DONE"
