#!/bin/bash
# usage: run_coex.sh prep T          -> runs/T<T>/prep: ice block NPT 1 ns, liquid block (melt 400 K, NPzT 1 ns), stack, EM
#        run_coex.sh run  T SEED     -> runs/T<T>/s<SEED>: NVT 20 ps start, NP_xy,P_zT production, energies + analysis
# Restartable: finished stages are skipped; mdrun resumes from .cpt.
set -euo pipefail
STAGE=$1; T=$2; SEED=${3:-1}
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
NTOMP=${SLURM_CPUS_PER_TASK:-8}
PY=${PY:-/gpfs/work/che/zhenghaowu/miniconda3/bin/python3}
if command -v gmx >/dev/null 2>&1; then GMX=gmx; else GMX=gmx_mpi; fi
NS_ICE=${NS_ICE:-500000}; NS_MELT=${NS_MELT:-50000}; NS_LIQ=${NS_LIQ:-500000}
NS_EQ=${NS_EQ:-10000}; NS_PROD=${NS_PROD:-25000000}      # 20 ps; 50 ns
NSTXTC=${NSTXTC:-25000}; SKIP_PS=${SKIP_PS:-1000}         # frames every 50 ps; analysis skips 1 ns
MAXWARN=${MAXWARN:-0}
done_md() { [ -s "$1.gro" ] && grep -q "Finished mdrun" "$1.log" 2>/dev/null; }
mkmdp() { sed -e "s/@REF_T@/$T/g" -e "s/@SEED@/$2/g" -e "s/@NSTEPS@/$3/g" -e "s/@NSTXTC@/$NSTXTC/g" "$ROOT/mdp/$1.mdp" > "$4"; }
log() { echo "$(date '+%F %T') $*" | tee -a provenance.txt; }
md() {  # name template seed nsteps conf topol [cpt]
  local name=$1 tmpl=$2 seed=$3 nsteps=$4 conf=$5 top=$6 cpt=${7:-}
  done_md "$name" && return 0
  mkmdp "$tmpl" "$seed" "$nsteps" "$name.mdp"
  [ -s "$name.tpr" ] || $GMX grompp -f "$name.mdp" -c "$conf" ${cpt:+-t "$cpt"} -p "$top" -o "$name.tpr" -maxwarn "$MAXWARN"
  $GMX mdrun -deffnm "$name" -ntomp "$NTOMP" -cpi "$name.cpt"
  log "$name done (seed $seed, $nsteps steps)"
}

if [ "$STAGE" = prep ]; then
  D=${RUNS_DIR:-$ROOT/runs}/T$T/prep; mkdir -p "$D" && cd "$D"
  cp -n "$ROOT"/tip4pice.itp "$ROOT"/topol_2048.top "$ROOT"/topol_4096.top .
  [ -s provenance.txt ] || log "prep T$T | $($GMX --version 2>/dev/null | grep -m1 'GROMACS version') | host $(hostname) job ${SLURM_JOB_ID:-none}"
  md ice_em em 0 0 "$ROOT/configs/ice_slab.gro" topol_2048.top
  md ice_npt ice_npt $((7000 + T)) "$NS_ICE" ice_em.gro topol_2048.top
  md liq_melt melt_nvt $((8000 + T)) "$NS_MELT" ice_npt.gro topol_2048.top
  md liq_npzt liq_npzt $((9000 + T)) "$NS_LIQ" liq_melt.gro topol_2048.top
  [ -s coex_init.gro ] || $PY "$ROOT/tools/stack_slab.py" ice_npt.gro liq_npzt.gro coex_init.gro | tee -a provenance.txt
  md coex_em em 0 0 coex_init.gro topol_4096.top
  $PY "$ROOT/analysis/analyze_coex.py" --gro ice_npt.gro liq_npzt.gro coex_em.gro | tee -a provenance.txt
else
  P=${RUNS_DIR:-$ROOT/runs}/T$T/prep; D=${RUNS_DIR:-$ROOT/runs}/T$T/s$SEED; mkdir -p "$D" && cd "$D"
  cp -n "$ROOT"/tip4pice.itp "$ROOT"/topol_4096.top .
  [ -s provenance.txt ] || log "run T$T seed $SEED | from $P/coex_em.gro | host $(hostname) job ${SLURM_JOB_ID:-none}"
  md coex_eq coex_eq $((100 * SEED + T)) "$NS_EQ" "$P/coex_em.gro" topol_4096.top
  md coex_npt coex_npt $((100 * SEED + T + 50)) "$NS_PROD" coex_eq.gro topol_4096.top coex_eq.cpt
  printf "Potential\nBox-X\nBox-Y\nBox-Z\nDensity\nTemperature\nPres-XX\nPres-YY\nPres-ZZ\nPressure\n\n" \
    | $GMX energy -f coex_npt.edr -o coex_energy.xvg > coex_energy.txt 2>&1
  $PY "$ROOT/analysis/analyze_coex.py" --dir . --temp "$T" --seed "$SEED" --skip_ps "$SKIP_PS" | tee -a provenance.txt
fi
