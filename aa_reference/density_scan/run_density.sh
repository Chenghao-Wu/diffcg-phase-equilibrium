#!/bin/bash
# usage: run_density.sh PHASE TEMP      (PHASE = liq | ice)
# 1-bar density of TIP4P/Ice: EM -> NPT eq -> NPT prod (10 ns) -> density.json (mean, 10-block SE).
#   liq: 1000 molecules from the equilibrated 300 K liquid (runs/tip4pice/liq/T300/npt.gro), isotropic C-rescale, eq 4 ns
#   ice: 1024 molecules, ice Ih (ice_ref/configs/ice_ih_p0.gro, c || z), semi-isotropic C-rescale, eq 2 ns
# Physics identical to ice_ref/ (PME, 0.9 nm cut-offs, DispCorr EnerPres, v-rescale). Restartable.
set -euo pipefail
PHASE=$1; TEMP=$2
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
AA=$(dirname "$ROOT")
DIR=${RUN_DIR:-$ROOT/runs/$PHASE/T$TEMP}
mkdir -p "$DIR" && cd "$DIR"
NTOMP=${SLURM_CPUS_PER_TASK:-8}
PY=${PY:-/gpfs/work/che/zhenghaowu/miniconda3/bin/python3}
if command -v gmx >/dev/null 2>&1; then GMX=gmx; else GMX=gmx_mpi; fi
if [ "$PHASE" = liq ]; then
  TOP=$AA/topol_liq_tip4pice.top; START=$AA/runs/tip4pice/liq/T300/npt.gro; NSTEPS_EQ=${NSTEPS_EQ:-2000000}
else
  TOP=$AA/ice_ref/topol.top; START=$AA/ice_ref/configs/ice_ih_p0.gro; NSTEPS_EQ=${NSTEPS_EQ:-1000000}
fi
NSTEPS_PROD=${NSTEPS_PROD:-5000000}
SEED=$((300000 + 10 * TEMP)); [ "$PHASE" = ice ] && SEED=$((SEED + 5))

done_md() { [ -s "$1.gro" ] && grep -q "Finished mdrun" "$1.log" 2>/dev/null; }
mkmdp() { sed -e "s/@REF_T@/$TEMP/g" -e "s/@SEED@/$2/g" -e "s/@NSTEPS@/$3/g" "$ROOT/mdp/$1.mdp" > "$4"; }
log() { echo "$(date '+%F %T') $*" | tee -a provenance.txt; }
[ -s provenance.txt ] || { log "$PHASE T$TEMP | start $START | top $TOP | host $(hostname) | job ${SLURM_JOB_ID:-none}";
                           log "$($GMX --version 2>/dev/null | grep -m1 'GROMACS version') | ntomp $NTOMP | nsteps eq/prod $NSTEPS_EQ/$NSTEPS_PROD | seeds $((SEED+1))/$((SEED+2))"; }

if ! done_md em; then
  cp "$START" box.gro; mkmdp em 0 0 em.mdp
  $GMX grompp -f em.mdp -c box.gro -p "$TOP" -o em.tpr -maxwarn 0
  $GMX mdrun -deffnm em -ntomp "$NTOMP"; log "EM done"
fi
if ! done_md npt_eq; then
  mkmdp ${PHASE}_npt_eq $((SEED + 1)) "$NSTEPS_EQ" npt_eq.mdp
  [ -s npt_eq.tpr ] || $GMX grompp -f npt_eq.mdp -c em.gro -p "$TOP" -o npt_eq.tpr -maxwarn 0
  $GMX mdrun -deffnm npt_eq -ntomp "$NTOMP" -cpi npt_eq.cpt; log "NPT eq done"
fi
if ! done_md npt; then
  mkmdp ${PHASE}_npt_prod $((SEED + 2)) "$NSTEPS_PROD" npt.mdp
  [ -s npt.tpr ] || $GMX grompp -f npt.mdp -c npt_eq.gro -t npt_eq.cpt -p "$TOP" -o npt.tpr -maxwarn 0
  $GMX mdrun -deffnm npt -ntomp "$NTOMP" -cpi npt.cpt; log "NPT prod done"
fi
printf "Density\nVolume\nTemperature\nPressure\nPotential\n\n" | $GMX energy -f npt.edr -o npt_energy.xvg > npt_energy.txt 2>&1
$PY - "$PHASE" "$TEMP" <<'EOF'
import json, sys
import numpy as np
phase, T = sys.argv[1], float(sys.argv[2])
lab, rows = [], []
for line in open('npt_energy.xvg'):
    if line.startswith('@ s') and 'legend' in line:
        lab.append(line.split('"')[1])
    elif line.strip() and line[0] not in '#@':
        rows.append([float(x) for x in line.split()])
d = np.array(rows); col = {k: i + 1 for i, k in enumerate(lab)}
out = {'phase': phase, 'T': T, 'length_ps': float(d[-1, 0] - d[0, 0])}
for k in ('Density', 'Temperature', 'Pressure', 'Potential', 'Volume'):
    x = d[:, col[k]]; b = np.array_split(x, 10)
    out[k] = float(x.mean()); out[k + '_se'] = float(np.std([bb.mean() for bb in b], ddof=1) / np.sqrt(10))
    out[k + '_drift_first_last_block'] = float(b[-1].mean() - b[0].mean())
json.dump(out, open('density.json', 'w'), indent=1)
print(json.dumps({k: round(v, 3) if isinstance(v, float) else v for k, v in out.items()}))
EOF
log "density.json written"
