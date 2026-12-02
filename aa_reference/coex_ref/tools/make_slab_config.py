#!/usr/bin/env python3
"""Ice Ih block for basal-plane direct coexistence: GenIce2 '1h' rep 4 8 4 (8 cells along c), proton-
disordered (depol strict), rotated so c || z (basal plane = xy, interface normal = z) with the in-plane ratio
set to 2/sqrt(3); same generator, rotation and ice-rule checks as aa_reference/ice_ref/tools/make_configs.py.

    python tools/make_slab_config.py --genice $(which genice2) --seed 201
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent / 'ice_ref' / 'tools'))
from make_configs import read_gro, orient, validate  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--genice', required=True)
ap.add_argument('--seed', type=int, default=201)
ap.add_argument('--rep', type=int, nargs=3, default=[4, 8, 4], help='GenIce frame: x || a*sqrt3, y || c, z || 2a')
a = ap.parse_args()
cmd = [a.genice, '1h', '--rep', *map(str, a.rep), '--seed', str(a.seed), '--depol', 'strict', '--water', 'tip4p',
       '--format', 'gromacs']
tmp = ROOT / 'configs' / '_raw.gro'
tmp.write_text(subprocess.run(cmd, capture_output=True, text=True, check=True).stdout)
names, x, box = read_gro(tmp)
tmp.unlink()
assert all(names[i:i + 4] == ['OW', 'HW1', 'HW2', 'MW'] for i in range(0, len(names), 4))
x, box, ratio0 = orient(x, box)
info, _ = validate(x, box)
out = ROOT / 'configs' / 'ice_slab.gro'
lines = [f'TIP4P/Ice ice Ih basal slab block: GenIce2 1h rep {" ".join(map(str, a.rep))} seed {a.seed} depol strict, c || z',
         f'{len(x):5d}']
for i in range(len(x)):
    lines.append(f'{i // 4 + 1:5d}{"SOL":<5s}{names[i]:>5s}{(i + 1) % 100000:5d}{x[i, 0]:8.3f}{x[i, 1]:8.3f}{x[i, 2]:8.3f}')
lines.append(f'{box[0]:10.5f}{box[1]:10.5f}{box[2]:10.5f}')
out.write_text('\n'.join(lines) + '\n')
info.update(seed=a.seed, rep_genice_frame=a.rep, command=' '.join(['genice2'] + cmd[1:]), genice_inplane_ratio=ratio0,
            orientation='x || 2a, y || a*sqrt(3), z || c (basal interface normal = z)')
(ROOT / 'configs' / 'ice_slab_manifest.json').write_text(json.dumps(info, indent=1))
print(json.dumps({k: info[k] for k in ('n_molecules', 'box_nm', 'ice_rules_ok', 'cell_dipole_over_N_mu', 'r_nn_OO_nm')}))
