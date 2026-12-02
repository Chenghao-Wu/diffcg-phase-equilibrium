#!/usr/bin/env python
"""Collect CG coexistence verdicts: python collect_coex_cg.py output/coexcg_ms_rc0.6 -> SUMMARY.md, summary.json, overview.png"""
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

root = Path(sys.argv[1])
rows = sorted((json.loads(p.read_text()) for p in root.glob('T*/coex_cg.json')), key=lambda r: (r['T'], r['seed']))
grow = [r['T'] for r in rows if r['verdict'].startswith('grows')]
melt = [r['T'] for r in rows if r['verdict'].startswith('melts')]
lo, hi = (max(grow) if grow else None), (min(melt) if melt else None)
ok = lo is None or hi is None or lo < hi
lines = ['| T (K) | ns | ice beads start → end | dn/dt (/ns) | dU/dt (kJ/mol/bead/ns) | Lz start → end (nm) | P xx/yy/zz (bar) | verdict |',
         '|' + '---|' * 8]
for r in rows:
    lines.append(f"| {r['T']:.0f} | {r['length_ps'] / 1000:.1f} | {r['n_ice_start']:.0f} → {r['n_ice_end']:.0f} | "
                 f"{r['slope_n_ice_per_ns']:+.0f} | {r['slope_U_per_bead_per_ns']:+.4f} | {r['Lz_start_end'][0]:.2f} → "
                 f"{r['Lz_start_end'][1]:.2f} | {'/'.join(f'{x:.0f}' for x in r['P_axes_bar'])} | {r['verdict']} |")
bracket = f'T_m^0 bracket: highest growing T = {lo} K, lowest melting T = {hi} K' + ('' if ok else ' (INCONSISTENT)')
(root / 'SUMMARY.md').write_text('# CG direct coexistence\n\n' + '\n'.join(lines) + f'\n\n{bracket}\n')
(root / 'summary.json').write_text(json.dumps({'runs': rows, 'T_grow_max': lo, 'T_melt_min': hi, 'consistent': ok}, indent=1))
fig, ax = plt.subplots(figsize=(7, 4.5))
temps = sorted({r['T'] for r in rows}); cmap = plt.get_cmap('coolwarm')
for r in rows:
    ts = np.load(root / f"T{r['T']:.0f}" / 'coex_cg_timeseries.npz')
    ax.plot(ts['t_ps'] / 1000, ts['n_ice'], color=cmap(temps.index(r['T']) / max(1, len(temps) - 1)), lw=1.2,
            label=f"{r['T']:.0f} K")
ax.set(xlabel='t (ns)', ylabel='ice-like beads (CHILL+)', title='CG model: basal ice|liquid coexistence')
ax.legend(frameon=False, fontsize=8); fig.tight_layout(); fig.savefig(root / 'overview.png', dpi=130)
print('\n'.join(lines)); print(bracket)
