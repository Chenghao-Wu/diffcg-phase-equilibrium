#!/usr/bin/env python3
"""Collect coexistence verdicts -> runs/SUMMARY.md, runs/summary.json, runs/coex_overview.png and the T* bracket."""
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
rows = [json.loads(p.read_text()) for p in sorted(ROOT.glob('runs/T*/s*/coex_analysis.json'))]
rows.sort(key=lambda r: (r['temperature'], r['seed']))
grow = [r['temperature'] for r in rows if r['verdict'].startswith('grows')]
melt = [r['temperature'] for r in rows if r['verdict'].startswith('melts')]
lo, hi = (max(grow) if grow else None), (min(melt) if melt else None)
consistent = lo is None or hi is None or lo < hi
lines = ['| T (K) | seed | ns | n_ice start → end | dn/dt (/ns) | dU/dt (kJ/mol/ns) | ⟨P_zz⟩ (bar) | verdict |', '|' + '---|' * 8]
for r in rows:
    lines.append(f"| {r['temperature']:.0f} | {r['seed']} | {r['length_ns']:.1f} | {r['n_ice_start']:.0f} → {r['n_ice_end']:.0f} | "
                 f"{r['slope_n_ice_per_ns']:+.1f} | {r['slope_U_kJmol_per_ns']:+.1f} | {r['mean_Pzz_bar']:.0f} | {r['verdict']} |")
bracket = (f'T* bracket: highest growing T = {lo} K, lowest melting T = {hi} K'
           + ('' if consistent else '  (INCONSISTENT: a growing T above a melting T; extend runs / add seeds)'))
(ROOT / 'runs' / 'SUMMARY.md').write_text('# TIP4P/Ice basal-plane direct coexistence\n\n' + '\n'.join(lines) + f'\n\n{bracket}\n')
(ROOT / 'runs' / 'summary.json').write_text(json.dumps({'runs': rows, 'T_grow_max': lo, 'T_melt_min': hi,
                                                        'consistent': consistent}, indent=1))
fig, ax = plt.subplots(figsize=(7, 4.5))
temps = sorted({r['temperature'] for r in rows})
cmap = plt.get_cmap('coolwarm')
for r in rows:
    ts = np.load(ROOT / 'runs' / f"T{r['temperature']:.0f}" / f"s{r['seed']}" / 'coex_timeseries.npz')
    c = cmap(temps.index(r['temperature']) / max(1, len(temps) - 1))
    ax.plot(ts['t_frames_ps'] / 1000, ts['n_ice'], color=c, lw=1.2, ls='-' if r['seed'] == 1 else '--',
            label=f"{r['temperature']:.0f} K s{r['seed']}")
ax.set(xlabel='t (ns)', ylabel='ice-like molecules (CHILL+)', title='TIP4P/Ice basal ice|liquid coexistence')
ax.legend(frameon=False, fontsize=7, ncol=2)
fig.tight_layout(); fig.savefig(ROOT / 'runs' / 'coex_overview.png', dpi=130)
print('\n'.join(lines)); print(bracket)
