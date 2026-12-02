#!/usr/bin/env python3
"""Direct-coexistence analysis.

    analyze_coex.py --gro a.gro [b.gro ...]          CHILL+ ice-like fraction of single frames (prep checks)
    analyze_coex.py --dir RUN --temp T --seed S      time series + verdict for one coexistence run

Per run: number of ice-like molecules n_ice(t) (CHILL+ hexagonal + cubic + interfacial ice on O, every
frame of coex_npt.xtc), potential energy U(t), box length Lz(t) from coex_energy.xvg. Linear fits after the
first 1 ns. Verdict: 'grows' if n_ice rises by > DN molecules over the run and U falls; 'melts' if n_ice
falls by > DN and U rises; 'grows (complete)' / 'melts (complete)' when a phase is exhausted; else
'undecided'. Writes coex_analysis.json and coex_timeseries.npz.
"""
import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent / 'ice_ref' / 'postprocess'))
from analyze_run import chill_plus  # noqa: E402  (same CHILL+ implementation as the ice reference)

DN = 100          # molecules (~5 % of one slab)
SKIP_PS = 1000.0


def read_xvg(path):
    legends, rows = [], []
    for line in open(path):
        if line.startswith('@'):
            m = re.match(r'@ s(\d+) legend "(.*)"', line)
            if m:
                legends.append(m.group(2))
        elif line.strip() and not line.startswith('#'):
            rows.append(line.split())
    a = np.array(rows, dtype=float)
    return a[:, 0], {n: a[:, i + 1] for i, n in enumerate(legends)}


def o_positions(u, box):
    o = u.atoms.positions[0::4].astype(float) / 10.0
    return np.mod(o, box)


def frame_fraction(path):
    import MDAnalysis as mda
    u = mda.Universe(path)
    box = u.dimensions[:3] / 10.0
    return float(chill_plus(o_positions(u, box), box)[:3].sum()), len(u.atoms) // 4


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--gro', nargs='+')
    ap.add_argument('--dir')
    ap.add_argument('--temp', type=float)
    ap.add_argument('--seed', type=int)
    ap.add_argument('--skip_ps', type=float, default=SKIP_PS)
    a = ap.parse_args()
    if a.gro:
        for g in a.gro:
            f, n = frame_fraction(g)
            print(f'CHILL+ ice-like fraction {Path(g).name}: {f:.3f} ({n} molecules)')
        return
    import MDAnalysis as mda
    d = Path(a.dir)
    u = mda.Universe(str(d / 'coex_eq.gro'), str(d / 'coex_npt.xtc'))
    n_mol = len(u.atoms) // 4
    t_x, n_ice = [], []
    for ts in u.trajectory:
        box = ts.dimensions[:3] / 10.0
        t_x.append(ts.time)
        n_ice.append(chill_plus(np.mod(ts.positions[0::4].astype(float) / 10.0, box), box)[:3].sum() * n_mol)
    t_x, n_ice = np.array(t_x), np.array(n_ice)
    t_e, e = read_xvg(d / 'coex_energy.xvg')
    m_x, m_e = t_x >= t_x[0] + a.skip_ps, t_e >= t_e[0] + a.skip_ps
    ns = 1e-3

    def slope(t, y):
        return float(np.polyfit(t * ns, y, 1)[0])

    s_n, s_u, s_z = slope(t_x[m_x], n_ice[m_x]), slope(t_e[m_e], e['Potential'][m_e]), slope(t_e[m_e], e['Box-Z'][m_e])
    k = max(3, len(n_ice) // 20)
    dn = float(n_ice[-k:].mean() - n_ice[m_x][:k].mean())
    if n_ice[-k:].mean() > 0.92 * n_mol:
        verdict = 'grows (complete)'
    elif n_ice[-k:].mean() < 0.03 * n_mol:
        verdict = 'melts (complete)'
    elif dn > DN and s_u < 0:
        verdict = 'grows'
    elif dn < -DN and s_u > 0:
        verdict = 'melts'
    else:
        verdict = 'undecided'
    out = {'temperature': a.temp, 'seed': a.seed, 'n_molecules': n_mol, 'length_ns': float((t_x[-1] - t_x[0]) * ns),
           'n_ice_start': float(n_ice[m_x][:k].mean()), 'n_ice_end': float(n_ice[-k:].mean()), 'dn_ice': dn,
           'slope_n_ice_per_ns': s_n, 'slope_U_kJmol_per_ns': s_u, 'slope_Lz_nm_per_ns': s_z,
           'mean_T': float(e['Temperature'].mean()), 'mean_Pzz_bar': float(e['Pres-ZZ'][m_e].mean()),
           'mean_Pxx_Pyy_bar': float(0.5 * (e['Pres-XX'][m_e] + e['Pres-YY'][m_e]).mean()), 'verdict': verdict}
    (d / 'coex_analysis.json').write_text(json.dumps(out, indent=1))
    np.savez(d / 'coex_timeseries.npz', t_frames_ps=t_x, n_ice=n_ice, t_energy_ps=t_e, U=e['Potential'], Lz=e['Box-Z'])
    print(f"T={a.temp:.0f} K seed {a.seed}: n_ice {out['n_ice_start']:.0f} -> {out['n_ice_end']:.0f} "
          f"({s_n:+.1f}/ns), dU/dt {s_u:+.1f} kJ/mol/ns, dLz/dt {s_z:+.4f} nm/ns -> {verdict}")


if __name__ == '__main__':
    main()
