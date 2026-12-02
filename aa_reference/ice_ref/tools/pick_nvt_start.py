#!/usr/bin/env python3
"""Choose the NVT starting configuration from an NPT production run.

The mean orthorhombic cell is the average of Box-X/Y/Z over the NPT energy file. The NPT
frame whose cell is closest to that mean is taken and every molecule is translated rigidly
(by its centre-of-mass displacement under the affine cell scaling), so molecular geometry
is untouched and the stored elastic strain is as small as the sampled frames allow.
"""
import argparse
import re

import MDAnalysis as mda
import numpy as np

M_O, M_H = 15.9994, 1.008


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
    return a[:, 0], {name: a[:, i + 1] for i, name in enumerate(legends)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--xvg', required=True)
    ap.add_argument('--gro', required=True)
    ap.add_argument('--xtc', required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()

    _, e = read_xvg(a.xvg)
    box_mean = np.array([e['Box-X'].mean(), e['Box-Y'].mean(), e['Box-Z'].mean()])

    u = mda.Universe(a.gro, a.xtc)
    names = list(u.atoms.names)
    assert all(names[i:i + 4] == ['OW', 'HW1', 'HW2', 'MW'] for i in range(0, len(names), 4))
    best = None
    for ts in u.trajectory:
        assert np.allclose(ts.dimensions[3:], 90.0), 'orthorhombic cell expected'
        dev = np.max(np.abs(ts.dimensions[:3] / 10.0 / box_mean - 1.0))
        if best is None or dev < best[0]:
            best = (dev, ts.frame, ts.time)
    u.trajectory[best[1]]
    L = u.dimensions[:3] / 10.0
    x = (u.atoms.positions / 10.0).reshape(-1, 4, 3).astype(float)
    O = x[:, 0]
    for k in (1, 2, 3):  # make molecules whole around their own O
        x[:, k] = O + (x[:, k] - O) - L * np.round((x[:, k] - O) / L)
    com = (M_O * x[:, 0] + M_H * (x[:, 1] + x[:, 2])) / (M_O + 2 * M_H)
    x += (com * (box_mean / L - 1.0))[:, None, :]
    x = x.reshape(-1, 3)

    lines = [f'NVT start: NPT frame t={best[2]:.1f} ps scaled to mean cell', f'{len(x):5d}']
    for i, (res, nm) in enumerate(zip(u.atoms.resids, names)):
        lines.append(f'{res % 100000:5d}{"SOL":<5s}{nm:>5s}{(i + 1) % 100000:5d}'
                     f'{x[i, 0]:8.3f}{x[i, 1]:8.3f}{x[i, 2]:8.3f}')
    lines.append(f'{box_mean[0]:10.5f}{box_mean[1]:10.5f}{box_mean[2]:10.5f}')
    open(a.out, 'w').write('\n'.join(lines) + '\n')
    print(f'NVT start: mean NPT cell {np.round(box_mean, 5).tolist()} nm over {len(e["Box-X"])} '
          f'energy frames; picked frame t={best[2]:.1f} ps, max |L/<L>-1| = {best[0]:.2e}')


if __name__ == '__main__':
    main()
