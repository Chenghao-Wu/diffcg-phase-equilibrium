#!/usr/bin/env python3
"""Stack an equilibrated ice block and a liquid block (same lateral cell) along z into a two-phase box.

    python stack_slab.py ice.gro liq.gro out.gro [--gap 0.15]

Molecules are made whole around their O and wrapped by the O position; the liquid is shifted by
Lz_ice + gap, the box is Lz_ice + Lz_liq + 2 gap (one gap at each of the two interfaces).
"""
import argparse
import numpy as np


def read(path):
    lines = open(path).read().splitlines()
    n = int(lines[1])
    names = [l[10:15].strip() for l in lines[2:2 + n]]
    x = np.array([[float(l[20:28]), float(l[28:36]), float(l[36:44])] for l in lines[2:2 + n]])
    box = np.array([float(v) for v in lines[2 + n].split()[:3]])
    assert all(names[i:i + 4] == ['OW', 'HW1', 'HW2', 'MW'] for i in range(0, n, 4))
    w = x.reshape(-1, 4, 3)
    w[:, 1:] = w[:, :1] + (w[:, 1:] - w[:, :1]) - box * np.round((w[:, 1:] - w[:, :1]) / box)
    w -= (np.floor(w[:, :1] / box) * box)            # wrap each molecule by its O
    return w, box


ap = argparse.ArgumentParser()
ap.add_argument('ice'); ap.add_argument('liq'); ap.add_argument('out')
ap.add_argument('--gap', type=float, default=0.15)
a = ap.parse_args()
wi, bi = read(a.ice)
wl, bl = read(a.liq)
assert np.allclose(bi[:2], bl[:2], atol=2e-4), f'lateral cells differ: {bi} {bl}'
wl = wl.copy(); wl[:, :, 2] += bi[2] + a.gap
box = np.array([bi[0], bi[1], bi[2] + bl[2] + 2 * a.gap])
x = np.concatenate([wi, wl]).reshape(-1, 3)
names = ['OW', 'HW1', 'HW2', 'MW'] * (len(x) // 4)
out = [f'two-phase ice|liquid box: {len(wi)} ice + {len(wl)} liquid molecules, interface normal z, gap {a.gap} nm',
       f'{len(x):5d}']
for i in range(len(x)):
    out.append(f'{(i // 4 + 1) % 100000:5d}{"SOL":<5s}{names[i]:>5s}{(i + 1) % 100000:5d}{x[i, 0]:8.3f}{x[i, 1]:8.3f}{x[i, 2]:8.3f}')
out.append(f'{box[0]:10.5f}{box[1]:10.5f}{box[2]:10.5f}')
open(a.out, 'w').write('\n'.join(out) + '\n')
print(f'stacked {len(wi)} ice + {len(wl)} liquid; ice z {bi[2]:.3f}, liquid z {bl[2]:.3f}, box {np.round(box, 4).tolist()}')
