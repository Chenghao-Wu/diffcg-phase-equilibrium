#!/usr/bin/env python3
"""Generate independent proton-disordered ice Ih configurations with GenIce2 and validate them.

    python tools/make_configs.py --genice /path/to/genice2 --seeds 101 102 103

Writes configs/ice_ih_p<k>.gro (residue SOL, atoms OW HW1 HW2 MW, matching tip4pice.itp)
and configs/genice_manifest.json.

Orientation: GenIce2 '1h' puts x || a*sqrt(3), y || c, z || 2a. The cell is rotated by the
cyclic (proper) permutation (x, y, z) <- (z, x, y), giving x || 2a, y || a*sqrt(3), z || c, so that
semi-isotropic pressure coupling (x, y together; z alone) matches the hexagonal symmetry. The
in-plane aspect ratio is then set exactly to 2/sqrt(3) at constant basal area by translating
molecules rigidly with their centre of mass (GenIce2's lattice deviates by ~4e-4).

Each configuration is checked for
  * Bernal-Fowler ice rules: every O donates exactly 2 H to 2 of its 4 lattice neighbours,
    every O-O lattice bond carries exactly one H;
  * zero net polarization of the H-bond network (GenIce2 --depol strict), and the resulting
    TIP4P/Ice cell dipole;
  * independence: fraction of molecules with the same donor pair in two preparations
    (random arrangements give ~1/6, the six Bernal-Fowler orientations of a site).
"""
import argparse
import json
import subprocess
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
# TIP4P/Ice (tip4pice.itp)
Q_H, Q_M = 0.5897, -1.1794
VSITE_A = 0.134583
E_NM_TO_DEBYE = 48.0321
M_O, M_H = 15.9994, 1.008


def read_gro(path):
    lines = Path(path).read_text().splitlines()
    n = int(lines[1])
    names = [l[10:15].strip() for l in lines[2:2 + n]]
    x = np.array([[float(l[20:28]), float(l[28:36]), float(l[36:44])] for l in lines[2:2 + n]])
    box = np.array([float(v) for v in lines[2 + n].split()[:3]])
    return names, x, box


def mic(d, box):
    return d - box * np.round(d / box)


def orient(x, box):
    """Cyclic axis permutation (c -> z) and ideal hexagonal in-plane ratio, molecules rigid."""
    x, box = x[:, [2, 0, 1]].copy(), box[[2, 0, 1]].copy()
    w = x.reshape(-1, 4, 3)
    O = w[:, 0]
    w[:, 1:] = O[:, None] + mic(w[:, 1:] - O[:, None], box)
    com = (M_O * O + M_H * (w[:, 1] + w[:, 2])) / (M_O + 2 * M_H)
    area = box[0] * box[1]
    new = np.array([np.sqrt(area * 2 / np.sqrt(3)), np.sqrt(area * np.sqrt(3) / 2), box[2]])
    w += (com * (new / box - 1.0))[:, None, :]
    return w.reshape(-1, 3), new, float(box[0] / box[1])


def validate(x, box):
    n_mol = len(x) // 4
    w = x.reshape(n_mol, 4, 3)
    O = w[:, 0]
    H = np.stack([O + mic(w[:, 1] - O, box), O + mic(w[:, 2] - O, box)], axis=1)
    d_oh = np.linalg.norm(H - O[:, None], axis=2)
    # lattice neighbours: the 4 nearest O (Ih nn distance ~0.276 nm, next shell ~0.45 nm)
    dO = mic(O[None] - O[:, None], box)
    r = np.linalg.norm(dO, axis=2)
    np.fill_diagonal(r, np.inf)
    nn = np.argsort(r, axis=1)[:, :4]
    r_nn = np.take_along_axis(r, nn, axis=1)
    # donor assignment: each H points at the neighbour whose O-O vector is best aligned
    donors = np.empty((n_mol, 2), dtype=int)
    for k in range(2):
        u = H[:, k] - O
        u /= np.linalg.norm(u, axis=1, keepdims=True)
        v = np.take_along_axis(dO, nn[:, :, None], axis=1) / r_nn[:, :, None]
        donors[:, k] = nn[np.arange(n_mol), np.argmax(np.einsum('nd,nkd->nk', u, v), axis=1)]
    bonds = {}
    for i in range(n_mol):
        for j in nn[i]:
            bonds[tuple(sorted((i, int(j))))] = 0
    for i in range(n_mol):
        for j in donors[i]:
            bonds[tuple(sorted((i, int(j))))] += 1
    h_per_bond = np.array(list(bonds.values()))
    bisector = (H[:, 0] + H[:, 1] - 2 * O)
    pol = bisector.sum(0) / np.linalg.norm(bisector, axis=1).mean()  # in units of one molecule
    M = O + VSITE_A * (H[:, 0] - O) + VSITE_A * (H[:, 1] - O)
    mu_mol = np.linalg.norm(Q_H * (H[:, 0] - O + H[:, 1] - O) + Q_M * (M - O), axis=1).mean()
    cell_dip = (Q_H * (H[:, 0] - O + H[:, 1] - O) + Q_M * (M - O)).sum(0)
    return {
        'n_molecules': int(n_mol),
        'box_nm': box.tolist(),
        'density_g_cm3': float(n_mol * 18.0154 / 6.02214076e23 / (np.prod(box) * 1e-21)),
        'd_OH_nm': [float(d_oh.min()), float(d_oh.max())],
        'r_nn_OO_nm': [float(r_nn.min()), float(r_nn.max())],
        'r_5th_OO_nm_min': float(np.sort(r, axis=1)[:, 4].min()),
        'ice_rules_ok': bool(np.all(h_per_bond == 1) and np.all(donors[:, 0] != donors[:, 1])
                            and len(bonds) == 2 * n_mol),
        'n_bonds': len(bonds),
        'net_polarization_molecule_units': pol.tolist(),
        'cell_dipole_debye': (cell_dip * E_NM_TO_DEBYE).tolist(),
        'molecular_dipole_debye': float(mu_mol * E_NM_TO_DEBYE),
        'cell_dipole_over_N_mu': float(np.linalg.norm(cell_dip) / (n_mol * mu_mol)),
    }, donors


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--genice', required=True)
    ap.add_argument('--seeds', type=int, nargs='+', default=[101, 102, 103])
    ap.add_argument('--rep', type=int, nargs=3, default=[4, 4, 4])
    args = ap.parse_args()
    version = subprocess.run([args.genice, '--version'], capture_output=True, text=True)
    version = (version.stdout + version.stderr).strip().splitlines()[-1]
    out = ROOT / 'configs'
    out.mkdir(exist_ok=True)
    manifest = {'generator': f'GenIce2 ({version})', 'lattice': '1h', 'rep': args.rep,
                'depol': 'strict', 'water': 'tip4p', 'preparations': []}
    all_donors = []
    for p, seed in enumerate(args.seeds):
        cmd = [args.genice, '1h', '--rep', *map(str, args.rep), '--seed', str(seed),
               '--depol', 'strict', '--water', 'tip4p', '--format', 'gromacs']
        gro = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout
        tmp = out / f'_raw_p{p}.gro'
        tmp.write_text(gro)
        names, x, box = read_gro(tmp)
        tmp.unlink()
        assert names[:4] == ['OW', 'HW1', 'HW2', 'MW'] and len(names) % 4 == 0
        assert all(names[i:i + 4] == ['OW', 'HW1', 'HW2', 'MW'] for i in range(0, len(names), 4))
        x, box, ratio0 = orient(x, box)
        info, donors = validate(x, box)
        info['genice_inplane_ratio'] = ratio0
        info['orientation'] = 'x || 2a, y || a*sqrt(3), z || c (ratio x/y = 2/sqrt(3))'
        all_donors.append([frozenset(d) for d in donors])
        n_mol = len(x) // 4
        lines = [f'TIP4P/Ice ice Ih p{p}: GenIce2 1h rep {" ".join(map(str, args.rep))} '
                 f'seed {seed} depol strict', f'{len(x):5d}']
        for i in range(len(x)):
            lines.append(f'{i // 4 + 1:5d}{"SOL":<5s}{names[i]:>5s}{(i + 1) % 100000:5d}'
                         f'{x[i, 0]:8.3f}{x[i, 1]:8.3f}{x[i, 2]:8.3f}')
        lines.append(f'{box[0]:10.5f}{box[1]:10.5f}{box[2]:10.5f}')
        (out / f'ice_ih_p{p}.gro').write_text('\n'.join(lines) + '\n')
        manifest['preparations'].append({'prep': p, 'seed': seed, 'file': f'configs/ice_ih_p{p}.gro',
                                         'command': ' '.join(['genice2'] + cmd[1:]), **info})
        print(f'p{p} seed {seed}: N={n_mol} ice_rules={info["ice_rules_ok"]} '
              f'pol={np.round(info["net_polarization_molecule_units"], 3)} '
              f'|M|/(N mu)={info["cell_dipole_over_N_mu"]:.2e} '
              f'r_nn=[{info["r_nn_OO_nm"][0]:.3f},{info["r_nn_OO_nm"][1]:.3f}] '
              f'r5_min={info["r_5th_OO_nm_min"]:.3f}')
    same = {}
    for a in range(len(all_donors)):
        for b in range(a + 1, len(all_donors)):
            f = float(np.mean([da == db for da, db in zip(all_donors[a], all_donors[b])]))
            same[f'p{a}-p{b}'] = f
            print(f'p{a} vs p{b}: fraction of molecules with identical donor pair = {f:.3f} '
                  f'(random ~0.167)')
    manifest['identical_orientation_fraction'] = same
    (out / 'genice_manifest.json').write_text(json.dumps(manifest, indent=1))


if __name__ == '__main__':
    main()
