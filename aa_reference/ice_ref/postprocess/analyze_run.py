#!/usr/bin/env python3
"""Analyse one TIP4P/Ice NVT production run.

    --map o    -> analysis_o.npz, o_frames.npz, analysis_summary_o.json   (project choice for ice)
    --map com  -> analysis.npz, com_frames.npz, analysis_summary.json

CG maps, one bead per molecule:
    'o-site-v1'  R_i = r_O                                              (bead on the oxygen)
    'com-v1'     R_i = (m_O r_O + m_H r_H1 + m_H r_H2) / (m_O + 2 m_H)  (M site massless; molecules made
                 whole, each H by minimum image around its own O, before mapping)
The bead-bead RDF and the fine pair histogram are stored for both maps; ADF, q, CN, r_init and the
saved frames use the selected map.

Observable definitions are fixed here, before any model comparison:
  rdf      bead-bead g(r), hard histogram, 0-1.2 nm, dr 0.002 nm, normalised with N(N-1)/V;
           plus a fine pair-distance histogram (0.0002 nm) from which assemble_targets.py builds the
           trainer-kernel RDF (Gaussian sigma = bin width, cg_model frame_rdf / chemtrain init_rdf)
  adf      chemtrain ADF: angle at the centre bead for every neighbour pair (j, k) with both
           |r_ij|, |r_ik| < r_outer; Gaussian kernel sigma = pi/150 evaluated at the 150 chemtrain
           bin centres, normalised by the trapezoid rule (custom_quantity.init_adf_nbrs).
           r_outer = 0.318 nm (chemtrain default) and 0.335 nm are both stored.
  q        Errington-Debenedetti tetrahedral order over the 4 nearest beads
  cn       neighbours within 0.335 nm
  CHILL+   (Nguyen & Molinero, JPCB 119, 9369 (2015)) on O and on COM beads: 4 nearest neighbours
           within 0.35 nm; c_ij = S_ij / sqrt(S_ii S_jj), S_ab = sum_{u in nb(a), v in nb(b)} P3(u.v)
           (addition theorem: identical to the normalised q3m inner product).
Uncertainties: equal-length time blocks (default 10 x 1 ns) -> standard error of the mean.
"""
import argparse
import json
import re
from pathlib import Path

import MDAnalysis as mda
import numpy as np
from scipy.spatial import cKDTree

M_O, M_H = 15.9994, 1.008          # tip4pice.itp
MAPPINGS = {'o': 'o-site-v1', 'com': 'com-v1'}
RDF_RMAX, RDF_DR = 1.2, 0.002
PAIR_FINE_DR = 0.0002
ADF_NBINS = 150
ADF_ROUTER = {'r0318': 0.318, 'r0335': 0.335}
ADF_FINE = 3600
SHELL_R = 0.335
CHILL_R = 0.35
Q_EDGES = np.linspace(-1.0, 1.0, 201)
CHILL_CLASSES = ['hexagonal', 'cubic', 'interfacial_ice', 'clathrate', 'interfacial_clathrate', 'liquid']
KJ_PER_MOL_NM3_TO_BAR = 16.6054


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


def block_stats(x, nblocks):
    n = len(x) // nblocks * nblocks
    b = np.asarray(x[:n]).reshape(nblocks, -1, *np.shape(x)[1:]).mean(axis=1)
    return b.mean(axis=0), b.std(axis=0, ddof=1) / np.sqrt(nblocks), b


def mic(d, L):
    return d - L * np.round(d / L)


def neighbour_table(i, j, vec, n, kmax=12):
    """Padded per-centre neighbour vectors from a symmetric pair list."""
    order = np.argsort(i, kind='stable')
    i, j, vec = i[order], j[order], vec[order]
    counts = np.bincount(i, minlength=n)
    start = np.concatenate([[0], np.cumsum(counts)[:-1]])
    slot = np.arange(len(i)) - start[i]
    keep = slot < kmax
    tab = np.zeros((n, kmax, 3))
    mask = np.zeros((n, kmax), dtype=bool)
    tab[i[keep], slot[keep]] = vec[keep]
    mask[i[keep], slot[keep]] = True
    return tab, mask, counts


def triplet_angles(tab, mask, r_outer):
    d = np.linalg.norm(tab, axis=2)
    ok = mask & (d < r_outer)
    k1, k2 = np.triu_indices(tab.shape[1], 1)
    both = ok[:, k1] & ok[:, k2]
    cos = np.einsum('nkd,nkd->nk', tab[:, k1], tab[:, k2]) / np.maximum(d[:, k1] * d[:, k2], 1e-12)
    return np.arccos(np.clip(cos[both], -1.0, 1.0))


def tetrahedral_q(u4):
    """u4: (N, 4, 3) unit vectors to the 4 nearest neighbours."""
    c = np.einsum('nkd,nld->nkl', u4, u4)
    k1, k2 = np.triu_indices(4, 1)
    return 1.0 - 3.0 / 8.0 * np.sum((c[:, k1, k2] + 1.0 / 3.0) ** 2, axis=1)


def chill_plus(pos, L):
    n = len(pos)
    tree = cKDTree(pos, boxsize=L)
    dist, idx = tree.query(pos, k=5, distance_upper_bound=CHILL_R)
    dist, idx = dist[:, 1:], idx[:, 1:]
    valid = np.isfinite(dist)
    idx_safe = np.where(valid, idx, 0)
    vec = mic(pos[idx_safe] - pos[:, None], L)
    u = vec / np.maximum(np.linalg.norm(vec, axis=2, keepdims=True), 1e-12)
    u[~valid] = 0.0

    def pair_sum(ua, ub, va, vb):
        x = np.einsum('nkd,nld->nkl', ua, ub)
        return np.sum(0.5 * (5 * x ** 3 - 3 * x) * (va[:, :, None] & vb[:, None, :]), axis=(1, 2))

    s_self = pair_sum(u, u, valid, valid)
    c = np.full((n, 4), np.nan)
    for k in range(4):
        j = idx_safe[:, k]
        s_ij = pair_sum(u, u[j], valid, valid[j])
        c[:, k] = np.where(valid[:, k], s_ij / np.sqrt(np.maximum(s_self * s_self[j], 1e-12)), np.nan)
    n_st = np.sum(c <= -0.8, axis=1)
    n_ec = np.sum((c >= -0.35) & (c <= 0.25), axis=1)
    four = valid.sum(1) == 4
    cls = np.full(n, 5)
    cls[(n_ec == 3) & four] = 4
    cls[(n_ec == 4) & four] = 3
    cls[((n_st == 2) | (n_st == 3)) & (cls == 5)] = 2
    cls[(n_st == 3) & (n_ec == 1) & four] = 0
    cls[(n_st == 4) & four] = 1
    return np.bincount(cls, minlength=6) / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dir', default='.')
    ap.add_argument('--temp', type=float, required=True)
    ap.add_argument('--prep', type=int, required=True)
    ap.add_argument('--discard_ps', type=float, default=1000.0)
    ap.add_argument('--nblocks', type=int, default=10)
    ap.add_argument('--chill_stride', type=int, default=10)
    ap.add_argument('--save_stride', type=int, default=10)
    ap.add_argument('--map', choices=['o', 'com'], default='com')
    a = ap.parse_args()
    d = Path(a.dir)
    MAPPING = MAPPINGS[a.map]
    sfx = '' if a.map == 'com' else '_' + a.map
    bead_key = 'g_com' if a.map == 'com' else 'g_oo'

    u = mda.Universe(str(d / 'nvtbox.gro'), str(d / 'nvt.xtc'))
    names = list(u.atoms.names)
    assert all(names[i:i + 4] == ['OW', 'HW1', 'HW2', 'MW'] for i in range(0, len(names), 4))
    n = len(names) // 4

    edges = np.arange(0.0, RDF_RMAX + 0.5 * RDF_DR, RDF_DR)
    r = 0.5 * (edges[1:] + edges[:-1])
    shell = 4.0 / 3.0 * np.pi * (edges[1:] ** 3 - edges[:-1] ** 3)
    fine_r_edges = np.arange(0.0, RDF_RMAX + 0.5 * PAIR_FINE_DR, PAIR_FINE_DR)
    fine_edges = np.linspace(0.0, np.pi, ADF_FINE + 1)

    traj = u.trajectory
    t0, dt = traj[0].time, traj.dt
    first = int(np.ceil((a.discard_ps - t0) / dt - 1e-6))
    nf = traj.n_frames - first
    assert nf >= a.nblocks, f'only {nf} frames after discarding {a.discard_ps} ps'
    blk = (np.arange(nf) * a.nblocks) // nf
    nblk = np.bincount(blk, minlength=a.nblocks).astype(float)
    acc = {'g_com': np.zeros((a.nblocks, len(r))), 'g_oo': np.zeros((a.nblocks, len(r))),
           'q_hist': np.zeros((a.nblocks, len(Q_EDGES) - 1)), 'cn': np.zeros((a.nblocks, 13)),
           'pair_fine_g_com': np.zeros((a.nblocks, len(fine_r_edges) - 1)),
           'pair_fine_g_oo': np.zeros((a.nblocks, len(fine_r_edges) - 1))}
    for tag in ADF_ROUTER:
        acc[f'adf_{tag}'] = np.zeros((a.nblocks, ADF_FINE))
    q_frames, chill_t, chill_o, chill_c, saved, saved_t, times = [], [], [], [], [], [], []
    box = None
    for fi, ts in enumerate(traj[first:]):
        assert abs(ts.time - (t0 + (first + fi) * dt)) < 1e-3 * dt, 'irregular frame spacing'
        assert np.allclose(ts.dimensions[3:], 90.0)
        L = ts.dimensions[:3].astype(float) / 10.0
        if box is None:
            box = L.copy()
        assert np.allclose(L, box, atol=1e-4), 'cell changed during NVT'
        V = float(np.prod(L))
        b = blk[fi]
        x = (ts.positions.astype(float) / 10.0).reshape(n, 4, 3)
        O = x[:, 0]
        H1 = O + mic(x[:, 1] - O, L)
        H2 = O + mic(x[:, 2] - O, L)
        com = np.mod((M_O * O + M_H * (H1 + H2)) / (M_O + 2 * M_H), L)
        O = np.mod(O, L)
        times.append(ts.time)

        for key, pos in (('g_com', com), ('g_oo', O)):
            tree = cKDTree(pos, boxsize=L)
            pr = tree.query_pairs(RDF_RMAX, output_type='ndarray')
            vec = mic(pos[pr[:, 1]] - pos[pr[:, 0]], L)
            dist = np.linalg.norm(vec, axis=1)
            cnt, _ = np.histogram(dist, bins=edges)
            acc[key][b] += 2.0 * cnt / (n * (n - 1) / V * shell)
            acc['pair_fine_' + key][b] += np.histogram(dist, bins=fine_r_edges)[0]
            if key == bead_key:
                sel = dist < max(ADF_ROUTER.values())
                pi, pj, pv = pr[sel, 0], pr[sel, 1], vec[sel]
                tab, mask, _ = neighbour_table(np.concatenate([pi, pj]), np.concatenate([pj, pi]),
                                               np.concatenate([pv, -pv]), n)
                for tag, ro in ADF_ROUTER.items():
                    acc[f'adf_{tag}'][b] += np.histogram(triplet_angles(tab, mask, ro), bins=fine_edges)[0]
                ncn = np.sum(mask & (np.linalg.norm(tab, axis=2) < SHELL_R), axis=1)
                acc['cn'][b] += np.bincount(np.minimum(ncn, 12), minlength=13) / n
                _, nn = tree.query(pos, k=5)
                v4 = mic(pos[nn[:, 1:]] - pos[:, None], L)
                q = tetrahedral_q(v4 / np.linalg.norm(v4, axis=2, keepdims=True))
                q_frames.append(q.mean())
                acc['q_hist'][b] += np.histogram(q, bins=Q_EDGES)[0] / n

        if fi % a.chill_stride == 0:
            chill_t.append(ts.time)
            chill_o.append(chill_plus(O, L))
            chill_c.append(chill_plus(com, L))
        if fi % a.save_stride == 0:
            saved.append((com if a.map == 'com' else O).astype(np.float32))
            saved_t.append(ts.time)
        last_com, last_o = com, O

    def from_blocks(sums):
        bm = sums / nblk[:, None]
        return bm.mean(0), bm.std(0, ddof=1) / np.sqrt(a.nblocks), bm

    out = {'r': r, 'box': box, 'r_init': last_com if a.map == 'com' else last_o,
           'r_init_com': last_com, 'r_init_o': last_o, 'temperature': a.temp,
           'prep': a.prep, 'n_frames': nf, 'frame_dt_ps': dt, 'discard_ps': a.discard_ps,
           'first_time_ps': times[0], 'last_time_ps': times[-1], 'mapping': MAPPING, 'n_beads': n}
    for key in ('g_com', 'g_oo'):
        m, se, bm = from_blocks(acc[key])
        out[f'rdf_{key[2:]}'], out[f'rdf_{key[2:]}_se'], out[f'rdf_{key[2:]}_blocks'] = m, se, bm

    # chemtrain-smoothed ADF from the fine histogram (fine bin 0.05 deg << sigma = 1.2 deg)
    dth = np.pi / ADF_NBINS
    centres = np.linspace(dth / 2, np.pi - dth / 2, ADF_NBINS)
    fine_c = 0.5 * (fine_edges[1:] + fine_edges[:-1])
    kern = np.exp(-0.5 * (fine_c[:, None] - centres[None]) ** 2 / dth ** 2) / np.sqrt(2 * np.pi * dth ** 2)
    out['adf_theta'] = centres
    for tag in ADF_ROUTER:
        h = acc[f'adf_{tag}']
        sm = h @ kern
        sm /= np.trapezoid(sm, centres, axis=1)[:, None]
        out[f'adf_{tag}'] = sm.mean(0)
        out[f'adf_{tag}_se'] = sm.std(0, ddof=1) / np.sqrt(a.nblocks)
        out[f'adf_{tag}_blocks'] = sm
        out[f'adf_{tag}_fine'] = h.sum(0) / (h.sum() * (fine_edges[1] - fine_edges[0]))
        out[f'adf_{tag}_triplets_per_bead'] = h.sum() / (nf * n)
    out['adf_fine_edges'] = fine_edges
    out['pair_fine_edges'] = fine_r_edges
    out['pair_fine_com_blocks'] = acc['pair_fine_g_com'] / nblk[:, None]   # unordered pairs per frame
    out['pair_fine_o_blocks'] = acc['pair_fine_g_oo'] / nblk[:, None]
    out['volume_nvt'] = float(np.prod(box))
    out['q_mean'], out['q_mean_se'], _ = block_stats(np.array(q_frames), a.nblocks)
    out['q_edges'], out['q_hist'] = Q_EDGES, from_blocks(acc['q_hist'])[0]
    out['cn_hist'] = from_blocks(acc['cn'])[0]
    out['chill_classes'] = np.array(CHILL_CLASSES)
    out['chill_time_ps'] = np.array(chill_t)
    out['chill_frac_o'] = np.array(chill_o)
    out['chill_frac_com'] = np.array(chill_c)

    # thermodynamics
    nvt_t, nvt = read_xvg(d / 'nvt_energy.xvg')
    keep = nvt_t >= a.discard_ps - 1e-6
    summ = {}
    for key, name in (('pressure_bar', 'Pressure'), ('pxx_bar', 'Pres-XX'), ('pyy_bar', 'Pres-YY'),
                      ('pzz_bar', 'Pres-ZZ'), ('temperature_nvt', 'Temperature')):
        m, se, _ = block_stats(nvt[name][keep], a.nblocks)
        out[key], out[key + '_se'] = m, se
    m, se, _ = block_stats(nvt['Potential'][keep] / n, a.nblocks)
    out['epot_nvt_kj_mol'], out['epot_nvt_kj_mol_se'] = m, se
    npt_t, npt = read_xvg(d / 'npt_energy.xvg')
    for key, name, scale in (('density_npt_kg_m3', 'Density', 1.0), ('enthalpy_npt_kj_mol', 'Enthalpy', 1.0 / n),
                             ('epot_npt_kj_mol', 'Potential', 1.0 / n), ('volume_npt_nm3', 'Volume', 1.0 / n),
                             ('pressure_npt_bar', 'Pressure', 1.0), ('temperature_npt', 'Temperature', 1.0)):
        m, se, _ = block_stats(npt[name] * scale, a.nblocks)
        out[key], out[key + '_se'] = m, se
    out['box_npt'] = np.array([npt['Box-X'].mean(), npt['Box-Y'].mean(), npt['Box-Z'].mean()])
    out['box_npt_std'] = np.array([npt['Box-X'].std(), npt['Box-Y'].std(), npt['Box-Z'].std()])

    np.savez(d / f'analysis{sfx}.npz', **{k: np.asarray(v) for k, v in out.items()})
    np.savez(d / f'{a.map}_frames.npz', positions=np.array(saved), time_ps=np.array(saved_t), box=box,
             mapping=MAPPING, masses=np.array([M_O, M_H, M_H, 0.0]))

    ice_o = out['chill_frac_o'][:, :3].sum(1)
    for k in ('box', 'q_mean', 'pressure_bar', 'pressure_bar_se', 'pxx_bar', 'pyy_bar', 'pzz_bar',
              'density_npt_kg_m3', 'density_npt_kg_m3_se', 'enthalpy_npt_kj_mol', 'epot_nvt_kj_mol',
              'temperature_nvt', 'n_frames'):
        summ[k] = np.asarray(out[k]).tolist()
    summ.update({'prep': a.prep, 'temperature': a.temp, 'mapping': MAPPING,
                 'chill_o_mean': dict(zip(CHILL_CLASSES, out['chill_frac_o'].mean(0).round(4).tolist())),
                 'ice_like_o_min': float(ice_o.min()), 'ice_like_o_first': float(ice_o[0]),
                 'ice_like_o_last': float(ice_o[-1]),
                 'adf_triplets_per_bead': {t: float(out[f'adf_{t}_triplets_per_bead']) for t in ADF_ROUTER}})
    (d / f'analysis_summary{sfx}.json').write_text(json.dumps(summ, indent=1))
    print(json.dumps(summ))


if __name__ == '__main__':
    main()
