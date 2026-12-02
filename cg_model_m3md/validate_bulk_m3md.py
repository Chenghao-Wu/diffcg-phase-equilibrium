#!/usr/bin/env python
"""Unbiased bulk validation of a trained CG water model (plan section 5.2 readiness gate, items 1-3).

Fresh Langevin NVT trajectories at fixed cells with the final parameters (no reweighting). Per case:
  RDF (trainer kernel), ADF (chemtrain definition, r_outer 0.318 nm; not a training target), tetrahedral
  order q and coordination (0.335 nm), CHILL+ ice-like fraction vs time, potential-energy drift, full
  diagonal pressure tensor (P_aa = (m sum v_a^2 - dU/deps_a) / V, as train_multistate_m3md.py), each with
  10-block standard errors; compared with the AA target of the same state when one is given.

  python validate_bulk_m3md.py --run_dir output/ms_ice255_liq300_rc0.6_c128_nr24_lr5e-3 \
      --case name=ice255,start=../aa_reference/ice_ref/targets/tip4pice_ice_T255_osite.npz,T=255 \
      --case name=liq255,start=../aa_reference/liq_ref/targets/tip4pice_liq_T300_osite.npz,T=255,target=none \
      --length 1000 --out_dir output/validate_ms_rc0.6
"""
import argparse
import json
import pickle
import time
from pathlib import Path

import numpy as onp
from scipy.spatial import cKDTree

import jax
from jax import numpy as jnp, random

import train_mace_rdf_m3md as base     # noqa: E402
import train_multistate_m3md as ms     # noqa: E402
import dpa4c_m3md                       # noqa: E402
import mace_m3md                        # noqa: E402
import m3md                             # noqa: E402

MASS, KB, BAR = base.MASS, base.KB, base.BAR
ADF_NBINS, ADF_ROUTER, SHELL_R, ADF_FINE = 150, 0.318, 0.335, 3600


def parse_case(text):
    c = dict(kv.split('=', 1) for kv in text.split(','))
    c['T'] = float(c['T'])
    c.setdefault('target', c['start'])
    return c


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run_dir', required=True, help='training output dir (params + descriptor_stats.npz)')
    ap.add_argument('--params', default='multistate_difftre_params.pkl')
    ap.add_argument('--case', action='append', type=parse_case, required=True,
                    help='name=..,start=NPZ (r_init, box),T=K[,target=NPZ|none]')
    ap.add_argument('--out_dir', required=True)
    ap.add_argument('--length', type=float, default=1000.0, help='production ps')
    ap.add_argument('--t_equil', type=float, default=20.0)
    ap.add_argument('--frame_every', type=float, default=1.0)
    ap.add_argument('--dt', type=float, default=0.004)
    ap.add_argument('--langevin_gamma', type=float, default=1.0)
    ap.add_argument('--r_max', type=float, default=0.6)
    ap.add_argument('--dpa4c_channels', type=int, default=128)
    ap.add_argument('--dpa4c_lmax', type=int, default=2)
    ap.add_argument('--dpa4c_n_radial', type=int, default=24)
    ap.add_argument('--dpa4c_neuron', type=int, nargs='+', default=[64, 64, 64])
    ap.add_argument('--skin', type=float, default=0.05)
    ap.add_argument('--capacity_margin', type=float, default=1.3)
    ap.add_argument('--eval_batch', type=int, default=4)
    ap.add_argument('--seed', type=int, default=2026)
    return ap.parse_args()


# ------------------------------------------------------------ structure (numpy)
def shell_vectors(pos, box, r_cut):
    tree = cKDTree(pos, boxsize=box)
    pr = tree.query_pairs(r_cut, output_type='ndarray')
    vec = pos[pr[:, 1]] - pos[pr[:, 0]]
    vec -= box * onp.round(vec / box)
    return pr, vec, tree


def frame_structure(pos, box, fine_edges):
    pos = onp.mod(onp.asarray(pos, dtype=float), box)
    n = len(pos)
    pr, vec, tree = shell_vectors(pos, box, SHELL_R)
    i = onp.concatenate([pr[:, 0], pr[:, 1]]); v = onp.concatenate([vec, -vec])
    order = onp.argsort(i, kind='stable'); i, v = i[order], v[order]
    counts = onp.bincount(i, minlength=n)
    start = onp.concatenate([[0], onp.cumsum(counts)[:-1]])
    slot = onp.arange(len(i)) - start[i]
    kmax = 12
    keep = slot < kmax
    tab = onp.zeros((n, kmax, 3)); mask = onp.zeros((n, kmax), bool)
    tab[i[keep], slot[keep]] = v[keep]; mask[i[keep], slot[keep]] = True
    d = onp.linalg.norm(tab, axis=2)
    ok = mask & (d < ADF_ROUTER)
    k1, k2 = onp.triu_indices(kmax, 1)
    both = ok[:, k1] & ok[:, k2]
    cos = onp.einsum('nkd,nkd->nk', tab[:, k1], tab[:, k2]) / onp.maximum(d[:, k1] * d[:, k2], 1e-12)
    adf_hist = onp.histogram(onp.arccos(onp.clip(cos[both], -1, 1)), bins=fine_edges)[0]
    cn = onp.bincount(onp.minimum((mask & (d < SHELL_R)).sum(1), 12), minlength=13) / n
    _, nn = tree.query(pos, k=5)
    v4 = pos[nn[:, 1:]] - pos[:, None]; v4 -= box * onp.round(v4 / box)
    u4 = v4 / onp.linalg.norm(v4, axis=2, keepdims=True)
    c = onp.einsum('nkd,nld->nkl', u4, u4)
    a1, a2 = onp.triu_indices(4, 1)
    q = 1.0 - 3.0 / 8.0 * onp.sum((c[:, a1, a2] + 1.0 / 3.0) ** 2, axis=1)
    return adf_hist, cn, float(q.mean())


def adf_smooth(hist_blocks, fine_edges):
    dth = onp.pi / ADF_NBINS
    centres = onp.linspace(dth / 2, onp.pi - dth / 2, ADF_NBINS)
    fc = 0.5 * (fine_edges[1:] + fine_edges[:-1])
    kern = onp.exp(-0.5 * (fc[:, None] - centres[None]) ** 2 / dth ** 2) / onp.sqrt(2 * onp.pi * dth ** 2)
    sm = hist_blocks @ kern
    return centres, sm / onp.trapezoid(sm, centres, axis=1)[:, None]


def blocks(x, nb=10):
    x = onp.asarray(x)
    n = len(x) // nb * nb
    b = x[:n].reshape(nb, -1, *x.shape[1:]).mean(1)
    return b.mean(0), b.std(0, ddof=1) / onp.sqrt(nb), b


# -------------------------------------------------------------------- main
def main():
    a = parse_args()
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    run = Path(a.run_dir)
    with onp.load(run / 'descriptor_stats.npz') as st:
        stats = (st['mean'], st['stddev'])
    config = dict(rcut=a.r_max, channels=a.dpa4c_channels, lmax=a.dpa4c_lmax, n_radial=a.dpa4c_n_radial,
                  radial_modes=0, neuron=tuple(a.dpa4c_neuron))
    pot = dpa4c_m3md.DPA4CPriorPotential(config, seed=11, descriptor_stats=stats)
    with open(run / a.params, 'rb') as f:
        params = pickle.load(f)
    print(f'model {config} | params {run / a.params}')
    n_frames = int(round(a.length / a.frame_every))
    spf = int(round(a.frame_every / a.dt))
    n_eq = int(round(a.t_equil / a.dt))
    fine_edges = onp.linspace(0.0, onp.pi, ADF_FINE + 1)
    key = random.PRNGKey(a.seed)
    summary = []
    for c in a.case:
        t0 = time.time()
        s0 = onp.load(c['start'])
        box = jnp.asarray(s0['box']); r0 = jnp.asarray(s0['r_init'])
        tgt = None if c['target'] == 'none' else onp.load(c['target'])
        kbt = KB * c['T']
        key, kv, ke, kp = random.split(key, 4)
        st = m3md.maxwell_velocities(m3md.from_system(r0, mass=MASS, cell=box), kv, kbt)
        builder = mace_m3md.make_neighbor_builder(st, a.r_max, skin=a.skin, capacity_margin=a.capacity_margin)
        for attempt in range(4):
            md = m3md.initialize(pot, params, builder, st)
            md = base.make_advance_fn(pot, builder, a.dt, a.langevin_gamma, kbt, n_eq)(params, md, ke)
            md, fr = base.make_produce_fn(pot, builder, a.dt, a.langevin_gamma, kbt, n_frames, spf)(params, md, kp)
            if not (bool(onp.asarray(fr['overflow']).any()) or bool(md.edges.overflow)):
                break
            builder = builder.with_capacity(int(builder.capacity * 1.35) + 1)
            print(f"[{c['name']}] neighbor overflow -> capacity {builder.capacity}, rerun", flush=True)
        else:
            raise RuntimeError('persistent neighbor overflow')
        t_md = time.time() - t0
        ev = ms.make_chunked_eval(pot, box, a.eval_batch, 'axes')
        u, du = ev(params, fr)
        ke2 = MASS * jnp.sum(fr['vel'] ** 2, axis=1)
        vol = float(jnp.prod(box))
        p_axes = onp.asarray((ke2 - du) / vol) / BAR                          # [F, 3] bar
        rdf = onp.asarray(ms.make_rdf_frames_fn(box)(fr['pos']))
        pos = onp.asarray(fr['pos']); boxn = onp.asarray(box)
        sub = onp.arange(0, n_frames, 5)
        st_adf, st_cn, st_q = [], [], []
        for i in sub:
            h, cn, q = frame_structure(pos[i], boxn, fine_edges)
            st_adf.append(h); st_cn.append(cn); st_q.append(q)
        ice_t = onp.arange(0, n_frames, 10)
        ice = onp.array([ms.ice_like_fraction(pos[i], boxn) for i in ice_t])
        u_np = onp.asarray(u) / len(r0)
        g_m, g_se, _ = blocks(rdf)
        p_m, p_se, _ = blocks(p_axes)
        q_m, q_se, _ = blocks(st_q)
        th, adf_b = adf_smooth(blocks(onp.array(st_adf, float))[2], fine_edges)
        adf_m = adf_b.mean(0)
        k = max(1, n_frames // 10)
        res = {'case': c['name'], 'T': c['T'], 'start': c['start'], 'target': c['target'], 'n_beads': int(len(r0)),
               'box_nm': boxn.tolist(), 'length_ps': a.length, 'md_minutes': t_md / 60,
               'P_bar': float(p_m.mean()), 'P_bar_se': float(onp.sqrt((p_se ** 2).mean() / 3)),
               'P_axes_bar': p_m.tolist(), 'P_axes_se': p_se.tolist(),
               'U_kj_mol_first_last': [float(u_np[:k].mean()), float(u_np[-k:].mean())],
               'ice_like_first_last_min_max': [float(ice[:3].mean()), float(ice[-3:].mean()), float(ice.min()), float(ice.max())],
               'q_mean': float(q_m), 'q_se': float(q_se), 'cn_hist': onp.mean(st_cn, 0).round(4).tolist()}
        if tgt is not None:
            g_ref = onp.asarray(base.make_rdf_reference(tgt['rdf']))
            res['rdf_mse'] = float(onp.mean((g_m - g_ref) ** 2))
            res['adf_mse'] = float(onp.mean((adf_m - tgt['adf'][:, 1]) ** 2))
            res['adf_peak_deg'] = [float(onp.degrees(th[onp.argmax(adf_m)])), float(onp.degrees(tgt['adf'][onp.argmax(tgt['adf'][:, 1]), 0]))]
            res['ref'] = {'P_bar': float(tgt['pressure_bar']), 'P_axes_bar': onp.asarray(tgt['pressure_tensor_bar']).tolist(),
                          'q_mean': float(tgt['q_mean']), 'cn_hist': onp.asarray(tgt['cn_hist'])[:13].round(4).tolist(),
                          'ice_like': float(onp.asarray(tgt['chill_frac_o'])[:3].sum())}
        onp.savez(out / f"{c['name']}.npz", r=onp.asarray(base.BIN_CENT), rdf=g_m, rdf_se=g_se,
                  rdf_ref=(onp.asarray(base.make_rdf_reference(tgt['rdf'])) if tgt is not None else onp.nan),
                  adf_theta=th, adf=adf_m, adf_ref=(tgt['adf'][:, 1] if tgt is not None else onp.nan),
                  p_axes=p_axes, u=u_np, ice_t_ps=ice_t * a.frame_every, ice=ice, q=onp.array(st_q))
        (out / f"{c['name']}.json").write_text(json.dumps(res, indent=1))
        summary.append(res)
        msg = (f"{c['name']:>8s} T={c['T']:.0f} | P {res['P_bar']:7.1f} bar (xx/yy/zz {'/'.join(f'{x:.0f}' for x in p_m)})"
               f" | ice-like {res['ice_like_first_last_min_max'][0]:.3f}->{res['ice_like_first_last_min_max'][1]:.3f}"
               f" (min {ice.min():.3f}) | q {q_m:.3f} | U {u_np[:k].mean():.3f}->{u_np[-k:].mean():.3f}")
        if tgt is not None:
            msg += (f" | rdf_mse {res['rdf_mse']:.2e} adf_mse {res['adf_mse']:.2e} | ref P {res['ref']['P_bar']:.1f}"
                    f" q {res['ref']['q_mean']:.3f}")
        print(msg + f' [{(time.time() - t0) / 60:.1f} min]', flush=True)
    (out / 'summary.json').write_text(json.dumps(summary, indent=1))


if __name__ == '__main__':
    main()
