#!/usr/bin/env python
"""1-bar densities and cell shape of a trained CG water model with the npt_m3md C-rescale barostat
(plan section 5.2 item 4, section 6.2), plus the barostat's own correctness test.

  --test  : (a) energy/forces/virial of npt_m3md vs m3md's force path and the per-frame virial fn;
            (b) thermodynamic consistency on one isotropic case: NVT P(V) at three volumes -> V(P0) and
                kappa_T from the slope, vs NPT <V> and kappa_T = <dV^2>/(kT <V>).
  default : NPT runs per --case name=..,start=NPZ,T=K,mode=iso|semiiso[,target=NPZ|none], compared with the
            AA target's NPT density and (ice) cell.

  python npt_validate_m3md.py --run_dir output/ms_ice255_liq300_rc0.6_c128_nr24_lr5e-3 --out_dir output/npt_ms_rc0.6 \
      --case name=liq300,start=../aa_reference/liq_ref/targets/tip4pice_liq_T300_osite.npz,T=300,mode=iso
"""
import argparse
import json
import pickle
import time
from pathlib import Path

import numpy as onp

import jax
from jax import numpy as jnp, random

import train_mace_rdf_m3md as base     # noqa: E402
import train_multistate_m3md as ms     # noqa: E402
import dpa4c_m3md                       # noqa: E402
import mace_m3md                        # noqa: E402
import m3md                             # noqa: E402
import npt_m3md                         # noqa: E402

MASS, KB, BAR = base.MASS, base.KB, base.BAR


def parse_case(text):
    c = dict(kv.split('=', 1) for kv in text.split(','))
    c['T'] = float(c['T'])
    c.setdefault('target', c['start'])
    c.setdefault('mode', 'iso')
    return c


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run_dir', required=True)
    ap.add_argument('--params', default='multistate_difftre_params.pkl')
    ap.add_argument('--case', action='append', type=parse_case, default=[])
    ap.add_argument('--out_dir', required=True)
    ap.add_argument('--test', action='store_true')
    ap.add_argument('--length', type=float, default=1000.0)
    ap.add_argument('--t_equil', type=float, default=100.0)
    ap.add_argument('--frame_every', type=float, default=1.0)
    ap.add_argument('--dt', type=float, default=0.004)
    ap.add_argument('--langevin_gamma', type=float, default=1.0)
    ap.add_argument('--tau_p', type=float, default=2.0)
    ap.add_argument('--nstpcouple', type=int, default=10)
    ap.add_argument('--P0_bar', type=float, default=1.0)
    ap.add_argument('--r_max', type=float, default=0.6)
    ap.add_argument('--dpa4c_channels', type=int, default=128)
    ap.add_argument('--dpa4c_lmax', type=int, default=2)
    ap.add_argument('--dpa4c_n_radial', type=int, default=24)
    ap.add_argument('--dpa4c_neuron', type=int, nargs='+', default=[64, 64, 64])
    ap.add_argument('--skin', type=float, default=0.05)
    ap.add_argument('--capacity_margin', type=float, default=1.4)
    ap.add_argument('--seed', type=int, default=4242)
    ap.add_argument('--structure', action='store_true',
                    help='also compute RDF (trainer kernel, per-frame box), ADF, q, CN and CHILL+ on the NPT frames and '
                         'compare with the AA target of the same state')
    return ap.parse_args()


def blocks(x, nb=10):
    x = onp.asarray(x, dtype=float)
    n = len(x) // nb * nb
    b = x[:n].reshape(nb, -1, *x.shape[1:]).mean(1)
    return b.mean(0), b.std(0, ddof=1) / onp.sqrt(nb)


def load_model(a):
    run = Path(a.run_dir)
    with onp.load(run / 'descriptor_stats.npz') as st:
        stats = (st['mean'], st['stddev'])
    cfg = dict(rcut=a.r_max, channels=a.dpa4c_channels, lmax=a.dpa4c_lmax, n_radial=a.dpa4c_n_radial,
               radial_modes=0, neuron=tuple(a.dpa4c_neuron))
    pot = dpa4c_m3md.DPA4CPriorPotential(cfg, seed=11, descriptor_stats=stats)
    with open(run / a.params, 'rb') as f:
        params = pickle.load(f)
    return pot, params


def simulate(a, pot, params, r0, box, T, mode, key, length, scale=1.0, compress=(4.5e-5, 4.5e-5)):
    """Equilibrate t_equil then produce `length` ps; returns frames dict (numpy) and overflow flag."""
    kbt = KB * T
    box = jnp.asarray(box) * scale
    r0 = jnp.mod(jnp.asarray(r0) * scale, box)
    k1, k2, k3 = random.split(key, 3)
    st = m3md.maxwell_velocities(m3md.from_system(r0, mass=MASS, cell=box), k1, kbt)
    builder = mace_m3md.make_neighbor_builder(st, a.r_max, skin=a.skin, capacity_margin=a.capacity_margin)
    spf = int(round(a.frame_every / a.dt))
    kw = dict(mode=mode, P0_bar=a.P0_bar, compressibility_bar=compress, tau_p=a.tau_p, nstpcouple=a.nstpcouple,
              steps_per_frame=spf)
    carry = npt_m3md.initialize(pot, params, builder, st)
    eq = npt_m3md.make_npt_run(pot, params, builder, a.dt, a.langevin_gamma, kbt,
                               n_frames=max(1, int(round(a.t_equil / a.frame_every))), **kw)
    carry, _ = eq(carry, k2)
    prod = npt_m3md.make_npt_run(pot, params, builder, a.dt, a.langevin_gamma, kbt,
                                 n_frames=int(round(length / a.frame_every)), **kw)
    carry, fr = prod(carry, k3)
    return jax.tree.map(onp.asarray, fr), bool(carry.overflow), builder.capacity


def run_test(a, pot, params, out):
    res = {}
    # (a) force / virial consistency on the liquid 300 K reference frame
    d = onp.load('../aa_reference/liq_ref/targets/tip4pice_liq_T300_osite.npz')
    box = jnp.asarray(d['box']); pos = jnp.mod(jnp.asarray(d['r_init']), box)
    st = m3md.from_system(pos, mass=MASS, cell=box)
    builder = mace_m3md.make_neighbor_builder(st, a.r_max, skin=a.skin, capacity_margin=a.capacity_margin)
    edges = builder.build(st)
    e, f, w = jax.jit(npt_m3md.make_energy_forces_virial(pot))(params, st, edges)
    ref = pot(params, st, edges)
    _, w_ref = jax.jit(pot.make_frame_energy_virial_fn())(params, pos, edges.senders, edges.receivers, edges.n_edge, box)
    res['energy_rel'] = float(abs(e - ref.energy[0]) / abs(ref.energy[0]))
    res['force_rel'] = float(jnp.max(jnp.abs(f - ref.forces)) / jnp.max(jnp.abs(ref.forces)))
    res['virial_rel'] = float(jnp.max(jnp.abs(w - w_ref)) / jnp.max(jnp.abs(w_ref)))
    print(f"(a) npt_m3md vs m3md: energy rel {res['energy_rel']:.1e}, forces rel {res['force_rel']:.1e}, "
          f"virial rel {res['virial_rel']:.1e}", flush=True)
    # (b) thermodynamic consistency, liquid 300 K, isotropic
    T = 300.0
    key = random.PRNGKey(a.seed)
    pv = []
    for i, s in enumerate((0.99, 1.0, 1.01)):
        fr, ov, _ = simulate(a, pot, params, d['r_init'], d['box'], T, 'nvt', random.fold_in(key, i), 300.0, scale=s)
        p = fr['p_axes'].mean(1) / BAR
        m, se = blocks(p)
        v = float(onp.prod(fr['box'][0]))
        pv.append((v, m, se)); print(f'    NVT scale {s}: V {v:.4f} nm^3  P {m:.1f} +- {se:.1f} bar  overflow {ov}', flush=True)
    V, P, S = (onp.array(x) for x in zip(*pv))
    slope, icpt = onp.polyfit(V, P, 1, w=1 / S)
    v_star = (a.P0_bar - icpt) / slope
    kappa_eos = -1.0 / (v_star * slope)                     # 1/bar
    fr, ov, _ = simulate(a, pot, params, d['r_init'], d['box'], T, 'iso', random.fold_in(key, 9), 2000.0)
    vols = onp.prod(fr['box'], axis=1)
    vm, vse = blocks(vols)
    pm, pse = blocks(fr['p_axes'].mean(1) / BAR)
    kappa_fl = float(vols.var() / (KB * T * vols.mean())) * BAR   # (nm^3 mol/kJ) -> 1/bar
    res.update(nvt_V=V.tolist(), nvt_P=P.tolist(), nvt_P_se=S.tolist(), V_star_eos=float(v_star),
               kappa_eos_per_bar=float(kappa_eos), npt_V=float(vm), npt_V_se=float(vse), npt_P=float(pm),
               npt_P_se=float(pse), kappa_fluct_per_bar=kappa_fl, npt_overflow=ov)
    print(f"(b) EOS: V(P0) {v_star:.4f} nm^3, kappa {kappa_eos:.2e}/bar | NPT: <V> {vm:.4f} +- {vse:.4f}, "
          f"<P> {pm:.1f} +- {pse:.1f} bar, kappa(fluct) {kappa_fl:.2e}/bar | dV {100 * (vm / v_star - 1):+.2f} %",
          flush=True)
    (out / 'barostat_test.json').write_text(json.dumps(res, indent=1))


def main():
    a = parse_args()
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    pot, params = load_model(a)
    if a.test:
        run_test(a, pot, params, out)
    key = random.PRNGKey(a.seed + 1)
    summary = []
    for c in a.case:
        t0 = time.time()
        s0 = onp.load(c['start'])
        tgt = None if c['target'] == 'none' else onp.load(c['target'])
        compress = (1.0e-5, 1.0e-5) if c['mode'] == 'semiiso' else (4.5e-5, 4.5e-5)
        key, k = random.split(key)
        fr, ov, cap = simulate(a, pot, params, s0['r_init'], s0['box'], c['T'], c['mode'], k, a.length,
                               compress=compress)
        n = s0['r_init'].shape[0]
        boxes = fr['box']
        vol = onp.prod(boxes, axis=1)
        rho = npt_m3md.DENSITY_FACTOR * n / vol
        rho_m, rho_se = blocks(rho)
        box_m, box_se = blocks(boxes)
        p_m, p_se = blocks(fr['p_axes'] / BAR)
        u_m, u_se = blocks(fr['energy'] / n)
        v_m, v_se = blocks(vol / n)
        ice = [ms.ice_like_fraction(fr['pos'][i], boxes[i]) for i in range(0, len(vol), 20)]
        res = {'case': c['name'], 'T': c['T'], 'mode': c['mode'], 'n': int(n), 'length_ps': a.length,
               'overflow': ov, 'capacity': cap, 'density_kg_m3': float(rho_m), 'density_se': float(rho_se),
               'u_per_bead_kj_mol': float(u_m), 'u_per_bead_se': float(u_se),
               'v_per_bead_nm3': float(v_m), 'v_per_bead_se': float(v_se),
               'box_nm': box_m.tolist(), 'box_se': box_se.tolist(), 'P_axes_bar': p_m.tolist(), 'P_axes_se': p_se.tolist(),
               'ice_like_first_last_min': [float(ice[0]), float(ice[-1]), float(min(ice))],
               'minutes': (time.time() - t0) / 60}
        if tgt is not None:
            res['ref_density'] = float(tgt['density_npt_kg_m3'])
            res['density_dev_pct'] = 100.0 * (res['density_kg_m3'] / res['ref_density'] - 1.0)
            if c['mode'] == 'semiiso':
                rb = onp.asarray(tgt['box'])
                res['ref_box_nm'] = rb.tolist()
                res['strain_vs_ref_pct'] = (100.0 * (box_m / rb - 1.0)).tolist()
                res['c_over_a_dev_pct'] = 100.0 * ((box_m[2] / box_m[0]) / (rb[2] / rb[0]) - 1.0)
        if a.structure:
            import validate_bulk_m3md as vb
            rdf_fn = jax.jit(lambda P, Bx: jax.lax.map(lambda pb: base.frame_rdf(pb[0], pb[1]), (P, Bx)))
            g = onp.asarray(rdf_fn(jnp.asarray(fr['pos']), jnp.asarray(boxes)))
            g_m, g_se = blocks(g)
            fine = onp.linspace(0.0, onp.pi, vb.ADF_FINE + 1)
            st_h, st_cn, st_q = [], [], []
            for i in range(0, len(vol), 5):
                h, cn, q = vb.frame_structure(fr['pos'][i], boxes[i], fine)
                st_h.append(h); st_cn.append(cn); st_q.append(q)
            th, adf_b = vb.adf_smooth(vb.blocks(onp.array(st_h, float))[2], fine)
            adf_m = adf_b.mean(0)
            q_m, q_se = blocks(st_q)
            res.update(q_mean=float(q_m), q_se=float(q_se), cn_hist=onp.mean(st_cn, 0).round(4).tolist(),
                       adf_peak_deg=float(onp.degrees(th[onp.argmax(adf_m)])))
            if tgt is not None:
                g_ref = onp.asarray(base.make_rdf_reference(tgt['rdf']))
                res.update(rdf_mse=float(onp.mean((g_m - g_ref) ** 2)), adf_mse=float(onp.mean((adf_m - tgt['adf'][:, 1]) ** 2)),
                           ref_q=float(tgt['q_mean']), ref_cn_hist=onp.asarray(tgt['cn_hist'])[:13].round(4).tolist(),
                           ref_adf_peak_deg=float(onp.degrees(tgt['adf'][onp.argmax(tgt['adf'][:, 1]), 0])))
            onp.savez(out / f"{c['name']}_structure.npz", r=onp.asarray(base.BIN_CENT), rdf=g_m, rdf_se=g_se,
                      rdf_ref=(onp.asarray(base.make_rdf_reference(tgt['rdf'])) if tgt is not None else onp.nan),
                      adf_theta=th, adf=adf_m, adf_ref=(tgt['adf'][:, 1] if tgt is not None else onp.nan),
                      q=onp.array(st_q), cn_hist=onp.mean(st_cn, 0))
            print(f"           structure: q {q_m:.3f}" + (f" (AA {res['ref_q']:.3f})" if tgt is not None else '')
                  + (f" | rdf_mse {res['rdf_mse']:.2e} adf_mse {res['adf_mse']:.2e}" if tgt is not None else '')
                  + f" | ADF peak {res['adf_peak_deg']:.1f} deg", flush=True)
        summary.append(res)
        (out / f"{c['name']}.json").write_text(json.dumps(res, indent=1))
        onp.savez(out / f"{c['name']}.npz", box=boxes, p_axes=fr['p_axes'] / BAR, energy=fr['energy'], rho=rho)
        # fixed-cell starting configuration for DiffTTC phases (plan 6.2): last frame scaled to the mean cell
        last = onp.mod(fr['pos'][-1], boxes[-1]) * (box_m / boxes[-1])
        onp.savez(out / f"{c['name']}_cell.npz", r_init=last, box=box_m, temperature=c['T'], pressure_bar=a.P0_bar,
                  mapping=str(s0['mapping']) if 'mapping' in s0.files else 'o-site-v1', phase=c['name'],
                  source=f"npt_validate_m3md mean {c['mode']} cell over {a.length} ps, run_dir {a.run_dir}",
                  density_kg_m3=rho_m, u_per_bead_kj_mol=u_m)
        msg = (f"{c['name']:>8s} {c['mode']:>7s} T={c['T']:.0f}: rho {rho_m:.2f} +- {rho_se:.2f} kg/m3"
               + (f" (AA {res['ref_density']:.2f}, {res['density_dev_pct']:+.2f} %)" if tgt is not None else '')
               + f" | box {'/'.join(f'{x:.4f}' for x in box_m)} | P {'/'.join(f'{x:.0f}' for x in p_m)} bar"
               + (f" | strain x/y/z {'/'.join(f'{x:+.2f}' for x in res['strain_vs_ref_pct'])} %, c/a {res['c_over_a_dev_pct']:+.2f} %"
                  if 'strain_vs_ref_pct' in res else '')
               + f" | ice-like {ice[0]:.3f}->{ice[-1]:.3f} | overflow {ov} [{res['minutes']:.1f} min]")
        print(msg, flush=True)
    if summary:
        (out / 'summary.json').write_text(json.dumps(summary, indent=1))


if __name__ == '__main__':
    main()
