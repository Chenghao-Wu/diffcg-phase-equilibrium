#!/usr/bin/env python
"""Verification of the DiffTTC estimators before any refinement run (plan section 7.3; first-ten-days 8-9).

  T0  energy shift: bias_atom_e += db changes U by exactly N*db on any frame.
  T1  bookkeeping: three successive bias shifts applied to a liquid and an ice phase with 'resampling'
      after each; reweighting delta F, BAR and the cumulative offsets must give N*sum(db) exactly and the
      per-bead coexistence residual r must stay unchanged (a uniform shift cannot move phase equilibrium).
  T2  gradient: d(delta F)/dtheta along a random direction (float64, fixed snapshots) vs central FD.
  T3  independent audit on a random perturbation theta1 = theta0 + eps*v (liquid, 300 K): reweighting
      (EXP from theta0 samples), reverse EXP, BAR (fresh theta1 samples) and thermodynamic integration over
      lambda in {0, .25, .5, .75, 1} (fresh samples at each lambda, <dU/dlambda> by forward-mode jvp, Simpson)
      must agree within their uncertainties.
"""
import argparse
import copy
import json
import sys
from pathlib import Path

import numpy as onp
import jax
from jax import numpy as jnp, random

import train_mace_rdf_m3md as base     # noqa: E402
import train_multistate_m3md as ms     # noqa: E402
import mace_m3md                        # noqa: E402
import m3md                             # noqa: E402
import diffttc_core as dc               # noqa: E402
from npt_validate_m3md import load_model  # noqa: E402

MASS, KB = base.MASS, base.KB
fails = []


def check(label, ok, msg):
    fails.extend([] if ok else [label])
    print(f"{'PASS' if ok else 'FAIL'}  {label}: {msg}", flush=True)


def shift_bias(params, db):
    p = copy.deepcopy(jax.tree.map(onp.asarray, params))
    p['fitting']['bias_atom_e'] = p['fitting']['bias_atom_e'] + db
    return jax.tree.map(jnp.asarray, p)


class Sampler:
    def __init__(self, a, pot, npz, T):
        d = onp.load(npz)
        self.box = jnp.asarray(d['box']); self.r0 = jnp.asarray(d['r_init']); self.n = int(len(d['r_init']))
        self.kbt = KB * T
        st = m3md.from_system(jnp.mod(self.r0, self.box), mass=MASS, cell=self.box)
        self.builder = mace_m3md.make_neighbor_builder(st, a.r_max, skin=0.05, capacity_margin=1.4)
        self.pot = pot
        self.advance = base.make_advance_fn(pot, self.builder, a.dt, 1.0, self.kbt, int(round(a.equil / a.dt)))
        self.produce = base.make_produce_fn(pot, self.builder, a.dt, 1.0, self.kbt, a.n_frames,
                                            int(round(a.frame_every / a.dt)))
        self.energies = ms.make_chunked_eval(pot, self.box, 2, 'energy')

    def sample(self, params, key):
        k1, k2, k3 = random.split(key, 3)
        st = m3md.maxwell_velocities(m3md.from_system(jnp.mod(self.r0, self.box), mass=MASS, cell=self.box),
                                     k1, self.kbt)
        md = m3md.initialize(self.pot, params, self.builder, st)
        md = self.advance(params, md, k2)
        _, fr = self.produce(params, md, k3)
        assert not bool(onp.asarray(fr['overflow']).any())
        return fr


def t3(a, pot, params, liq, key, res, out, finish=True):
    # ---- T3 independent audit: reweighting / EXP / BAR / TI on a random perturbation
    leaves, tdef = jax.tree.flatten(params)
    dv = jax.tree.unflatten(tdef, [a.eps * (jnp.std(x) + 1e-3) * random.normal(k, x.shape, x.dtype)
                                   for x, k in zip(leaves, random.split(random.PRNGKey(11), len(leaves)))])
    th1 = jax.tree.map(jnp.add, params, dv)
    f0 = liq.sample(params, random.fold_in(key, 100))
    u00 = liq.energies(params, f0); u10 = liq.energies(th1, f0)
    w = onp.asarray(-(u10 - u00) / liq.kbt, float); w = onp.exp(w - w.max()); w /= w.sum()
    ess = float(onp.exp(-onp.sum(w * onp.log(onp.maximum(w, 1e-300)))))
    f1 = liq.sample(th1, random.fold_in(key, 101))
    dF_bar, se_bar, fwd, rev = dc.bar(onp.asarray(u10 - u00, float), onp.asarray(liq.energies(params, f1) - liq.energies(th1, f1), float),
                                      liq.kbt, n_boot=100)
    lams = onp.array([0.0, 0.25, 0.5, 0.75, 1.0])
    du_dl, du_dl_se = [], []
    for i, lam in enumerate(lams):
        th = jax.tree.map(lambda x, y: x + lam * y, params, dv)
        fl = f0 if lam == 0.0 else (f1 if lam == 1.0 else liq.sample(th, random.fold_in(key, 200 + i)))
        _, dudl = jax.jvp(lambda p: liq.energies(p, fl), (th,), (dv,))
        x = onp.asarray(dudl, float)
        b = x[:len(x) // 10 * 10].reshape(10, -1).mean(1)
        du_dl.append(x.mean()); du_dl_se.append(b.std(ddof=1) / onp.sqrt(10))
    du_dl, du_dl_se = onp.array(du_dl), onp.array(du_dl_se)
    wts = onp.array([1, 4, 2, 4, 1]) * 0.25 / 3.0
    dF_ti = float(onp.sum(wts * du_dl)); se_ti = float(onp.sqrt(onp.sum((wts * du_dl_se) ** 2)))
    tol = 3 * onp.hypot(se_bar, se_ti) + 0.5
    res['T3'] = dict(ess_frac=ess / a.n_frames, exp_fwd=fwd, exp_rev=rev, bar=dF_bar, bar_se=se_bar, ti=dF_ti, ti_se=se_ti,
                     du_dl=du_dl.tolist(), du_dl_se=du_dl_se.tolist(), per_bead_bar=dF_bar / liq.n)
    check('T3 BAR vs TI', abs(dF_bar - dF_ti) < tol,
          f'BAR {dF_bar:.3f} +- {se_bar:.3f}, TI {dF_ti:.3f} +- {se_ti:.3f}, EXP fwd {fwd:.3f}, rev {rev:.3f} kJ/mol '
          f'(ESS {ess / a.n_frames:.2f}, per bead {dF_bar / liq.n:+.4f})')
    check('T3 reweighting (EXP fwd) vs BAR', abs(fwd - dF_bar) < tol, f'{fwd:.3f} vs {dF_bar:.3f}')
    # fixed-frame identity: on the theta0 frames, <U1 - U0> must equal the lambda-integral of <dU/dlambda>
    lam11 = onp.linspace(0.0, 1.0, 11)
    vals = []
    for lam in lam11:
        th = jax.tree.map(lambda x, y: x + lam * y, params, dv)
        _, dudl = jax.jvp(lambda p: liq.energies(p, f0), (th,), (dv,))
        vals.append(float(onp.mean(onp.asarray(dudl, float))))
    w11 = onp.array([1, 4, 2, 4, 2, 4, 2, 4, 2, 4, 1]) * 0.1 / 3.0
    integ = float(onp.sum(w11 * onp.array(vals)))
    du_mean = float(onp.mean(onp.asarray(u10 - u00, float)))
    res['T3_fixed_frames'] = dict(du_mean=du_mean, integral=integ, dudl=vals)
    check('T3 fixed-frame identity <dU> = int <dU/dlambda>', abs(du_mean - integ) < 1e-2 * max(1.0, abs(du_mean)),
          f'<U1-U0>_0 {du_mean:.3f} vs Simpson-11 {integ:.3f} (dU/dl at 0 {vals[0]:.2f}, 0.5 {vals[5]:.2f}, 1 {vals[-1]:.2f})')
    if finish:
        res['fails'] = fails
        (out / 'tests.json').write_text(json.dumps(res, indent=1, default=float))
        print('ALL PASS' if not fails else f'FAILED: {fails}')
        sys.exit(1 if fails else 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run_dir', default='output/ms_ice255_liq300_rc0.6_c128_nr24_lr5e-3')
    ap.add_argument('--params', default='multistate_difftre_params.pkl')
    ap.add_argument('--out', default='output/diffttc_tests')
    ap.add_argument('--equil', type=float, default=10.0)
    ap.add_argument('--frame_every', type=float, default=0.1)
    ap.add_argument('--only_t3', action='store_true')
    ap.add_argument('--n_frames', type=int, default=600)
    ap.add_argument('--dt', type=float, default=0.004)
    ap.add_argument('--eps', type=float, default=0.003, help='T3 perturbation size (relative to leaf std)')
    ap.add_argument('--r_max', type=float, default=0.6)
    ap.add_argument('--dpa4c_channels', type=int, default=128)
    ap.add_argument('--dpa4c_lmax', type=int, default=2)
    ap.add_argument('--dpa4c_n_radial', type=int, default=24)
    ap.add_argument('--dpa4c_neuron', type=int, nargs='+', default=[64, 64, 64])
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    pot, params = load_model(a)
    params = jax.tree.map(jnp.asarray, params)
    res = {}
    liq = Sampler(a, pot, '../aa_reference/liq_ref/targets/tip4pice_liq_T300_osite.npz', 300.0)
    ice = Sampler(a, pot, '../aa_reference/ice_ref/targets/tip4pice_ice_T255_osite.npz', 255.0)
    key = random.PRNGKey(7)

    offs = {}
    if a.only_t3:
        return t3(a, pot, params, liq, key, res, out)
    # ---- T0
    fr = liq.sample(params, random.fold_in(key, 0))
    db = 0.05
    u0 = onp.asarray(liq.energies(params, fr), dtype=onp.float64)
    u1 = onp.asarray(liq.energies(shift_bias(params, db), fr), dtype=onp.float64)
    dev = float(onp.max(onp.abs(u1 - u0 - liq.n * db)))
    tol0 = 4e-6 * float(onp.max(onp.abs(u0)))          # a few float32 ulps of the total energy
    check('T0 bias shift dU = N db', dev < tol0, f'max |dU - N db| = {dev:.2e} kJ/mol (N db = {liq.n * db}, '
          f'float32 tolerance {tol0:.1e})')

    # ---- T1 bookkeeping over three resamplings
    anchor = -1.0
    offs = {'liq': dc.PhaseOffset(liq.n), 'ice': dc.PhaseOffset(ice.n)}
    cur = params
    total = 0.0
    frames = {'liq': fr, 'ice': ice.sample(params, random.fold_in(key, 1))}
    samp = {'liq': liq, 'ice': ice}
    for step, d in enumerate((0.02, -0.035, 0.01)):
        new = shift_bias(cur, d)
        total += d
        dfs = {}
        for ph in ('liq', 'ice'):
            s, f_old = samp[ph], frames[ph]
            u_old = s.energies(cur, f_old)
            df_rw = float(dc.delta_f_reweight(s.energies(new, f_old), u_old, s.kbt))
            f_new = s.sample(new, random.fold_in(key, 10 + step))
            du_f = onp.asarray(s.energies(new, f_old) - u_old, dtype=float)
            du_r = onp.asarray(s.energies(cur, f_new) - s.energies(new, f_new), dtype=float)
            dF, se, fwd, rev = dc.bar(du_f, du_r, s.kbt, n_boot=20)
            offs[ph].update(step, dF, se, fwd, rev)
            frames[ph] = f_new
            dfs[ph] = df_rw
            check(f'T1 step {step} {ph}: reweight and BAR = N db', abs(df_rw - s.n * d) < 2e-2 and abs(dF - s.n * d) < 2e-2,
                  f'rw {df_rw:.4f}, BAR {dF:.4f} +- {se:.1e}, N db {s.n * d:.4f}')
        cur = new
    r = dc.residual(anchor, offs['liq'], 0.0, offs['ice'], 0.0)
    check('T1 cumulative offsets', abs(offs['liq'].c - liq.n * total) < 5e-2 and abs(offs['ice'].c - ice.n * total) < 5e-2,
          f"C_liq {offs['liq'].c:.4f} (N sum db {liq.n * total:.4f}), C_ice {offs['ice'].c:.4f} ({ice.n * total:.4f})")
    check('T1 residual invariant under uniform shift', abs(r - anchor) < 1e-4, f'r = {r:.6f} vs anchor {anchor}')

    # ---- T2 FD gradient of the fixed-snapshot estimator (float64)
    jax.config.update('jax_enable_x64', True)
    p64 = jax.tree.map(lambda x: jnp.asarray(x, jnp.float64), params)
    f40 = jax.tree.map(lambda x: x[:40], fr)
    f40 = {k: (jnp.asarray(v, jnp.float64) if k in ('pos', 'vel') else v) for k, v in f40.items()}
    ev64 = ms.make_chunked_eval(pot, jnp.asarray(liq.box, jnp.float64), 2, 'energy')
    u_ref = ev64(p64, f40)
    leaves, tdef = jax.tree.flatten(p64)
    ks = random.split(random.PRNGKey(3), len(leaves))
    p_t = jax.tree.unflatten(tdef, [x + 0.002 * (jnp.std(x) + 1e-3) * random.normal(k, x.shape, x.dtype)
                                    for x, k in zip(leaves, ks)])
    v = jax.tree.unflatten(tdef, [random.normal(k, x.shape, x.dtype) * (jnp.std(x) + 1e-3)
                                  for x, k in zip(leaves, random.split(random.PRNGKey(5), len(leaves)))])

    def df_est(p):
        return dc.delta_f_reweight(ev64(p, f40), u_ref, liq.kbt)

    g = jax.jit(jax.grad(df_est))(p_t)
    dd = float(sum(jnp.vdot(x, y) for x, y in zip(jax.tree.leaves(g), jax.tree.leaves(v))))
    h = 1e-6
    fd = float((df_est(jax.tree.map(lambda x, y: x + h * y, p_t, v)) - df_est(jax.tree.map(lambda x, y: x - h * y, p_t, v))) / (2 * h))
    rel = abs(dd - fd) / max(abs(fd), 1e-12)
    check('T2 FD gradient of delta F', rel < 1e-5, f'grad.v {dd:.6e} vs FD {fd:.6e} (rel {rel:.1e})')
    jax.config.update('jax_enable_x64', False)

    t3(a, pot, params, liq, key, res, out, finish=False)
    res['T1'] = {k: o.state() for k, o in offs.items()}
    res['fails'] = fails
    (out / 'tests.json').write_text(json.dumps(res, indent=1, default=float))
    print('ALL PASS' if not fails else f'FAILED: {fails}')
    sys.exit(1 if fails else 0)


if __name__ == '__main__':
    main()
