#!/usr/bin/env python
"""Diagnose U(theta0 + lambda*dv) on fixed frames (float64): fine lambda scan, FD vs jvp vs vjp."""
import sys
import numpy as onp
import jax
jax.config.update('jax_enable_x64', True)
from jax import numpy as jnp, random  # noqa: E402
import train_multistate_m3md as ms  # noqa: E402
from test_diffttc_m3md import Sampler  # noqa: E402
from npt_validate_m3md import load_model  # noqa: E402


class A:  # minimal args for load_model / Sampler
    run_dir = 'output/ms_ice255_liq300_rc0.6_c128_nr24_lr5e-3'; params = 'multistate_difftre_params.pkl'
    r_max, dpa4c_channels, dpa4c_lmax, dpa4c_n_radial, dpa4c_neuron = 0.6, 128, 2, 24, [64, 64, 64]
    dt, equil, n_frames, frame_every, eps = 0.004, 10.0, 200, 0.5, 0.003


a = A()
pot, params32 = load_model(a)
params32 = jax.tree.map(lambda x: jnp.asarray(x, jnp.float32), params32)
leaves32, tdef = jax.tree.flatten(params32)
# the exact float32 direction of test_diffttc_m3md T3
dv32 = jax.tree.unflatten(tdef, [a.eps * (jnp.std(x) + 1e-3) * random.normal(k, x.shape, x.dtype)
                                 for x, k in zip(leaves32, random.split(random.PRNGKey(11), len(leaves32)))])
liq = Sampler(a, pot, '../aa_reference/liq_ref/targets/tip4pice_liq_T300_osite.npz', 300.0)
ice = Sampler(a, pot, '../aa_reference/ice_ref/targets/tip4pice_ice_T255_osite.npz', 255.0)
P32 = jax.tree.map(lambda x: jnp.asarray(x, jnp.float32), params32)
frames = {'liq': liq.sample(P32, random.PRNGKey(5)), 'ice': ice.sample(P32, random.PRNGKey(6))}
boxes = {'liq': liq.box, 'ice': ice.box}
nb = {'liq': liq.n, 'ice': ice.n}
res = {}
for prec in ('float32', 'float64'):
    dt = jnp.float32 if prec == 'float32' else jnp.float64
    P = jax.tree.map(lambda x: jnp.asarray(x, dt), params32)
    D = jax.tree.map(lambda x: jnp.asarray(x, dt), dv32)
    for ph in ('liq', 'ice'):
        fr = {k: (jnp.asarray(v, dt) if k == 'pos' else v) for k, v in frames[ph].items()}
        ev = ms.make_chunked_eval(pot, jnp.asarray(boxes[ph], dt), 2, 'energy')
        u0 = ev(P, fr); u1 = ev(jax.tree.map(lambda x, y: x + y, P, D), fr)
        res[(prec, ph)] = float(jnp.mean(u1 - u0)) / nb[ph]
for ph in ('liq', 'ice'):
    print(f'{ph}: <dU>/N float32 {res[("float32", ph)]:+.6f}  float64 {res[("float64", ph)]:+.6f}  '
          f'error {res[("float32", ph)] - res[("float64", ph)]:+.6f} kJ/mol/bead')
d32 = res[('float32', 'liq')] - res[('float32', 'ice')]; d64 = res[('float64', 'liq')] - res[('float64', 'ice')]
print(f'phase difference <dU>_L/N_L - <dU>_I/N_I: float32 {d32:+.6f}  float64 {d64:+.6f}  error {d32 - d64:+.6f} kJ/mol/bead '
      f'(= {(d32 - d64) / 0.0377:+.3f} s_mu)', flush=True)
sys.exit(0)
names = ['/'.join(str(getattr(q, 'key', q)) for q in path) for path, _ in jax.tree_util.tree_flatten_with_path(params32)[0]]
for prec in ('float32', 'float64'):
    dt = jnp.float32 if prec == 'float32' else jnp.float64
    P = jax.tree.map(lambda x: jnp.asarray(x, dt), params32)
    D = jax.tree.map(lambda x: jnp.asarray(x, dt), dv32)
    fr = {k: (jnp.asarray(v, dt) if k == 'pos' else v) for k, v in fr32.items()}
    ev = ms.make_chunked_eval(pot, jnp.asarray(liq.box, dt), 2, 'energy')
    mean_u = lambda p: jnp.mean(ev(p, fr))                                      # noqa: E731
    path = lambda lam: jax.tree.map(lambda x, y: x + jnp.asarray(lam, dt) * y, P, D)   # noqa: E731
    du = float(mean_u(path(1.0)) - mean_u(path(0.0)))
    lam11 = onp.linspace(0, 1, 11)
    vals = [float(jax.jvp(mean_u, (path(l),), (D,))[1]) for l in lam11]
    integ = float(onp.sum(onp.array([1, 4, 2, 4, 2, 4, 2, 4, 2, 4, 1]) * 0.1 / 3 * onp.array(vals)))
    scan = onp.array([float(mean_u(path(l))) for l in onp.linspace(0, 1, 51)])
    print(f'{prec}: <U(1)-U(0)> {du:+.4f}  int jvp {integ:+.4f}  diff {du - integ:+.4f} | jvp(0) {vals[0]:+.3f} jvp(1) {vals[-1]:+.3f} '
          f'| max |2nd diff| of 51-pt scan {onp.abs(onp.diff(scan, 2)).max():.3e}', flush=True)
    for gname in ('descriptor/radial_basis', 'descriptor/type_embedding', 'descriptor/readout', 'descriptor/pair_film',
                  'descriptor/radial_embedding', 'fitting/nets', 'fitting/bias_atom_e'):
        mask = [n.startswith(gname) for n in names]
        Dg = jax.tree.unflatten(tdef, [x if mk else jnp.zeros_like(x) for x, mk in zip(jax.tree.leaves(D), mask)])
        pg = lambda lam: jax.tree.map(lambda x, y: x + jnp.asarray(lam, dt) * y, P, Dg)   # noqa: E731
        d_end = float(mean_u(pg(1.0)) - mean_u(pg(0.0)))
        vg = [float(jax.jvp(mean_u, (pg(l),), (Dg,))[1]) for l in lam11]
        ig = float(onp.sum(onp.array([1, 4, 2, 4, 2, 4, 2, 4, 2, 4, 1]) * 0.1 / 3 * onp.array(vg)))
        print(f'   {prec} {gname:28s}: dU {d_end:+.4f}  int jvp {ig:+.4f}  diff {d_end - ig:+.4f}', flush=True)
