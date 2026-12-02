#!/usr/bin/env python
"""Correctness checks for the per-axis pressure of train_multistate_m3md.py (float64).

On a perturbed ice frame with the production model config:
  1. dU/deps_a (forward-mode axial strain) == -W_aa from the displacement-gradient virial
     (dpa4c_m3md make_frame_energy_virial_fn)
  2. sum_a dU/deps_a == scalar strain derivative (make_frame_energy_strain_fn, used by the sweeps)
  3. dU/deps_a == central finite difference of U(pos_a (1+h), box_a (1+h))
  4. parameter gradient of L = sum_a (dU/deps_a)^2 along a random direction == finite difference
Exit code 1 if any relative error exceeds its tolerance.
"""
import sys
import numpy as onp

import jax
jax.config.update('jax_enable_x64', True)
from jax import numpy as jnp  # noqa: E402

import train_multistate_m3md as ms  # noqa: E402
import dpa4c_m3md, mace_m3md, m3md  # noqa: E402,E401

ICE = '../aa_reference/ice_ref/targets/tip4pice_ice_T255_osite.npz'
cfg = dict(rcut=0.6, channels=128, lmax=2, n_radial=24, radial_modes=0, neuron=(64, 64, 64))
d = onp.load(ICE)
box = jnp.asarray(d['box'], dtype=jnp.float64)
rng = onp.random.default_rng(0)
pos = jnp.asarray(onp.mod(d['r_init'] + rng.normal(0, 0.01, d['r_init'].shape), d['box']), dtype=jnp.float64)
pot = dpa4c_m3md.DPA4CPriorPotential(cfg, seed=11, calibration_frames=[(onp.asarray(pos), onp.asarray(box))],
                                     calibration_mode='standardize')
params = jax.tree.map(lambda x: jnp.asarray(x, dtype=jnp.float64), pot.init_params)
# make the learned part non-trivial: random perturbation of all parameters
leaves, tdef = jax.tree.flatten(params)
keys = jax.random.split(jax.random.PRNGKey(3), len(leaves))
params = jax.tree.unflatten(tdef, [x + 0.05 * jax.random.normal(k, x.shape, x.dtype) * (jnp.std(x) + 1e-3)
                                   for x, k in zip(leaves, keys)])
st = m3md.from_system(pos, mass=18.0154, cell=box)
builder = mace_m3md.make_neighbor_builder(st, 0.6, skin=0.05, capacity_margin=1.3)
edges = builder.build(st)
args = (pos, edges.senders, edges.receivers, edges.n_edge, box)

u3, du3 = jax.jit(ms.make_frame_energy_strain_axes_fn(pot))(params, *args)
u1, du1 = jax.jit(pot.make_frame_energy_strain_fn())(params, *args)
uw, W = jax.jit(pot.make_frame_energy_virial_fn())(params, *args)
frame_e = jax.jit(pot.make_frame_energy_fn())
h = 1e-5
fd = []
for a in range(3):
    e = jnp.zeros(3).at[a].set(h)
    up = frame_e(params, pos * (1 + e), edges.senders, edges.receivers, edges.n_edge, box * (1 + e))
    um = frame_e(params, pos * (1 - e), edges.senders, edges.receivers, edges.n_edge, box * (1 - e))
    fd.append((up - um) / (2 * h))
fd = jnp.asarray(fd)

fails = []


def check(label, a, b, tol):
    a, b = onp.asarray(a), onp.asarray(b)
    rel = float(onp.max(onp.abs(a - b)) / max(onp.max(onp.abs(b)), 1e-12))
    ok = rel < tol
    fails.extend([] if ok else [label])
    print(f'{"PASS" if ok else "FAIL"}  {label}: rel err {rel:.2e} (tol {tol:g})  {a} vs {b}')


print(f'U = {float(u3):.6f} kJ/mol (strain fn) | {float(u1):.6f} (scalar fn) | {float(uw):.6f} (virial fn)')
check('dU/deps_a vs -diag(W)', du3, -jnp.diag(W), 1e-8)
check('sum_a dU/deps_a vs scalar dU/deps', jnp.sum(du3), du1, 1e-8)
check('dU/deps_a vs central FD (h=1e-5)', du3, fd, 1e-6)

# 4. parameter gradient through the forward-mode strain (reverse-over-linearize)
def loss(p):
    return jnp.sum(ms.make_frame_energy_strain_axes_fn(pot)(p, *args)[1] ** 2)


g = jax.jit(jax.grad(loss))(params)
v = jax.tree.unflatten(tdef, [jax.random.normal(k, x.shape, x.dtype) for x, k in
                              zip(leaves, jax.random.split(jax.random.PRNGKey(7), len(leaves)))])
dirderiv = sum(jnp.vdot(a, b) for a, b in zip(jax.tree.leaves(g), jax.tree.leaves(v)))
eps = 1e-6
lp = jax.jit(loss)(jax.tree.map(lambda x, y: x + eps * y, params, v))
lm = jax.jit(loss)(jax.tree.map(lambda x, y: x - eps * y, params, v))
check('d/dtheta sum_a (dU/deps_a)^2 along random v vs FD', dirderiv, (lp - lm) / (2 * eps), 1e-5)
print('ALL PASS' if not fails else f'FAILED: {fails}')
sys.exit(1 if fails else 0)
