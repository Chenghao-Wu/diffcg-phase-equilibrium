#!/usr/bin/env python
"""Validation of the DPA-4C m3md adapter (dpa4c_m3md.py) against the
chemtrain template path (dpa4c_energy.make_dpa4c_template, already
validated bit-exact against the official dpmodel reference).

Checks:
  1. energy + forces of DPA4CPriorPotential vs the chemtrain template
     (same params, r_init frame)
  2. per-frame virial from make_frame_energy_virial_fn vs FD box strain
  3. 2 ps Langevin BAOAB smoke at init params (finite, ~300 K, no overflow)

Run:
  cd cg_model && XLA_PYTHON_CLIENT_MEM_FRACTION=0.3 \
  PYTHONPATH=/home/zhenghaowu/m3md/src ../venv-train/bin/python test_dpa4c_m3md.py
"""
import os
import sys
import time
from pathlib import Path

import numpy as onp

import jax
jax.config.update('jax_default_matmul_precision', 'highest')
from jax import numpy as jnp, random  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, os.environ.get('M3MD', '/home/zhenghaowu/m3md/src'))

import dpa4c_energy  # noqa: E402
import dpa4c_m3md  # noqa: E402

import m3md  # noqa: E402
from jax_md import space  # noqa: E402
from jax_md_mod import custom_space  # noqa: E402

DATA = (Path(__file__).resolve().parent.parent
        / 'aa_reference/targets/tip4p2005_liq_T300.npz')
SEED = 11
MASS = 18.0154
KB = 0.0083145107

RESULTS = []


def report(name, ok, detail):
    RESULTS.append((name, ok))
    print(f'[{"PASS" if ok else "FAIL"}] {name}: {detail}', flush=True)


def main():
    data = onp.load(DATA)
    box = jnp.asarray(data['box'])
    r = jnp.asarray(data['r_init'])

    pot = dpa4c_m3md.DPA4CPriorPotential(None, seed=SEED)
    params = pot.init_params
    n_params = sum(x.size for x in jax.tree.leaves(params))

    # ---------------- reference: chemtrain template ----------------
    box_tensor, scale_fn = custom_space.init_fractional_coordinates(
        onp.asarray(box))
    displacement_fn, _ = space.periodic_general(
        box_tensor, fractional_coordinates=True, wrapped=True)
    neighbor_fn = dpa4c_energy.make_neighbor_fn(
        displacement_fn, onp.asarray(box), r_cutoff=0.6,
        dr_threshold=0.0, fractional_coordinates=True)
    template, template_params = dpa4c_energy.make_dpa4c_template(
        displacement_fn, box_tensor, config=None, seed=SEED,
        fractional_coordinates=True, repulsion_prior=True,
        length_scale=10.0)
    same = jax.tree.map(lambda a, b: bool(onp.allclose(a, b, rtol=1e-6,
                                                       atol=0.0)),
                        params, template_params)
    report('params pytree identical', all(jax.tree.leaves(same)),
           f'adapter vs template init_params allclose '
           f'({n_params} params)')

    energy_fn = template(params)
    r_frac = scale_fn(r)
    nbrs = neighbor_fn.allocate(r_frac, capacity_multiplier=1.5,
                                extra_capacity=1)
    e_ref, g_frac = jax.jit(jax.value_and_grad(
        lambda R: energy_fn(R, nbrs)))(r_frac)
    # space.transform's custom JVP passes position gradients through
    # unchanged, so dE/dR_frac IS the real-space gradient (see
    # memory: chemtrain-tf32-distance-noise).
    f_ref = -g_frac

    # ---------------- adapter ----------------
    state = m3md.from_system(r, mass=MASS, cell=box)
    builder = dpa4c_m3md.make_neighbor_builder(state, 0.6)
    edges = builder.build(state)
    out = jax.jit(lambda p, s, e: pot(p, s, e))(params, state, edges)
    e_m3 = float(out.energy.sum())
    f_m3 = onp.asarray(out.forces)

    e_ref = float(e_ref)
    de = abs(e_m3 - e_ref)
    f_ref = onp.asarray(f_ref)
    df = onp.abs(f_m3 - f_ref)
    rms_f = float(onp.sqrt(onp.mean(f_ref ** 2)))
    report('energy vs chemtrain', de < 0.05,
           f'E_m3md={e_m3:.4f} E_ref={e_ref:.4f} |dE|={de:.5f} kJ/mol')
    report('forces vs chemtrain',
           float(df.max()) < max(0.02 * rms_f, 0.5),
           f'max|dF|={df.max():.4f} rms|dF|={onp.sqrt(onp.mean(df**2)):.5f} '
           f'vs rms|F|={rms_f:.2f} kJ/mol/nm')

    # ---------------- virial FD ----------------
    frame_e = pot.make_frame_energy_fn()
    frame_uw = pot.make_frame_energy_virial_fn()
    snd, rcv, n_edge = edges.senders, edges.receivers, edges.n_edge
    u, w = jax.jit(frame_uw)(params, r, snd, rcv, n_edge, box)
    p_conf_w = float(jnp.trace(w) / (3.0 * jnp.prod(box)))
    eps = 1.0e-3
    u_plus = jax.jit(frame_e)(params, r * (1.0 + eps), snd, rcv, n_edge,
                              box * (1.0 + eps))
    u_minus = jax.jit(frame_e)(params, r * (1.0 - eps), snd, rcv, n_edge,
                               box * (1.0 - eps))
    volume = float(jnp.prod(box))
    p_conf_fd = -float(u_plus - u_minus) / (2.0 * eps * 3.0 * volume)
    rel = abs(p_conf_w - p_conf_fd) / max(abs(p_conf_fd), 1.0)
    report('virial vs FD strain', rel < 2.0e-3,
           f'TrW/3V={p_conf_w:.4f} -dU/dV={p_conf_fd:.4f} '
           f'kJ/mol/nm^3 rel_err={rel:.2e} (U={float(u):.3f})')

    # ---------------- MD smoke ----------------
    kbt = KB * 300.0
    key = random.PRNGKey(123)
    state = m3md.maxwell_velocities(state, key, kbt)
    md = m3md.initialize(pot, params, builder, state)
    n = state.particles.position.shape[0]
    prop = m3md.langevin_baoab(pot, params, builder, 0.002, 1.0, kbt)

    def log_fn(md):
        ke = 0.5 * MASS * jnp.sum(md.state.particles.velocity ** 2)
        return dict(energy=md.energies[0], ke=ke,
                    overflow=md.edges.overflow)

    def run(key, md):
        return m3md.run(prop, key, md, 1000, log=log_fn)

    t0 = time.time()
    md, logs = jax.jit(run)(key, md)
    jax.block_until_ready(logs)
    dt_ms = (time.time() - t0) * 1e3 / 1000.0
    energy = onp.asarray(logs['energy'])
    ke = onp.asarray(logs['ke'])
    temp = 2.0 * ke / (3.0 * (n - 1) * KB)
    finite = bool(onp.all(onp.isfinite(energy)) and onp.all(onp.isfinite(ke)))
    overflow = bool(onp.asarray(logs['overflow']).any()) or bool(
        md.edges.overflow)
    report('MD smoke 2 ps', finite and not overflow
           and 200.0 < float(temp[-20:].mean()) < 450.0,
           f'E[0]={energy[0]:.1f} E[-1]={energy[-1]:.1f} kJ/mol, '
           f'T(last 20)={temp[-20:].mean():.0f} K, overflow={overflow}, '
           f'{dt_ms:.2f} ms/step (incl. compile), '
           f'n_edge={int(edges.n_edge)} capacity={edges.capacity}')

    n_fail = sum(1 for _, ok in RESULTS if not ok)
    print(f'\n{len(RESULTS) - n_fail}/{len(RESULTS)} checks passed')
    sys.exit(1 if n_fail else 0)


if __name__ == '__main__':
    main()
