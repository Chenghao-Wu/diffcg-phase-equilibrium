"""
Constant-pressure Langevin dynamics for the m3md CG potentials (DPA4CPriorPotential / MACEPriorPotential).

m3md has NVE and Langevin NVT only, and these potentials cannot return a virial inside m3md's
force_evaluate. This module adds, without touching m3md or the potential classes:

  make_energy_forces_virial(pot)  one value_and_grad over the minimum-image edge displacements
      d_e = MIC(r_sender - r_receiver) gives energy, forces and the virial tensor
      W = -sum_e d_e (x) dE/dd_e (m3md convention, positive for repulsion; identical to
      pot.make_frame_energy_virial_fn and to -dU/deps used by the training pressure).

  make_npt_run(...)  Langevin BAOAB + stochastic cell rescaling (C-rescale, Bernetti & Bussi, JCP 153,
      114107 (2020)) for one orthorhombic box, every `nstpcouple` steps, as a jitted lax.scan:
        B A O A [C] (neighbor update | forced rebuild after C) F B
      Pressure tensor P_ab = (sum_i m v_ia v_ib + W_ab) / V, with W from the last force evaluation.
      Log-length updates over dtc = nstpcouple * dt (P0, P in kJ/mol/nm^3, beta_T in nm^3 mol/kJ):
        iso:       d ln V   = -(beta/tau)(P0 - P - kT/V) dtc + sqrt(2 kT beta dtc / (V tau)) xi;
                   mu_a = exp(d ln V / 3)
        semiiso:   d ln L_x = d ln L_y = -(beta_xy/(3 tau))(P0 - (Pxx+Pyy)/2 - kT/(2V)) dtc
                                         + sqrt(kT beta_xy dtc / (3 V tau)) xi_1
                   d ln L_z = -(beta_z/(3 tau))(P0 - Pzz - kT/V) dtc + sqrt(2 kT beta_z dtc / (3 V tau)) xi_2
      (overdamped Langevin on the log box lengths with mobilities beta/(3 V tau) per length; the
      semi-isotropic form matches GROMACS's C-rescale up to the O(kT/V) ~ 1 bar measure term).
      Positions and cell are scaled by mu, velocities by 1/mu. After a cell change the neighbor list
      is rebuilt (m3md's skin criterion does not account for box changes).

Units: nm, ps, amu, kJ/mol. 1 bar = 1/16.6054 kJ/mol/nm^3.
"""
import dataclasses
from typing import NamedTuple

import jax
import jax.numpy as jnp

BAR = 1.0 / 16.6054
DENSITY_FACTOR = 18.0154e-3 / 6.02214076e23 / 1e-27   # kg/m^3 per (molecules / nm^3), 1-site water


def make_energy_forces_virial(pot):
    def efv(params, state, edges):
        d, valid = pot.edge_displacements(state, edges)
        n = state.particles.position.shape[0]

        def e_of(dv):
            return pot._total_energy_from_d(params, edges.senders, edges.receivers, valid, dv, n)

        energy, g = jax.value_and_grad(e_of)(d)
        g = g * valid[:, None].astype(g.dtype)
        # d = r_s - r_r  ->  dE/dr_s = +g, dE/dr_r = -g ; F = -dE/dr
        forces = (jax.ops.segment_sum(-g, edges.senders, num_segments=n)
                  + jax.ops.segment_sum(g, edges.receivers, num_segments=n))
        virial = -jnp.einsum('ea,eb->ab', d, g)
        return energy, forces, virial
    return efv


class NPTCarry(NamedTuple):
    state: object
    edges: object
    energy: jax.Array
    forces: jax.Array
    virial: jax.Array
    step: jax.Array
    overflow: jax.Array


def initialize(pot, params, builder, state):
    params = jax.tree.map(jnp.asarray, params)
    edges = builder.build(state)
    e, f, w = make_energy_forces_virial(pot)(params, state, edges)
    return NPTCarry(state, edges, e, f, w, jnp.asarray(0, jnp.int32), edges.overflow)


def _set(state, position, velocity, cell):
    p = dataclasses.replace(state.particles, position=position, velocity=velocity)
    s = dataclasses.replace(state.systems, cell=cell[None, :])
    return dataclasses.replace(state, particles=p, systems=s)


def pressure_tensor_diag(state, virial):
    m = state.particles.mass[:, None]
    box = state.systems.cell[0]
    return (jnp.sum(m * state.particles.velocity ** 2, axis=0) + jnp.diag(virial)) / jnp.prod(box)


def make_npt_run(pot, params, builder, dt, gamma, kT, *, mode='iso', P0_bar=1.0,
                 compressibility_bar=(4.5e-5, 4.5e-5), tau_p=2.0, nstpcouple=10,
                 n_frames=100, steps_per_frame=250):
    """Returns jitted run(carry, key) -> (carry, frames). mode: 'iso' | 'semiiso' | 'nvt'.
    compressibility_bar = (beta_xy, beta_z) in 1/bar (iso uses the first)."""
    efv = make_energy_forces_virial(pot)
    params = jax.tree.map(jnp.asarray, params)   # checkpoints hold numpy leaves; closed-over numpy params would
    p0 = P0_bar * BAR                            # make the model index a numpy embedding table with tracers
    b_xy, b_z = (c / BAR for c in compressibility_bar)          # 1/bar -> nm^3 mol/kJ
    c1 = jnp.exp(-gamma * dt)
    c2 = jnp.sqrt(1.0 - c1 ** 2)
    dtc = nstpcouple * dt

    def crescale(r, v, box, w, m, key):
        V = jnp.prod(box)
        paa = (jnp.sum(m * v ** 2, axis=0) + jnp.diag(w)) / V
        xi = jax.random.normal(key, (2,), dtype=r.dtype)
        if mode == 'iso':
            p = jnp.mean(paa)
            dlnv = (-(b_xy / tau_p) * (p0 - p - kT / V) * dtc
                    + jnp.sqrt(2.0 * kT * b_xy * dtc / (V * tau_p)) * xi[0])
            lnmu = jnp.full(3, dlnv / 3.0)
        else:
            pxy = 0.5 * (paa[0] + paa[1])
            l_xy = (-(b_xy / (3.0 * tau_p)) * (p0 - pxy - kT / (2.0 * V)) * dtc
                    + jnp.sqrt(kT * b_xy * dtc / (3.0 * V * tau_p)) * xi[0])
            l_z = (-(b_z / (3.0 * tau_p)) * (p0 - paa[2] - kT / V) * dtc
                   + jnp.sqrt(2.0 * kT * b_z * dtc / (3.0 * V * tau_p)) * xi[1])
            lnmu = jnp.stack([l_xy, l_xy, l_z])
        mu = jnp.exp(lnmu)
        return r * mu, v / mu, box * mu

    def step(carry, key):
        k_o, k_c = jax.random.split(key)
        st = carry.state
        m = st.particles.mass[:, None]
        box = st.systems.cell[0]
        v = st.particles.velocity + 0.5 * dt * carry.forces / m
        r = st.particles.position + 0.5 * dt * v
        v = c1 * v + c2 * jnp.sqrt(kT / m) * jax.random.normal(k_o, v.shape, v.dtype)
        r = jnp.mod(r + 0.5 * dt * v, box)
        if mode == 'nvt':
            do_c = jnp.asarray(False)
        else:
            do_c = (carry.step % nstpcouple) == (nstpcouple - 1)
            r, v, box = jax.lax.cond(do_c, lambda a: crescale(*a, carry.virial, m, k_c),
                                     lambda a: a, (r, v, box))
        st = _set(st, r, v, box)
        edges = jax.lax.cond(do_c, lambda: builder.build_with_capacity(st, carry.edges.capacity),
                             lambda: builder.update(st, carry.edges))
        e, f, w = efv(params, st, edges)
        v = v + 0.5 * dt * f / m
        st = _set(st, r, v, box)
        return NPTCarry(st, edges, e, f, w, carry.step + 1, carry.overflow | edges.overflow), None

    def frame(carry, key):
        carry, _ = jax.lax.scan(step, carry, jax.random.split(key, steps_per_frame))
        st = carry.state
        out = dict(pos=st.particles.position, box=st.systems.cell[0], energy=carry.energy,
                   p_axes=pressure_tensor_diag(st, carry.virial), n_edge=carry.edges.n_edge)
        return carry, out

    def run(carry, key):
        return jax.lax.scan(frame, carry, jax.random.split(key, n_frames))

    return jax.jit(run)
