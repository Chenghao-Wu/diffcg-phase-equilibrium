"""
DPA-4C (deepmd-kit) potential on the m3md engine.

Adapter between the flax-nnx DPA-4C energy model (dpa4c_energy.py, the
validated JAX port of DeePMD-kit's DPA4C descriptor) and m3md's
Potential / propagator API — the DPA-4C analog of mace_m3md.py. Units stay
nm / kJ/mol / amu / ps throughout (the nm/amu/kJ-mol system is
self-consistent: the time unit is 1 ps).

Provided:

  * DPA4CPriorPotential (m3md.BasePotential): total CG energy
        E(R) = E_DPA4C(R; params) + E_prior(R; fixed LJ repulsion)
    for MD propagation with m3md integrators (forces via BasePotential).
  * frame_energy / frame_energy_virial fns: per-frame (U, virial W)
    evaluation for the DiffTRe reweighting loss — one value_and_grad over
    the edge displacements, no force pass:
        W = -sum_e d_e x dE/dd_e   (m3md.potential._edge_virial formula)
    valid because the model is translation invariant (all position
    dependence enters through minimum-image edge vectors).
  * make_neighbor_builder: re-exported from mace_m3md (potential-
    independent; measured-n_edge sizing).

Graph mapping (much simpler than MACE's, see dpa4c_energy.py): m3md edges
are undirected (i < j); DPA-4C needs directed edges in both directions
(every center's shell is reduced onto), so edges are doubled with
edge_vec = MIC(r_sender - r_receiver) = [d, -d] — exactly the convention
the descriptor expects (edge_vec = r_neighbor - r_center). DPA-4C carries
an explicit edge_mask, so invalid (padding) slots contribute exactly zero:
no padding node, no PAD_SHIFT, and no all-to-one scatter penalty.
"""
from functools import partial

import numpy as onp
from flax import nnx

import jax
import jax.numpy as jnp

import dpa4c_energy  # noqa: E402  (same directory)
import mace_m3md    # noqa: E402  (prior energies + neighbor builder)

import m3md
from m3md.cells import batched_displacement
from m3md.partition import edge_valid_mask

# Default model: Neo-grade DPA-4C for 1-site CG water, rcut 0.6 nm,
# single "species" (oxygen). Same defaults as dpa4c_energy.
DPA4C_M3MD_DEFAULT_CONFIG = dict(dpa4c_energy.DPA4C_DEFAULT_CONFIG)

# Excluded-volume prior (delta-learning), same as mace_energy.PRIOR_DEFAULTS
# with r_cutoff following the descriptor rcut (shared neighbor list).
PRIOR_DEFAULTS = dict(mace_m3md.PRIOR_DEFAULTS)


class DPA4CPriorPotential(m3md.BasePotential):
    """Total CG potential: DPA-4C (trainable params) + fixed repulsion prior.

    ``params`` is the pure-dict param pytree of the DPA-4C model (from
    ``nnx.split(model, nnx.Param, ...)[1].to_pure_dict()``); the prior
    constants are closed over and never trained. Atom types are fixed at
    construction (CG water: all type 0) and closed over as well.

    ``calibration_frames`` (iterable of (positions [N, 3] nm, box [3] nm))
    enables the descriptor output calibration (dpa4c_energy.
    calibrate_descriptor, ``calibration_mode`` 'rms' = DeePMD reference or
    'standardize' = per-feature mean/std) measured at the init params; the
    resulting (mean, stddev) are kept in ``descriptor_stats`` (None when
    disabled, i.e. the previous mean 0 / std 1 behavior). The calibration
    is a function of (config, seed, frames, mode), but float32 rounding
    differs between devices (GPU vs CPU: up to ~2e-3 relative in the
    smallest-variance features), so restarts and offline analyses should
    pass the run's saved ``descriptor_stats`` = (mean, stddev) instead,
    which are set verbatim and take precedence over calibration_frames.
    """

    def __init__(self, config=None, prior_params=None, seed=0,
                 length_scale=10.0, repulsion_prior=True, atypes=None,
                 calibration_frames=None, calibration_mode='rms',
                 descriptor_stats=None):
        self.config = {**DPA4C_M3MD_DEFAULT_CONFIG, **(config or {})}
        self.length_scale = length_scale
        model = dpa4c_energy.build_dpa4c_model(
            self.config, seed, length_scale=length_scale)
        self.descriptor_stats = None
        if descriptor_stats is not None:
            mean, stddev = (onp.asarray(x, dtype=onp.float64)
                            for x in descriptor_stats)
            dim = model.descriptor.get_dim_out()
            if mean.shape != (dim,) or stddev.shape != (dim,):
                raise ValueError(f'descriptor_stats must have shape ({dim},),'
                                 f' got {mean.shape} and {stddev.shape}')
            model.descriptor.set_stat_mean_and_stddev(mean, stddev)
            self.descriptor_stats = (mean, stddev)
        elif calibration_frames is not None:
            self.descriptor_stats = dpa4c_energy.calibrate_descriptor(
                model, calibration_frames, length_scale=length_scale,
                atypes=atypes, mode=calibration_mode)
        # split off trainable nnx.Param leaves; fixed layouts (coupling
        # tensors, indices, calibration) close over as constants.
        graphdef, param_state, rest = nnx.split(model, nnx.Param, ...)
        self.graphdef = graphdef
        self.rest = rest
        self.init_params = param_state.to_pure_dict()
        self.atypes = atypes  # None -> all type 0
        pp = {**PRIOR_DEFAULTS, **(prior_params or {})}
        pp.setdefault('r_cut', self.config['rcut'])
        self.prior = pp if repulsion_prior else None

    # ---------------------------------------------------------------- core
    def _dpa4c_energy(self, params, senders, receivers, valid, dvec_u,
                      n_nodes):
        """DPA-4C energy of the single system from undirected edges.

        senders/receivers [C] int (i < j); valid [C] bool; dvec_u [C, 3]
        undirected minimum-image displacements MIC(r_sender - r_receiver),
        zeros on invalid slots; n_nodes = N.
        """
        # directed edges both ways: every center's shell reduces onto it;
        # dvec_u is in nm, the model consumes model units (length_scale)
        snd = jnp.concatenate([senders, receivers])
        rcv = jnp.concatenate([receivers, senders])
        mask = jnp.concatenate([valid, valid])
        dvec = jnp.concatenate([dvec_u, -dvec_u]) * self.length_scale
        atype = (jnp.zeros(n_nodes, dtype=jnp.int32)
                 if self.atypes is None else self.atypes)
        model = nnx.merge(self.graphdef, params, self.rest)
        return model(atype, snd, rcv, dvec, mask)

    def _total_energy_from_d(self, params, senders, receivers, valid,
                             dvec_u, n_nodes):
        """E_DPA4C + E_prior as a function of the edge displacements only.

        dvec_u is in nm: the DPA-4C model scales to model units internally,
        and the prior constants are nm. Positions enter solely through
        dvec_u, so the displacement gradient gives the exact virial; the
        prior depends on |dvec_u| directly.
        """
        energy = self._dpa4c_energy(params, senders, receivers, valid,
                                    dvec_u, n_nodes)
        if self.prior is not None:
            r2 = jnp.sum(dvec_u * dvec_u, axis=-1)
            energy = energy + jnp.sum(
                mace_m3md._prior_energies(r2, valid, **self.prior))
        return energy

    def edge_displacements(self, state, edges):
        """Minimum-image MIC(r_sender - r_receiver) per edge, 0 on padding."""
        p = state.particles
        i, j = edges.senders, edges.receivers
        sys_e = p.system[i]
        d = batched_displacement(p.position[i], p.position[j],
                                 state.systems.cell[sys_e],
                                 state.systems.periodic[sys_e])
        valid = edge_valid_mask(edges)
        return d * valid[:, None].astype(d.dtype), valid

    # ------------------------------------------------------- m3md Potential
    def energy_per_system(self, params, state, edges):
        if edges is None:
            edges = m3md.dense_edges(state)
        dvec_u, valid = self.edge_displacements(state, edges)
        energy = self._total_energy_from_d(
            params, edges.senders, edges.receivers, valid, dvec_u,
            state.particles.position.shape[0])
        return jnp.atleast_1d(energy)

    # ------------------------------------------------- DiffTRe frame evals
    @staticmethod
    def _frame_displacements(pos, senders, receivers, n_edge, box):
        """MIC(r_sender - r_receiver) per edge slot, 0 on padding slots."""
        capacity = senders.shape[0]
        valid = jnp.arange(capacity) < n_edge
        d = m3md.minimum_image(pos[senders] - pos[receivers], box)
        d = d * valid[:, None].astype(d.dtype)
        return d, valid

    def make_frame_energy_fn(self):
        """Per-frame energy: (params, pos, snd, rcv, n_edge, box) -> U."""

        def frame_energy(params, pos, senders, receivers, n_edge, box):
            d, valid = self._frame_displacements(pos, senders, receivers,
                                                 n_edge, box)
            return self._total_energy_from_d(params, senders, receivers,
                                             valid, d, pos.shape[0])

        return frame_energy

    def make_frame_energy_virial_fn(self):
        """Per-frame (U, virial tensor W) in one displacement-grad pass.

        W = -sum_e d_e x dE/dd_e  (m3md.potential._edge_virial); exact for
        this translation-invariant energy (all position dependence enters
        through the edge displacements).
        """
        def frame_uw(params, pos, senders, receivers, n_edge, box):
            d, valid = self._frame_displacements(pos, senders, receivers,
                                                 n_edge, box)

            def energy_from_d(dv):
                return self._total_energy_from_d(params, senders, receivers,
                                                 valid, dv, pos.shape[0])

            energy, g_d = jax.value_and_grad(energy_from_d)(d)
            virial = -jnp.einsum('ea,eb->ab', d, g_d)
            return energy, virial

        return frame_uw

    def make_frame_energy_strain_fn(self):
        """Per-frame (U, dU/d(eps)) in one forward-mode JVP pass.

        The scalar strain derivative dU/deps at eps=0 of
        U((1+eps) pos, (1+eps) box) equals -Tr W (the negative virial
        trace; FD-verified against the displacement-grad virial and the
        box-strain identity). Mathematically identical to Tr W from
        make_frame_energy_virial_fn, but forward-mode: the parameter
        gradient of the DiffTRe pressure loss is then
        reverse-over-forward (~4x forward cost) instead of nested
        reverse-over-reverse (measured ~1000x forward cost, 1.8 s/frame,
        2026-10-04).
        """
        frame_e = self.make_frame_energy_fn()

        def frame_ue(params, pos, senders, receivers, n_edge, box):
            def u_of(eps):
                return frame_e(params, pos * (1.0 + eps), senders,
                               receivers, n_edge, box * (1.0 + eps))

            return jax.jvp(u_of, (0.0,), (1.0,))

        return frame_ue


def make_neighbor_builder(state, r_max, skin=0.05, capacity_margin=1.15):
    """NeighborListBuilder sized from a measured build (see mace_m3md).

    DPA-4C masks padded slots exactly, so padding costs compute but has no
    all-to-one scatter penalty; the tight measured sizing still avoids
    wasted per-slot work.
    """
    return mace_m3md.make_neighbor_builder(
        state, r_max, skin=skin, capacity_margin=capacity_margin)
