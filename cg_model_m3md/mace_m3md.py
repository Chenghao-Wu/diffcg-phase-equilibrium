"""
MACE (mace-jax) 1-site CG water potential on the m3md engine.

Adapter between the mace-jax nnx MACE model (same construction as
mace_energy.py, which trains it via jax-md / chemtrain) and m3md's
Potential / propagator API. Units stay nm / kJ/mol / amu / ps throughout
(the nm/amu/kJ-mol system is self-consistent: the time unit is 1 ps).

Provided:

  * MACEPriorPotential (m3md.BasePotential): total CG energy
        E(R) = E_MACE(R; params) + E_prior(R; fixed LJ repulsion)
    for MD propagation with m3md integrators (forces via BasePotential).
  * frame_energy_virial_fn: per-frame (U, virial W) evaluation used by the
    DiffTRe reweighting loss — one value_and_grad over the edge
    displacements, no force pass:
        W = -sum_e d_e x dE/dd_e   (m3md.potential._edge_virial formula)
    valid because the model is translation invariant (all position
    dependence enters through minimum-image edge vectors).
  * make_neighbor_builder: NeighborListBuilder sized for this system.

Graph convention (identical to mace_energy._build_graph, the ground truth
v7 trained with): m3md edges are undirected (i < j); they are doubled into
directed edges (i->j, j->i). m3md's displacement for edge e is
d = MIC(r_sender - r_receiver); mace_jax computes
vectors = pos[receiver] - pos[sender] + shifts and wants the minimum-image
vector MIC(r_receiver - r_sender) = -d, so shifts = -dvec - base with
base = pos[recv] - pos[send]. Invalid (padding) edges are rewired as
self-loops distributed across the nodes (NOT all onto the padding node —
an all-to-one scatter serializes, ~2.3x per-edge penalty), still with a
huge shift (PAD_SHIFT) so mace_jax's PolynomialCutoff (exactly 0 for
r >= r_max, radial.py:150) kills their radial embedding. Edges in the
Verlet skin region (r > r_max) are harmless for the same reason.
"""
from functools import partial

import numpy as onp
from flax import nnx

import jax
import jax.numpy as jnp

import mace_energy  # noqa: E402  (same directory)

import m3md
from m3md.cells import batched_displacement
from m3md.partition import edge_valid_mask

# Shift given to padded edges: length >> r_max -> polynomial cutoff = 0.
PAD_SHIFT = 1.0e4  # nm (same value as mace_energy.PAD_SHIFT)

# Default model: 1-layer MACE for 1-site CG water, r_max 0.8 nm, channels as
# the v7 run (128x0e+128x1o). avg_num_neighbors scaled from the 0.6 nm
# default (30) by (0.8/0.6)^3 to match the true coordination at 0.8 nm.
MACE_M3MD_DEFAULT_CONFIG = dict(
    r_max=0.8,                      # nm, must match the neighbor-list cutoff
    max_ell=1,
    hidden_irreps='128x0e+128x1o',
    correlation=3,
    num_interactions=1,
    radial_MLP=(32, 32),
    avg_num_neighbors=71.1,
)

# Excluded-volume prior (delta-learning), same as mace_energy.PRIOR_DEFAULTS
# with r_cutoff following the MACE r_max (shared neighbor list).
PRIOR_DEFAULTS = dict(
    sigma=0.3165,     # nm (SPC oxygen)
    epsilon=1.0,      # kJ/mol
    exp=12.0,
    r_onset=0.5,      # nm
)


def _prior_energies(r2, valid, sigma, epsilon, exp, r_onset, r_cut):
    """Repulsion prior on squared distances, replicating jax-md exactly.

    u(r) = S(r) * epsilon * (sigma / r)^exp with the HOOMD C1 switch
    S(r) = 1                                   r < r_onset
         = (rc^2-r^2)^2 (rc^2+2r^2-3ro^2)/(rc^2-ro^2)^3   r_onset <= r < r_cut
         = 0                                   r >= r_cut
    (jax_md.energy.multiplicative_isotropic_cutoff applied to
    jax_md_mod.custom_energy.generic_repulsion).
    """
    rc2 = r_cut ** 2
    ro2 = r_onset ** 2
    switch_inner = ((rc2 - r2) ** 2 * (rc2 + 2.0 * r2 - 3.0 * ro2)
                    / (rc2 - ro2) ** 3)
    switch = jnp.where(r2 < ro2, 1.0,
                       jnp.where(r2 < rc2, switch_inner, 0.0))
    # guard padded/invalid slots so the division can never produce 0 * inf
    r2_safe = jnp.where(valid, r2, jnp.ones_like(r2))
    u = epsilon * (sigma / jnp.sqrt(r2_safe)) ** exp
    return u * switch * valid


class MACEPriorPotential(m3md.BasePotential):
    """Total CG potential: MACE (trainable params) + fixed repulsion prior.

    ``params`` is the mace_jax pure-dict param pytree (from
    ``nnx.split(model, nnx.Param, ...)[1].to_pure_dict()``); the prior
    constants are closed over and never trained.
    """

    def __init__(self, config=None, prior_params=None, seed=0,
                 length_scale=10.0, repulsion_prior=True):
        self.config = {**MACE_M3MD_DEFAULT_CONFIG, **(config or {})}
        self.length_scale = length_scale
        model = mace_energy.build_mace_model(
            self.config, seed, length_scale=length_scale)
        # split off trainable nnx.Param leaves; everything else (bessel
        # weights, layout configs, normalization constants) closes over.
        graphdef, param_state, rest = nnx.split(model, nnx.Param, ...)
        self.graphdef = graphdef
        self.rest = rest
        self.init_params = param_state.to_pure_dict()
        pp = {**PRIOR_DEFAULTS, **(prior_params or {})}
        pp.setdefault('r_cut', self.config['r_max'])
        self.prior = pp if repulsion_prior else None

    # ---------------------------------------------------------------- core
    def _mace_energy(self, params, pos, senders, receivers, valid, dvec_u):
        """MACE energy of the single system from edge displacements.

        pos [N, 3] nm; senders/receivers [C] int; valid [C] bool;
        dvec_u [C, 3] undirected minimum-image displacements
        MIC(r_sender - r_receiver), zeros on invalid slots.
        """
        ls = self.length_scale
        n = pos.shape[0]
        R_real = jnp.concatenate([pos, jnp.zeros((1, 3), dtype=pos.dtype)],
                                 axis=0)
        # directed edges both ways (message passing needs j->i and i->j)
        si = jnp.concatenate([senders, receivers])
        sj = jnp.concatenate([receivers, senders])
        sv = jnp.concatenate([valid, valid])
        dvec = jnp.concatenate([dvec_u, -dvec_u])
        # invalid edges -> self-loops distributed across all nodes, NOT all
        # onto padding node n: an all-to-one scatter into node n serializes
        # (measured: ~2.3x the cost of a valid edge). Self-loops with
        # pad_vec shift are equally inert (polynomial cutoff = 0) but the
        # scatter targets are spread over the whole system.
        loop = jnp.arange(si.shape[0], dtype=si.dtype) % n
        ii = jnp.where(sv, si, loop)
        jj = jnp.where(sv, sj, loop)
        base = R_real[jj] - R_real[ii]
        # mace vector = MIC(r_recv - r_send) = -dvec; shift = vector - base
        pad_vec = jnp.array([PAD_SHIFT, 0.0, 0.0], dtype=pos.dtype)
        shifts = jnp.where(sv[:, None], -dvec - base, pad_vec)
        data = {
            'positions': R_real * ls,
            'cell': jnp.zeros((2, 3, 3), dtype=pos.dtype),
            'shifts': shifts * ls,
            'edge_index': jnp.stack([ii, jj]).astype(jnp.int32),
            'batch': jnp.concatenate([jnp.zeros(n, dtype=jnp.int32),
                                      jnp.ones(1, dtype=jnp.int32)]),
            'ptr': jnp.array([0, n, n + 1], dtype=jnp.int32),
            'node_attrs': jnp.ones((n + 1, 1), dtype=pos.dtype),
        }
        model = nnx.merge(self.graphdef, params, self.rest)
        out = model(data, compute_force=False, compute_stress=False)
        return out['energy'][0]        # drop the padding graph

    def _total_energy_from_d(self, params, pos, senders, receivers, valid,
                             dvec_u):
        """E_MACE + E_prior as a function of the edge displacements only.

        Positions enter the MACE term solely through dvec_u (the shifts
        cancel them exactly), so the displacement gradient gives the exact
        virial; the prior depends on |dvec_u| directly.
        """
        energy = self._mace_energy(params, pos, senders, receivers, valid,
                                   dvec_u)
        if self.prior is not None:
            r2 = jnp.sum(dvec_u * dvec_u, axis=-1)
            energy = energy + jnp.sum(_prior_energies(r2, valid, **self.prior))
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
            params, state.particles.position, edges.senders, edges.receivers,
            valid, dvec_u)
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
            return self._total_energy_from_d(params, pos, senders, receivers,
                                             valid, d)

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
                return self._total_energy_from_d(params, pos, senders,
                                                 receivers, valid, dv)

            energy, g_d = jax.value_and_grad(energy_from_d)(d)
            virial = -jnp.einsum('ea,eb->ab', d, g_d)
            return energy, virial

        return frame_uw


def make_neighbor_builder(state, r_max, skin=0.05, capacity_margin=1.15):
    """NeighborListBuilder with a static capacity sized from a measured build.

    cutoff = r_max (MACE applies its own polynomial cutoff; skin edges are
    harmless). Capacity = measured n_edge at ``state`` * margin (the
    builder's own density estimate overshoots by ~26%, and every padded
    slot costs ~2.3x a real edge: padded edges are rewired onto a single
    padding node in the MACE graph and that all-to-one scatter
    serializes. Measured 2026-10-03 at 0.8 nm + 0.1 skin, energy-only:
    11.9 ms at zero padding vs 29.5 ms at 1.64x padding). n_edge
    fluctuates only ~0.6% over 4 ps of Langevin dynamics, so a 1.15
    margin over the measured count is ample; callers must still check
    ``edges.overflow`` after builds and grow/rebuild if set.
    """
    builder = m3md.NeighborListBuilder(cutoff=r_max, skin=skin).resolve(state)
    measured = int(builder.build(state).n_edge)
    capacity = max(1, int(onp.ceil(measured * capacity_margin)))
    return builder.with_capacity(capacity)
