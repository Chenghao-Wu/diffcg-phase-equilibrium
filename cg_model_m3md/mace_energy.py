"""
MACE (mace-jax) 1-site CG water potential with a jax-md / chemtrain interface.

Replaces the Stillinger-Weber potential (sw_energy.py) by a message-passing
MACE model from reference/mace-jax. Units stay nm / kJ/mol / amu / ps:
positions are fed to the model in nm, the energy comes out in kJ/mol
(the model is trained from scratch, so its output scale defines the unit).

chemtrain interface (same contract as sw_energy.make_sw_template):

    template, init_params = make_mace_template(displacement_fn, reference_box)
    energy_fn = template(params)          # params: nested dict of jnp arrays
    E = energy_fn(R, neighbor)            # gradients flow to params and R
    E = energy_fn(R, neighbor, box=B)     # dynamic box (virial pressure path)

How the jax-md dense neighbor list is mapped onto a MACE graph:

  * The dense neighbor list idx (N, max_n) with padding value N becomes a
    fixed-shape edge list. Padded edges are rewired to a single extra
    *padding node* (index N) that sits in its own *padding graph*
    (batch = 1), mirroring jraph.pad_with_graphs: its energy contribution
    is scattered to graph 1 and discarded; we return energy[0].
  * Padded edges get a huge shift (PAD_SHIFT) so their length exceeds r_max
    and the polynomial cutoff kills their radial embedding (avoids the
    0/0 Bessel NaN at r = 0 as well).
  * Edge vectors under PBC are computed with the jax-md displacement
    function (minimum image, fractional or Cartesian coordinates) and
    passed to MACE via the standard positions + shifts convention:
        vectors = pos[receiver] - pos[sender] + shifts = displacement vector
    exactly, so box gradients (virial pressure) flow through both.
"""
from functools import partial

import numpy as onp
from e3nn_jax import Irreps
from flax import nnx

import jax.numpy as jnp
from jax_md import space
from jax_md_mod import custom_energy

from mace_jax.modules.models import MACE
from mace_jax.modules.blocks import (
    RealAgnosticInteractionBlock,
    RealAgnosticResidualInteractionBlock,
)

# Shift given to padded edges: length >> r_max -> polynomial cutoff = 0.
PAD_SHIFT = 1.0e4  # nm

# Default model: small MACE for 1-site CG water, single "species" (oxygen).
MACE_DEFAULT_CONFIG = dict(
    r_max=0.6,                     # nm, must match the neighbor-list cutoff
    num_bessel=8,
    num_polynomial_cutoff=5,
    max_ell=2,
    num_interactions=2,
    hidden_irreps='32x0e+32x1o+32x2e',
    MLP_irreps='16x0e',
    # mean O-O coordination within 0.6 nm for ~1 g/cm^3 water
    avg_num_neighbors=30.0,
    correlation=3,
    radial_MLP=(64, 64, 64),
    atomic_numbers=(8,),
    atomic_energies=(0.0,),        # kJ/mol per-particle offset, trainable
)

# Excluded-volume prior (delta-learning), as in the chemtrain CG-water
# Difftre example: the repulsive term of a Lennard-Jones potential,
# smoothly switched off between r_onset and r_cutoff. A randomly
# initialized MACE has no hard core, so particles would collapse in the
# first MD steps; the fixed prior prevents that and enforces Pauli
# exclusion while MACE learns the residual. Units nm / kJ/mol.
PRIOR_DEFAULTS = dict(
    sigma=0.3165,     # nm (SPC oxygen)
    epsilon=1.0,      # kJ/mol
    exp=12.0,
    r_onset=0.5,      # nm
    # r_cutoff defaults to the MACE r_max (shared neighbor list)
)


def build_mace_model(config=None, seed=0, length_scale=1.0):
    """Construct the flax nnx MACE module from a config dict.

    length_scale converts nm (outside units) to model units; r_max from the
    config is given in nm and scaled accordingly. The default template uses
    length_scale=10, so the model internally sees Angstrom-like numbers,
    which keeps the random initialization well conditioned.
    """
    cfg = {**MACE_DEFAULT_CONFIG, **(config or {})}
    return MACE(
        r_max=cfg['r_max'] * length_scale,
        num_bessel=cfg['num_bessel'],
        num_polynomial_cutoff=cfg['num_polynomial_cutoff'],
        max_ell=cfg['max_ell'],
        interaction_cls=RealAgnosticResidualInteractionBlock,
        interaction_cls_first=RealAgnosticInteractionBlock,
        atomic_energies=onp.asarray(cfg['atomic_energies'], dtype=float),
        atomic_numbers=tuple(cfg['atomic_numbers']),
        num_interactions=cfg['num_interactions'],
        num_elements=len(cfg['atomic_numbers']),
        hidden_irreps=Irreps(cfg['hidden_irreps']),
        MLP_irreps=Irreps(cfg['MLP_irreps']),
        avg_num_neighbors=cfg['avg_num_neighbors'],
        correlation=cfg['correlation'],
        radial_MLP=list(cfg['radial_MLP']),
        rngs=nnx.Rngs(seed),
    )


def _build_graph(R, neighbor, displacement_fn, box_tensor,
                 fractional_coordinates, length_scale=1.0):
    """MACE input dict from positions + jax-md dense neighbor list.

    Adds one padding node (index N) in a separate graph (batch index 1)
    that absorbs all padded edges; its outputs are discarded by the caller.
    Positions and shifts are multiplied by length_scale (nm -> model units).
    """
    n = R.shape[0]
    idx = neighbor.idx                                # (N, max_n), pad = N
    max_n = idx.shape[1]
    mask = idx < n                                    # (N, max_n)

    if fractional_coordinates:
        R_real = space.transform(box_tensor, R)       # fractional -> nm
    else:
        R_real = R
    # padding node at the origin
    R_real = jnp.concatenate([R_real, jnp.zeros((1, 3), dtype=R.dtype)],
                             axis=0)

    receivers_2d = jnp.broadcast_to(jnp.arange(n)[:, None], (n, max_n))
    senders = jnp.where(mask, idx, n).reshape(-1)
    receivers = jnp.where(mask, receivers_2d, n).reshape(-1)

    # minimum-image displacement vectors for all neighbor slots
    R_neigh = R[jnp.minimum(idx, n - 1)]              # (N, max_n, 3)
    dvec = space.map_neighbor(displacement_fn)(R, R_neigh).reshape(-1, 3)

    # standard MACE convention: vector = pos[recv] - pos[send] + shift
    base = R_real[receivers] - R_real[senders]
    pad_vec = jnp.array([PAD_SHIFT, 0.0, 0.0], dtype=R.dtype)
    shifts = jnp.where(mask.reshape(-1)[:, None], dvec - base, pad_vec)

    return {
        'positions': R_real * length_scale,
        'cell': jnp.zeros((2, 3, 3), dtype=R.dtype),
        'shifts': shifts * length_scale,
        'edge_index': jnp.stack([senders, receivers]).astype(jnp.int32),
        'batch': jnp.concatenate([jnp.zeros(n, dtype=jnp.int32),
                                  jnp.ones(1, dtype=jnp.int32)]),
        'ptr': jnp.array([0, n, n + 1], dtype=jnp.int32),
        'node_attrs': jnp.ones((n + 1, 1), dtype=R.dtype),
    }


def make_mace_template(displacement_fn, reference_box, config=None, seed=0,
                       fractional_coordinates=True, repulsion_prior=True,
                       prior_params=None, length_scale=10.0):
    """chemtrain-style template: params dict -> energy_fn(R, neighbor, **dyn).

    Args:
        displacement_fn: jax_md space displacement function. For
            fractional_coordinates=True this must be the fractional
            periodic_general displacement (as in the chemtrain CG-water
            example); the energy then depends on the box, which is required
            for the virial box-gradient pressure.
        reference_box: (3, 3) box tensor. Used to map fractional positions
            to nm and as fallback when no dynamic 'box' kwarg is given.
        config: optional overrides for MACE_DEFAULT_CONFIG.
        seed: RNG seed for weight initialization.
        fractional_coordinates: whether R is fractional (chemtrain default)
            or Cartesian nm.
        repulsion_prior: add the fixed LJ-repulsion excluded-volume prior
            (PRIOR_DEFAULTS) to the energy (delta-learning). Strongly
            recommended for MD with a from-scratch MACE.
        prior_params: optional overrides for PRIOR_DEFAULTS.
        length_scale: nm -> model-unit conversion for positions/shifts
            (default 10.0, i.e. the model sees Angstrom). The energy output
            is unscaled, so the model output unit is kJ/mol. Feeding the
            model Angstrom-scale distances keeps the random initialization
            at physical energy/force scales; with nm inputs the initial
            forces are ~100x larger and MD explodes.

    Returns:
        (template, init_params): template(params) -> energy_fn, and the
        initial trainable parameters as a nested dict of jnp arrays
        (optax-compatible pytree).
    """
    model = build_mace_model(config, seed, length_scale=length_scale)
    # split off trainable nnx.Param leaves; everything else (bessel weights,
    # layout configs, normalization constants) is closed over as constants.
    graphdef, param_state, rest = nnx.split(model, nnx.Param, ...)
    init_params = param_state.to_pure_dict()

    cfg = {**MACE_DEFAULT_CONFIG, **(config or {})}
    prior_fn = None
    if repulsion_prior:
        pp = {**PRIOR_DEFAULTS, **(prior_params or {})}
        prior_fn = custom_energy.generic_repulsion_neighborlist(
            displacement_fn, sigma=pp['sigma'], epsilon=pp['epsilon'],
            exp=pp['exp'], r_onset=pp['r_onset'],
            r_cutoff=pp.get('r_cutoff', cfg['r_max']),
            initialize_neighbor_list=False)

    def template(params):
        def energy_fn(R, neighbor, **dynamic_kwargs):
            # chemtrain's virial path passes a (strained) 'box' kwarg.
            box = dynamic_kwargs.get('box', reference_box)
            d = (partial(displacement_fn, **dynamic_kwargs)
                 if dynamic_kwargs else displacement_fn)
            data = _build_graph(R, neighbor, d, box, fractional_coordinates,
                                length_scale)
            model_merged = nnx.merge(graphdef, params, rest)
            out = model_merged(data, compute_force=False, compute_stress=False)
            energy = out['energy'][0]        # drop the padding graph
            if prior_fn is not None:
                energy = energy + prior_fn(R, neighbor, **dynamic_kwargs)
            return energy

        return energy_fn

    return template, init_params


# The dense neighbor-list builder is potential-independent; reuse it.
def make_neighbor_fn(displacement_fn, box, r_cutoff=0.6, **kwargs):
    from sw_energy import make_neighbor_fn as _make
    return _make(displacement_fn, box, r_cutoff=r_cutoff, **kwargs)
