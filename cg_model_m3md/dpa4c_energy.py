"""
DPA-4C (deepmd-kit) energy function with a jax-md / chemtrain interface.

JAX/flax-nnx port of DeePMD-kit's DPA4C descriptor + energy fitting, the
compact one-hop member of the DPA4 family: per-edge radial MLP -> ordered
type-pair FiLM conditioning x C^3 cutoff envelope -> degree-wise (l <= lmax)
moment reduction -> fixed invariant readout (exact Grams, Cartesian
bispectrum, projected quartic) -> per-type fitting MLP -> atomic energies.
No message passing: the neighbor shell is read exactly once.

Ported from the dpmodel (numpy/array-API) reference:
  deepmd/dpmodel/descriptor/dpa4c.py, dpa4c_nn/*, dpa4_nn/{radial,mlp,
  embedding}.py, dpmodel/utils/network.py, dpmodel/fitting/general_fitting.py
of https://github.com/deepmodeling/deepmd-kit (LGPL-3.0-or-later). The
Lebedev quadrature data in lebedev_rules.npz (same license) is used to build
the fixed Cartesian Gaunt coupling tensors. Initialization replicates the
dpmodel seeding (numpy default_rng over child_seed lists), so a model built
with the same (config, seed) has bit-identical initial parameters to the
reference; test_dpa4c_energy.py validates the forward pass against the
reference to float64 tolerance.

Units follow mace_energy.py: positions are fed in nm, rcut is configured in
nm, and length_scale (default 10) converts to Angstrom-like model units
inside, which keeps the random initialization well conditioned. The energy
output is unscaled: the model is trained from scratch, so its output scale
defines the energy unit (kJ/mol for the DiffTRe pipeline).

chemtrain interface (same contract as mace_energy.make_mace_template):

    template, init_params = make_dpa4c_template(displacement_fn, reference_box)
    energy_fn = template(params)          # params: nested dict of jnp arrays
    E = energy_fn(R, neighbor)            # gradients flow to params and R
    E = energy_fn(R, neighbor, box=B)     # dynamic box (virial pressure path)

Neighbor-graph handling differs from MACE: DPA4C carries an explicit
edge_mask, so padded neighbor slots contribute exactly zero and no padding
node / padding graph is needed.

Not ported (structure leaves room): native spin, charge-state conditioning,
model compression/tabulation, mixed-types fitting, AMP.
"""
from functools import partial
import itertools
import math

import numpy as onp
from flax import nnx

import jax
import jax.numpy as jnp
from jax_md import space
from jax_md_mod import custom_energy

# --------------------------------------------------------------------------
# Config
# --------------------------------------------------------------------------

# Default model: Neo grade (the general-purpose DPA4C release grade) for
# 1-site CG water, single "species", cutoff matching the neighbor list.
DPA4C_DEFAULT_CONFIG = dict(
    rcut=0.6,                       # nm, must match the neighbor-list cutoff
    ntypes=1,
    channels=64,                    # one of 8, 16, 32, 64, 128
    lmax=2,                         # one of 2, 3, 4
    basis_type='bessel',            # or 'gaussian'
    n_radial=16,
    radial_modes=0,                 # shared radial profiles per type pair
    exclude_types=(),               # ordered (type_a, type_b) pairs to mask
    neuron=(256, 256, 256),         # fitting-net hidden widths
    activation_function='silu',
    resnet_dt=False,
)

_ENVELOPE_EXPONENT = 5
_DEGREE_NORM_FLOOR = 0.25
_EPS = 1.0e-7                       # model units (Angstrom at length_scale 10)
MAX_ANGULAR_DEGREE = 4
SUPPORTED_CHANNELS = (8, 16, 32, 64, 128)
SUPPORTED_LMAX = (2, 3, 4)


def _child_seed(seed, idx):
    """Replicates deepmd.dpmodel.utils.seed.child_seed exactly."""
    if seed is None:
        return None
    if isinstance(seed, int):
        return [idx, seed]
    return [idx, *seed]


# --------------------------------------------------------------------------
# Derived layouts (numpy, one-time; ports of dpa4c_nn.geometry/bispectrum)
# --------------------------------------------------------------------------

def derive_degree_channels(channels, lmax):
    """Fixed degree-wise channel profile (port of derive_degree_channels)."""
    if channels not in SUPPORTED_CHANNELS:
        raise ValueError(
            f'`channels` must be one of {SUPPORTED_CHANNELS}, got {channels}')
    if lmax not in SUPPORTED_LMAX:
        raise ValueError(f'`lmax` must be one of {SUPPORTED_LMAX}, got {lmax}')
    exponent = int(channels).bit_length() - 1
    degree_one = max(4, 1 << ((exponent + 1) // 2))
    degree_two = max(4, degree_one >> 1)
    return [channels, degree_one, degree_two] + [1] * (lmax - 2)


def derive_bispectrum_ranks(degree_channels):
    """Fixed bispectrum probe ranks (port of derive_bispectrum_ranks)."""
    if len(degree_channels) not in {3, 4, 5}:
        raise ValueError('`degree_channels` must contain three to five '
                         f'entries, got {len(degree_channels)}')
    return [int(degree_channels[2]), 2] + [1] * (len(degree_channels) - 3)


def degree_offsets(degree_channels):
    offsets = [0]
    for degree, width in enumerate(degree_channels):
        offsets.append(offsets[-1] + (2 * degree + 1) * int(width))
    return tuple(offsets)


def build_moment_indices(degree_channels):
    """Channel and harmonic indices of the flat edge moment payload."""
    channel_index, harmonic_index = [], []
    for degree, width in enumerate(degree_channels):
        for component in range(2 * degree + 1):
            channel_index.extend(range(int(width)))
            harmonic_index.extend([degree * degree + component] * int(width))
    return (onp.asarray(channel_index, dtype=onp.int64),
            onp.asarray(harmonic_index, dtype=onp.int64))


def _resolve_swiglu_hidden_width(width, multiple=8):
    """Parameter-matched SwiGLU hidden width: ceil(8d/3) to a multiple of 8."""
    numerator = 8 * int(width)
    denominator = 3 * int(multiple)
    return int(multiple) * ((numerator + denominator - 1) // denominator)


# --------------------------------------------------------------------------
# Angular basis (ports of dpa4c_nn.geometry, jnp)
# --------------------------------------------------------------------------

def build_angular_basis(direction, lmax):
    """Normalized real Cartesian harmonics through degree 4.

    direction: (E, 3) regularized edge directions.
    Returns (E, (lmax + 1) ** 2): concatenated degree blocks.
    """
    if lmax < 0 or lmax > MAX_ANGULAR_DEGREE:
        raise ValueError(f'`lmax` must be between 0 and {MAX_ANGULAR_DEGREE}')
    x, y, z = direction[:, 0], direction[:, 1], direction[:, 2]
    squared_norm = x * x + y * y + z * z
    blocks = [jnp.ones_like(x)[:, None]]
    if lmax >= 1:
        blocks.append(jnp.stack([x, y, z], axis=-1))
    if lmax >= 2:
        sqrt_three = math.sqrt(3.0)
        blocks.append(jnp.stack(
            [sqrt_three * x * y,
             sqrt_three * y * z,
             0.5 * (3.0 * z * z - squared_norm),
             sqrt_three * x * z,
             0.5 * sqrt_three * (x * x - y * y)], axis=-1))
    if lmax >= 3:
        blocks.append(jnp.stack(
            [math.sqrt(5.0 / 8.0) * y * (3.0 * x * x - y * y),
             math.sqrt(15.0) * x * y * z,
             math.sqrt(3.0 / 8.0) * y * (5.0 * z * z - squared_norm),
             0.5 * z * (5.0 * z * z - 3.0 * squared_norm),
             math.sqrt(3.0 / 8.0) * x * (5.0 * z * z - squared_norm),
             0.5 * math.sqrt(15.0) * z * (x * x - y * y),
             math.sqrt(5.0 / 8.0) * x * (x * x - 3.0 * y * y)], axis=-1))
    if lmax >= 4:
        z_squared = z * z
        x2_minus_y2 = x * x - y * y
        blocks.append(jnp.stack(
            [0.5 * math.sqrt(35.0) * x * y * x2_minus_y2,
             0.25 * math.sqrt(70.0) * y * z * (3.0 * x * x - y * y),
             0.5 * math.sqrt(5.0) * x * y * (7.0 * z_squared - squared_norm),
             0.25 * math.sqrt(10.0) * y * z
             * (7.0 * z_squared - 3.0 * squared_norm),
             0.125 * (35.0 * z_squared * z_squared
                      - 30.0 * z_squared * squared_norm
                      + 3.0 * squared_norm * squared_norm),
             0.25 * math.sqrt(10.0) * x * z
             * (7.0 * z_squared - 3.0 * squared_norm),
             0.25 * math.sqrt(5.0) * x2_minus_y2
             * (7.0 * z_squared - squared_norm),
             0.25 * math.sqrt(70.0) * x * z * (x * x - 3.0 * y * y),
             0.125 * math.sqrt(35.0)
             * (x**4 - 6.0 * x * x * y * y + y**4)], axis=-1))
    return jnp.concatenate(blocks, axis=-1)


def packed_l2_to_stf(packed):
    """Normalized degree-two coefficients (..., 5) -> STF matrices (..., 3, 3)."""
    inv_sqrt_two = 1.0 / math.sqrt(2.0)
    inv_sqrt_six = 1.0 / math.sqrt(6.0)
    q0, q1, q2, q3, q4 = (packed[..., index] for index in range(5))
    qxy = q0 * inv_sqrt_two
    qyz = q1 * inv_sqrt_two
    qxz = q3 * inv_sqrt_two
    qxx = -q2 * inv_sqrt_six + q4 * inv_sqrt_two
    qyy = -q2 * inv_sqrt_six - q4 * inv_sqrt_two
    qzz = 2.0 * q2 * inv_sqrt_six
    return jnp.stack(
        [jnp.stack([qxx, qxy, qxz], axis=-1),
         jnp.stack([qxy, qyy, qyz], axis=-1),
         jnp.stack([qxz, qyz, qzz], axis=-1)], axis=-2)


# --------------------------------------------------------------------------
# Bispectrum layout (numpy, one-time; port of dpa4c_nn.bispectrum)
# --------------------------------------------------------------------------

def _load_lebedev_rule(precision=13):
    """Load a Lebedev rule from the packaged data file (deepmd-kit, LGPL)."""
    import os
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        'lebedev_rules.npz')
    key = f'{int(precision):03d}'
    with onp.load(path) as rules:
        return (onp.asarray(rules[f'points_{key}'], dtype=onp.float64),
                onp.asarray(rules[f'weights_{key}'], dtype=onp.float64))


def _build_angular_basis_np(direction, lmax):
    """numpy twin of build_angular_basis (used only for coupling tables)."""
    return onp.asarray(
        jax.device_get(build_angular_basis(jnp.asarray(direction), lmax)),
        dtype=onp.float64)


def _enumerate_degree_triples(lmax):
    triples = []
    for degree_1 in range(1, lmax + 1):
        for degree_2 in range(degree_1, lmax + 1):
            for degree_3 in range(degree_2, lmax + 1):
                if degree_3 > degree_1 + degree_2:
                    continue
                if (degree_1 + degree_2 + degree_3) % 2 != 0:
                    continue
                triples.append((degree_1, degree_2, degree_3))
    return tuple(triples)


def _symmetrize_equal_degrees(coupling, degrees):
    if degrees[0] == degrees[2]:
        permutations = tuple(itertools.permutations((0, 1, 2)))
    elif degrees[0] == degrees[1]:
        permutations = ((0, 1, 2), (1, 0, 2))
    elif degrees[1] == degrees[2]:
        permutations = ((0, 1, 2), (0, 2, 1))
    else:
        return coupling
    return sum(onp.transpose(coupling, axes) for axes in permutations) / len(
        permutations)


_COUPLING_CACHE = {}


def _coupling_tables(lmax):
    """Unit-norm real Cartesian Gaunt tensors per degree triple (float64)."""
    if lmax in _COUPLING_CACHE:
        return _COUPLING_CACHE[lmax]
    triples = _enumerate_degree_triples(lmax)
    points, weights = _load_lebedev_rule(13)
    basis = _build_angular_basis_np(points, lmax)
    couplings = []
    for degree_1, degree_2, degree_3 in triples:
        block_1 = basis[:, degree_1**2:(degree_1 + 1)**2]
        block_2 = basis[:, degree_2**2:(degree_2 + 1)**2]
        block_3 = basis[:, degree_3**2:(degree_3 + 1)**2]
        coupling = onp.einsum('n,ni,nj,nk->ijk', weights,
                              block_1, block_2, block_3, optimize=True)
        coupling = _symmetrize_equal_degrees(
            coupling, (degree_1, degree_2, degree_3))
        norm = float(onp.linalg.norm(coupling))
        if not math.isfinite(norm) or norm <= 1.0e-14:
            raise ValueError('Degenerate bispectrum coupling for degree '
                             f'triple {(degree_1, degree_2, degree_3)}')
        coupling /= norm
        significant = onp.flatnonzero(onp.abs(coupling) > 1.0e-14)
        if significant.size > 0 and coupling.flat[significant[0]] < 0.0:
            coupling = -coupling
        couplings.append(coupling)
    _COUPLING_CACHE[lmax] = (triples, tuple(couplings))
    return _COUPLING_CACHE[lmax]


def _probe_entries(degrees, ranks):
    """Independent flattened probe indices and isometric scales."""
    entries, scales = [], []
    rank_1, rank_2, rank_3 = (int(ranks[degree - 1]) for degree in degrees)
    if degrees[0] == degrees[2]:
        for entry in itertools.combinations_with_replacement(range(rank_1), 3):
            entries.append(entry)
            counts = [entry.count(value) for value in set(entry)]
            multiplicity = math.factorial(3)
            for count in counts:
                multiplicity //= math.factorial(count)
            scales.append(math.sqrt(float(multiplicity)))
    elif degrees[0] == degrees[1]:
        for first, second in itertools.combinations_with_replacement(
                range(rank_1), 2):
            scale = 1.0 if first == second else math.sqrt(2.0)
            for third in range(rank_3):
                entries.append((first, second, third))
                scales.append(scale)
    elif degrees[1] == degrees[2]:
        for first in range(rank_1):
            for second, third in itertools.combinations_with_replacement(
                    range(rank_2), 2):
                entries.append((first, second, third))
                scales.append(1.0 if second == third else math.sqrt(2.0))
    else:
        entries.extend(itertools.product(range(rank_1), range(rank_2),
                                         range(rank_3)))
        scales.extend([1.0] * (rank_1 * rank_2 * rank_3))
    index = onp.asarray(
        [(first * rank_2 + second) * rank_3 + third
         for first, second, third in entries], dtype=onp.int64)
    return index, onp.asarray(scales, dtype=onp.float64)


class BispectrumLayout:
    """Flattened coupling and probe tables (numpy constants)."""

    def __init__(self, lmax, ranks):
        if len(ranks) != lmax or any(int(r) <= 0 for r in ranks):
            raise ValueError(f'`ranks` must contain {lmax} positive entries')
        triples = _enumerate_degree_triples(lmax)
        self.degree_triples = triples
        if not triples:
            self.coupling = onp.empty(0)
            self.coupling_offsets = (0,)
            self.probe_index = onp.empty(0, dtype=onp.int64)
            self.probe_scale = onp.empty(0)
            self.probe_offsets = (0,)
            return
        _, coupling_tables = _coupling_tables(lmax)
        coupling_offsets, probe_offsets = [0], [0]
        coupling_parts, probe_index_parts, probe_scale_parts = [], [], []
        for degrees, coupling in zip(triples, coupling_tables):
            coupling_parts.append(coupling.reshape(-1))
            coupling_offsets.append(coupling_offsets[-1] + coupling.size)
            index, scale = _probe_entries(degrees, ranks)
            probe_index_parts.append(index)
            probe_scale_parts.append(scale)
            probe_offsets.append(probe_offsets[-1] + index.size)
        self.coupling = onp.concatenate(coupling_parts)
        self.coupling_offsets = tuple(coupling_offsets)
        self.probe_index = onp.concatenate(probe_index_parts)
        self.probe_scale = onp.concatenate(probe_scale_parts)
        self.probe_offsets = tuple(probe_offsets)


# --------------------------------------------------------------------------
# nnx building blocks
# --------------------------------------------------------------------------

def _silu(x):
    return x * jax.nn.sigmoid(x)


_ACTIVATIONS = {
    'silu': _silu,
    'tanh': jnp.tanh,
    'gelu': jax.nn.gelu,
    'none': lambda x: x,
}


class NativeLayerJ(nnx.Module):
    """Affine layer with optional activation, timestep, and residual.

    Port of deepmd.dpmodel.utils.network.NativeLayer:
    y = r(x) + d * act(x W + b), with r the identity (in == out) or
    duplicated (out == 2 in) residual, d = 1 without a timestep.
    Init matches the reference: w ~ N(0, 1/sqrt(in + out)), b ~ N(0, 1),
    idt ~ N(0.1, 0.001) (only when a skip connection exists).
    """

    def __init__(self, num_in, num_out, bias=True, use_timestep=False,
                 activation_function=None, resnet=False, seed=None):
        use_timestep = use_timestep and (num_out == num_in
                                         or num_out == num_in * 2)
        rng = onp.random.default_rng(seed)
        w = rng.normal(size=(num_in, num_out),
                       scale=1.0 / onp.sqrt(num_out + num_in))
        self.w = nnx.Param(jnp.asarray(w))
        self.b = (nnx.Param(jnp.asarray(rng.normal(size=(num_out,),
                                                   scale=1.0)))
                  if bias else None)
        self.idt = (nnx.Param(jnp.asarray(rng.normal(size=(num_out,),
                                                     scale=0.001) + 0.1))
                    if use_timestep else None)
        self.activation_function = (activation_function
                                    if activation_function is not None
                                    else 'none')
        self.resnet = bool(resnet)

    def __call__(self, x):
        fn = _ACTIVATIONS[self.activation_function.lower()]
        y = jnp.matmul(x, self.w.value)
        if self.b is not None:
            y = y + self.b.value
        y = fn(y)
        if self.idt is not None:
            y = y * self.idt.value
        in_dim, out_dim = self.w.value.shape
        if self.resnet and out_dim == in_dim:
            y = y + x
        elif self.resnet and out_dim == 2 * in_dim:
            y = y + jnp.concatenate([x, x], axis=-1)
        return y


class SwiGLUMLP(nnx.Module):
    """Bias-free SwiGLU hidden layers + scaled linear output projection.

    Port of dpa4_nn.mlp.SwiGLUMLP: each hidden affine map produces 2H
    channels; SwiGLU returns SiLU(gate) * value with width H.
    """

    def __init__(self, mlp_layers, output_scale=1.0, seed=None):
        if len(mlp_layers) < 2 or any(w <= 0 for w in mlp_layers):
            raise ValueError('`mlp_layers` must be positive widths')
        self.mlp_layers = [int(w) for w in mlp_layers]
        self.output_scale = float(output_scale)
        layers = []
        for index, (width_in, width_out) in enumerate(
                zip(self.mlp_layers[:-1], self.mlp_layers[1:])):
            is_output = index == len(self.mlp_layers) - 2
            layers.append(NativeLayerJ(
                width_in, width_out if is_output else 2 * width_out,
                bias=False, seed=_child_seed(seed, index)))
        self.layers = nnx.data(layers)

    @staticmethod
    def _swiglu(x):
        nc = (x.shape[-1] + 1) // 2
        gate = x[..., :nc]
        value = x[..., nc:]
        return gate * jax.nn.sigmoid(gate) * value

    def __call__(self, inputs):
        return self.call_output(self.call_hidden(inputs))

    def call_hidden(self, inputs):
        output = inputs
        for layer in self.layers[:-1]:
            output = self._swiglu(layer(output))
        return output

    def call_hidden_affine(self, inputs):
        return self.layers[0](inputs)

    def call_from_hidden_affine(self, pre_activation):
        output = self._swiglu(pre_activation)
        for layer in self.layers[1:-1]:
            output = self._swiglu(layer(output))
        return self.call_output(output)

    def call_output(self, hidden):
        return self.layers[-1](hidden) * self.output_scale


class C3CutoffEnvelope:
    """C^3-continuous polynomial cutoff envelope (p = 5).

    E(x) = u^4 * (1 + 4x + 10x^2 + 20x^3 + 35x^4), x = r/rcut, u = 1 - x.
    """

    def __init__(self, rcut, exponent=_ENVELOPE_EXPONENT):
        self.rcut = float(rcut)
        self.p = int(exponent)
        self._coeffs = tuple(float(math.comb(k + 3, 3)) for k in range(self.p))

    def __call__(self, dst):
        u = jnp.clip((self.rcut - dst) / self.rcut, 0.0, 1.0)
        x = 1.0 - u
        series = jnp.full_like(x, self._coeffs[-1])
        for coefficient in reversed(self._coeffs[:-1]):
            series = coefficient + x * series
        return u**4 * series


class RadialBasis(nnx.Module):
    """Raw Bessel/Gaussian radial basis with trainable frequencies.

    Bessel: phi_n(r) = w_n sinc(w_n r / pi), w_n init n*pi/rcut (1/Angstrom
    in model units). DPA4C requests the raw basis (apply_envelope=False);
    one shared explicit envelope gates the combined amplitude.
    """

    def __init__(self, rcut, basis_type='bessel', n_radial=16):
        if rcut <= 0.0 or n_radial <= 0:
            raise ValueError('`rcut` and `n_radial` must be positive')
        self.rcut = float(rcut)
        self.n_radial = int(n_radial)
        self.basis_type = str(basis_type).lower()
        if self.basis_type not in ('bessel', 'gaussian'):
            raise ValueError("`basis_type` must be 'bessel' or 'gaussian'")
        if self.basis_type == 'bessel':
            freqs = onp.arange(1, self.n_radial + 1) * (math.pi / self.rcut)
        else:
            freqs = onp.linspace(0.0, self.rcut, self.n_radial)
        self.adam_freqs = nnx.Param(
            jnp.asarray(freqs.reshape(1, self.n_radial)))
        gaussian_width = self.rcut / max(self.n_radial - 1, 1)
        self.gaussian_coeff = -0.5 / (gaussian_width * gaussian_width)

    def __call__(self, r):
        """r: (E, 1) distances -> (E, n_radial) raw basis."""
        freqs = self.adam_freqs.value
        if self.basis_type == 'bessel':
            x = r * freqs
            sinc = jnp.where(x == 0.0, jnp.ones_like(x), jnp.sin(x) / x)
            return freqs * sinc
        dr = r - freqs
        return jnp.exp(dr * dr * self.gaussian_coeff)


class SeZMTypeEmbedding(nnx.Module):
    """(ntypes + 1) x channels type table; trailing row is the zero padding."""

    def __init__(self, ntypes, embed_dim, seed=None):
        self.ntypes = int(ntypes)
        init_std = 1.0 / math.sqrt(float(ntypes + embed_dim))
        rng = onp.random.default_rng(_child_seed(seed, 0))
        table = onp.empty((ntypes + 1, embed_dim))
        table[:ntypes] = rng.normal(0.0, init_std, size=(ntypes, embed_dim))
        table[ntypes] = 0.0
        self.adam_type_embedding = nnx.Param(jnp.asarray(table))

    def __call__(self):
        return self.adam_type_embedding.value


class OrderedPairFiLM(nnx.Module):
    """Ordered type-pair FiLM cache (spin-free: geometric heads only).

    z_ab = [T_a | T_b] -> SwiGLU trunk; heads on 0.1 * logits:
    gamma = 1 + tanh(s), beta = T_a + T_b + tanh(d), U = tanh(u).
    """

    _OUTPUT_SCALE = 0.1

    def __init__(self, channels, radial_modes=0, seed=None):
        self.channels = int(channels)
        self.radial_modes = int(radial_modes)
        input_dim = 2 * self.channels
        self.hidden_dim = _resolve_swiglu_hidden_width(input_dim)
        output_dim = self.channels * (2 + self.radial_modes)
        self.network = SwiGLUMLP(
            [input_dim, self.hidden_dim, output_dim],
            output_scale=self._OUTPUT_SCALE, seed=_child_seed(seed, 0))

    def pair_latent(self, type_embedding):
        """(pre_activation, base_shift) tables over (T + 1)^2 ordered pairs."""
        ntypes = type_embedding.shape[0]
        pair_shape = (ntypes, ntypes, self.channels)
        pair_input = jnp.reshape(
            jnp.concatenate(
                [jnp.broadcast_to(type_embedding[:, None, :], pair_shape),
                 jnp.broadcast_to(type_embedding[None, :, :], pair_shape)],
                axis=-1),
            (-1, 2 * self.channels))
        return (self.network.call_hidden_affine(pair_input),
                jnp.reshape(type_embedding[:, None, :]
                            + type_embedding[None, :, :],
                            (-1, self.channels)))

    def heads(self, pre_activation, base_shift):
        """(scale, shift, mixing) from a hidden pre-activation."""
        logits = self.network.call_from_hidden_affine(pre_activation)
        c = self.channels
        shift_end = 2 * c
        mixing_end = shift_end + c * self.radial_modes
        mixing = None
        if self.radial_modes > 0:
            mixing = jnp.reshape(
                jnp.tanh(logits[..., shift_end:mixing_end]),
                (-1, c, self.radial_modes))
        return (1.0 + jnp.tanh(logits[..., :c]),
                base_shift + jnp.tanh(logits[..., c:shift_end]),
                mixing)

    def __call__(self, type_embedding):
        pre_activation, base_shift = self.pair_latent(type_embedding)
        return self.heads(pre_activation, base_shift)


class InvariantReadout(nnx.Module):
    """Fixed O(3)-invariant readout of the degree-wise moments.

    Degrees one and two pass through full-width residual channel maps; then
    exact channel Grams (upper-triangular, sqrt(2) off-diagonal), a fixed
    Cartesian bispectrum over every O(3)-even degree triple (low-rank probe
    projections where rank < width), and the projected quartic |Q_b v_a|^2.
    """

    def __init__(self, channels, lmax, seed=None):
        self.channels = int(channels)
        self.lmax = int(lmax)
        self.degree_channels = derive_degree_channels(channels, lmax)
        self.bispectrum_ranks = derive_bispectrum_ranks(self.degree_channels)
        self.degree_offsets = degree_offsets(self.degree_channels)

        # degree-local full channel alignment (degrees 1 and 2)
        alignment_seed = _child_seed(seed, 0)
        self.channel_alignment = nnx.data([NativeLayerJ(
            self.degree_channels[degree], self.degree_channels[degree],
            bias=False, resnet=True,
            seed=_child_seed(alignment_seed, degree))
            for degree in range(1, 3)])

        # exact Gram layout (upper triangle, sqrt(2) off-diagonal)
        gram_index_parts, gram_scale_parts, gram_offsets = [], [], [0]
        for width in self.degree_channels[1:]:
            row, column = onp.triu_indices(width)
            gram_index_parts.append((row * width + column).astype(onp.int64))
            gram_scale_parts.append(
                onp.where(row == column, 1.0, math.sqrt(2.0)))
            gram_offsets.append(gram_offsets[-1] + row.size)
        self.gram_index = onp.concatenate(gram_index_parts)
        self.gram_scale = onp.concatenate(gram_scale_parts)
        self.gram_offsets = tuple(gram_offsets)

        # bispectrum layout and low-rank probes
        layout = BispectrumLayout(self.lmax, self.bispectrum_ranks)
        self.degree_triples = layout.degree_triples
        self.coupling_offsets = layout.coupling_offsets
        self.probe_offsets = layout.probe_offsets
        self.bispectrum_coupling = layout.coupling
        self.probe_index = layout.probe_index
        self.probe_scale = layout.probe_scale

        probe_seed = _child_seed(seed, 1)
        probe_projections = []
        for degree, (width, rank) in enumerate(
                zip(self.degree_channels[1:], self.bispectrum_ranks),
                start=1):
            if rank == width:
                probe_projections.append(None)
                continue
            degree_seed = _child_seed(probe_seed, degree)
            projection = NativeLayerJ(width, rank, bias=False,
                                      seed=degree_seed)
            # overwrite with an orthonormal basis of deterministic sign
            rng = onp.random.default_rng(degree_seed)
            orthogonal, triangular = onp.linalg.qr(
                rng.normal(size=(width, rank)), mode='reduced')
            sign = onp.where(onp.diag(triangular) < 0.0, -1.0, 1.0)
            projection.w = nnx.Param(
                jnp.asarray(orthogonal * sign[None, :]))
            probe_projections.append(projection)
        self.probe_projections = nnx.data(probe_projections)

        self.bispectrum_dim = int(self.probe_index.shape[0])
        self.quartic_dim = self.bispectrum_ranks[0] * self.bispectrum_ranks[1]

    def __call__(self, moments):
        """moments: (N, S) flat degree-wise moments -> (N, dim_out)."""
        blocks = [
            jnp.reshape(
                moments[:, self.degree_offsets[degree]:
                        self.degree_offsets[degree + 1]],
                (moments.shape[0], 2 * degree + 1,
                 self.degree_channels[degree]))
            for degree in range(self.lmax + 1)
        ]
        aligned = list(blocks)
        for degree, projection in enumerate(self.channel_alignment, start=1):
            aligned[degree] = projection(blocks[degree])
        projected = [
            block if projection is None else projection(block)
            for projection, block in zip(self.probe_projections, aligned[1:])
        ]
        bispectrum, quartic = self._build_bispectrum(projected)
        return jnp.concatenate(
            [blocks[0][:, 0, :],
             *self._build_grams(aligned),
             *bispectrum,
             quartic], axis=-1)

    def _build_grams(self, blocks):
        gram_index = jnp.asarray(self.gram_index)
        gram_scale = jnp.asarray(self.gram_scale)
        parts = []
        for degree, block in enumerate(blocks[1:]):
            gram = jnp.einsum('nmc,nmd->ncd', block, block)
            flat = jnp.reshape(
                gram, (block.shape[0], self.degree_channels[degree + 1] ** 2))
            start, end = self.gram_offsets[degree:degree + 2]
            parts.append(flat[:, gram_index[start:end]]
                         * gram_scale[None, start:end])
        return parts

    def _build_bispectrum(self, projected):
        coupling = jnp.asarray(self.bispectrum_coupling)
        probe_index = jnp.asarray(self.probe_index)
        probe_scale = jnp.asarray(self.probe_scale)
        parts = []
        bispectrum_112, quartic = self._contract_vector_tensor(
            projected[0], projected[1])
        for triple_index, degrees in enumerate(self.degree_triples):
            degree_1, degree_2, degree_3 = degrees
            if degrees == (1, 1, 2):
                full = bispectrum_112
            else:
                c_start, c_end = self.coupling_offsets[
                    triple_index:triple_index + 2]
                full = self._contract_bispectrum(
                    jnp.reshape(coupling[c_start:c_end],
                                (2 * degree_1 + 1, 2 * degree_2 + 1,
                                 2 * degree_3 + 1)),
                    projected[degree_1 - 1], projected[degree_2 - 1],
                    projected[degree_3 - 1])
            p_start, p_end = self.probe_offsets[triple_index:triple_index + 2]
            parts.append(full[:, probe_index[p_start:p_end]]
                         * probe_scale[None, p_start:p_end])
        return parts, quartic

    @staticmethod
    def _contract_vector_tensor(vector, packed_tensor):
        """The (1,1,2) triple, sharing Q.v with the quartic |Q_b v_a|^2."""
        vectors = jnp.transpose(vector, (0, 2, 1))            # (N, K1, 3)
        tensors = packed_l2_to_stf(
            jnp.transpose(packed_tensor, (0, 2, 1)))          # (N, K2, 3, 3)
        tensor_vector = jnp.einsum('nqab,nkb->nqka', tensors, vectors)
        full = jnp.einsum('nia,nqja->nijq', vectors, tensor_vector)
        n = vector.shape[0]
        k1, k2 = vectors.shape[1], tensors.shape[1]
        full = jnp.reshape(full, (n, k1 * k1 * k2)) * (-1.0 / math.sqrt(5.0))
        quartic = jnp.reshape(
            jnp.einsum('nqka,nqka->nqk', tensor_vector, tensor_vector),
            (n, k2 * k1))
        return full, quartic

    @staticmethod
    def _contract_bispectrum(coupling, value_1, value_2, value_3):
        """Generic triple contraction -> (N, K1 * K2 * K3)."""
        n = value_1.shape[0]
        k1, k2, k3 = value_1.shape[-1], value_2.shape[-1], value_3.shape[-1]
        full = jnp.einsum('abc,nak,nbm,ncl->nkml',
                          coupling, value_1, value_2, value_3)
        return jnp.reshape(full, (n, k1 * k2 * k3))

    def get_dim_out(self):
        return (self.channels + int(self.gram_index.shape[0])
                + self.bispectrum_dim + self.quartic_dim)


class DPA4CDescriptor(nnx.Module):
    """DPA4C descriptor: edges -> calibrated invariant node features.

    Spin-free and charge-free port of DescrptDPA4C.evaluate_graph. All
    fixed layouts are plain closed-over numpy attributes (never params).
    """

    def __init__(self, rcut, ntypes, channels=32, lmax=2,
                 basis_type='bessel', n_radial=16, radial_modes=0,
                 exclude_types=(), seed=None):
        self.rcut = float(rcut)
        self.ntypes = int(ntypes)
        self.channels = int(channels)
        self.lmax = int(lmax)
        self.radial_modes = int(radial_modes)
        self.degree_channels = derive_degree_channels(channels, lmax)
        self.bispectrum_ranks = derive_bispectrum_ranks(self.degree_channels)
        radial_hidden = _resolve_swiglu_hidden_width(self.channels)

        self.type_embedding = SeZMTypeEmbedding(
            ntypes=self.ntypes, embed_dim=self.channels,
            seed=_child_seed(seed, 0))
        self.radial_basis = RadialBasis(
            rcut=self.rcut, basis_type=basis_type, n_radial=n_radial)
        self.radial_embedding = SwiGLUMLP(
            [int(n_radial), radial_hidden, self.channels],
            seed=_child_seed(seed, 1))
        self.radial_mode_head = (
            NativeLayerJ(radial_hidden, self.radial_modes, bias=False,
                         seed=_child_seed(seed, 2))
            if self.radial_modes > 0 else None)
        self.edge_envelope = C3CutoffEnvelope(rcut=self.rcut)
        self.pair_film = OrderedPairFiLM(
            self.channels, radial_modes=self.radial_modes,
            seed=_child_seed(seed, 3))
        self.readout = InvariantReadout(
            self.channels, self.lmax, seed=_child_seed(seed, 4))

        channel_index, harmonic_index = build_moment_indices(
            self.degree_channels)
        self.angular_channel_index = channel_index[self.channels:]
        self.angular_harmonic_index = harmonic_index[self.channels:]
        self.degree_offsets = degree_offsets(self.degree_channels)

        # ordered-pair exclusion table over (T + 1)^2 pairs; like the
        # reference PairExcludeMask, exclusion is UNORDERED: both (a, b)
        # and (b, a) are masked.
        excluded = onp.zeros((self.ntypes + 1,) * 2, dtype=bool)
        for type_a, type_b in exclude_types:
            excluded[int(type_a), int(type_b)] = True
            excluded[int(type_b), int(type_a)] = True
        self.exclude_pair = excluded.reshape(-1)

        self.mean = onp.zeros(self.get_dim_out())
        self.stddev = onp.ones(self.get_dim_out())

    def get_dim_out(self):
        return self.readout.get_dim_out() + 2 + self.channels

    def set_stat_mean_and_stddev(self, mean, stddev):
        self.mean = onp.asarray(mean, dtype=onp.float64)
        self.stddev = onp.asarray(stddev, dtype=onp.float64)

    def __call__(self, atype, senders, receivers, edge_vec, edge_mask):
        """Evaluate the descriptor on a flat directed edge list.

        atype: (N,) int node types (all < ntypes). senders/receivers: (E,)
        int; receivers are the centers reduced onto. edge_vec: (E, 3)
        minimum-image (r_neighbor - r_center) in model units. edge_mask:
        (E,) bool; masked edges contribute exactly zero.
        Returns (N, get_dim_out()).
        """
        type_embedding = self.type_embedding()
        center_features = type_embedding[atype]
        scale_t, shift_t, mixing_t = self.pair_film(type_embedding)

        # edge features
        distance_squared = jnp.sum(edge_vec * edge_vec, axis=-1,
                                   keepdims=True)
        distance = jnp.sqrt(distance_squared + _EPS * _EPS)
        direction = edge_vec / distance
        mask = edge_mask.astype(edge_vec.dtype)
        if self.exclude_pair.any():
            pair_index = atype[receivers] * (self.ntypes + 1) + atype[senders]
            mask = mask * (~jnp.asarray(self.exclude_pair)[pair_index]
                           ).astype(edge_vec.dtype)
        envelope = self.edge_envelope(distance)[:, 0] * mask
        radial_basis = self.radial_basis(distance)
        radial_hidden = self.radial_embedding.call_hidden(radial_basis)
        radial = self.radial_embedding.call_output(radial_hidden)

        pair_index = atype[receivers] * (self.ntypes + 1) + atype[senders]
        # Per-edge conditioning via a one-hot matmul, NOT a gather:
        # scale_t[pair_index]. The gather's backward is a scatter-add of
        # (E, C) updates into the tiny (n_pairs, C) table, and XLA's
        # lowering of that scatter is pathological for this graph —
        # measured 2026-10-04: ~1950 ms/frame for the full param
        # backward vs 4.5 ms with this formulation (435x). A one-hot
        # matmul keeps the backward a plain GEMM. HIGHEST precision
        # avoids TF32 rounding of the conditioning values (~5e-4,
        # which WOULD change the forward — see chemtrain-tf32-distance-noise).
        n_pairs = (self.ntypes + 1) ** 2
        pair_oh = jax.nn.one_hot(pair_index, n_pairs, dtype=radial.dtype)

        def cond_matmul(table):
            return jnp.matmul(pair_oh, table,
                              precision=jax.lax.Precision.HIGHEST)

        amplitude = radial * cond_matmul(scale_t) + cond_matmul(shift_t)
        if mixing_t is not None:
            modes = self.radial_mode_head(radial_hidden)          # (E, R)
            mixing_e = cond_matmul(
                mixing_t.reshape(n_pairs, -1)).reshape(
                    pair_index.shape[0], self.channels, self.radial_modes)
            amplitude = amplitude + jnp.sum(
                mixing_e * modes[:, None, :], axis=-1)
        amplitude = amplitude * envelope[:, None]
        basis = build_angular_basis(direction, self.lmax) * mask[:, None]

        # one segment reduction of the full moment payload
        envelope_squared = envelope * envelope
        channel_index = jnp.asarray(self.angular_channel_index)
        harmonic_index = jnp.asarray(self.angular_harmonic_index)
        payload = jnp.concatenate(
            [envelope_squared[:, None],
             (envelope_squared * envelope_squared)[:, None],
             amplitude,
             amplitude[:, channel_index] * basis[:, harmonic_index]
             * envelope[:, None]], axis=1)
        reduced = jax.ops.segment_sum(payload, receivers,
                                      num_segments=atype.shape[0])

        scalar_end = 2 + self.channels
        divisors = jnp.sqrt(reduced[:, :2] + _DEGREE_NORM_FLOOR)
        moments = jnp.concatenate(
            [reduced[:, 2:scalar_end] / divisors[:, :1],
             reduced[:, scalar_end:] / divisors[:, 1:]], axis=1)

        descriptor = jnp.concatenate(
            [self.readout(moments), divisors, center_features], axis=-1)
        mean = jnp.asarray(self.mean, dtype=descriptor.dtype)
        stddev = jnp.asarray(self.stddev, dtype=descriptor.dtype)
        return (descriptor - mean[None, :]) / stddev[None, :]


class EnerFittingNet(nnx.Module):
    """Per-type energy fitting: FittingNet per type + per-type energy bias.

    Port of the standard DeePMD ener fitting (GeneralFitting with
    mixed_types=False): hidden layers are bias + activation + resnet
    NativeLayers, the output layer is a plain linear with bias.
    """

    def __init__(self, dim_in, ntypes, neuron=(256, 256, 256),
                 activation_function='silu', resnet_dt=False, seed=None):
        self.ntypes = int(ntypes)
        self.neuron = [int(w) for w in neuron]
        nets = []
        for type_i in range(self.ntypes):
            layers = []
            i_in = dim_in
            for idx, width in enumerate(self.neuron):
                layers.append(NativeLayerJ(
                    i_in, width, bias=True, use_timestep=resnet_dt,
                    activation_function=activation_function, resnet=True,
                    seed=_child_seed(_child_seed(seed, type_i), idx)))
                i_in = width
            layers.append(NativeLayerJ(
                i_in, 1, bias=True, activation_function=None, resnet=False,
                seed=_child_seed(_child_seed(seed, type_i),
                                 len(self.neuron))))
            nets.append(layers)
        self.nets = nnx.data(nets)
        self.bias_atom_e = nnx.Param(jnp.zeros((self.ntypes, 1)))

    def __call__(self, descriptor, atype):
        """descriptor: (N, D), atype: (N,) -> per-atom energies (N,)."""
        outs = jnp.zeros(descriptor.shape[0], dtype=descriptor.dtype)
        for type_i, net in enumerate(self.nets):
            h = descriptor
            for layer in net:
                h = layer(h)
            outs = outs + jnp.where(atype == type_i, h[:, 0], 0.0)
        return outs + self.bias_atom_e.value[atype, 0]


class DPA4CEnergyModel(nnx.Module):
    """DPA4C descriptor + energy fitting: the full conservative potential.

    __call__(positions_unused, atype, senders, receivers, edge_vec,
    edge_mask) -> total energy of one system. All position dependence
    enters through edge_vec (minimum-image, model units).
    """

    def __init__(self, rcut, ntypes, channels=32, lmax=2,
                 basis_type='bessel', n_radial=16, radial_modes=0,
                 exclude_types=(), neuron=(256, 256, 256),
                 activation_function='silu', resnet_dt=False,
                 seed=None, fitting_seed=None):
        self.descriptor = DPA4CDescriptor(
            rcut=rcut, ntypes=ntypes, channels=channels, lmax=lmax,
            basis_type=basis_type, n_radial=n_radial,
            radial_modes=radial_modes, exclude_types=exclude_types,
            seed=seed)
        self.fitting = EnerFittingNet(
            dim_in=self.descriptor.get_dim_out(), ntypes=ntypes,
            neuron=neuron, activation_function=activation_function,
            resnet_dt=resnet_dt,
            seed=seed if fitting_seed is None else fitting_seed)

    def __call__(self, atype, senders, receivers, edge_vec, edge_mask):
        descriptor = self.descriptor(atype, senders, receivers,
                                     edge_vec, edge_mask)
        return jnp.sum(self.fitting(descriptor, atype))


# --------------------------------------------------------------------------
# chemtrain / jax-md interface (mirrors mace_energy.py)
# --------------------------------------------------------------------------

def build_dpa4c_model(config=None, seed=0, length_scale=10.0):
    """Construct the flax nnx DPA-4C energy model from a config dict.

    length_scale converts nm (outside units) to model units; rcut from the
    config is given in nm and scaled accordingly. With the default
    length_scale=10 the model internally sees Angstrom-scale numbers, which
    keeps the Bessel frequencies and the random initialization at the
    physical scales of the reference implementation.
    """
    cfg = {**DPA4C_DEFAULT_CONFIG, **(config or {})}
    return DPA4CEnergyModel(
        rcut=cfg['rcut'] * length_scale,
        ntypes=cfg['ntypes'],
        channels=cfg['channels'],
        lmax=cfg['lmax'],
        basis_type=cfg['basis_type'],
        n_radial=cfg['n_radial'],
        radial_modes=cfg['radial_modes'],
        exclude_types=tuple(cfg['exclude_types']),
        neuron=tuple(cfg['neuron']),
        activation_function=cfg['activation_function'],
        resnet_dt=cfg['resnet_dt'],
        seed=seed,
        fitting_seed=cfg.get('fitting_seed'),
    )


_STAT_EPS = 1.0e-12


def calibrate_descriptor(model, frames, length_scale=10.0, atypes=None,
                         mode='rms'):
    """Fixed DPA4C output calibration (port of compute_input_stats).

    mode='rms' replicates DescrptDPA4C.compute_input_stats of the dpmodel
    reference (spin-free path): every geometric output coordinate (readout
    invariants + the two moment divisors) is divided by its RMS over all
    sampled atoms and multiplied by the RMS of the type-embedding table, so
    all invariant families (scalar moments, Grams, bispectrum, quartic)
    enter the fitting net at the type-embedding scale; the two divisors are
    additionally mean-centred (they carry their information on a large
    offset). Without it (mean 0 / std 1) the angular invariants sit 1-4
    orders of magnitude below the scalar moments.

    mode='standardize' applies the divisor treatment to every geometric
    coordinate: subtract the per-feature mean and divide by the per-feature
    std (times the same type-embedding RMS), so every invariant varies
    across atoms at the same scale. Unlike 'rms', this does not shrink the
    scalar moments, whose atom-to-atom variation is a few percent of their
    offset (RMS scaling cuts their variation ~7x for CG water at 0.8 nm).

    Both modes keep the center-type tail at mean 0 / std 1 and are
    measured once at the model's current (init) params: a fixed
    preconditioner, not a running normalization.

    frames: iterable of (positions [N, 3] nm, box [3] nm), orthorhombic.
    Sets model.descriptor mean/stddev in place (call BEFORE nnx.split) and
    returns (mean, stddev) as float64 numpy arrays.
    """
    if mode not in ('rms', 'standardize'):
        raise ValueError(f"mode must be 'rms' or 'standardize', got {mode}")
    desc = model.descriptor
    dim = desc.get_dim_out()
    geometry_dim = dim - desc.channels
    desc.set_stat_mean_and_stddev(onp.zeros(dim), onp.ones(dim))
    square_sum = onp.zeros(geometry_dim)
    value_sum = onp.zeros(geometry_dim)
    count = 0
    for pos, box in frames:
        pos = onp.asarray(pos, dtype=onp.float64) * length_scale
        box = onp.asarray(box, dtype=onp.float64) * length_scale
        n = pos.shape[0]
        d = pos[None, :, :] - pos[:, None, :]          # [center, neighbor]
        d -= box * onp.round(d / box)
        r = onp.linalg.norm(d, axis=-1)
        onp.fill_diagonal(r, onp.inf)
        center, neighbor = onp.nonzero(r < desc.rcut)
        atype = (jnp.zeros(n, dtype=jnp.int32) if atypes is None
                 else jnp.asarray(atypes, dtype=jnp.int32))
        out = desc(atype, jnp.asarray(neighbor, dtype=jnp.int32),
                   jnp.asarray(center, dtype=jnp.int32),
                   jnp.asarray(d[center, neighbor], dtype=jnp.float32),
                   jnp.ones(center.shape[0], dtype=bool))
        geometry = onp.asarray(out, dtype=onp.float64)[:, :geometry_dim]
        square_sum += onp.sum(geometry * geometry, axis=0)
        value_sum += onp.sum(geometry, axis=0)
        count += n
    if count == 0:
        raise ValueError('calibrate_descriptor: no atoms in the frames')

    feature_rms = onp.sqrt(square_sum / count)
    bad = ~onp.isfinite(feature_rms) | (feature_rms <= 0.0)
    if onp.any(bad):
        raise ValueError('DPA4C output calibration requires finite, strictly '
                         'positive geometric RMS values, got invalid indices '
                         f'{onp.flatnonzero(bad)}')
    type_table = onp.asarray(desc.type_embedding(),
                             dtype=onp.float64)[:desc.ntypes]
    target_rms = float(onp.sqrt(onp.mean(type_table * type_table)))
    if not math.isfinite(target_rms) or target_rms <= 0.0:
        raise ValueError('DPA4C type embedding has a degenerate calibration '
                         f'RMS {target_rms}')
    feature_mean = value_sum / count
    feature_std = onp.sqrt(onp.maximum(
        square_sum / count - feature_mean * feature_mean, 0.0))
    if mode == 'rms':
        standardized = onp.zeros(geometry_dim, dtype=bool)
        standardized[geometry_dim - 2:] = True     # the two divisors
    else:
        standardized = onp.ones(geometry_dim, dtype=bool)
    degenerate = standardized & (feature_std <= _STAT_EPS)
    if onp.any(degenerate):
        raise ValueError('DPA4C geometric features are constant over the '
                         'calibration sample at indices '
                         f'{onp.flatnonzero(degenerate)}')
    geometry_stddev = feature_rms / target_rms
    geometry_mean = onp.zeros(geometry_dim)
    geometry_mean[standardized] = feature_mean[standardized]
    geometry_stddev[standardized] = feature_std[standardized] / target_rms

    mean = onp.concatenate([geometry_mean, onp.zeros(desc.channels)])
    stddev = onp.concatenate([geometry_stddev, onp.ones(desc.channels)])
    inverse = onp.reciprocal(stddev.astype(onp.float32))
    if not onp.all(onp.isfinite(inverse) & (inverse > 0.0)):
        raise ValueError('DPA4C calibration scales are not invertible in '
                         'float32')
    desc.set_stat_mean_and_stddev(mean, stddev)
    return mean, stddev


def _build_edges(R, neighbor, displacement_fn, box_tensor,
                 fractional_coordinates, length_scale=1.0):
    """Directed masked edge list from a jax-md dense neighbor list.

    Returns (senders, receivers, edge_vec, edge_mask) with
    edge_vec = minimum-image (r_neighbor - r_center) in model units.
    Masked (padding) slots point at the center itself, giving zero vectors;
    the explicit mask removes them exactly. Box gradients (virial pressure)
    flow through the displacement function, as in mace_energy._build_graph.
    """
    n = R.shape[0]
    idx = neighbor.idx                                # (N, max_n), pad = N
    max_n = idx.shape[1]
    mask = idx < n                                    # (N, max_n)

    senders = jnp.where(mask, idx, 0).reshape(-1)
    receivers = jnp.broadcast_to(jnp.arange(n)[:, None],
                                 (n, max_n)).reshape(-1)
    # displacement_fn(a, b) = MIC(a - b) and map_neighbor expects the
    # centers first; MIC(r_neighbor - r_center) is the negation.
    R_neigh = R[jnp.minimum(idx, n - 1)]              # (N, max_n, 3)
    dvec = -space.map_neighbor(displacement_fn)(R, R_neigh).reshape(-1, 3)

    return (senders.astype(jnp.int32), receivers.astype(jnp.int32),
            dvec * length_scale, mask.reshape(-1))


def make_dpa4c_template(displacement_fn, reference_box, config=None, seed=0,
                        fractional_coordinates=True, repulsion_prior=True,
                        prior_params=None, length_scale=10.0, atypes=None):
    """chemtrain-style template: params dict -> energy_fn(R, neighbor, **dyn).

    Args:
        displacement_fn: jax_md space displacement function. For
            fractional_coordinates=True this must be the fractional
            periodic_general displacement (as in the chemtrain CG-water
            example); the energy then depends on the box, which is required
            for the virial box-gradient pressure.
        reference_box: (3, 3) box tensor. Used to map fractional positions
            to nm and as fallback when no dynamic 'box' kwarg is given.
        config: optional overrides for DPA4C_DEFAULT_CONFIG.
        seed: RNG seed for weight initialization (replicates the dpmodel
            reference seeding, so init params are comparable).
        fractional_coordinates: whether R is fractional (chemtrain default)
            or Cartesian nm.
        repulsion_prior: add the fixed LJ-repulsion excluded-volume prior
            (PRIOR_DEFAULTS from mace_energy) to the energy (delta-learning).
        prior_params: optional overrides for PRIOR_DEFAULTS.
        length_scale: nm -> model-unit conversion (default 10.0, i.e. the
            model sees Angstrom). The energy output is unscaled.
        atypes: optional (N,) int array of atom types, closed over. Default
            None = every atom is type 0 (1-site CG water).

    Returns:
        (template, init_params): template(params) -> energy_fn, and the
        initial trainable parameters as a nested dict of jnp arrays
        (optax-compatible pytree).
    """
    from mace_energy import PRIOR_DEFAULTS

    model = build_dpa4c_model(config, seed, length_scale=length_scale)
    # split off trainable nnx.Param leaves; fixed layouts (coupling tensors,
    # indices, mean/std) are plain attributes closed over as constants.
    graphdef, param_state, rest = nnx.split(model, nnx.Param, ...)
    init_params = param_state.to_pure_dict()

    cfg = {**DPA4C_DEFAULT_CONFIG, **(config or {})}
    prior_fn = None
    if repulsion_prior:
        pp = {**PRIOR_DEFAULTS, **(prior_params or {})}
        prior_fn = custom_energy.generic_repulsion_neighborlist(
            displacement_fn, sigma=pp['sigma'], epsilon=pp['epsilon'],
            exp=pp['exp'], r_onset=pp['r_onset'],
            r_cutoff=pp.get('r_cutoff', cfg['rcut']),
            initialize_neighbor_list=False)

    def template(params):
        def energy_fn(R, neighbor, **dynamic_kwargs):
            # chemtrain's virial path passes a (strained) 'box' kwarg.
            box = dynamic_kwargs.get('box', reference_box)
            d = (partial(displacement_fn, **dynamic_kwargs)
                 if dynamic_kwargs else displacement_fn)
            senders, receivers, edge_vec, edge_mask = _build_edges(
                R, neighbor, d, box, fractional_coordinates, length_scale)
            atype = (jnp.zeros(R.shape[0], dtype=jnp.int32)
                     if atypes is None else atypes)
            model_merged = nnx.merge(graphdef, params, rest)
            energy = model_merged(atype, senders, receivers,
                                  edge_vec, edge_mask)
            if prior_fn is not None:
                energy = energy + prior_fn(R, neighbor, **dynamic_kwargs)
            return energy

        return energy_fn

    return template, init_params


# The dense neighbor-list builder is potential-independent; reuse it.
def make_neighbor_fn(displacement_fn, box, r_cutoff=0.6, **kwargs):
    from sw_energy import make_neighbor_fn as _make
    return _make(displacement_fn, box, r_cutoff=r_cutoff, **kwargs)
