#!/usr/bin/env python
"""
DiffTRe training of the 1-site MACE CG water model on a single statepoint
(default: tip4p2005_liq_T300), target = O-O RDF + pressure, using m3md as
the MD sampler (no chemtrain / JAX-MD propagation).

Model: 1-layer MACE, r_max = 0.8 nm, v7 channels (128x0e+128x1o); all other
hyperparameters follow output/mace_rdf_T300_v7 (see train_mace_rdf.py):
  - loss = rdf_mse + pressure_gamma * (P - P_target)^2  (rdf_gamma=1.0,
    pressure_gamma=1e-7, measured pressure target)
  - dt=0.002 ps, total_time=70 ps, t_equilib=10 ps, print_every=0.1 ps
    -> 600 sampled frames/epoch
  - reweight_ratio 0.9 (ESS < 540 -> resample), raw gradients (no step-size
    adaption), Adam(0.1, 0.4) + exponential lr decay, 300 epochs, seed 11
  - fixed LJ-repulsion prior (sigma 0.3165, epsilon 1.0, exp 12, onset 0.5,
    cutoff = r_max), length_scale 10

Deviations forced by the engine swap:
  - integrator: m3md Langevin BAOAB (gamma=1.0 /ps) instead of Nose-Hoover;
    both sample the NVT ensemble the targets are defined on.
  - avg_num_neighbors 71.1 (v7's 30 scaled by (0.8/0.6)^3 to the true
    coordination at 0.8 nm; keeps init conditioning at v7's scale).

DiffTRe reweighting replicates chemtrain exactly (ensemble/reweighting.py):
  w = softmax(-beta * (U_theta - U_ref)), max-subtracted;
  n_eff = exp(-sum w log w) with 1e-10 masking;
  rdf_pred = sum_f w_f * rdf_f (per-frame RDFs are param-independent,
  computed once per trajectory); P_pred = sum_f w_f * (2 KE_f + Tr W_f)/3V
  with W_f the per-frame virial at theta (one displacement-grad pass,
  mace_m3md.MACEPriorPotential.make_frame_energy_virial_fn).

Launch (GPU-exclusive; when sharing, lower MEM_FRACTION):
  XLA_PYTHON_CLIENT_MEM_FRACTION=0.85 PYTHONPATH=/home/zhenghaowu/m3md/src \
  nohup ../venv-train/bin/python train_mace_rdf_m3md.py \
      --out_dir output/mace_rdf_T300_m3md_v1 > output/mace_rdf_T300_m3md_v1.log 2>&1 &

Timing (measured 2026-10-03, RTX 4090D): ~17 ms/MD step at dt=0.002 ->
~10 min per 70 ps trajectory; dt=0.004 halves the step count (validated:
T statistics identical to dt=0.002 over 20 ps). Sharing the GPU with
another JAX job costs ~1.5x. NOTE: the m3md benchmark's "120 us/step"
was a units artifact (per-eval time divided by 100); m3md gives only a
modest wall-clock win over chemtrain for this model. Neighbor capacity
auto-sizes to the current structure (1.35x measured n_edge, 5000-edge
buckets) — mid-training clustering can grow n_edge >50% above the
r_init value and crash a statically-sized list. XLA command buffers
on/off made no measurable difference.

Restart: if out_dir already contains history.txt, the latest
params_epoch_XXX.pkl is loaded (checkpoints written every epoch; decade
ones kept permanently), history rows at/past the checkpoint epoch are
dropped automatically, and epochs continue (Adam state resets, fresh
trajectory on the first epoch). A NaN/inf loss triggers an in-process
rollback to the previous finite-loss params with the lr factor halved
(persistent, floor 1/32), up to 5 consecutive times before stopping —
the 1-layer/0.8 nm model shape is prone to ESS~1 excursions that
diverged v8/v9 outright.
"""
import argparse
import dataclasses
import os
import pickle
import time
from pathlib import Path

import numpy as onp
import optax
from scipy import interpolate

import jax


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data_dir', default='../aa_reference/targets')
    ap.add_argument('--statepoint', default='tip4p2005_liq_T300')
    ap.add_argument('--out_dir', required=True)
    ap.add_argument('--num_updates', type=int, default=300)
    ap.add_argument('--initial_lr', type=float, default=0.01)
    ap.add_argument('--lr_decay', type=float, default=0.005,
                    help='optax.exponential_decay decay_rate over num_updates')
    ap.add_argument('--adam_b1', type=float, default=0.1,
                    help='Adam beta1 (v7 protocol: 0.1; standard: 0.9)')
    ap.add_argument('--adam_b2', type=float, default=0.4,
                    help='Adam beta2 (v7 protocol: 0.4; standard: 0.999)')
    ap.add_argument('--reweight_ratio', type=float, default=0.9)
    ap.add_argument('--seed', type=int, default=11)
    # --- v7 sampling protocol ---
    ap.add_argument('--total_time', type=float, default=70.0)
    ap.add_argument('--t_equilib', type=float, default=10.0)
    ap.add_argument('--print_every', type=float, default=0.1)
    ap.add_argument('--dt', type=float, default=0.002)
    ap.add_argument('--langevin_gamma', type=float, default=1.0,
                    help='m3md Langevin BAOAB friction / 1/ps (m3md has no '
                         'Nose-Hoover; gamma=1.0 as config_difftre_mace.py)')
    # --- loss weights (v6/v7 values, verified from history.txt) ---
    ap.add_argument('--rdf_gamma', type=float, default=1.0)
    ap.add_argument('--pressure_gamma', type=float, default=1.0e-7)
    ap.add_argument('--pressure_target', default='measured',
                    choices=['ref', 'measured'])
    # --- model architecture (v7 channels; 1 layer, 0.8 nm cutoff) ---
    ap.add_argument('--r_max', type=float, default=0.8)
    ap.add_argument('--max_ell', type=int, default=1)
    ap.add_argument('--hidden_irreps', default='128x0e+128x1o')
    ap.add_argument('--correlation', type=int, default=3)
    ap.add_argument('--num_interactions', type=int, default=1)
    ap.add_argument('--radial_MLP', type=int, nargs='+', default=[32, 32])
    ap.add_argument('--avg_num_neighbors', type=float, default=71.1)
    ap.add_argument('--model', default='mace', choices=['mace', 'dpa4c'],
                    help='energy function: mace (mace_m3md.py) or dpa4c '
                         '(DeePMD DPA-4C one-hop descriptor, dpa4c_m3md.py; '
                         'cutoff follows --r_max)')
    # --- DPA-4C architecture (Neo grade; only with --model dpa4c) ---
    ap.add_argument('--dpa4c_channels', type=int, default=64,
                    help='one of 8, 16, 32, 64, 128')
    ap.add_argument('--dpa4c_lmax', type=int, default=2,
                    help='one of 2, 3, 4')
    ap.add_argument('--dpa4c_n_radial', type=int, default=16)
    ap.add_argument('--dpa4c_radial_modes', type=int, default=0)
    ap.add_argument('--dpa4c_neuron', type=int, nargs='+',
                    default=[256, 256, 256])
    ap.add_argument('--dpa4c_calibrate', default='none',
                    choices=['none', 'rms', 'standardize'],
                    help='descriptor output calibration on the reference '
                         'frame r_init at init params (dpa4c_energy.'
                         'calibrate_descriptor): rms = DeePMD compute_input_'
                         'stats port, standardize = per-feature mean/std; '
                         'none = mean 0 / std 1 (v1/v2)')
    ap.add_argument('--no_repulsion_prior', action='store_true')
    ap.add_argument('--init_params', default=None,
                    help='optional pickle of params to warm-start from')
    ap.add_argument('--x64', action='store_true')
    # --- m3md specifics ---
    ap.add_argument('--skin', type=float, default=0.05,
                    help='Verlet skin / nm (neighbor list = r_max + skin); '
                         '0.05 measured ~20% faster per step than 0.1 '
                         '(fewer skin edges amortized over rebuilds)')
    ap.add_argument('--capacity_margin', type=float, default=1.15,
                    help='neighbor capacity = measured n_edge * margin; '
                         'keep tight: padded edges scatter onto one padding '
                         'node in the MACE graph and cost ~2.3x a real edge '
                         '(1.64x padding nearly tripled the force eval); '
                         'n_edge fluctuates only ~0.6% over 4 ps')
    ap.add_argument('--eval_batch', type=int, default=8,
                    help='frames per chunk in energy/virial evals '
                         '(must divide the frame count); ~0.2 GB activations '
                         'per frame at C~50k edges, 128 channels')
    return ap.parse_args()


from jax import numpy as jnp, random  # noqa: E402

import sys  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, os.environ.get('M3MD', '/home/zhenghaowu/m3md/src'))
import mace_m3md  # noqa: E402
import dpa4c_m3md  # noqa: E402

import m3md  # noqa: E402
from jax_md_mod import custom_quantity  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

# ---------------------------------------------------------------- constants
MASS = 18.0154                    # amu
KB = 0.0083145107                 # kJ / (mol K)
BAR = 1.0 / 16.6054               # 1 bar in kJ / (mol nm^3)
RDF_NBINS = 300
RDF_CUT = 1.0                     # nm

# RDF discretization identical to chemtrain's target/init_rdf
BIN_CENT, BIN_BOUND, RDF_SIGMA = custom_quantity.rdf_discretization(
    RDF_CUT, RDF_NBINS, 0.0)
BIN_SIZE = jnp.diff(BIN_BOUND)


# ------------------------------------------------------------- observables
def frame_rdf(pos, box):
    """Gaussian-smoothed RDF of one frame, replicating
    jax_md_mod.custom_quantity.init_rdf (no species selection) exactly:
    per-pair Gaussian (sigma = bin width) normalized so each pair's discrete
    integral is 1, summed over all ordered pairs / N, divided by the
    ideal-gas bin density. pos [N, 3] nm Cartesian, box [3] nm.
    """
    n = pos.shape[0]
    n_chunks = 8
    norm = jnp.sqrt(2 * jnp.pi * RDF_SIGMA ** 2)

    def accumulate(total, j_chunk):
        d = pos[:, None, :] - pos[None, j_chunk, :]        # [N, Jc, 3]
        d = m3md.minimum_image(d, box)
        dr = jnp.linalg.norm(d, axis=-1)
        dr = jnp.where(dr > 1.0e-7, dr, 1.0e7)             # mask self-pairs
        exponent = (dr[:, :, None] - BIN_CENT) ** 2.0
        exponent *= -0.5 / RDF_SIGMA ** 2
        gdist = jnp.exp(exponent) * BIN_SIZE / norm
        return total + jnp.sum(gdist, axis=(0, 1)), None

    total, _ = jax.lax.scan(accumulate, jnp.zeros(RDF_NBINS),
                            jnp.arange(n).reshape(n_chunks, -1))
    mean_pair_corr = total / n
    volume = jnp.prod(box)
    particle_density = n / volume
    r_small = BIN_BOUND[:-1]
    r_large = BIN_BOUND[1:]
    bin_volume = (4.0 / 3.0) * jnp.pi * (r_large ** 3 - r_small ** 3)
    normalization = bin_volume * particle_density
    return mean_pair_corr / normalization


def build_weights(exponents):
    """chemtrain ensemble.reweighting._build_weights + n_eff, replicated.

    weights = softmax(exponents) (max-subtracted); n_eff = exp(-sum w log w)
    with weights masked at 1e-10 inside the estimate (not renormalized).
    """
    exponents = exponents - jnp.max(exponents)
    prob_ratios = jnp.exp(exponents)
    weights = prob_ratios / jnp.sum(prob_ratios)
    w_safe = jnp.where(weights > 1.0e-10, weights, 1.0e-10)
    n_eff = jnp.exp(-jnp.sum(w_safe * jnp.log(w_safe)))
    return weights, n_eff


def make_rdf_reference(rdf_target):
    """Cubic-spline interpolation of the target onto the bin centers
    (chemtrain init_radial_distribution_target)."""
    rdf_spline = interpolate.interp1d(
        rdf_target[:, 0], rdf_target[:, 1], kind='cubic')
    return jnp.asarray(rdf_spline(onp.asarray(BIN_CENT)), dtype=jnp.float32)


# ---------------------------------------------------------------- sampling
def make_advance_fn(pot, builder, dt, gamma, kbt, n_steps):
    """jitted equilibration advance: (params, md, key) -> md."""
    def fn(params, md, key):
        prop = m3md.langevin_baoab(pot, params, builder, dt, gamma, kbt)
        md, _ = jax.lax.scan(lambda m, k: (prop(k, m), None), md,
                             jax.random.split(key, n_steps))
        return md
    return jax.jit(fn)


def make_produce_fn(pot, builder, dt, gamma, kbt, n_frames, steps_per_frame):
    """jitted production run: (params, md, key) -> (md, frames).

    frames: dict of stacked per-frame arrays — pos [F,N,3], vel [F,N,3],
    snd/rcv [F,C] int32, n_edge [F] int32, overflow [F] bool. The per-frame
    edge lists are reused for all energy/virial evaluations (edge topology
    is params-independent).
    """
    def fn(params, md, key):
        prop = m3md.langevin_baoab(pot, params, builder, dt, gamma, kbt)

        def outer(md, k):
            keys = jax.random.split(k, steps_per_frame)
            md, _ = jax.lax.scan(lambda m, kk: (prop(kk, m), None), md, keys)
            frame = dict(pos=md.state.particles.position,
                         vel=md.state.particles.velocity,
                         snd=md.edges.senders, rcv=md.edges.receivers,
                         n_edge=md.edges.n_edge, overflow=md.edges.overflow)
            return md, frame

        return jax.lax.scan(outer, md, jax.random.split(key, n_frames))
    return jax.jit(fn)


# ------------------------------------------------------------ frame evals
def make_chunked_eval(pot, box, eval_batch, virial):
    """Chunked (scan) vmapped per-frame eval with checkpointing.

    virial=False -> energies [F]; virial=True -> (energies [F], du_deps
    [F]) where du_deps = dU/d(strain) = -Tr W from the forward-mode
    strain fn (pressure trace without the second-order virial path).
    """
    frame_fn = (pot.make_frame_energy_strain_fn() if virial
                else pot.make_frame_energy_fn())

    def one_chunk(params, chunk):
        return jax.vmap(frame_fn, in_axes=(None, 0, 0, 0, 0, None))(
            params, chunk['pos'], chunk['snd'], chunk['rcv'], chunk['n_edge'],
            box)

    one_chunk = jax.checkpoint(one_chunk)

    def evaluate(params, frames):
        n_frames = frames['pos'].shape[0]
        if n_frames % eval_batch != 0:
            raise ValueError(f'eval_batch {eval_batch} does not divide '
                             f'{n_frames} frames')
        chunked = jax.tree.map(
            lambda x: x.reshape(n_frames // eval_batch, eval_batch, *x.shape[1:])
            if x.ndim > 1 else x.reshape(n_frames // eval_batch, eval_batch),
            {k: frames[k] for k in ('pos', 'snd', 'rcv', 'n_edge')})
        _, out = jax.lax.scan(
            lambda _, chunk: (None, one_chunk(params, chunk)), None, chunked)
        return jax.tree.map(lambda x: x.reshape(n_frames, *x.shape[2:]), out)

    return jax.jit(evaluate)


def make_loss_and_grad(pot, box, eval_batch, rdf_ref, kbt, volume,
                       p_target, rdf_gamma, pressure_gamma):
    """DiffTRe loss + gradient, v7 definition:
    loss = rdf_gamma * MSE(rdf_pred, rdf_ref)
         + pressure_gamma * (P_pred - p_target)^2.
    The pressure trace Tr W is the forward-mode strain derivative
    (pot.make_frame_energy_strain_fn): the parameter gradient is then
    reverse-over-forward (~4x forward) instead of nested
    reverse-over-reverse (measured ~1000x forward, ~18 min/epoch,
    2026-10-04). With pressure_gamma == 0 the pressure term (and the
    strain eval) is skipped entirely — energies only, first-order.
    """
    energy_virial_fn = (make_chunked_eval(pot, box, eval_batch, virial=True)
                        if pressure_gamma > 0.0 else None)
    energy_fn = (make_chunked_eval(pot, box, eval_batch, virial=False)
                 if pressure_gamma == 0.0 else None)
    beta = 1.0 / kbt

    def loss_fn(params, frames, u_ref, rdf_frames, ke_frames):
        if energy_virial_fn is not None:
            u, du_deps = energy_virial_fn(params, frames)
            # P_f = (2 KE_f + Tr W_f) / 3V with Tr W = -dU/d(strain)
            p_frames = (2.0 * ke_frames - du_deps) / (3.0 * volume)
        else:
            u = energy_fn(params, frames)
            p_frames = jnp.zeros_like(u)
        weights, n_eff = build_weights(-beta * (u - u_ref))
        rdf_pred = jnp.sum(weights[:, None] * rdf_frames, axis=0)
        p_pred = (jnp.sum(weights * p_frames) if energy_virial_fn is not None
                  else jnp.asarray(onp.nan, dtype=u.dtype))
        rdf_mse = jnp.mean((rdf_pred - rdf_ref) ** 2)
        if energy_virial_fn is not None:
            loss = (rdf_gamma * rdf_mse
                    + pressure_gamma * (p_pred - p_target) ** 2)
        else:
            loss = rdf_gamma * rdf_mse
        aux = dict(rdf=rdf_pred, pressure=p_pred, n_eff=n_eff,
                   rdf_mse=rdf_mse)
        return loss, aux

    return jax.jit(jax.value_and_grad(loss_fn, has_aux=True))


# ---------------------------------------------------------------- figures
def make_figure(r_bin, rdf_ref, rdf_pred, epoch, rdf_mses, pressures,
                p_target, mse):
    fig, axes = plt.subplots(1, 3, figsize=(4.95 * 3, 3.6))
    ax = axes[0]
    ax.plot(r_bin, rdf_ref, 'k-', label='reference')
    ax.plot(r_bin, rdf_pred, 'r-', label=f'epoch {epoch}')
    ax.set(xlabel='r [nm]', ylabel='g(r)', title=f'RDF | MSE={mse:.5f}')
    ax.legend()
    ax = axes[1]
    ax.semilogy(rdf_mses, 'b.-', ms=3, lw=0.8)
    ax.set(xlabel='epoch', ylabel='RDF MSE',
           title=f'convergence | best={min(rdf_mses):.5f}')
    ax = axes[2]
    ax.plot(pressures, 'b.-', ms=3, lw=0.8, label='predicted')
    ax.axhline(p_target, color='k', ls='--', label=f'target {p_target:.3f}')
    ax.set(xlabel='epoch', ylabel='pressure [kJ/mol/nm^3]', title='pressure')
    ax.legend()
    fig.tight_layout()
    return fig


# -------------------------------------------------------------------- main
def main():
    args = parse_args()
    if args.x64:
        jax.config.update('jax_enable_x64', True)

    out_dir = Path(args.out_dir)
    plots_dir = out_dir / 'plots'
    plots_dir.mkdir(parents=True, exist_ok=True)
    history_path = out_dir / 'history.txt'

    # ---------------- system / targets ----------------
    data = onp.load(Path(args.data_dir) / f'{args.statepoint}.npz')
    box = jnp.asarray(data['box'])                       # [3] nm
    r_init = jnp.asarray(data['r_init'])                 # [N, 3] nm
    temperature = float(data['temperature'])
    kbt = KB * temperature
    volume = float(jnp.prod(box))
    rdf_ref = make_rdf_reference(data['rdf'])
    p_target = (float(data['pressure_bar']) * BAR
                if args.pressure_target == 'measured' else BAR)

    n_frames = int(round((args.total_time - args.t_equilib) / args.print_every))
    steps_per_frame = int(round(args.print_every / args.dt))
    n_eq_steps = int(round(args.t_equilib / args.dt))
    if args.eval_batch > n_frames or n_frames % args.eval_batch != 0:
        raise ValueError(f'--eval_batch {args.eval_batch} must divide '
                         f'{n_frames} frames')

    # ---------------- model / potential ----------------
    if args.model == 'mace':
        config = dict(
            r_max=args.r_max, max_ell=args.max_ell,
            hidden_irreps=args.hidden_irreps, correlation=args.correlation,
            num_interactions=args.num_interactions,
            radial_MLP=tuple(args.radial_MLP),
            avg_num_neighbors=args.avg_num_neighbors,
        )
        pot = mace_m3md.MACEPriorPotential(
            config, seed=args.seed,
            repulsion_prior=not args.no_repulsion_prior)
    else:
        config = dict(
            rcut=args.r_max, channels=args.dpa4c_channels,
            lmax=args.dpa4c_lmax, n_radial=args.dpa4c_n_radial,
            radial_modes=args.dpa4c_radial_modes,
            neuron=tuple(args.dpa4c_neuron),
        )
        calibration_frames = ([(onp.asarray(data['r_init']),
                                onp.asarray(data['box']))]
                              if args.dpa4c_calibrate != 'none' else None)
        # on restart reuse the calibration measured at this run's first
        # start verbatim (recomputing can differ in float32 rounding)
        stats_path = out_dir / 'descriptor_stats.npz'
        saved_stats = None
        if args.dpa4c_calibrate != 'none' and stats_path.exists():
            with onp.load(stats_path) as s:
                saved_stats = (s['mean'], s['stddev'])
        pot = dpa4c_m3md.DPA4CPriorPotential(
            config, seed=args.seed,
            repulsion_prior=not args.no_repulsion_prior,
            calibration_frames=calibration_frames,
            calibration_mode=('rms' if args.dpa4c_calibrate == 'none'
                              else args.dpa4c_calibrate),
            descriptor_stats=saved_stats)
        if saved_stats is not None:
            print(f'descriptor calibration loaded from {stats_path}')
        elif pot.descriptor_stats is not None:
            stat_mean, stat_std = pot.descriptor_stats
            onp.savez(stats_path, mean=stat_mean, stddev=stat_std)
            print(f'descriptor calibrated ({args.dpa4c_calibrate}) on '
                  f'r_init: dim {stat_std.size}, '
                  f'stddev range [{stat_std.min():.3e}, '
                  f'{stat_std.max():.3e}] -> {stats_path}')
    params = pot.init_params
    n_params = sum(x.size for x in jax.tree.leaves(params))
    print(f'{args.model} trainable parameters: {n_params} | config: {config}')
    print(f'integrator: m3md langevin_baoab gamma={args.langevin_gamma} /ps, '
          f'dt={args.dt} ps')
    print(f'sampling: total_time={args.total_time} ps, '
          f't_equilib={args.t_equilib} ps, print_every={args.print_every} ps '
          f'-> {n_frames} frames/epoch ({steps_per_frame} steps/frame)')
    print(f'pressure target: {p_target:.4f} kJ/mol/nm^3 '
          f'({p_target / BAR:.1f} bar), gamma={args.pressure_gamma:g}')

    # ---------------- initial state / neighbor list ----------------
    builder_holder = {}
    eval_holder = {}

    def rebuild_fns(builder):
        builder_holder['builder'] = builder
        builder_holder['advance'] = make_advance_fn(
            pot, builder, args.dt, args.langevin_gamma, kbt, n_eq_steps)
        builder_holder['produce'] = make_produce_fn(
            pot, builder, args.dt, args.langevin_gamma, kbt, n_frames,
            steps_per_frame)
        eval_holder['energies'] = make_chunked_eval(pot, box, args.eval_batch,
                                                    virial=False)
        eval_holder['loss_grad'] = make_loss_and_grad(
            pot, box, args.eval_batch, rdf_ref, kbt, volume, p_target,
            args.rdf_gamma, args.pressure_gamma)

    key = random.PRNGKey(args.seed)
    state0 = m3md.from_system(r_init, mass=MASS, cell=box)
    key, subkey = random.split(key)
    state0 = m3md.maxwell_velocities(state0, subkey, kbt)
    builder = mace_m3md.make_neighbor_builder(
        state0, args.r_max, skin=args.skin,
        capacity_margin=args.capacity_margin)
    rebuild_fns(builder)
    print(f'neighbor list: cutoff {args.r_max} + skin {args.skin} nm, '
          f'capacity {builder.capacity}')

    md = m3md.initialize(pot, params, builder, state0)

    # ---------------- restart / warm-start ----------------
    start_epoch = 0
    rdf_mses_hist, pressures_hist = [], []
    if args.init_params is not None:
        with open(args.init_params, 'rb') as f:
            params = pickle.load(f)
        print(f'Warm-starting from {args.init_params}')
    elif history_path.exists():
        ckpts = sorted(out_dir.glob('params_epoch_*.pkl'))
        if ckpts:
            with open(ckpts[-1], 'rb') as f:
                params = pickle.load(f)
            start_epoch = int(ckpts[-1].stem.split('_')[-1]) + 1
            print(f'Restarting from {ckpts[-1]} (epoch {start_epoch}); '
                  f'Adam state resets.')
        # drop history rows at/past the checkpoint epoch (they belong to a
        # crashed/rolled-back lineage that is about to be redone) and
        # rewrite the file so history always matches the param lineage
        kept = []
        for line in history_path.read_text().splitlines():
            if line.startswith('#') or not line.strip():
                continue
            parts = line.split()
            if int(float(parts[0])) >= start_epoch:
                continue
            rdf_mses_hist.append(float(parts[2]))
            pressures_hist.append(float(parts[4]))
            kept.append(line)
        history_path.write_text(
            '# epoch loss rdf_mse grad_norm pressure_kJmolnm3 '
            'elapsed_min\n' + '\n'.join(kept) + ('\n' if kept else ''))
    # re-initialize cached forces for the (possibly reloaded) params
    md = m3md.initialize(pot, params, builder, md.state)

    # ---------------- optimizer (v7: raw gradients, Adam(0.1, 0.4)) ----------------
    lr_schedule = optax.exponential_decay(args.initial_lr,
                                          args.num_updates, args.lr_decay)
    optimizer = optax.chain(
        optax.scale_by_adam(args.adam_b1, args.adam_b2),
        optax.scale_by_schedule(lr_schedule),
        optax.scale_by_learning_rate(1.0, flip_sign=True),
    )
    opt_state = optimizer.init(params)
    print('step-size adaption DISABLED: using raw gradients (as v7); '
          f'Adam(b1={args.adam_b1}, b2={args.adam_b2}), '
          f'lr {args.initial_lr} decay {args.lr_decay}')

    beta = 1.0 / kbt
    ess_threshold = args.reweight_ratio * n_frames

    def rdf_of_frames(positions):
        return jax.lax.map(lambda p: frame_rdf(p, box), positions)
    rdf_frames_fn = jax.jit(rdf_of_frames)

    def resize_builder(md_start):
        """Size neighbor capacity to the CURRENT structure, both ways.

        Mid-training the model's local coordination drifts far from the
        r_init estimate (during collapse phases n_edge grew >50% and
        crashed the first run). Re-measure n_edge at md_start and set
        capacity = measured * 1.35, quantized to 5000-edge buckets so the
        jitted sampling fns recompile only on bucket changes (not every
        epoch). Returns md_start with matching-capacity edges.
        """
        b = builder_holder['builder']
        n_edge_now = int(b.build(md_start.state).n_edge)
        want = int(onp.ceil(n_edge_now * 1.35 / 5000.0) * 5000)
        if want != b.capacity:
            new_builder = b.with_capacity(want)
            print(f'[NeighborList] resize: n_edge={n_edge_now}, capacity '
                  f'{b.capacity} -> {want}', flush=True)
            rebuild_fns(new_builder)
            md_start = dataclasses.replace(
                md_start, edges=new_builder.build(md_start.state))
        return md_start

    def sample_and_prepare(params, md_start, key):
        """Equilibrate + produce a fresh trajectory at params; compute the
        per-frame reference quantities. The neighbor capacity is STATIC
        (sized generously at startup from --capacity_margin): no per-epoch
        resize, because every capacity change recompiles the four jitted
        sampling/eval graphs (~15 min of XLA compile per re-bucket, the
        dominant per-epoch cost in the resize experiments). On genuine
        overflow the retry grows capacity 1.35x (one recompile, rare).
        """
        for attempt in range(4):
            key, k_eq, k_prod = random.split(key, 3)
            md_out = builder_holder['advance'](params, md_start, k_eq)
            md_out, frames = builder_holder['produce'](params, md_out, k_prod)
            overflow = bool(onp.asarray(frames['overflow']).any())
            overflow |= bool(md_out.edges.overflow)
            if not overflow:
                u_ref = eval_holder['energies'](params, frames)
                rdf_frames = rdf_frames_fn(frames['pos'])
                ke_frames = 0.5 * MASS * jnp.sum(
                    frames['vel'] ** 2, axis=(1, 2))
                return md_out, frames, u_ref, rdf_frames, ke_frames
            old_cap = builder_holder['builder'].capacity
            new_builder = builder_holder['builder'].with_capacity(
                int(old_cap * 1.35) + 1)
            print(f'[NeighborList] overflow at capacity {old_cap} '
                  f'(attempt {attempt + 1}); reallocating to '
                  f'{new_builder.capacity} and resampling', flush=True)
            rebuild_fns(new_builder)
            md_start = dataclasses.replace(
                md_start, edges=new_builder.build(md_start.state))
        raise RuntimeError('neighbor list overflow persisted after 4 '
                           'capacity increases')

    # ---------------- initial trajectory ----------------
    t_start = time.time()
    print('sampling initial trajectory...', flush=True)
    md, frames, u_ref, rdf_frames, ke_frames = sample_and_prepare(
        params, md, key)
    print(f'initial trajectory done in '
          f'{(time.time() - t_start) / 60.0:.2f} min', flush=True)

    if not history_path.exists():
        history_path.write_text(
            '# epoch loss rdf_mse grad_norm pressure_kJmolnm3 elapsed_min\n')

    r_bin = onp.asarray(BIN_CENT)
    rdf_ref_np = onp.asarray(rdf_ref)
    rdf_mses, pressures = list(rdf_mses_hist), list(pressures_hist)
    # per-epoch predicted RDFs (rdf_history.npz), for windowed error analysis;
    # on restart keep only the rows of the surviving param lineage
    rdf_hist_path = out_dir / 'rdf_history.npz'
    rdf_hist_epochs, rdf_hist_rows = [], []
    if rdf_hist_path.exists():
        with onp.load(rdf_hist_path) as h:
            keep = h['epochs'] < start_epoch
            rdf_hist_epochs = list(h['epochs'][keep])
            rdf_hist_rows = list(h['rdf'][keep])
    gpu_device = jax.devices()[0]

    # ---------------- epoch loop ----------------
    prev_params = params   # last params that produced a finite loss
    md_good = md           # MD end state of the last finite-loss trajectory
    force_resample = False  # set by a NaN rollback
    lr_factor = 1.0        # halved on each NaN rollback (persistent)
    rollback_count = 0
    for epoch in range(start_epoch, args.num_updates):
        # ESS check at current params (chemtrain [Propagate] line)
        t_ep = time.time()
        u_now = eval_holder['energies'](params, frames)
        _, n_eff = build_weights(-beta * (u_now - u_ref))
        n_eff = float(n_eff)
        t_ess = time.time() - t_ep
        # after a rollback the stored frames come from the poisoned
        # trajectory: their ESS can pass the threshold (seen: 541/540)
        # and would re-produce the same NaN loss, so always resample
        recompute = (n_eff < ess_threshold or force_resample
                     or not onp.isfinite(n_eff))
        print(f'[Propagate] Effective sample size: {n_eff:.1f} '
              f'({ess_threshold}) -> Recompute is {recompute}'
              + (' (forced after rollback)' if force_resample else ''),
              flush=True)
        t_sample = 0.0
        if recompute:
            key, subkey = random.split(key)
            t0 = time.time()
            md, frames, u_ref, rdf_frames, ke_frames = sample_and_prepare(
                params, md, subkey)
            t_sample = time.time() - t0
            force_resample = False

        t0 = time.time()
        (loss, aux), grads = eval_holder['loss_grad'](
            params, frames, u_ref, rdf_frames, ke_frames)
        loss = float(loss)
        t_loss = time.time() - t0
        if not onp.isfinite(loss):
            # NaN/inf: the last update stepped into a poisoned region
            # (ESS~1 excursions at this model shape; v8/v9 diverged the
            # same way). Roll back to the last finite-loss params and the
            # MD state of their trajectory (the current one may have
            # exploded), halve the lr factor, and force the next epoch to
            # resample + redo the step. Nothing was written to history
            # for this epoch.
            rollback_count += 1
            if rollback_count > 5:
                print(f'epoch {epoch}: loss NaN/inf through 5 consecutive '
                      f'rollbacks -> stopping. Restart from the last '
                      f'params_epoch_*.pkl.')
                break
            lr_factor = max(lr_factor * 0.5, 1.0 / 32.0)
            params = prev_params
            # rebuild edges in case the bad trajectory grew the capacity
            md = dataclasses.replace(
                md_good,
                edges=builder_holder['builder'].build(md_good.state))
            force_resample = True
            print(f'epoch {epoch}: loss is NaN -> rollback to previous '
                  f'params and MD state, lr factor now {lr_factor:.3f}; '
                  f'next epoch resamples and redoes the step.', flush=True)
            continue
        rollback_count = 0
        md_good = md
        updates, opt_state = optimizer.update(grads, opt_state, params)
        prev_params = params
        params = optax.apply_updates(
            params, jax.tree.map(lambda u: u * lr_factor, updates))
        gnorm = float(optax.global_norm(grads))

        elapsed = (time.time() - t_start) / 60.0
        rdf_pred = onp.asarray(aux['rdf'])
        press = float(aux['pressure'])
        mse = float(aux['rdf_mse'])
        rdf_mses.append(mse)
        pressures.append(press)

        with open(history_path, 'a') as f:
            f.write(f'{epoch} {loss:.6e} {mse:.6e} {gnorm:.6e} '
                    f'{press:.6f} {elapsed:.2f}\n')
        rdf_hist_epochs.append(epoch)
        rdf_hist_rows.append(rdf_pred)
        onp.savez(rdf_hist_path, r=r_bin, ref=rdf_ref_np,
                  epochs=onp.asarray(rdf_hist_epochs),
                  rdf=onp.asarray(rdf_hist_rows))

        fig = make_figure(r_bin, rdf_ref_np, rdf_pred, epoch, rdf_mses,
                          pressures, p_target, mse)
        fig.savefig(plots_dir / f'epoch_{epoch:03d}.png', dpi=100)
        fig.savefig(out_dir / 'latest.png', dpi=100)
        plt.close(fig)

        # checkpoint every epoch (0.4 MB); decade checkpoints are kept,
        # intermediate ones pruned to the latest
        with open(out_dir / f'params_epoch_{epoch:03d}.pkl', 'wb') as f:
            pickle.dump(jax.tree.map(onp.asarray, params), f)
        stale = epoch - 1
        if stale % 10 != 9:
            stale_p = out_dir / f'params_epoch_{stale:03d}.pkl'
            if stale_p.exists():
                stale_p.unlink()

        print(f'epoch {epoch}: loss={loss:.5f} rdf_mse={mse:.5f} '
              f'|grad|={gnorm:.2e} P={press:.3f} (target {p_target:.3f}) '
              f'[{elapsed:.1f} min]', flush=True)
        mem_stats = gpu_device.memory_stats() or {}
        mem_peak = mem_stats.get('peak_bytes_in_use', 0) / 2.0 ** 30
        print(f'  [timing] ess={t_ess:.1f}s sample={t_sample:.1f}s '
              f'loss+grad={t_loss:.1f}s mem_peak={mem_peak:.2f}GB',
              flush=True)

    with open(out_dir / 'mace_difftre_params.pkl', 'wb') as f:
        pickle.dump(jax.tree.map(onp.asarray, params), f)
    print(f'DONE. Total training time: '
          f'{(time.time() - t_start) / 3600.0:.2f} h')


if __name__ == '__main__':
    main()
