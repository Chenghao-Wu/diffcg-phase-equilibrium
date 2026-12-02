#!/usr/bin/env python
"""
Multi-state DiffTRe training of the 1-site DPA4C CG water model on m3md.

One potential, several systems trained jointly, e.g. (O-site beads, TIP4P/Ice references)
  ice    aa_reference/ice_ref/targets/tip4pice_ice_T255_osite.npz   (255 K, 1024 beads)
  liquid aa_reference/liq_ref/targets/tip4pice_liq_T300_osite.npz   (300 K, 1000 beads)

Per system s (each with its own temperature, neighbor list, trajectory and ESS check):
  loss_s = rdf_gamma * MSE(g_s, g_ref,s) + pressure_gamma * Ppen_s
  Ppen_s = (P_s - P_ref,s)^2                          pressure=scalar
         = (1/3) sum_a (P_aa,s - P_ref,s)^2            pressure=axes (hydrostatic target on each
                                                       diagonal stress component; identical to the
                                                       scalar term for an isotropic error)
  P_aa  = (m sum_i v_ia^2 - dU/deps_a) / V, dU/deps_a = forward-mode derivative of
          U(pos_a (1+eps_a), box_a (1+eps_a)) at 0 (= -W_aa, the diagonal virial; checked against
          the displacement-gradient virial by test_multistate_pressure.py). The scalar mode is the
          trace / 3, exactly as train_mace_rdf_m3md.py.
Total loss = sum_s loss_s; one Adam step per epoch from the summed gradient.

A system is resampled when its ESS < reweight_ratio * n_frames. Systems with reset=1 start every
resampled trajectory from their reference configuration r_init with fresh Maxwell velocities (ice:
an early-epoch melt must not leave the crystal targets fitted against a liquid); the others continue
from their last state. Each new trajectory gets a CHILL+ ice-like fraction (hexagonal + cubic +
interfacial ice, O-site beads = water oxygens) on its middle and last frame, logged per epoch.

Everything else is imported unchanged from train_mace_rdf_m3md.py: RDF kernel (chemtrain init_rdf),
reweighting (chemtrain), sampling functions, Adam + exponential lr decay; NaN rollback and per-epoch
checkpoints/restart follow the same logic.

Example (XEC, 1 GPU):
  PYTHONPATH=/gpfs/home/che/zhenghaowu/m3md/src python train_multistate_m3md.py \
    --system name=ice,data=../aa_reference/ice_ref/targets,statepoint=tip4pice_ice_T255_osite,pressure=axes,reset=1 \
    --system name=liq,data=../aa_reference/liq_ref/targets,statepoint=tip4pice_liq_T300_osite,pressure=scalar,reset=0 \
    --r_max 0.6 --dpa4c_channels 128 --dpa4c_n_radial 24 --initial_lr 0.005 --lr_decay 0.002 \
    --out_dir output/ms_ice255_liq300
"""
import argparse
import dataclasses
import pickle
import time
from pathlib import Path

import numpy as onp
import optax
from scipy.spatial import cKDTree

import jax
from jax import numpy as jnp, random

import train_mace_rdf_m3md as base   # noqa: E402  (same directory; also sets up sys.path for m3md)
import dpa4c_m3md                     # noqa: E402
import mace_m3md                      # noqa: E402
import m3md                           # noqa: E402

import matplotlib                     # noqa: E402
matplotlib.use('Agg')
import matplotlib.pyplot as plt       # noqa: E402

MASS, KB, BAR = base.MASS, base.KB, base.BAR


def parse_system(text):
    spec = dict(kv.split('=', 1) for kv in text.split(','))
    for key in ('name', 'data', 'statepoint'):
        if key not in spec:
            raise ValueError(f'--system needs {key}=...: {text}')
    spec.setdefault('pressure', 'scalar')
    spec['reset'] = spec.get('reset', '0') in ('1', 'true', 'yes')
    if spec['pressure'] not in ('scalar', 'axes'):
        raise ValueError(f'pressure must be scalar or axes: {text}')
    return spec


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument('--system', action='append', type=parse_system, required=True,
                    help='name=..,data=DIR,statepoint=NAME,pressure=scalar|axes,reset=0|1 (repeat)')
    ap.add_argument('--out_dir', required=True)
    ap.add_argument('--num_updates', type=int, default=300)
    ap.add_argument('--initial_lr', type=float, default=0.005)
    ap.add_argument('--lr_decay', type=float, default=0.002,
                    help='optax.exponential_decay rate over num_updates (0.005 * 0.002 = 1e-5)')
    ap.add_argument('--adam_b1', type=float, default=0.9)
    ap.add_argument('--adam_b2', type=float, default=0.999)
    ap.add_argument('--reweight_ratio', type=float, default=0.9)
    ap.add_argument('--seed', type=int, default=11)
    ap.add_argument('--total_time', type=float, default=70.0)
    ap.add_argument('--t_equilib', type=float, default=10.0)
    ap.add_argument('--print_every', type=float, default=0.1)
    ap.add_argument('--dt', type=float, default=0.004)
    ap.add_argument('--langevin_gamma', type=float, default=1.0)
    ap.add_argument('--rdf_gamma', type=float, default=1.0)
    ap.add_argument('--pressure_gamma', type=float, default=1.0e-7)
    ap.add_argument('--pressure_target', default='measured', choices=['ref', 'measured'])
    ap.add_argument('--r_max', type=float, default=0.6)
    ap.add_argument('--dpa4c_channels', type=int, default=128)
    ap.add_argument('--dpa4c_lmax', type=int, default=2)
    ap.add_argument('--dpa4c_n_radial', type=int, default=24)
    ap.add_argument('--dpa4c_radial_modes', type=int, default=0)
    ap.add_argument('--dpa4c_neuron', type=int, nargs='+', default=[64, 64, 64])
    ap.add_argument('--dpa4c_calibrate', default='standardize', choices=['none', 'rms', 'standardize'],
                    help='descriptor calibration measured on the r_init of ALL systems')
    ap.add_argument('--no_repulsion_prior', action='store_true')
    ap.add_argument('--init_params', default=None)
    ap.add_argument('--x64', action='store_true')
    ap.add_argument('--skin', type=float, default=0.05)
    ap.add_argument('--capacity_margin', type=float, default=1.3)
    ap.add_argument('--eval_batch', type=int, default=2)
    ap.add_argument('--clip_grad_norm', type=float, default=0.0,
                    help='clip the summed gradient by global norm before Adam (0 = off, the seed-11 protocol)')
    ap.add_argument('--robust_rollback', action='store_true',
                    help='on NaN: re-draw every system from its reference configuration, restore the lr factor '
                         'after 5 good epochs, fall back to the last x9 checkpoint from the 3rd consecutive failure')
    return ap.parse_args()


# ------------------------------------------------------------ pressure evals
def make_frame_energy_strain_axes_fn(pot):
    """Per-frame (U, dU/deps_a [3]) for axial strains: 3 forward-mode tangents of one linearization."""
    frame_e = pot.make_frame_energy_fn()

    def frame_ue3(params, pos, senders, receivers, n_edge, box):
        def u_of(eps):
            scale = 1.0 + eps
            return frame_e(params, pos * scale, senders, receivers, n_edge, box * scale)

        eps0 = jnp.zeros(3, dtype=pos.dtype)
        u, lin = jax.linearize(u_of, eps0)
        return u, jax.vmap(lin)(jnp.eye(3, dtype=pos.dtype))

    return frame_ue3


def make_chunked_eval(pot, box, eval_batch, mode):
    """base.make_chunked_eval with a selectable frame fn: energy | strain | axes."""
    frame_fn = {'energy': pot.make_frame_energy_fn(),
                'strain': pot.make_frame_energy_strain_fn(),
                'axes': make_frame_energy_strain_axes_fn(pot)}[mode]

    def one_chunk(params, chunk):
        return jax.vmap(frame_fn, in_axes=(None, 0, 0, 0, 0, None))(
            params, chunk['pos'], chunk['snd'], chunk['rcv'], chunk['n_edge'], box)

    one_chunk = jax.checkpoint(one_chunk)

    def evaluate(params, frames):
        n_frames = frames['pos'].shape[0]
        chunked = jax.tree.map(
            lambda x: x.reshape(n_frames // eval_batch, eval_batch, *x.shape[1:]),
            {k: frames[k] for k in ('pos', 'snd', 'rcv', 'n_edge')})
        _, out = jax.lax.scan(lambda _, c: (None, one_chunk(params, c)), None, chunked)
        return jax.tree.map(lambda x: x.reshape(n_frames, *x.shape[2:]), out)

    return jax.jit(evaluate)


def make_system_loss_and_grad(pot, s, eval_batch, rdf_gamma, pressure_gamma, runtime_weights=False):
    """runtime_weights=True: the returned fn takes (params, w, frames, ...) and uses w = (w_rdf, w_p) instead of
    the fixed gammas (pressure_gamma > 0 still decides whether the pressure is computed), so the weights can change
    between updates without recompiling (uncertainty-weighted DiffTTC)."""
    box, volume, beta, rdf_ref, p_ref, mode = (s['box'], s['volume'], s['beta'], s['rdf_ref'],
                                               s['p_ref'], s['pressure'])
    use_p = pressure_gamma > 0.0
    ev = make_chunked_eval(pot, box, eval_batch,
                           ('axes' if mode == 'axes' else 'strain') if use_p else 'energy')

    def loss_fn(params, frames, u_ref, rdf_frames, ke2_axes, w=None):
        # ke2_axes [F, 3] = m sum_i v_ia^2 (twice the per-axis kinetic energy)
        nan3 = jnp.full(3, jnp.nan)
        if use_p and mode == 'axes':
            u, du = ev(params, frames)                                     # du [F, 3]
            p_frames = (ke2_axes - du) / volume                            # [F, 3]
        elif use_p:
            u, du = ev(params, frames)                                     # du [F] = -Tr W
            p_frames = (jnp.sum(ke2_axes, axis=1) - du) / (3.0 * volume)
        else:
            u = ev(params, frames)
            p_frames = jnp.zeros_like(u)
        weights, n_eff = base.build_weights(-beta * (u - u_ref))
        rdf_pred = jnp.sum(weights[:, None] * rdf_frames, axis=0)
        rdf_mse = jnp.mean((rdf_pred - rdf_ref) ** 2)
        if use_p and mode == 'axes':
            p_axes = jnp.sum(weights[:, None] * p_frames, axis=0)
            p_pred = jnp.mean(p_axes)
            ppen = jnp.mean((p_axes - p_ref) ** 2)
        elif use_p:
            p_pred = jnp.sum(weights * p_frames)
            p_axes = nan3
            ppen = (p_pred - p_ref) ** 2
        else:
            p_pred, p_axes, ppen = jnp.asarray(jnp.nan), nan3, jnp.asarray(0.0)
        loss = (rdf_gamma * rdf_mse + pressure_gamma * ppen) if w is None else (w[0] * rdf_mse + w[1] * ppen)
        return loss, dict(rdf=rdf_pred, pressure=p_pred, p_axes=p_axes, n_eff=n_eff,
                          rdf_mse=rdf_mse, ppen=ppen)

    if runtime_weights:
        return jax.jit(jax.value_and_grad(lambda params, w, *args: loss_fn(params, *args, w=w), has_aux=True))
    return jax.jit(jax.value_and_grad(loss_fn, has_aux=True))


def make_rdf_frames_fn(box):
    """Per-frame trainer-kernel RDFs (base.frame_rdf) of a stacked trajectory at a fixed box."""
    return jax.jit(lambda positions: jax.lax.map(lambda p: base.frame_rdf(p, box), positions))


# ------------------------------------------------------- phase monitor (CHILL+)
def ice_like_fraction(pos, box, r_nb=0.35):
    """CHILL+ (Nguyen & Molinero 2015) hexagonal + cubic + interfacial-ice fraction of one frame.
    c_ij = S_ij / sqrt(S_ii S_jj), S_ab = sum P3(u.v) over the 4 nearest neighbours (addition theorem),
    as postprocess/analyze_run.py of aa_reference/ice_ref."""
    pos = onp.asarray(pos, dtype=float)
    if not (onp.all(onp.isfinite(pos)) and onp.all(onp.isfinite(box))):
        return float('nan')     # exploded trajectory: let the non-finite loss trigger the rollback path
    cls = chillplus_classes(pos, box, r_nb)
    return float(onp.mean(cls['hexagonal'] | cls['cubic'] | cls['interfacial']))


def chillplus_classes(pos, box, r_nb=0.35):
    """Per-bead CHILL+ masks: hexagonal (3 staggered + 1 eclipsed), cubic (4 staggered), interfacial ice
    (2-3 staggered, otherwise), clathrate (>= 3 eclipsed) - see ice_like_fraction."""
    box = onp.asarray(box, dtype=float)
    pos = onp.mod(onp.asarray(pos, dtype=float), box)
    tree = cKDTree(pos, boxsize=box)
    dist, idx = tree.query(pos, k=5, distance_upper_bound=r_nb)
    dist, idx = dist[:, 1:], idx[:, 1:]
    valid = onp.isfinite(dist)
    idx = onp.where(valid, idx, 0)
    vec = pos[idx] - pos[:, None]
    vec -= box * onp.round(vec / box)
    u = vec / onp.maximum(onp.linalg.norm(vec, axis=2, keepdims=True), 1e-12)
    u[~valid] = 0.0

    def pair_sum(ua, ub, va, vb):
        x = onp.einsum('nkd,nld->nkl', ua, ub)
        return onp.sum(0.5 * (5 * x ** 3 - 3 * x) * (va[:, :, None] & vb[:, None, :]), axis=(1, 2))

    s_self = pair_sum(u, u, valid, valid)
    c = onp.full((len(pos), 4), onp.nan)
    for k in range(4):
        j = idx[:, k]
        c[:, k] = onp.where(valid[:, k], pair_sum(u, u[j], valid, valid[j])
                            / onp.sqrt(onp.maximum(s_self * s_self[j], 1e-12)), onp.nan)
    n_st = onp.sum(c <= -0.8, axis=1)
    n_ec = onp.sum((c >= -0.35) & (c <= 0.25), axis=1)
    four = valid.sum(1) == 4
    hexa = (n_st == 3) & (n_ec == 1) & four
    cubic = (n_st == 4) & four
    clath = four & (n_ec >= 3)
    interf = ((n_st == 2) | (n_st == 3)) & ~hexa & ~cubic & ~clath
    return {'hexagonal': hexa, 'cubic': cubic, 'interfacial': interf, 'clathrate': clath}


# ---------------------------------------------------------------- figure
def make_figure(systems, hist, epoch):
    fig, axes = plt.subplots(2, 3, figsize=(15, 7.5))
    r_bin = onp.asarray(base.BIN_CENT)
    colors = ['#2a78d6', '#eb6834', '#1baf7a']
    for k, s in enumerate(systems[:2]):
        ax = axes[0, k]
        ax.plot(r_bin, onp.asarray(s['rdf_ref']), color='0.2', lw=1.2, label='AA reference')
        if s.get('rdf_pred') is not None:
            ax.plot(r_bin, s['rdf_pred'], color=colors[0], lw=1.2, label=f'epoch {epoch}')
        ax.set(xlabel='r (nm)', ylabel='g(r)', title=f"{s['name']} {s['temperature']:.0f} K")
        ax.legend(frameon=False)
    ax = axes[0, 2]
    for k, s in enumerate(systems):
        ax.semilogy(hist['epoch'], hist[f"{s['name']}_rdf_mse"], '.-', ms=3, lw=0.8,
                    color=colors[k % 3], label=s['name'])
    ax.set(xlabel='epoch', ylabel='RDF MSE')
    ax.legend(frameon=False)
    ax = axes[1, 0]
    for k, s in enumerate(systems):
        if s['pressure'] == 'axes':
            for a, (lab, mk) in enumerate((('xx', 'o'), ('yy', 's'), ('zz', '^'))):
                ax.plot(hist['epoch'], hist[f"{s['name']}_P{lab}_bar"], mk, ms=3,
                        color=colors[a], label=f"{s['name']} P_{lab}")
        ax.plot(hist['epoch'], hist[f"{s['name']}_P_bar"], '-', lw=1.0, color=f'C{k + 3}',
                label=f"{s['name']} P")
        ax.axhline(s['p_ref'] / BAR, color=f'C{k + 3}', ls='--', lw=0.8)
    ax.set(xlabel='epoch', ylabel='pressure (bar)')
    ax.legend(frameon=False, fontsize=7)
    ax = axes[1, 1]
    for k, s in enumerate(systems):
        ax.plot(hist['epoch'], hist[f"{s['name']}_ess"], '.-', ms=3, lw=0.8, color=colors[k % 3],
                label=s['name'])
    ax.set(xlabel='epoch', ylabel='ESS before update')
    ax.legend(frameon=False)
    ax = axes[1, 2]
    for k, s in enumerate(systems):
        ax.plot(hist['epoch'], hist[f"{s['name']}_icelike"], '.-', ms=3, lw=0.8, color=colors[k % 3],
                label=s['name'])
    ax.set(xlabel='epoch', ylabel='CHILL+ ice-like fraction (last trajectory)', ylim=(-0.02, 1.02))
    ax.legend(frameon=False)
    fig.tight_layout()
    return fig


# -------------------------------------------------------------------- main
def main():
    args = parse_args()
    if args.x64:
        jax.config.update('jax_enable_x64', True)
    out_dir = Path(args.out_dir)
    (out_dir / 'plots').mkdir(parents=True, exist_ok=True)
    history_path = out_dir / 'history.txt'

    n_frames = int(round((args.total_time - args.t_equilib) / args.print_every))
    steps_per_frame = int(round(args.print_every / args.dt))
    n_eq_steps = int(round(args.t_equilib / args.dt))
    if n_frames % args.eval_batch != 0:
        raise ValueError(f'--eval_batch {args.eval_batch} must divide {n_frames} frames')

    # ---------------- systems / targets ----------------
    systems = []
    for spec in args.system:
        data = onp.load(Path(spec['data']) / f"{spec['statepoint']}.npz")
        s = dict(spec)
        s['box'] = jnp.asarray(data['box'])
        s['r_init'] = jnp.asarray(data['r_init'])
        s['temperature'] = float(data['temperature'])
        s['kbt'] = KB * s['temperature']
        s['beta'] = 1.0 / s['kbt']
        s['volume'] = float(jnp.prod(s['box']))
        s['rdf_ref'] = base.make_rdf_reference(data['rdf'])
        s['p_ref'] = (float(data['pressure_bar']) * BAR if args.pressure_target == 'measured' else BAR)
        s['mapping'] = str(data['mapping']) if 'mapping' in data.files else 'unknown'
        if 2.0 * base.RDF_CUT >= float(onp.min(data['box'])):
            raise ValueError(f"{s['name']}: box {data['box']} too small for RDF_CUT {base.RDF_CUT}")
        systems.append(s)
        print(f"system {s['name']}: {spec['statepoint']} | N={s['r_init'].shape[0]} box={onp.asarray(s['box'])} "
              f"T={s['temperature']} K mapping={s['mapping']} | P_ref={s['p_ref'] / BAR:.2f} bar "
              f"({s['pressure']}) | reset_from_ref={s['reset']}")
    names = [s['name'] for s in systems]
    if len(set(names)) != len(names):
        raise ValueError('system names must be unique')

    # ---------------- model ----------------
    config = dict(rcut=args.r_max, channels=args.dpa4c_channels, lmax=args.dpa4c_lmax,
                  n_radial=args.dpa4c_n_radial, radial_modes=args.dpa4c_radial_modes,
                  neuron=tuple(args.dpa4c_neuron))
    stats_path = out_dir / 'descriptor_stats.npz'
    saved_stats = None
    if args.dpa4c_calibrate != 'none' and stats_path.exists():
        with onp.load(stats_path) as st:
            saved_stats = (st['mean'], st['stddev'])
    calibration_frames = ([(onp.asarray(s['r_init']), onp.asarray(s['box'])) for s in systems]
                          if args.dpa4c_calibrate != 'none' else None)
    pot = dpa4c_m3md.DPA4CPriorPotential(
        config, seed=args.seed, repulsion_prior=not args.no_repulsion_prior,
        calibration_frames=calibration_frames,
        calibration_mode=('rms' if args.dpa4c_calibrate == 'none' else args.dpa4c_calibrate),
        descriptor_stats=saved_stats)
    if saved_stats is not None:
        print(f'descriptor calibration loaded from {stats_path}')
    elif pot.descriptor_stats is not None:
        onp.savez(stats_path, mean=pot.descriptor_stats[0], stddev=pot.descriptor_stats[1])
        print(f'descriptor calibrated ({args.dpa4c_calibrate}) on r_init of {names} -> {stats_path}')
    params = pot.init_params
    n_params = sum(x.size for x in jax.tree.leaves(params))
    print(f'dpa4c trainable parameters: {n_params} | config: {config}')
    print(f'sampling per system: {args.total_time} ps ({args.t_equilib} ps equilibration), '
          f'{n_frames} frames, dt {args.dt} ps, Langevin gamma {args.langevin_gamma} /ps')
    print(f'loss = sum_s [{args.rdf_gamma} * rdf_mse_s + {args.pressure_gamma:g} * Ppen_s]; '
          f'Adam({args.adam_b1}, {args.adam_b2}), lr {args.initial_lr} * {args.lr_decay}^(t/{args.num_updates})')

    # ---------------- per-system MD + compiled fns ----------------
    key = random.PRNGKey(args.seed)

    def rebuild_fns(s, builder):
        s['builder'] = builder
        s['advance'] = base.make_advance_fn(pot, builder, args.dt, args.langevin_gamma, s['kbt'], n_eq_steps)
        s['produce'] = base.make_produce_fn(pot, builder, args.dt, args.langevin_gamma, s['kbt'],
                                            n_frames, steps_per_frame)
        s['energies'] = make_chunked_eval(pot, s['box'], args.eval_batch, 'energy')
        s['loss_grad'] = make_system_loss_and_grad(pot, s, args.eval_batch, args.rdf_gamma,
                                                   args.pressure_gamma)

    def fresh_state(s, k):
        st = m3md.from_system(s['r_init'], mass=MASS, cell=s['box'])
        return m3md.maxwell_velocities(st, k, s['kbt'])

    for s in systems:
        key, k = random.split(key)
        st0 = fresh_state(s, k)
        builder = mace_m3md.make_neighbor_builder(st0, args.r_max, skin=args.skin,
                                                  capacity_margin=args.capacity_margin)
        rebuild_fns(s, builder)
        s['md'] = m3md.initialize(pot, params, builder, st0)
        s['rdf_frames_fn'] = make_rdf_frames_fn(s['box'])
        print(f"{s['name']}: neighbor capacity {builder.capacity}")

    # ---------------- restart / warm start ----------------
    start_epoch = 0
    hist = {}
    if args.init_params is not None:
        with open(args.init_params, 'rb') as f:
            params = pickle.load(f)
        print(f'warm start from {args.init_params}')
    elif history_path.exists():
        ckpts = sorted(out_dir.glob('params_epoch_*.pkl'))
        if ckpts:
            with open(ckpts[-1], 'rb') as f:
                params = pickle.load(f)
            start_epoch = int(ckpts[-1].stem.split('_')[-1]) + 1
            print(f'restart from {ckpts[-1]} (epoch {start_epoch}); Adam state resets')
        lines = history_path.read_text().splitlines()
        header = lines[0].lstrip('# ').split()
        hist = {h: [] for h in header}
        kept = [lines[0]]
        for line in lines[1:]:
            parts = line.split()
            if not parts or int(float(parts[0])) >= start_epoch:
                continue
            for h, v in zip(header, parts):
                hist[h].append(float(v))
            kept.append(line)
        history_path.write_text('\n'.join(kept) + '\n')
    for s in systems:
        s['md'] = m3md.initialize(pot, params, s['builder'], s['md'].state)

    # ---------------- optimizer ----------------
    lr_schedule = optax.exponential_decay(args.initial_lr, args.num_updates, args.lr_decay)
    optimizer = optax.chain(*([optax.clip_by_global_norm(args.clip_grad_norm)] if args.clip_grad_norm > 0 else []),
                            optax.scale_by_adam(args.adam_b1, args.adam_b2),
                            optax.scale_by_schedule(lr_schedule),
                            optax.scale_by_learning_rate(1.0, flip_sign=True))
    print(f'guards: clip_grad_norm {args.clip_grad_norm or "off"}, robust_rollback {args.robust_rollback}')
    opt_state = optimizer.init(params)
    ess_threshold = args.reweight_ratio * n_frames

    def sample_and_prepare(s, params, key):
        md_start = s['md']
        for attempt in range(4):
            key, k_v, k_eq, k_prod = random.split(key, 4)
            if s['reset']:
                md_start = m3md.initialize(pot, params, s['builder'], fresh_state(s, k_v))
            md_out = s['advance'](params, md_start, k_eq)
            md_out, frames = s['produce'](params, md_out, k_prod)
            overflow = bool(onp.asarray(frames['overflow']).any()) or bool(md_out.edges.overflow)
            if not overflow:
                u_ref = s['energies'](params, frames)
                rdf_frames = s['rdf_frames_fn'](frames['pos'])
                ke2_axes = MASS * jnp.sum(frames['vel'] ** 2, axis=1)          # [F, 3]
                pos_np = onp.asarray(frames['pos'][jnp.array([n_frames // 2, n_frames - 1])])
                ice = float(onp.mean([ice_like_fraction(p, onp.asarray(s['box'])) for p in pos_np]))
                return md_out, frames, u_ref, rdf_frames, ke2_axes, ice
            old_cap = s['builder'].capacity
            new_builder = s['builder'].with_capacity(int(old_cap * 1.35) + 1)
            print(f"[{s['name']}] neighbor overflow at capacity {old_cap} (attempt {attempt + 1}); "
                  f'reallocating to {new_builder.capacity} and resampling', flush=True)
            rebuild_fns(s, new_builder)
            md_start = dataclasses.replace(md_start, edges=new_builder.build(md_start.state))
        raise RuntimeError(f"{s['name']}: neighbor overflow persisted after 4 capacity increases")

    def resample(s, params, key):
        s['md'], s['frames'], s['u_ref'], s['rdf_frames'], s['ke2'], s['icelike'] = \
            sample_and_prepare(s, params, key)

    # ---------------- initial trajectories ----------------
    t_start = time.time()
    for s in systems:
        key, k = random.split(key)
        t0 = time.time()
        resample(s, params, k)
        print(f"initial {s['name']} trajectory: {(time.time() - t0) / 60:.2f} min, "
              f"CHILL+ ice-like {s['icelike']:.3f}", flush=True)

    cols = ['epoch', 'loss', 'grad_norm', 'lr', 'elapsed_min']
    for s in systems:
        cols += [f"{s['name']}_{c}" for c in ('rdf_mse', 'P_bar', 'Pxx_bar', 'Pyy_bar', 'Pzz_bar',
                                              'ess', 'resampled', 'icelike')]
    if not history_path.exists():
        history_path.write_text('# ' + ' '.join(cols) + '\n')
    for c in cols:
        hist.setdefault(c, [])
    rdf_hist = {s['name']: ([], []) for s in systems}
    rh_path = out_dir / 'rdf_history.npz'
    if rh_path.exists():
        with onp.load(rh_path) as h:
            for s in systems:
                keep = h[f"{s['name']}_epochs"] < start_epoch
                rdf_hist[s['name']] = (list(h[f"{s['name']}_epochs"][keep]),
                                       list(h[f"{s['name']}_rdf"][keep]))
    gpu = jax.devices()[0]

    # ---------------- epoch loop ----------------
    prev_params = params
    md_good = {s['name']: s['md'] for s in systems}
    force_resample, lr_factor, rollback_count, good_streak = False, 1.0, 0, 0
    for epoch in range(start_epoch, args.num_updates):
        t_ep = time.time()
        timing = {}
        for s in systems:
            t0 = time.time()
            u_now = s['energies'](params, s['frames'])
            _, n_eff = base.build_weights(-s['beta'] * (u_now - s['u_ref']))
            s['ess'] = float(n_eff)
            s['resampled'] = (s['ess'] < ess_threshold or force_resample or not onp.isfinite(s['ess']))
            if s['resampled']:
                key, k = random.split(key)
                resample(s, params, k)
            timing[s['name']] = time.time() - t0
        force_resample = False
        print('[Propagate] ' + ' | '.join(
            f"{s['name']} ESS {s['ess']:.1f} ({ess_threshold}) -> resample {s['resampled']}"
            + (f", ice-like {s['icelike']:.3f}" if s['resampled'] else '') for s in systems), flush=True)

        t0 = time.time()
        loss, grads, auxes = 0.0, None, {}
        for s in systems:
            (l_s, aux), g_s = s['loss_grad'](params, s['frames'], s['u_ref'], s['rdf_frames'], s['ke2'])
            loss += float(l_s)
            auxes[s['name']] = aux
            grads = g_s if grads is None else jax.tree.map(jnp.add, grads, g_s)
        t_loss = time.time() - t0
        if not onp.isfinite(loss):
            rollback_count += 1
            limit = 8 if args.robust_rollback else 5
            if rollback_count > limit:
                print(f'epoch {epoch}: loss NaN/inf through {limit} consecutive rollbacks -> stopping.')
                break
            lr_factor = max(lr_factor * 0.5, 1.0 / 32.0)
            good_streak = 0
            target, origin = prev_params, 'previous params'
            if args.robust_rollback and rollback_count >= 3:
                dec = sorted((int(q.stem.split('_')[-1]), q) for q in out_dir.glob('params_epoch_*.pkl')
                             if int(q.stem.split('_')[-1]) % 10 == 9 and int(q.stem.split('_')[-1]) < epoch - 1)
                if dec:
                    with open(dec[-1][1], 'rb') as f:
                        target = jax.tree.map(jnp.asarray, pickle.load(f))
                    origin = dec[-1][1].name
            params = prev_params = target
            for s in systems:
                if args.robust_rollback:
                    key, k = random.split(key)
                    s['md'] = m3md.initialize(pot, params, s['builder'], fresh_state(s, k))
                else:
                    s['md'] = dataclasses.replace(md_good[s['name']],
                                                  edges=s['builder'].build(md_good[s['name']].state))
            force_resample = True
            print(f'epoch {epoch}: loss NaN -> rollback to {origin}, lr factor {lr_factor:.3f}; resampling all '
                  f'systems next epoch' + (' from their reference configurations' if args.robust_rollback else ''),
                  flush=True)
            continue
        rollback_count = 0
        if args.robust_rollback and lr_factor < 1.0:
            good_streak += 1
            if good_streak >= 5:
                lr_factor, good_streak = min(1.0, 2.0 * lr_factor), 0
                print(f'epoch {epoch}: 5 good epochs -> lr factor restored to {lr_factor:.3f}', flush=True)
        md_good = {s['name']: s['md'] for s in systems}
        updates, opt_state = optimizer.update(grads, opt_state, params)
        prev_params = params
        params = optax.apply_updates(params, jax.tree.map(lambda u: u * lr_factor, updates))
        gnorm = float(optax.global_norm(grads))
        if args.clip_grad_norm > 0 and gnorm > args.clip_grad_norm:
            print(f'epoch {epoch}: |grad| {gnorm:.1f} clipped to {args.clip_grad_norm}', flush=True)
        elapsed = (time.time() - t_start) / 60.0

        row = [epoch, loss, gnorm, float(lr_schedule(epoch)) * lr_factor, elapsed]
        for s in systems:
            aux = auxes[s['name']]
            p_axes = onp.asarray(aux['p_axes']) / BAR
            s['rdf_pred'] = onp.asarray(aux['rdf'])
            row += [float(aux['rdf_mse']), float(aux['pressure']) / BAR, *p_axes.tolist(), s['ess'],
                    int(s['resampled']), s['icelike']]
            rdf_hist[s['name']][0].append(epoch)
            rdf_hist[s['name']][1].append(s['rdf_pred'])
        for c, v in zip(cols, row):
            hist[c].append(float(v))
        with open(history_path, 'a') as f:
            f.write(' '.join(f'{v:.6e}' if isinstance(v, float) else str(v) for v in row) + '\n')
        onp.savez(rh_path, r=onp.asarray(base.BIN_CENT),
                  **{f"{n}_ref": onp.asarray(s['rdf_ref']) for n, s in zip(names, systems)},
                  **{f"{n}_epochs": onp.asarray(e) for n, (e, _) in rdf_hist.items()},
                  **{f"{n}_rdf": onp.asarray(r) for n, (_, r) in rdf_hist.items()})
        fig = make_figure(systems, hist, epoch)
        fig.savefig(out_dir / 'plots' / f'epoch_{epoch:03d}.png', dpi=90)
        fig.savefig(out_dir / 'latest.png', dpi=90)
        plt.close(fig)
        with open(out_dir / f'params_epoch_{epoch:03d}.pkl', 'wb') as f:
            pickle.dump(jax.tree.map(onp.asarray, params), f)
        stale = out_dir / f'params_epoch_{epoch - 1:03d}.pkl'
        if (epoch - 1) % 10 != 9 and stale.exists():
            stale.unlink()

        print(f'epoch {epoch}: loss={loss:.5f} |grad|={gnorm:.2e} ' + ' | '.join(
            f"{s['name']} mse={float(auxes[s['name']]['rdf_mse']):.5f} "
            f"P={float(auxes[s['name']]['pressure']) / BAR:.0f} bar"
            + (' (xx/yy/zz ' + '/'.join(f'{v:.0f}' for v in onp.asarray(auxes[s['name']]['p_axes']) / BAR)
               + ')' if s['pressure'] == 'axes' else '')
            + f" [target {s['p_ref'] / BAR:.1f}]" for s in systems)
            + f' [{elapsed:.1f} min]', flush=True)
        mem = (gpu.memory_stats() or {}).get('peak_bytes_in_use', 0) / 2.0 ** 30
        print('  [timing] ' + ' '.join(f'{n}_ess+sample={t:.1f}s' for n, t in timing.items())
              + f' loss+grad={t_loss:.1f}s epoch={time.time() - t_ep:.1f}s mem_peak={mem:.2f}GB',
              flush=True)

    with open(out_dir / 'multistate_difftre_params.pkl', 'wb') as f:
        pickle.dump(jax.tree.map(onp.asarray, params), f)
    print(f'DONE. Total training time: {(time.time() - t_start) / 3600.0:.2f} h')


if __name__ == '__main__':
    main()
