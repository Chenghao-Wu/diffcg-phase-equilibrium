#!/usr/bin/env python
"""
DiffTTC refinement of a structurally trained CG water model (plan sections 6-7; experiments C and D).

Starts from a structural checkpoint B (--init_params, --descriptor_stats of that run). Two kinds of systems:
  --system  structural state points exactly as train_multistate_m3md.py (RDF + pressure; rdf=0 drops the RDF)
  --phase   the two coexisting phases at T* in FIXED cells (NVT), kind=ice|liq, with a pressure term towards
            1 bar (the cells are the baseline's 1-bar NPT mean cells, plan 6.2)
Coexistence residual (per bead, kJ/mol; Delta mu = mu_liq - mu_ice):
  r = anchor_dmu + (C_L + dF_L)/N_L - (C_I + dF_I)/N_I,   dF_a = -kT log <exp(-beta(U_theta - U_eta))>_eta
  loss_mu = lambda_eff (r / s_mu)^2, lambda_eff ramped linearly over --mu_warmup updates
The phases are resampled together when either ESS < reweight_ratio * n_frames; the cumulative offsets C_a are
then advanced by standard BAR between the old (eta) and new (theta) samples; if the BAR error per bead exceeds
--bar_max_se_bead the step is bridged through the midpoint parameters (plan 7.2). Each new phase trajectory must
pass a CHILL+ identity check (ice-like >= --ice_min for ice, <= --liq_max for liquid; ice is re-drawn from the
crystal up to 3 times). Optimizer: Adam + optional decoupled decay of (theta - theta_B) (DiffTTC reference code),
exponential lr decay. Checkpoints hold theta, eta per phase, offsets with BAR history, anchor and cells (plan 11);
a restart re-samples each phase at its eta first, so the offset chain stays valid.
--loss_weighting uncertainty: multi-objective weighting of the objectives L_i = {<sys>_rdf, <sys>_P per system,
mu} (each including its fixed gamma / lambda_eff) by learned log-variances, L_tot = sum_i exp(-s_i) L_i + s_i
(dc.UncertaintyWeights, GradCG uncertaintyweightedloss); the s_i have their own Adam (--uw_lr), start at
log L_i of the first update (--uw_init data) and are bounded below by noise floors (--uw_floor_*) and, for mu,
optionally above by a tolerance (--uw_ceil_mu), so that mu is not down-weighted while it is far from coexistence.
"""
import argparse
import dataclasses
import json
import pickle
import time
from pathlib import Path

import numpy as onp
import optax
import jax
from jax import numpy as jnp, random

import train_mace_rdf_m3md as base     # noqa: E402
import train_multistate_m3md as ms     # noqa: E402
import dpa4c_m3md                       # noqa: E402
import mace_m3md                        # noqa: E402
import m3md                             # noqa: E402
import diffttc_core as dc               # noqa: E402

import matplotlib                       # noqa: E402
matplotlib.use('Agg')
import matplotlib.pyplot as plt         # noqa: E402

MASS, KB, BAR = base.MASS, base.KB, base.BAR


def parse_phase(text):
    spec = ms.parse_system(text)
    if spec.get('kind') not in ('ice', 'liq'):
        raise ValueError(f'--phase needs kind=ice|liq: {text}')
    return spec


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument('--system', action='append', type=ms.parse_system, default=[])
    ap.add_argument('--phase', action='append', type=parse_phase, required=True)
    ap.add_argument('--init_params', required=True)
    ap.add_argument('--descriptor_stats', required=True)
    ap.add_argument('--out_dir', required=True)
    ap.add_argument('--anchor_dmu', type=float, required=True, help='Delta mu_theta0(T*) per bead, kJ/mol')
    ap.add_argument('--anchor_se', type=float, default=0.0)
    ap.add_argument('--T_star', type=float, required=True)
    ap.add_argument('--s_mu', type=float, default=0.0377, help='kJ/mol per bead (2 K x AA Delta s_fus)')
    ap.add_argument('--lambda_mu', type=float, default=1e-3)
    ap.add_argument('--mu_warmup', type=int, default=10)
    ap.add_argument('--dh_monitor', type=float, default=3.77, help='CG Delta h (kJ/mol) for the T_m monitor')
    ap.add_argument('--num_updates', type=int, default=400)
    ap.add_argument('--initial_lr', type=float, default=1e-4)
    ap.add_argument('--lr_decay', type=float, default=0.1)
    ap.add_argument('--adam_b1', type=float, default=0.9)
    ap.add_argument('--adam_b2', type=float, default=0.99)
    ap.add_argument('--decay_to_init', type=float, default=1e-2)
    ap.add_argument('--reweight_ratio', type=float, default=0.9)
    ap.add_argument('--seed', type=int, default=21)
    ap.add_argument('--dt', type=float, default=0.002)
    ap.add_argument('--langevin_gamma', type=float, default=1.0)
    ap.add_argument('--total_time', type=float, default=70.0)
    ap.add_argument('--t_equilib', type=float, default=10.0)
    ap.add_argument('--print_every', type=float, default=0.1)
    ap.add_argument('--phase_total_time', type=float, default=120.0)
    ap.add_argument('--phase_t_equilib', type=float, default=20.0)
    ap.add_argument('--phase_print_every', type=float, default=0.5)
    ap.add_argument('--rdf_gamma', type=float, default=1.0)
    ap.add_argument('--pressure_gamma', type=float, default=1.0e-7)
    ap.add_argument('--phase_pressure_gamma', type=float, default=1.0e-7)
    ap.add_argument('--bar_max_se_bead', type=float, default=0.005)
    ap.add_argument('--ice_min', type=float, default=0.90)
    ap.add_argument('--liq_max', type=float, default=0.10)
    ap.add_argument('--r_max', type=float, default=0.6)
    ap.add_argument('--dpa4c_channels', type=int, default=128)
    ap.add_argument('--dpa4c_lmax', type=int, default=2)
    ap.add_argument('--dpa4c_n_radial', type=int, default=24)
    ap.add_argument('--dpa4c_neuron', type=int, nargs='+', default=[64, 64, 64])
    ap.add_argument('--skin', type=float, default=0.05)
    ap.add_argument('--capacity_margin', type=float, default=1.3)
    ap.add_argument('--eval_batch', type=int, default=2)
    ap.add_argument('--loss_weighting', choices=('fixed', 'uncertainty'), default='fixed')
    ap.add_argument('--uw_lr', type=float, default=0.05, help='Adam lr of the log-variances s_i')
    ap.add_argument('--uw_init', choices=('data', 'zero'), default='data',
                    help='data: s_i = log L_i at the first update (balanced start); zero: start at the fixed weights')
    ap.add_argument('--uw_floor_p_bar', type=float, default=25.0,
                    help='pressure noise floor (bar): sigma^2 >= gamma_P (floor * BAR)^2; 0 = unbounded')
    ap.add_argument('--uw_floor_rdf', type=float, default=0.0, help='RDF-MSE floor: sigma^2 >= rdf_gamma * floor')
    ap.add_argument('--uw_floor_mu', type=float, default=None,
                    help='|r| floor in s_mu: sigma^2 >= lambda_eff floor^2 (default anchor_se / s_mu; 0 = unbounded)')
    ap.add_argument('--uw_ceil_mu', type=float, default=None,
                    help='|r| tolerance in s_mu: sigma^2 <= lambda_eff ceil^2, mu keeps full weight while |r| > ceil '
                         '(default none: tolerance = starting error)')
    return ap.parse_args()


def decay_towards(init_params, rate):
    """Decoupled weight decay of (theta - theta_init), added to the Adam direction (DiffTTC reference)."""
    def init_fn(params):
        return optax.EmptyState()

    def update_fn(updates, state, params=None):
        return jax.tree.map(lambda u, p, p0: u + rate * (p - p0), updates, params, init_params), state
    return optax.GradientTransformation(init_fn, update_fn)


def main():
    a = parse_args()
    out = Path(a.out_dir); (out / 'plots').mkdir(parents=True, exist_ok=True)
    hist_path = out / 'history.txt'
    t_start = time.time()

    # ---------------- model (B's calibration and parameters) ----------------
    with onp.load(a.descriptor_stats) as st:
        stats = (st['mean'], st['stddev'])
    config = dict(rcut=a.r_max, channels=a.dpa4c_channels, lmax=a.dpa4c_lmax, n_radial=a.dpa4c_n_radial,
                  radial_modes=0, neuron=tuple(a.dpa4c_neuron))
    pot = dpa4c_m3md.DPA4CPriorPotential(config, seed=11, descriptor_stats=stats)
    with open(a.init_params, 'rb') as f:
        params0 = jax.tree.map(jnp.asarray, pickle.load(f))
    params = params0

    # ---------------- systems ----------------
    def load(spec, phase):
        d = onp.load(Path(spec['data']) / f"{spec['statepoint']}.npz")
        s = dict(spec)
        s['is_phase'] = phase
        s['box'] = jnp.asarray(d['box']); s['r_init'] = jnp.mod(jnp.asarray(d['r_init']), s['box'])
        s['n'] = int(len(d['r_init']))
        s['temperature'] = float(d['temperature']) if not phase else a.T_star
        s['kbt'] = KB * s['temperature']; s['beta'] = 1.0 / s['kbt']
        s['volume'] = float(jnp.prod(s['box']))
        has_rdf = 'rdf' in d.files and not phase and spec.get('rdf', '1') != '0'
        s['rdf_ref'] = base.make_rdf_reference(d['rdf']) if has_rdf else jnp.zeros(base.RDF_NBINS)
        s['rdf_w'] = a.rdf_gamma if has_rdf else 0.0
        s['p_ref'] = (1.0 * BAR) if phase else float(d['pressure_bar']) * BAR
        s['p_w'] = a.phase_pressure_gamma if phase else a.pressure_gamma
        tt, te, pe = ((a.phase_total_time, a.phase_t_equilib, a.phase_print_every) if phase
                      else (a.total_time, a.t_equilib, a.print_every))
        s['n_frames'] = int(round((tt - te) / pe)); s['spf'] = int(round(pe / a.dt)); s['n_eq'] = int(round(te / a.dt))
        assert s['n_frames'] % a.eval_batch == 0
        print(f"{'phase' if phase else 'system'} {s['name']}: N={s['n']} box={onp.asarray(s['box']).round(4)} "
              f"T={s['temperature']} | P_ref {s['p_ref'] / BAR:.1f} bar ({s['pressure']}) rdf_w {s['rdf_w']} "
              f"| {s['n_frames']} frames x {pe} ps after {te} ps | reset {s['reset']}")
        return s

    systems = [load(sp, False) for sp in a.system] + [load(sp, True) for sp in a.phase]
    phases = {s['kind']: s for s in systems if s['is_phase']}
    assert set(phases) == {'ice', 'liq'}

    # ---------------- objectives of the uncertainty weighting (raw L_i include their fixed gamma / lambda_eff)
    uw = a.loss_weighting == 'uncertainty'
    tasks = ([f"{s['name']}_{q}" for s in systems for q, w in (('rdf', s['rdf_w']), ('P', s['p_w'])) if w > 0]
             + ['mu'])
    floor_mu = (a.anchor_se / a.s_mu) if a.uw_floor_mu is None else a.uw_floor_mu

    def uw_floors(lam):
        f = {'mu': lam * floor_mu ** 2}
        for s in systems:
            f[f"{s['name']}_rdf"] = s['rdf_w'] * a.uw_floor_rdf
            f[f"{s['name']}_P"] = s['p_w'] * (a.uw_floor_p_bar * BAR) ** 2
        return f

    def uw_ceilings(lam):
        if a.uw_ceil_mu is None:
            return None
        assert a.uw_ceil_mu > floor_mu, '--uw_ceil_mu must exceed the mu floor'
        return {'mu': lam * a.uw_ceil_mu ** 2}

    def build(s, builder):
        s['builder'] = builder
        s['advance'] = base.make_advance_fn(pot, builder, a.dt, a.langevin_gamma, s['kbt'], s['n_eq'])
        s['produce'] = base.make_produce_fn(pot, builder, a.dt, a.langevin_gamma, s['kbt'], s['n_frames'], s['spf'])
        s['energies'] = ms.make_chunked_eval(pot, s['box'], a.eval_batch, 'energy')
        s['loss_grad'] = ms.make_system_loss_and_grad(pot, s, a.eval_batch, s['rdf_w'], s['p_w'], runtime_weights=uw)
        s['rdf_fn'] = ms.make_rdf_frames_fn(s['box'])
        if s['is_phase']:
            ev, kbt = s['energies'], s['kbt']
            s['df_grad'] = jax.jit(jax.value_and_grad(lambda p, fr, u: dc.delta_f_reweight(ev(p, fr), u, kbt)))

    def fresh(s, key):
        return m3md.maxwell_velocities(m3md.from_system(s['r_init'], mass=MASS, cell=s['box']), key, s['kbt'])

    key = random.PRNGKey(a.seed)
    for s in systems:
        key, k = random.split(key)
        st0 = fresh(s, k)
        build(s, mace_m3md.make_neighbor_builder(st0, a.r_max, skin=a.skin, capacity_margin=a.capacity_margin))
        s['md'] = m3md.initialize(pot, params, s['builder'], st0)

    def sample(s, p, key):
        md_start = s['md']
        for attempt in range(4):
            key, kv, ke, kp = random.split(key, 4)
            if s['reset']:
                md_start = m3md.initialize(pot, p, s['builder'], fresh(s, kv))
            else:
                md_start = m3md.initialize(pot, p, s['builder'], md_start.state)
            md = s['advance'](p, md_start, ke)
            md, fr = s['produce'](p, md, kp)
            if not (bool(onp.asarray(fr['overflow']).any()) or bool(md.edges.overflow)):
                return md, fr
            nb = s['builder'].with_capacity(int(s['builder'].capacity * 1.35) + 1)
            print(f"[{s['name']}] neighbor overflow -> capacity {nb.capacity}", flush=True)
            build(s, nb)
            md_start = dataclasses.replace(md_start, edges=nb.build(md_start.state))
        raise RuntimeError('persistent neighbor overflow')

    def identity(s, fr):
        pos = onp.asarray(fr['pos'][jnp.array([s['n_frames'] // 2, s['n_frames'] - 1])])
        f = float(onp.mean([ms.ice_like_fraction(x, onp.asarray(s['box'])) for x in pos]))
        ok = (f >= a.ice_min) if s.get('kind') == 'ice' else (f <= a.liq_max) if s.get('kind') == 'liq' else True
        return f, ok

    def prepare(s, p, key):
        """Sample at p (with identity retries for phases) and store frames + reference energies."""
        for tries in range(3):
            key, k = random.split(key)
            md, fr = sample(s, p, k)
            f, ok = identity(s, fr)
            if ok:
                break
            print(f"[{s['name']}] identity check failed (ice-like {f:.3f}); re-drawing from the reference "
                  f"configuration", flush=True)
            s['md'] = m3md.initialize(pot, p, s['builder'], fresh(s, k))
        else:
            raise RuntimeError(f"{s['name']}: phase identity lost in 3 consecutive samples")
        s['md'], s['frames'], s['icelike'] = md, fr, f
        s['u_ref'] = s['energies'](p, fr)
        s['rdf_frames'] = s['rdf_fn'](fr['pos'])
        s['ke2'] = MASS * jnp.sum(fr['vel'] ** 2, axis=1)
        s['eta'] = p

    def bar_step(s, p_old, fr_old, u_old, p_new, fr_new, u_new):
        du_f = onp.asarray(s['energies'](p_new, fr_old) - u_old, float)
        du_r = onp.asarray(s['energies'](p_old, fr_new) - u_new, float)
        return dc.bar(du_f, du_r, s['kbt'], n_boot=100, block=4)

    # ---------------- restart state ----------------
    offsets = {k: dc.PhaseOffset(phases[k]['n']) for k in ('ice', 'liq')}
    start_epoch, lr_factor = 0, 1.0
    state_path = out / 'diffttc_state.json'
    uwt = dc.UncertaintyWeights(tasks, a.uw_lr, a.adam_b1, a.adam_b2) if uw else None
    ckpts = sorted(out.glob('params_epoch_*.pkl'))
    if ckpts and state_path.exists():
        with open(ckpts[-1], 'rb') as f:
            params = jax.tree.map(jnp.asarray, pickle.load(f))
        stt = json.loads(state_path.read_text())
        start_epoch = int(ckpts[-1].stem.split('_')[-1]) + 1
        offsets = {k: dc.PhaseOffset.from_state(v) for k, v in stt['offsets'].items()}
        lr_factor = stt.get('lr_factor', 1.0)
        assert stt['epoch'] == start_epoch - 1, 'state/checkpoint mismatch'
        assert uw == ('uw' in stt), 'restart must keep --loss_weighting'
        if uw:
            uwt = dc.UncertaintyWeights.from_state(stt['uw'], a.uw_lr, a.adam_b1, a.adam_b2)
            assert uwt.names == tasks, f'objective mismatch on restart: {uwt.names} vs {tasks}'
        for k in ('ice', 'liq'):
            with open(out / f'eta_{k}.pkl', 'rb') as f:
                phases[k]['eta_restart'] = jax.tree.map(jnp.asarray, pickle.load(f))
        lines = hist_path.read_text().splitlines()
        hist_path.write_text('\n'.join([lines[0]] + [l for l in lines[1:] if l and int(float(l.split()[0])) < start_epoch]) + '\n')
        print(f'restart at epoch {start_epoch}; offsets {[round(o.c, 4) for o in offsets.values()]}', flush=True)

    # ---------------- initial samples ----------------
    for s in systems:
        key, k = random.split(key)
        p_s = s.get('eta_restart', params)
        t0 = time.time()
        prepare(s, p_s, k)
        print(f"initial {s['name']}: {(time.time() - t0) / 60:.1f} min, ice-like {s['icelike']:.3f}", flush=True)

    # ---------------- optimizer ----------------
    lr_schedule = optax.exponential_decay(a.initial_lr, a.num_updates, a.lr_decay)
    optimizer = optax.chain(optax.scale_by_adam(a.adam_b1, a.adam_b2), decay_towards(params0, a.decay_to_init),
                            optax.scale_by_schedule(lambda c: lr_schedule(c + start_epoch)),   # schedule position
                            optax.scale_by_learning_rate(1.0, flip_sign=True))                  # survives restarts
    opt_state = optimizer.init(params)

    cols = ['epoch', 'loss', 'r_bead', 'r_over_smu', 'Tm_est', 'lambda_eff', 'C_liq', 'C_ice', 'dF_liq', 'dF_ice',
            'grad_norm', 'lr', 'elapsed_min']
    for s in systems:
        cols += [f"{s['name']}_{c}" for c in ('rdf_mse', 'P_bar', 'Pxx', 'Pyy', 'Pzz', 'ess', 'resampled', 'icelike')]
    if uw:
        cols += ['uw_loss'] + [f'uw_s_{t}' for t in tasks]
        if start_epoch == 0:
            print(f"uncertainty weighting: objectives {tasks}, uw_lr {a.uw_lr}, init {a.uw_init}, floors "
                  + ' '.join(f'{k} {v:.2e}' for k, v in uw_floors(a.lambda_mu).items() if k in tasks)
                  + f", ceilings {uw_ceilings(a.lambda_mu)}", flush=True)
    if start_epoch == 0:
        hist_path.write_text('# ' + ' '.join(cols) + '\n')
    hist = {c: [] for c in cols}
    for line in hist_path.read_text().splitlines()[1:]:
        for c, v in zip(cols, line.split()):
            hist[c].append(float(v))
    prev = None
    uw_need_init = uw and a.uw_init == 'data' and start_epoch == 0

    for epoch in range(start_epoch, a.num_updates):
        t_ep = time.time()
        # ---- structural systems: individual ESS/resampling
        for s in systems:
            u_now = s['energies'](params, s['frames'])
            _, ne = base.build_weights(-s['beta'] * (u_now - s['u_ref']))
            s['ess'], s['resampled'] = float(ne), False
        thr = lambda s: a.reweight_ratio * s['n_frames']                       # noqa: E731
        for s in systems:
            if not s['is_phase'] and (s['ess'] < thr(s) or not onp.isfinite(s['ess'])):
                key, k = random.split(key); prepare(s, params, k); s['resampled'] = True
        # ---- phases: joint resampling + BAR offset update (bridged if the overlap is poor)
        if any(phases[k]['ess'] < thr(phases[k]) or not onp.isfinite(phases[k]['ess']) for k in phases):
            for kind, s in phases.items():
                p_old, fr_old, u_old = s['eta'], s['frames'], s['u_ref']
                key, k = random.split(key); prepare(s, params, k)
                dF, se, fwd, rev = bar_step(s, p_old, fr_old, u_old, params, s['frames'], s['u_ref'])
                if se / s['n'] > a.bar_max_se_bead:
                    mid = jax.tree.map(lambda x, y: 0.5 * (x + y), p_old, params)
                    keep = (s['md'], s['frames'], s['u_ref'], s['rdf_frames'], s['ke2'], s['icelike'], s['eta'])
                    key, k = random.split(key); prepare(s, mid, k)
                    fr_m, u_m = s['frames'], s['u_ref']
                    d1 = bar_step(s, p_old, fr_old, u_old, mid, fr_m, u_m)
                    d2 = bar_step(s, mid, fr_m, u_m, params, keep[1], keep[2])
                    s['md'], s['frames'], s['u_ref'], s['rdf_frames'], s['ke2'], s['icelike'], s['eta'] = keep
                    print(f'  [{kind}] BAR se {se:.3f} > {a.bar_max_se_bead * s["n"]:.3f}: bridged '
                          f'{d1[0]:+.3f} + {d2[0]:+.3f} (vs direct {dF:+.3f})', flush=True)
                    dF, se, fwd, rev = d1[0] + d2[0], float(onp.hypot(d1[1], d2[1])), d1[2] + d2[2], d1[3] + d2[3]
                offsets[kind].update(epoch, dF, se, fwd, rev)
                s['resampled'] = True
                with open(out / f'eta_{kind}.pkl', 'wb') as f:
                    pickle.dump(jax.tree.map(onp.asarray, s['eta']), f)
            print(f"  [phases] resampled: BAR dF ice {offsets['ice'].history[-1][1]:+.3f}, "
                  f"liq {offsets['liq'].history[-1][1]:+.3f} kJ/mol; C ice {offsets['ice'].c:+.3f}, "
                  f"liq {offsets['liq'].c:+.3f}; ice-like ice {phases['ice']['icelike']:.3f} "
                  f"liq {phases['liq']['icelike']:.3f}", flush=True)

        # ---- losses and gradients
        def system_terms(wts):
            """sum of the fixed-weight system losses, the (uncertainty-)weighted gradient and the raw objectives."""
            tot, grads, auxes, task_l = 0.0, None, {}, {}
            for s in systems:
                args = (s['frames'], s['u_ref'], s['rdf_frames'], s['ke2'])
                if wts is None:
                    (l_s, aux), g_s = s['loss_grad'](params, *args)
                    tot += float(l_s)
                else:
                    w = jnp.asarray([s['rdf_w'] * wts.get(f"{s['name']}_rdf", 1.0),
                                     s['p_w'] * wts.get(f"{s['name']}_P", 1.0)])
                    (_, aux), g_s = s['loss_grad'](params, w, *args)
                    task_l[f"{s['name']}_rdf"] = s['rdf_w'] * float(aux['rdf_mse'])
                    task_l[f"{s['name']}_P"] = s['p_w'] * float(aux['ppen'])
                    tot += task_l[f"{s['name']}_rdf"] + task_l[f"{s['name']}_P"]
                auxes[s['name']] = aux
                grads = g_s if grads is None else jax.tree.map(jnp.add, grads, g_s)
            return tot, grads, auxes, task_l

        t0 = time.time()
        dfs, gds = {}, {}
        for kind, s in phases.items():
            v, g = s['df_grad'](params, s['frames'], s['u_ref'])
            dfs[kind], gds[kind] = float(v), g
        r = dc.residual(a.anchor_dmu, offsets['liq'], dfs['liq'], offsets['ice'], dfs['ice'])
        lam = a.lambda_mu * min(1.0, (epoch + 1) / max(1, a.mu_warmup))
        l_mu = lam * (r / a.s_mu) ** 2
        if uw_need_init:                       # one extra pass at the first update: s_i = log L_i
            task_l = system_terms(uwt.weights())[3]
            uwt.init_from({**task_l, 'mu': l_mu}, uw_floors(lam), uw_ceilings(lam))
            uw_need_init = False
        wts = uwt.weights() if uw else None
        loss, grads, auxes, task_l = system_terms(wts)
        loss += l_mu
        coef = lam * 2.0 * r / a.s_mu ** 2 * (wts['mu'] if uw else 1.0)
        nl, ni = phases['liq']['n'], phases['ice']['n']
        grads = jax.tree.map(lambda g, gl, gi: g + coef * (gl / nl - gi / ni), grads, gds['liq'], gds['ice'])
        t_loss = time.time() - t0
        if not onp.isfinite(loss):
            if prev is None:
                raise RuntimeError('non-finite loss at the first update')
            params, lr_factor = prev, max(lr_factor * 0.5, 1 / 32)
            print(f'epoch {epoch}: non-finite loss -> rollback, lr factor {lr_factor}', flush=True)
            continue
        updates, opt_state = optimizer.update(grads, opt_state, params)
        prev = params
        params = optax.apply_updates(params, jax.tree.map(lambda u: u * lr_factor, updates))
        gnorm = float(optax.global_norm(grads))
        tm_est = a.T_star * a.dh_monitor / (a.dh_monitor - r)
        if uw:                                 # s_i used by this update are logged; then step them on the same L_i
            task_l['mu'] = l_mu
            uw_loss, uw_s = uwt.objective(task_l), uwt.s.copy()
            uwt.step(task_l, uw_floors(lam), uw_ceilings(lam))

        row = [epoch, loss, r, r / a.s_mu, tm_est, lam, offsets['liq'].c, offsets['ice'].c, dfs['liq'], dfs['ice'],
               gnorm, float(lr_schedule(epoch)) * lr_factor, (time.time() - t_start) / 60]
        for s in systems:
            x = auxes[s['name']]
            pa = onp.asarray(x['p_axes']) / BAR
            s['rdf_pred'] = onp.asarray(x['rdf'])
            row += [float(x['rdf_mse']), float(x['pressure']) / BAR, *pa.tolist(), s['ess'], int(s['resampled']),
                    s['icelike']]
        if uw:
            row += [uw_loss, *uw_s.tolist()]
        for c, v in zip(cols, row):
            hist[c].append(float(v))
        with open(hist_path, 'a') as f:
            f.write(' '.join(f'{v:.6e}' if isinstance(v, float) else str(v) for v in row) + '\n')
        with open(out / f'params_epoch_{epoch:03d}.pkl', 'wb') as f:
            pickle.dump(jax.tree.map(onp.asarray, params), f)
        stale = out / f'params_epoch_{epoch - 1:03d}.pkl'
        if (epoch - 1) % 10 != 9 and stale.exists():
            stale.unlink()
        state_path.write_text(json.dumps({'epoch': epoch, 'anchor_dmu': a.anchor_dmu, 'anchor_se': a.anchor_se,
                                          'T_star': a.T_star, 's_mu': a.s_mu, 'lr_factor': lr_factor,
                                          'offsets': {k: o.state() for k, o in offsets.items()},
                                          'cells': {k: onp.asarray(phases[k]['box']).tolist() for k in phases},
                                          'r_bead': r, 'init_params': a.init_params,
                                          **({'uw': uwt.state()} if uw else {})}, indent=1))
        if epoch % 5 == 0 or epoch == a.num_updates - 1:
            fig, ax = plt.subplots(1, 4 if uw else 3, figsize=(20 if uw else 15, 4))
            ax[0].plot(hist['epoch'], hist['r_over_smu'], '.-'); ax[0].axhline(0, color='k', lw=0.8)
            ax[0].set(xlabel='update', ylabel='r / s_mu', title='coexistence residual')
            ax[1].plot(hist['epoch'], hist['Tm_est'], '.-'); ax[1].axhline(a.T_star, color='k', lw=0.8, ls='--')
            ax[1].set(xlabel='update', ylabel='K', title='T_m monitor (Gibbs-Helmholtz, const dh)')
            for s in systems:
                if s['rdf_w'] > 0:
                    ax[2].semilogy(hist['epoch'], hist[f"{s['name']}_rdf_mse"], '.-', label=s['name'])
            ax[2].set(xlabel='update', ylabel='RDF MSE', title='structural retention'); ax[2].legend(frameon=False)
            if uw:
                for t in tasks:
                    ax[3].plot(hist['epoch'], hist[f'uw_s_{t}'], '.-', label=t)
                ax[3].set(xlabel='update', ylabel='s = log sigma^2', title='uncertainty weights')
                ax[3].legend(frameon=False, fontsize=7)
            fig.tight_layout(); fig.savefig(out / 'latest.png', dpi=90); plt.close(fig)
        print(f"epoch {epoch}: loss {loss:.5f} r {r:+.4f} kJ/mol/bead ({r / a.s_mu:+.1f} s_mu, T_m~{tm_est:.1f} K) "
              f"lam {lam:.1e} | dF liq {dfs['liq']:+.2f} ice {dfs['ice']:+.2f} | "
              + ' '.join(f"{s['name']}" + (f" mse {float(auxes[s['name']]['rdf_mse']):.2e}" if s['rdf_w'] > 0 else '')
                         + f" P {float(auxes[s['name']]['pressure']) / BAR:.0f}" for s in systems)
              + ' | ess ' + ' '.join(f"{s['name']}:{s['ess']:.0f}" for s in systems)
              + (f" | uw {uw_loss:.2f} s " + ' '.join(f'{t}:{v:+.2f}' for t, v in zip(tasks, uw_s)) if uw else '')
              + f" [{time.time() - t_ep:.0f} s, loss {t_loss:.0f} s]", flush=True)

    with open(out / 'diffttc_params.pkl', 'wb') as f:
        pickle.dump(jax.tree.map(onp.asarray, params), f)
    print(f'DONE. {(time.time() - t_start) / 3600:.2f} h')


if __name__ == '__main__':
    main()
