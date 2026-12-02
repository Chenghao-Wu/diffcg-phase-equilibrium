#!/usr/bin/env python
"""Direct ice|liquid coexistence of a trained CG water model at one temperature (plan sections 5.2 item 5,
6.1 step 1, 9.2: the model's own melting point T_m^0 from a growth/melting bracket).

Per temperature, with the npt_m3md Langevin + C-rescale integrator (all at 1 bar):
  1. ice block: O-site lattice of the AA basal slab block (2048 beads, c || z), semi-isotropic NPT (xy | z);
  2. liquid block: copy of the ice block melted at --T_melt (NVT), then NPT along z only at T (xy fixed to
     the ice lateral cell, beta_xy = 0);
  3. stacked along z (gap 0.15 nm at both interfaces) -> two-phase box, basal interfaces normal to z;
  4. production: semi-isotropic NPT (xy together beta 1e-5/bar, z beta 4.5e-5/bar), frames every
     --frame_every ps: CHILL+ ice-like bead count, box Lz, potential energy.
Verdict as aa_reference/coex_ref/analysis/analyze_coex.py: 'grows'/'melts' when the ice count changes by more
than 100 beads with the matching energy trend, '(complete)' when a phase is exhausted, else 'undecided'.
Runs in chunks; a chunk that overflows the neighbor list is redone with 1.35x capacity.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as onp
import jax
from jax import numpy as jnp, random

import train_mace_rdf_m3md as base     # noqa: E402
import train_multistate_m3md as ms     # noqa: E402
import mace_m3md                        # noqa: E402
import m3md                             # noqa: E402
import npt_m3md                         # noqa: E402
from npt_validate_m3md import load_model  # noqa: E402

MASS, KB, BAR = base.MASS, base.KB, base.BAR
DN = 100


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run_dir', required=True)
    ap.add_argument('--params', default='multistate_difftre_params.pkl')
    ap.add_argument('--ice_block', required=True, help='npz with r_init [N,3] (c || z) and box [3]')
    ap.add_argument('--T', type=float, required=True)
    ap.add_argument('--out_dir', required=True)
    ap.add_argument('--T_melt', type=float, default=380.0)
    ap.add_argument('--t_ice', type=float, default=200.0)
    ap.add_argument('--t_melt', type=float, default=50.0)
    ap.add_argument('--t_liq', type=float, default=200.0)
    ap.add_argument('--t_prod', type=float, default=5000.0)
    ap.add_argument('--chunk', type=float, default=500.0)
    ap.add_argument('--frame_every', type=float, default=5.0)
    ap.add_argument('--gap', type=float, default=0.15)
    ap.add_argument('--dt', type=float, default=0.004)
    ap.add_argument('--langevin_gamma', type=float, default=1.0)
    ap.add_argument('--tau_p', type=float, default=5.0)
    ap.add_argument('--nstpcouple', type=int, default=50)
    ap.add_argument('--r_max', type=float, default=0.6)
    ap.add_argument('--dpa4c_channels', type=int, default=128)
    ap.add_argument('--dpa4c_lmax', type=int, default=2)
    ap.add_argument('--dpa4c_n_radial', type=int, default=24)
    ap.add_argument('--dpa4c_neuron', type=int, nargs='+', default=[64, 64, 64])
    ap.add_argument('--skin', type=float, default=0.05)
    ap.add_argument('--capacity_margin', type=float, default=1.4)
    ap.add_argument('--seed', type=int, default=1)
    return ap.parse_args()


class Runner:
    """Chunked npt_m3md runs with neighbor-overflow recovery."""

    def __init__(self, a, pot, params):
        self.a, self.pot, self.params = a, pot, params

    def run(self, state, T, mode, compress, length, key, frame_every=None, record=False):
        a = self.a
        fe = frame_every or a.frame_every
        kbt = KB * T
        builder = mace_m3md.make_neighbor_builder(state, a.r_max, skin=a.skin, capacity_margin=a.capacity_margin)
        carry = npt_m3md.initialize(self.pot, self.params, builder, state)
        n_chunks = max(1, int(round(length / a.chunk)))
        frames_per_chunk = max(1, int(round(min(a.chunk, length) / fe)))
        fns = {}
        out = []
        for c in range(n_chunks):
            for attempt in range(4):
                if builder.capacity not in fns:
                    fns[builder.capacity] = npt_m3md.make_npt_run(
                        self.pot, self.params, builder, a.dt, a.langevin_gamma, kbt, mode=mode,
                        compressibility_bar=compress, tau_p=a.tau_p, nstpcouple=a.nstpcouple,
                        n_frames=frames_per_chunk, steps_per_frame=int(round(fe / a.dt)))
                key, k = random.split(key)
                new, fr = fns[builder.capacity](carry, k)
                if not bool(new.overflow):
                    carry = new
                    break
                builder = builder.with_capacity(int(builder.capacity * 1.35) + 1)
                print(f'    neighbor overflow -> capacity {builder.capacity}, redo chunk {c}', flush=True)
                carry = carry._replace(edges=builder.build(carry.state), overflow=jnp.asarray(False))
            else:
                raise RuntimeError('persistent neighbor overflow')
            if record:
                out.append(jax.tree.map(onp.asarray, fr))
        frames = {k: onp.concatenate([o[k] for o in out]) for k in out[0]} if record else None
        return carry.state, frames


def stack(ice_state, liq_state, gap):
    bi = onp.asarray(ice_state.systems.cell[0]); bl = onp.asarray(liq_state.systems.cell[0])
    assert onp.allclose(bi[:2], bl[:2], rtol=1e-4), (bi, bl)
    ri = onp.mod(onp.asarray(ice_state.particles.position), bi)
    rl = onp.mod(onp.asarray(liq_state.particles.position), bl)
    rl[:, 2] += bi[2] + gap
    box = onp.array([bi[0], bi[1], bi[2] + bl[2] + 2 * gap])
    return onp.concatenate([ri, rl]), box, len(ri)


def main():
    a = parse_args()
    out = Path(a.out_dir) / f'T{a.T:.0f}'
    out.mkdir(parents=True, exist_ok=True)
    pot, params = load_model(a)
    R = Runner(a, pot, params)
    key = random.PRNGKey(1000 * a.seed + int(a.T))
    t0 = time.time()
    blk = onp.load(a.ice_block)
    k = random.split(key, 6)
    st = m3md.maxwell_velocities(m3md.from_system(jnp.asarray(blk['r_init']), mass=MASS, cell=jnp.asarray(blk['box'])),
                                 k[0], KB * a.T)
    ice_st, _ = R.run(st, a.T, 'semiiso', (1.0e-5, 1.0e-5), a.t_ice, k[1])
    bi = onp.asarray(ice_st.systems.cell[0])
    f_ice = ms.ice_like_fraction(ice_st.particles.position, bi)
    melt_st = m3md.maxwell_velocities(ice_st, k[2], KB * a.T_melt)
    melt_st, _ = R.run(melt_st, a.T_melt, 'nvt', (1e-5, 1e-5), a.t_melt, k[3])
    liq_st = m3md.maxwell_velocities(melt_st, k[4], KB * a.T)
    liq_st, _ = R.run(liq_st, a.T, 'semiiso', (0.0, 4.5e-5), a.t_liq, k[5])
    bl = onp.asarray(liq_st.systems.cell[0])
    f_liq = ms.ice_like_fraction(liq_st.particles.position, bl)
    print(f'T={a.T:.0f}: ice block box {bi.round(4).tolist()} ice-like {f_ice:.3f} | liquid block box '
          f'{bl.round(4).tolist()} ice-like {f_liq:.3f} [{(time.time() - t0) / 60:.1f} min]', flush=True)
    pos, box, n_ice_beads = stack(ice_st, liq_st, a.gap)
    key, kv, kp = random.split(key, 3)
    st = m3md.maxwell_velocities(m3md.from_system(jnp.asarray(pos), mass=MASS, cell=jnp.asarray(box)), kv, KB * a.T)
    _, fr = R.run(st, a.T, 'semiiso', (1.0e-5, 4.5e-5), a.t_prod, kp, record=True)
    n = len(pos)
    t = (onp.arange(len(fr['box'])) + 1) * a.frame_every
    n_ice = onp.array([ms.ice_like_fraction(fr['pos'][i], fr['box'][i]) * n for i in range(len(t))])
    u = fr['energy'] / n
    lz = fr['box'][:, 2]
    m = t >= 100.0
    s_n = float(onp.polyfit(t[m] * 1e-3, n_ice[m], 1)[0])
    s_u = float(onp.polyfit(t[m] * 1e-3, u[m], 1)[0])
    kk = max(3, len(t) // 20)
    dn = float(n_ice[-kk:].mean() - n_ice[m][:kk].mean())
    if n_ice[-kk:].mean() > 0.92 * n:
        verdict = 'grows (complete)'
    elif n_ice[-kk:].mean() < 0.03 * n:
        verdict = 'melts (complete)'
    elif dn > DN and s_u < 0:
        verdict = 'grows'
    elif dn < -DN and s_u > 0:
        verdict = 'melts'
    else:
        verdict = 'undecided'
    res = {'T': a.T, 'seed': a.seed, 'n_beads': n, 'n_ice_block': n_ice_beads, 'length_ps': a.t_prod,
           'ice_block_box': bi.tolist(), 'liquid_block_box': bl.tolist(), 'ice_block_icelike': f_ice,
           'liquid_block_icelike': f_liq, 'n_ice_start': float(n_ice[m][:kk].mean()), 'n_ice_end': float(n_ice[-kk:].mean()),
           'dn_ice': dn, 'slope_n_ice_per_ns': s_n, 'slope_U_per_bead_per_ns': s_u,
           'Lz_start_end': [float(lz[:kk].mean()), float(lz[-kk:].mean())],
           'P_axes_bar': (fr['p_axes'][m].mean(0) / BAR).tolist(), 'verdict': verdict,
           'minutes': (time.time() - t0) / 60}
    (out / 'coex_cg.json').write_text(json.dumps(res, indent=1))
    onp.savez(out / 'coex_cg_timeseries.npz', t_ps=t, n_ice=n_ice, u=u, box=fr['box'], p_axes=fr['p_axes'] / BAR,
              final_pos=fr['pos'][-1])
    print(f"T={a.T:.0f} K seed {a.seed}: n_ice {res['n_ice_start']:.0f} -> {res['n_ice_end']:.0f} ({s_n:+.0f}/ns), "
          f"dU/dt {s_u:+.4f} kJ/mol/bead/ns, Lz {lz[0]:.3f} -> {lz[-1]:.3f} -> {verdict} [{res['minutes']:.1f} min]",
          flush=True)


if __name__ == '__main__':
    main()
