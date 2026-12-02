#!/usr/bin/env python
"""G5 analysis of a refined CG model (plan 9.2, 9.3, 10).

  coexistence   all T*/coex_cg.json under the --coex dirs (one dir per MD seed): interface rate dn_ice/dt per run
                (refit here on [0, 3 ns] and on the full run), T_m = zero of a linear fit rate(T) over all runs,
                bootstrap over runs; verdicts at 3 ns vs the full length (duration convergence)
  thermodynamics 1-bar NPT ice{T}/liq{T} cases in --thermo (npt_validate_m3md.py summary.json):
                Delta h(T) = h_liq - h_ice, Delta v(T), linear fit Delta h = a + b T; Gibbs-Helmholtz from T_m
                (Delta mu(T_m) = 0):  Delta mu(T) = T [a (1/T - 1/T_m) + b ln(T_m / T)]  (mu_liq - mu_ice, > 0 = ice
                stable); Delta s_fus = Delta h(T_m)/T_m; Clausius-Clapeyron dT_m/dP = T_m Delta v / Delta h; AA
                comparison (Delta h_fus 270 K and T* from the G3 anchor file, densities from the --aa_struct summary)
  audit         coexistence-based Delta mu(T*) vs the trainer's accumulated-BAR residual r (--run diffttc_state.json):
                independent of the anchor, so the difference measures path drift + anchor error + fixed-cell bias
usage: python g5_analysis.py --coex DIR [DIR ...] --thermo DIR --run RUN_DIR --out OUT_DIR [--T_m T (skip coex)]
"""
import argparse
import json
from pathlib import Path

import numpy as onp
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

BAR_NM3 = 0.0602214076                # 1 bar nm^3 in kJ/mol
NA = 6.02214076e23
M_W = 18.01528e-3                     # kg/mol (one bead = one water)


DN = 100.0                            # coex_cg_m3md.py verdict threshold (ice beads)


def window(t, n_ice, u, t_max, n_beads):
    """coex_cg_m3md.py statistics restricted to t <= t_max: rate fit for t >= 100 ps, dn between the mean of the
    first and last len/20 frames, and the same verdict rule."""
    w = t <= t_max + 1e-6
    t, n_ice, u = t[w], n_ice[w], u[w]
    m = t >= 100.0
    s_n = float(onp.polyfit(t[m] * 1e-3, n_ice[m], 1)[0])
    s_u = float(onp.polyfit(t[m] * 1e-3, u[m], 1)[0])
    kk = max(3, len(t) // 20)
    end, dn = float(n_ice[-kk:].mean()), float(n_ice[-kk:].mean() - n_ice[m][:kk].mean())
    if end > 0.92 * n_beads:
        v = 'grows (complete)'
    elif end < 0.03 * n_beads:
        v = 'melts (complete)'
    elif dn > DN and s_u < 0:
        v = 'grows'
    elif dn < -DN and s_u > 0:
        v = 'melts'
    else:
        v = 'undecided'
    return s_n, dn, v


def coexistence(dirs, t_short, n_boot, rng, window_K=2.5, exhaust=0.10):
    runs = []
    for d in dirs:
        for p in sorted(Path(d).glob('T*/coex_cg.json')):
            r = json.loads(p.read_text())
            ts = onp.load(p.parent / 'coex_cg_timeseries.npz')
            t, n, u = (onp.asarray(ts[k], float) for k in ('t_ps', 'n_ice', 'u'))
            k_full, dn_full, v_full = window(t, n, u, t[-1], r['n_beads'])
            k_short, dn_short, v_short = window(t, n, u, min(t_short, t[-1]), r['n_beads'])
            assert abs(k_full - r['slope_n_ice_per_ns']) < 1e-6 * max(1.0, abs(k_full)) and v_full == r['verdict'], \
                f'{p}: refit {k_full:.3f} {v_full} != stored {r["slope_n_ice_per_ns"]:.3f} {r["verdict"]}'
            frac_end = r['n_ice_end'] / r['n_beads']
            runs.append(dict(T=r['T'], seed=r['seed'], length_ns=r['length_ps'] / 1000, verdict=r['verdict'],
                             rate_full=k_full, dn_full=dn_full, rate_3ns=k_short, dn_3ns=dn_short, verdict_3ns=v_short,
                             n_start=r['n_ice_start'], n_end=r['n_ice_end'], P_axes_bar=r['P_axes_bar'], dir=str(d),
                             exhausted=bool(frac_end < exhaust or frac_end > 1 - exhaust)))
    if not runs:
        return None

    def tm(Ts, ks):
        if len(set(Ts)) < 2:
            return onp.nan
        b, a = onp.polyfit(Ts, ks, 1)
        return -a / b if b < 0 else onp.nan

    # consensus bracket: highest T with every seed (and every lower T) growing, lowest T with every seed melting
    temps = sorted({r['T'] for r in runs})
    vs = {T: [r['verdict'] for r in runs if r['T'] == T] for T in temps}
    lo = None
    for T in temps:
        if all(v.startswith('grows') for v in vs[T]):
            lo = T
        else:
            break
    hi = next((T for T in temps if all(v.startswith('melts') for v in vs[T])), None)
    # rate fit near T_m: drop runs in which a phase is (nearly) exhausted (their rate saturates), keep |T - T0| <= window
    T0 = 0.5 * (lo + hi) if lo is not None and hi is not None else onp.median(temps)
    use = [r for r in runs if not r['exhausted'] and abs(r['T'] - T0) <= window_K]
    T = onp.array([r['T'] for r in use]); k = onp.array([r['rate_full'] for r in use])
    k3 = onp.array([r['rate_3ns'] for r in use])
    boot = []
    for _ in range(n_boot):
        i = rng.integers(0, len(use), len(use))
        boot.append(tm(T[i], k[i]))
    boot = onp.asarray(boot); boot = boot[onp.isfinite(boot)]
    ok = len(boot) > 10
    q = (lambda p: float(onp.percentile(boot, p))) if ok else (lambda p: onp.nan)
    return dict(runs=runs, n_fit=len(use), fit_T0=float(T0), fit_window_K=window_K,
                T_m=tm(T, k), T_m_se=0.5 * (q(84.135) - q(15.865)), T_m_ci95=[q(2.5), q(97.5)],
                boot_valid_frac=len(boot) / n_boot, T_m_3ns=tm(T, k3),
                slope_per_K=float(onp.polyfit(T, k, 1)[0]) if len(set(T)) > 1 else onp.nan, bracket=[lo, hi])


def thermodynamics(tdir, T_m, P0_bar=1.0):
    rows = {r['case']: r for r in json.loads((Path(tdir) / 'summary.json').read_text())}
    temps = sorted({float(c[3:]) for c in rows if c.startswith(('ice', 'liq'))
                    and f'ice{c[3:]}' in rows and f'liq{c[3:]}' in rows})
    out = []
    for T in temps:
        ri, rl = rows[f'ice{T:.0f}'], rows[f'liq{T:.0f}']
        ok = min(ri['ice_like_first_last_min']) >= 0.9 and max(rl['ice_like_first_last_min']) <= 0.1
        hi = ri['u_per_bead_kj_mol'] + P0_bar * ri['v_per_bead_nm3'] * BAR_NM3
        hl = rl['u_per_bead_kj_mol'] + P0_bar * rl['v_per_bead_nm3'] * BAR_NM3
        out.append(dict(T=T, dh=hl - hi, dh_se=float(onp.hypot(ri['u_per_bead_se'], rl['u_per_bead_se'])),
                        dv=rl['v_per_bead_nm3'] - ri['v_per_bead_nm3'], rho_ice=ri['density_kg_m3'],
                        rho_liq=rl['density_kg_m3'], phases_ok=bool(ok)))
    good = [o for o in out if o['phases_ok']]
    Tg = onp.array([o['T'] for o in good]); dh = onp.array([o['dh'] for o in good])
    w = 1.0 / onp.array([max(o['dh_se'], 1e-4) for o in good])
    b, a = onp.polyfit(Tg, dh, 1, w=w)
    dvf = onp.polyfit(Tg, [o['dv'] for o in good], 1)

    def dmu(T):
        return T * (a * (1.0 / T - 1.0 / T_m) + b * onp.log(T_m / T))

    dh_m, dv_m = a + b * T_m, onp.polyval(dvf, T_m)
    for o in out:
        o['dmu'] = float(dmu(o['T']))
    return dict(rows=out, dh_fit=[float(a), float(b)], dh_Tm=float(dh_m), dv_Tm=float(dv_m),
                ds_Tm=float(dh_m / T_m), dTdP_K_per_kbar=float(T_m * dv_m * BAR_NM3 / dh_m * 1000.0),
                dmu_fn=dmu)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--coex', nargs='*', default=[])
    ap.add_argument('--thermo')
    ap.add_argument('--run', help='DiffTTC run dir (diffttc_state.json) for the parameter-path audit')
    ap.add_argument('--anchor', default='output/dh_ms_rc0.6/anchor_final.json')
    ap.add_argument('--aa_struct', default='output/g4trial_npt_struct_Dp6/summary.json',
                    help='any npt_validate --structure summary (only its AA ref_density fields are used)')
    ap.add_argument('--T_m', type=float, default=None, help='use this T_m instead of the coexistence fit')
    ap.add_argument('--t_short', type=float, default=3000.0)
    ap.add_argument('--n_boot', type=int, default=4000)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    rng = onp.random.default_rng(0)
    anc = json.loads(Path(a.anchor).read_text())
    T_star, T_star_se, dh_aa = anc['T_star'], anc['T_star_se'], anc['aa_dh_fus_270']
    ref = {r['case']: r['ref_density'] for r in json.loads(Path(a.aa_struct).read_text())}
    rho_i = ref['ice270'] + (ref['ice270'] - ref['ice255']) / 15.0 * (T_star - 270.0)
    rho_l = ref['liq260'] + (ref['liq280'] - ref['liq260']) * (T_star - 260.0) / 20.0
    dv_aa = (M_W / rho_l - M_W / rho_i) / NA * 1e27           # nm^3 per molecule
    aa = dict(T_star=T_star, T_star_se=T_star_se, dh_fus=dh_aa, ds_fus=dh_aa / T_star, dv=dv_aa,
              dTdP_K_per_kbar=T_star * dv_aa * BAR_NM3 / dh_aa * 1000.0)
    res, md = {'AA': aa}, []

    co = coexistence(a.coex, a.t_short, a.n_boot, rng) if a.coex else None
    if co:
        res['coexistence'] = co
        md += ['## Fresh coexistence', '',
               '| T (K) | seed | ns | ice beads start → end | rate (/ns) | Δn | verdict | rate 0–3 ns | Δn 0–3 ns | verdict 3 ns |',
               '|' + '---|' * 10]
        for r in sorted(co['runs'], key=lambda r: (r['T'], r['seed'])):
            md.append(f"| {r['T']:.0f} | {r['seed']} | {r['length_ns']:.0f} | {r['n_start']:.0f} → {r['n_end']:.0f} | "
                      f"{r['rate_full']:+.0f} | {r['dn_full']:+.0f} | {r['verdict']} | {r['rate_3ns']:+.0f} | "
                      f"{r['dn_3ns']:+.0f} | {r['verdict_3ns']} |")
        md += ['', f"Consensus bracket (all seeds grow at and below / melt at and above): **{co['bracket']} K**. "
               f"T_m from a linear fit of rate vs T ({co['n_fit']} runs within ±{co['fit_window_K']} K of "
               f"{co['fit_T0']:.1f} K, phase-exhausted runs excluded) = **{co['T_m']:.2f} ± {co['T_m_se']:.2f} K** (bootstrap "
               f"over runs, 68 % half-width; 95 % {co['T_m_ci95'][0]:.2f}–{co['T_m_ci95'][1]:.2f}; "
               f"{100 * co['boot_valid_frac']:.0f} % of resamples with a falling rate); first 3 ns only: "
               f"{co['T_m_3ns']:.2f} K; rate slope {co['slope_per_K']:.0f} /ns/K. AA T* = {T_star} ± {T_star_se} K → "
               f"ΔT_m = {co['T_m'] - T_star:+.2f} ± {float(onp.hypot(co['T_m_se'], T_star_se)):.2f} K.", '']
    T_m = a.T_m if a.T_m is not None else (co['T_m'] if co else None)
    T_m_se = 0.0 if a.T_m is not None else (co['T_m_se'] if co else 0.0)

    if a.thermo and T_m:
        th = thermodynamics(a.thermo, T_m)
        dmu = th.pop('dmu_fn')
        res['thermodynamics'] = th
        md += ['## Held-out thermodynamics (1-bar NPT, Gibbs–Helmholtz from T_m = %.2f K)' % T_m, '',
               '| T (K) | ρ ice | ρ liquid (kg/m³) | Δh (kJ/mol/bead) | Δv (nm³) | Δμ CG (kJ/mol) | Δμ AA (kJ/mol) | phases ok |',
               '|' + '---|' * 8]
        for o in th['rows']:
            dmu_aa = dh_aa * (T_star - o['T']) / T_star
            md.append(f"| {o['T']:.0f} | {o['rho_ice']:.1f} | {o['rho_liq']:.1f} | {o['dh']:.3f} ± {o['dh_se']:.3f} | "
                      f"{o['dv']:+.5f} | {o['dmu']:+.4f} | {dmu_aa:+.4f} | {'yes' if o['phases_ok'] else 'NO'} |")
        md += ['', f"At T_m: Δh_fus {th['dh_Tm']:.3f} kJ/mol (AA {dh_aa:.3f}, ratio {th['dh_Tm'] / dh_aa:.2f}); "
               f"Δs_fus {th['ds_Tm'] * 1000:.2f} J/mol/K (AA {aa['ds_fus'] * 1000:.2f}); Δv {th['dv_Tm']:+.5f} nm³ "
               f"(AA {dv_aa:+.5f}); Clausius–Clapeyron dT_m/dP {th['dTdP_K_per_kbar']:+.1f} K/kbar "
               f"(AA {aa['dTdP_K_per_kbar']:+.1f}). AA Δμ(T) = Δh_fus (T* − T)/T* (constant Δh).", '']
        if a.run:
            st = json.loads((Path(a.run) / 'diffttc_state.json').read_text())
            o = st['offsets']
            r_se = float(onp.sqrt(st['anchor_se'] ** 2 + (o['liq']['c_se'] / o['liq']['n_beads']) ** 2
                                  + (o['ice']['c_se'] / o['ice']['n_beads']) ** 2))
            d_coex = float(dmu(T_star))
            d_se = abs(th['dh_Tm'] / T_m) * T_m_se
            res['audit'] = dict(T_star=T_star, dmu_coex=d_coex, dmu_coex_se=d_se, r_trainer=st['r_bead'],
                                r_trainer_se=r_se, epoch=st['epoch'], s_mu=st['s_mu'],
                                diff=st['r_bead'] - d_coex, diff_se=float(onp.hypot(r_se, d_se)))
            au = res['audit']
            md += ['## Parameter-path audit (plan §10)', '',
                   f"Δμ(T* = {T_star} K): coexistence + Δh {d_coex:+.4f} ± {d_se:.4f} kJ/mol/bead vs trainer residual "
                   f"(accumulated BAR, update {st['epoch']}) {st['r_bead']:+.4f} ± {r_se:.4f} → difference "
                   f"{au['diff']:+.4f} ± {au['diff_se']:.4f} kJ/mol/bead = {au['diff'] / st['s_mu']:+.2f} ± "
                   f"{au['diff_se'] / st['s_mu']:.2f} s_μ.", '']

        fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))
        if co:
            seed_col = {s: c for s, c in zip(sorted({r['seed'] for r in co['runs']}), ('#2a78d6', '#eb6834', '#1baf7a'))}
            for s, c in seed_col.items():
                rs = [r for r in co['runs'] if r['seed'] == s]
                for r in rs:
                    ax[0].plot(r['T'], r['rate_full'], 'o', ms=7, color=c, mfc='none' if r['exhausted'] else c,
                               mec=c, mew=1.5)
                ax[0].plot([], [], 'o', color=c, label=f'seed {s}')
            ax[0].plot([], [], 'o', mfc='none', mec='#898781', label='phase exhausted (not fitted)')
            Tl = onp.linspace(co['fit_T0'] - co['fit_window_K'], co['fit_T0'] + co['fit_window_K'], 10)
            ax[0].plot(Tl, co['slope_per_K'] * (Tl - co['T_m']), color='#52514e', lw=1.5)
            ax[0].axhline(0, color='#c3c2b7', lw=1); ax[0].axvline(T_star, color='#0b0b0b', lw=1, label='AA T*')
            ax[0].set(xlabel='T (K)', ylabel='dn_ice/dt (/ns)', title=f"coexistence: T_m {co['T_m']:.2f} K")
            ax[0].legend(frameon=False, fontsize=8)
        Tg = onp.array([o['T'] for o in th['rows']])
        ax[1].errorbar(Tg, [o['dh'] for o in th['rows']], [o['dh_se'] for o in th['rows']], fmt='o', label='CG')
        ax[1].axhline(dh_aa, color='r', ls='--', lw=0.8, label='AA Δh_fus (270 K)')
        ax[1].set(xlabel='T (K)', ylabel='Δh (kJ/mol/bead)', title='melting enthalpy'); ax[1].legend()
        Tf = onp.linspace(Tg.min(), Tg.max(), 50)
        ax[2].plot(Tf, dmu(Tf), label='CG (Gibbs–Helmholtz from T_m)')
        ax[2].plot(Tf, dh_aa * (T_star - Tf) / T_star, 'r--', label='AA')
        ax[2].axhline(0, color='k', lw=0.5)
        ax[2].set(xlabel='T (K)', ylabel='Δμ = μ_liq − μ_ice (kJ/mol)', title='Δμ(T)'); ax[2].legend()
        fig.tight_layout(); fig.savefig(out / 'g5_overview.png', dpi=110); plt.close(fig)

    (out / 'G5_SUMMARY.md').write_text('# G5 analysis\n\n' + '\n'.join(md) + '\n')
    (out / 'g5_summary.json').write_text(json.dumps(res, indent=1, default=float))
    print('\n'.join(md))


if __name__ == '__main__':
    main()
