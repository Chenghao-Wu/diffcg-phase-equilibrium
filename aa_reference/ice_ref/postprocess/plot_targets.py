#!/usr/bin/env python3
"""Overview figure of the pooled ice targets -> <targets>/ice_reference_overview.png

    python postprocess/plot_targets.py [--map o] [--targets targets]

Structure panels show the training (lowest), T* and highest temperatures (an ordinal blue ramp
cannot keep six lines distinguishable); scalar panels show every state. Table view: SUMMARY.md.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

SURFACE, INK, INK2, GRID = '#fcfcfb', '#0b0b0b', '#52514e', '#e4e3df'
RAMP3 = ['#5598e7', '#256abf', '#0d366b']           # ordinal blue, validated light mode
CAT3 = ['#2a78d6', '#eb6834', '#1baf7a']            # categorical slots 1-3, validated all-pairs
NEUTRAL = '#52514e'


def style(ax, title, xlabel, ylabel):
    ax.set_facecolor(SURFACE)
    ax.set_title(title, loc='left', fontsize=10, color=INK)
    ax.set_xlabel(xlabel, fontsize=9, color=INK2)
    ax.set_ylabel(ylabel, fontsize=9, color=INK2)
    ax.grid(color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    for s in ('left', 'bottom'):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default=str(Path(__file__).resolve().parents[1]))
    ap.add_argument('--map', choices=['o', 'com'], default='o')
    ap.add_argument('--targets', default='targets')
    a = ap.parse_args()
    root = Path(a.root)
    suffix, label = {'o': ('osite', 'O-site'), 'com': ('com', 'COM')}[a.map]
    tg = {}
    for f in sorted((root / a.targets).glob(f'tip4pice_ice_T*_{suffix}.npz')):
        d = np.load(f)
        tg[float(d['temperature'])] = d
    runs = {}
    for f in sorted(root.glob(f'runs/p*/T*/analysis{"_o" if a.map == "o" else ""}.npz')):
        d = np.load(f)
        runs[(int(d['prep']), float(d['temperature']))] = d
    Ts = sorted(tg)
    t_star = float(tg[Ts[0]]['t_star_provisional'])
    show = sorted({Ts[0], min(Ts, key=lambda t: abs(t - t_star)), Ts[-1]})
    colors = dict(zip(show, RAMP3[-len(show):] if len(show) < 3 else RAMP3))

    fig, axs = plt.subplots(2, 3, figsize=(13, 7.2), facecolor=SURFACE)
    # A: COM g(r)
    ax = axs[0, 0]
    for T in show:
        r, g = tg[T]['rdf'].T
        ax.plot(r, g, color=colors[T], lw=1.5, label=f'{T:.0f} K')
    ax.set_xlim(0.22, float(tg[show[0]]['rdf'][-1, 0]))
    style(ax, f'{label} bead g(r) (trainer kernel)', 'r (nm)', 'g(r)')
    ax.legend(frameon=False, fontsize=8, labelcolor=INK2)
    # B: ADF
    ax = axs[0, 1]
    for T in show:
        th, p = tg[T]['adf'].T
        ax.plot(np.degrees(th), p, color=colors[T], lw=1.5, label=f'{T:.0f} K')
    ax.set_xlim(40, 180)
    style(ax, 'Neighbour-angle distribution (r_outer 0.318 nm)', 'angle (deg)', 'P(θ) (1/rad)')
    ax.legend(frameon=False, fontsize=8, labelcolor=INK2)
    # C: mapping effect
    ax = axs[0, 2]
    T0 = Ts[0]
    r, g_o = tg[T0]['rdf_hist_o'].T
    ax.axhline(0, color=GRID, lw=1)
    ax.plot(r, g_o - tg[T0]['rdf_hist_com'][:, 1], color=NEUTRAL, lw=1.5)
    ax.set_xlim(0.22, 1.2)
    style(ax, f'O-site map minus COM map, {T0:.0f} K', 'r (nm)', 'g_OO − g_COM')
    # D: density
    ax = axs[1, 0]
    rho = np.array([float(tg[T]['density_npt_kg_m3']) for T in Ts])
    err = np.array([float(tg[T]['density_npt_kg_m3_err']) for T in Ts])
    ax.errorbar(Ts, rho, yerr=err, color=CAT3[0], lw=1.5, marker='o', ms=6, capsize=2,
                mec=SURFACE, mew=1.5)
    ax.axvline(t_star, color=GRID, lw=1, ls='--')
    style(ax, 'Ice Ih density, NPT 1 bar', 'T (K)', 'ρ (kg/m³)')
    # E: pressure tensor
    ax = axs[1, 1]
    ax.axhspan(-49, 51, color='#f0efec', lw=0)
    ends = []
    for k, (key, lab, mk) in enumerate((('pxx_bar', 'P_xx', 'o'), ('pyy_bar', 'P_yy', 's'),
                                         ('pzz_bar', 'P_zz (c axis)', '^'))):
        y = [float(tg[T][key]) for T in Ts]
        e = [float(tg[T][key + '_err']) for T in Ts]
        ax.errorbar(Ts, y, yerr=e, color=CAT3[k], lw=1.5, marker=mk, ms=6, capsize=2,
                    mec=SURFACE, mew=1.5, label=lab)
        ends.append([y[-1], lab])
    ends.sort()                                   # direct labels, spread to >= 9 bar apart
    for i in range(1, len(ends)):
        ends[i][0] = max(ends[i][0], ends[i - 1][0] + 9.0)
    for yl, lab in ends:
        ax.annotate(lab, (Ts[-1], yl), xytext=(6, 0), textcoords='offset points',
                    fontsize=8, color=INK2, va='center')
    ax.set_xlim(Ts[0] - 2, Ts[-1] + 7)
    style(ax, 'NVT stress at the mean cell (band: 1 ± 50 bar)', 'T (K)', 'pressure (bar)')
    ax.legend(frameon=False, fontsize=8, labelcolor=INK2, loc='best')
    # F: phase identity per run
    ax = axs[1, 2]
    ax.axhline(0.90, color=GRID, lw=1, ls='--')
    for p, mk in zip(range(3), ('o', 's', '^')):
        pts = [(T, float(d['chill_frac_o'][:, :3].sum(1).min())) for (pp, T), d in runs.items() if pp == p]
        if pts:
            x, y = np.array(sorted(pts)).T
            ax.plot(x + (p - 1) * 0.6, y, ls='none', marker=mk, ms=6, color=NEUTRAL, mfc=SURFACE,
                    mew=1.5, label=f'preparation p{p}')
    style(ax, 'Lowest ice-like fraction in each run (CHILL+, O)', 'T (K)', 'fraction (gate 0.90)')
    ax.set_ylim(0.85, 1.005)
    ax.legend(frameon=False, fontsize=8, labelcolor=INK2, loc='best')

    fig.suptitle(f'TIP4P/Ice ice Ih reference, {label}-mapped (T* = {t_star:.0f} K provisional)',
                 x=0.01, ha='left', fontsize=12, color=INK)
    fig.tight_layout()
    out = root / a.targets / 'ice_reference_overview.png'
    fig.savefig(out, dpi=150, facecolor=SURFACE)
    print(out)


if __name__ == '__main__':
    main()
