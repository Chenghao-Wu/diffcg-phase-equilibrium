#!/usr/bin/env python
"""1-bar density vs temperature of TIP4P/Ice (AA), the structural CG model B and the DiffTTC model Dp6.

Inputs (collected into this folder): aa/{liq,ice}/T*/density.json (TIP4P/Ice NPT scan), aa/ice_manifest.json
(ice_ref 255-280 K, 3 proton arrangements), cg/rho_scan_{B,Dp6}_{ice,liq}/summary.json (CG NPT scans).
Outputs: density_vs_T.{png,pdf}, density_vs_T.csv, density_vs_T.md (table + TMD).
"""
import csv
import json
from pathlib import Path

import numpy as onp
import matplotlib
import matplotlib.ticker
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

H = Path(__file__).resolve().parent
INK, INK2, MUTED, GRID, AXIS, SURF = '#0b0b0b', '#52514e', '#898781', '#e1e0d9', '#c3c2b7', '#fcfcfb'
COL = {'AA': INK, 'B': '#2a78d6', 'Dp6': '#eb6834'}
LAB = {'AA': 'AA (TIP4P/Ice)', 'B': 'B (structural CG)', 'Dp6': 'Dp6 (DiffTTC CG)'}
TM = {'AA': 271.0, 'B': 208.2, 'Dp6': 270.1}
plt.rcParams.update({'font.size': 9, 'axes.edgecolor': AXIS, 'axes.labelcolor': INK2, 'xtick.color': MUTED,
                     'ytick.color': MUTED, 'axes.titlecolor': INK, 'axes.grid': True, 'grid.color': GRID,
                     'grid.linewidth': 0.8, 'axes.axisbelow': True, 'figure.facecolor': SURF, 'axes.facecolor': SURF,
                     'savefig.facecolor': SURF, 'legend.frameon': False, 'lines.linewidth': 2.0})


def load():
    data = {m: {'ice': {}, 'liq': {}} for m in COL}          # model -> phase -> T -> (rho, se, ok, source)
    for p in sorted((H / 'aa').glob('*/T*/density.json')):
        ext = p.with_name('density_extended.json')                # supercooled runs extended by 20 ns
        r = json.loads((ext if ext.exists() else p).read_text())
        data['AA'][r['phase']][r['T']] = (r['Density'], r['Density_se'], True, 'scan+20ns' if ext.exists() else 'scan')
    man = json.loads((H / 'aa' / 'ice_manifest.json').read_text())
    for st in man['states']:
        v = [pp['density_npt'] for pp in st['per_prep']]
        T = st['temperature_K']
        if T not in data['AA']['ice']:
            data['AA']['ice'][T] = (float(onp.mean(v)), float(onp.std(v, ddof=1) / onp.sqrt(len(v))), True, 'ice_ref')
    for m in ('B', 'Dp6'):
        for ph in ('ice', 'liq'):
            runs = [(s, r) for s in sorted((H / 'cg').glob(f'rho_scan_{m}_{ph}*/summary.json'))  # scan + _lowT
                    for r in json.loads(s.read_text())]
            for s, r in runs:
                f = r['ice_like_first_last_min']
                ok = min(f) >= 0.9 if ph == 'ice' else max(f) <= 0.1
                data[m][ph][r['T']] = (r['density_kg_m3'], r['density_se'], bool(ok), s.parent.name)
    return data


def tmd(points):
    """Temperature of maximum density: quadratic fit to the 5 points around the maximum (None if at the edge)."""
    T = onp.array(sorted(points)); rho = onp.array([points[t][0] for t in T])
    i = int(onp.argmax(rho))
    if i == 0 or i == len(T) - 1:
        return None, float(T[i]), float(rho[i])
    sel = slice(max(0, i - 2), min(len(T), i + 3))
    c = onp.polyfit(T[sel], rho[sel], 2)
    t0 = -c[1] / (2 * c[0])
    return float(t0), float(t0), float(onp.polyval(c, t0))


def combined(data):
    """Ice and liquid on one density axis (g/cm³, 0.8-1.1), 230-330 K: colour = model, marker = phase (square ice,
    circle liquid); shaded = interpolation between the training temperatures; stars = AA training targets."""
    G = 1e-3                                                    # kg/m³ -> g/cm³
    fig, a = plt.subplots(figsize=(7.5, 5.6), layout='constrained')
    mk = {'ice': 's', 'liq': 'o'}
    t_lo, t_hi = 255.0, 300.0                                   # training temperatures: ice 255, T* 271, liquid 300 K
    a.axvspan(t_lo, t_hi, color=GRID, alpha=0.55, lw=0, zorder=0)
    a.text(286.0, 1.06, 'interpolation\n(between training temperatures)', ha='center', va='center', fontsize=7.5,
           color=INK2)                                         # right of the T_m lines, above the liquid branch
    x_lo, x_hi = 200.0, 332.0                                   # from 200 K so that T_m(B) = 208.2 K is visible
    for x in (0.5 * (x_lo + t_lo), 0.5 * (t_hi + x_hi)):
        a.text(x, 1.095, 'extrapolation', ha='center', va='top', fontsize=7.5, color=MUTED)
    for m in ('AA', 'B', 'Dp6'):
        for ph in ('ice', 'liq'):
            pts = data[m][ph]
            T = onp.array(sorted(t for t in pts if pts[t][2]))
            rho = G * onp.array([pts[t][0] for t in T]); se = G * onp.array([pts[t][1] for t in T])
            a.plot(T, rho, color=COL[m], lw=2.4 if m == 'AA' else 2, zorder=3 if m == 'AA' else 2,
                   label=LAB[m] if ph == 'liq' else None)
            a.errorbar(T, rho, se, fmt=mk[ph], ms=6, color=COL[m], mec=SURF, mew=1.5, lw=1.2, zorder=4)
    for ph, t in (('ice', 255.0), ('liq', 300.0)):              # AA state points used as training targets
        a.plot(t, G * data['AA'][ph][t][0], '*', ms=17, color=INK, mec=SURF, mew=1.2, zorder=6,
               label='training target (AA ice 255 K, liquid 300 K)' if ph == 'ice' else None)
    for m in ('AA', 'Dp6'):                                       # liquid density maxima: text label only
        t0, _, r0 = tmd({t: v for t, v in data[m]['liq'].items() if v[2]})
        if t0:
            a.annotate(f'TMD {t0:.0f} K', (t0, G * r0), xytext=(0, 9 if m == 'AA' else 18), textcoords='offset points',
                       ha='center', fontsize=7.5, color=INK2)       # Dp6 label above B's liquid branch
    for m in ('AA', 'Dp6', 'B'):                                # melting points: legend entries (no room for text)
        a.axvline(TM[m], color=COL[m], lw=1, alpha=0.6, zorder=1, label=f'T_m {m} ({TM[m]:.1f} K)')
    a.text(232, 1.014, 'liquid', fontsize=9, color=INK2)
    a.text(212, 0.918, 'ice Ih', fontsize=9, color=INK2)
    melted = [t for t, v in data['B']['ice'].items() if not v[2]]
    if melted:
        a.text(213, 0.81, f"B bulk ice melts at {', '.join(f'{t:.0f}' for t in sorted(melted))} K\n(superheating limit ≈ 275 K)",
               fontsize=7.5, color=INK2, ha='left')
    a.set(xlim=(x_lo, x_hi), xticks=range(200, 331, 10), ylim=(0.8, 1.1), yticks=onp.arange(0.80, 1.101, 0.05),
          xlabel='T (K)', ylabel='density (g/cm³)', title='1-bar density of ice Ih (squares) and liquid (circles)')
    a.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter('%.2f'))
    a.text(0.995, 0.005, 'error bars (±1 SE ≤ 0.0013 g/cm³) are within the symbols',
           transform=a.transAxes, ha='right', va='bottom', fontsize=7, color=MUTED)
    a.legend(loc='lower right', fontsize=8.5, bbox_to_anchor=(1.0, 0.035))
    fig.savefig(H / 'density_vs_T_combined.png', dpi=170); fig.savefig(H / 'density_vs_T_combined.pdf'); plt.close(fig)


def main():
    data = load()
    combined(data)
    fig, ax = plt.subplots(2, 2, figsize=(12, 7.5), sharex='col', gridspec_kw={'height_ratios': [1.6, 1]},
                           layout='constrained')
    rows, md = [], []
    for j, (ph, title) in enumerate((('ice', 'ice Ih'), ('liq', 'liquid'))):
        a, d = ax[0, j], ax[1, j]
        aa = data['AA'][ph]
        for m in ('AA', 'B', 'Dp6'):
            pts = data[m][ph]
            if not pts:
                continue
            T = onp.array(sorted(pts)); rho = onp.array([pts[t][0] for t in T]); se = onp.array([pts[t][1] for t in T])
            ok = onp.array([pts[t][2] for t in T])
            for t, r, s, o in zip(T, rho, se, ok):
                rows.append([ph, m, t, r, s, o, pts[t][3]])
            # phase-failed runs (bulk ice melted) carry no ice density: kept in the table/CSV, noted on the plot
            a.plot(T[ok], rho[ok], color=COL[m], lw=2.4 if m == 'AA' else 2, label=LAB[m], zorder=3 if m == 'AA' else 2)
            a.errorbar(T[ok], rho[ok], se[ok], fmt='o', ms=6, color=COL[m], mec=SURF, mew=1.5, lw=1.2, zorder=4)
            if (~ok).any():
                a.text(0.02, 0.03 + 0.06 * (m == 'Dp6'), f"{m}: bulk ice melted at {', '.join(f'{t:.0f}' for t in T[~ok])} K "
                       "(superheating limit) — not shown", transform=a.transAxes, ha='left', va='bottom', fontsize=7.5,
                       color=INK2)
            if m != 'AA':
                common = [t for t in T[ok] if t in aa]
                dev = [100 * (pts[t][0] / aa[t][0] - 1) for t in common]
                d.plot(common, dev, '-', color=COL[m], lw=2)
                d.plot(common, dev, 'o', ms=6, color=COL[m], mec=SURF, mew=1.5)
        for m in ('AA', 'Dp6', 'B'):
            if TM[m] and min(data['AA'][ph] or [0]) - 5 <= TM[m] <= max(data['AA'][ph] or [0]) + 5:
                a.axvline(TM[m], color=COL[m], lw=1, alpha=0.6)
        a.set(title=f"{'ab'[j]}  {title}, 1 bar", ylabel='density (kg/m³)' if j == 0 else '')
        d.axhspan(-1, 1, color=GRID, alpha=0.6, lw=0); d.axhline(0, color=AXIS, lw=1)
        d.set(xlabel='T (K)', ylabel='deviation from AA (%)' if j == 0 else '', title=f"{'cd'[j]}  CG − AA")
    ax[0, 1].text(0.99, 0.02, 'vertical lines: T_m (AA 271.0, Dp6 270.1, B 208.2 K)', transform=ax[0, 1].transAxes, ha='right',
                  fontsize=7.5, color=MUTED)
    h, l = ax[0, 1].get_legend_handles_labels()
    fig.legend(h, l, loc='outside upper center', ncol=3)
    fig.savefig(H / 'density_vs_T.png', dpi=160); fig.savefig(H / 'density_vs_T.pdf'); plt.close(fig)
    with open(H / 'density_vs_T.csv', 'w', newline='') as f:
        w = csv.writer(f); w.writerow(['phase', 'model', 'T_K', 'density_kg_m3', 'se', 'phase_ok', 'source']); w.writerows(rows)
    # markdown table
    for ph, title in (('ice', 'Ice Ih'), ('liq', 'Liquid')):
        temps = sorted(set().union(*[data[m][ph].keys() for m in COL]))
        md += [f'### {title} (kg/m³; deviation from AA in brackets)', '', '| T (K) | AA | B | Dp6 |', '|---|---|---|---|']
        for t in temps:
            cells = []
            for m in ('AA', 'B', 'Dp6'):
                v = data[m][ph].get(t)
                if v is None:
                    cells.append('—'); continue
                s = f'{v[0]:.1f} ± {v[1]:.1f}'
                if m != 'AA' and t in data['AA'][ph]:
                    s += f' ({100 * (v[0] / data["AA"][ph][t][0] - 1):+.2f} %)'
                if not v[2]:
                    s += ' ✗phase'
                cells.append(s)
            md.append(f'| {t:.0f} | ' + ' | '.join(cells) + ' |')
        md.append('')
    md.append('### Liquid temperature of maximum density (quadratic fit around the maximum)')
    for m in COL:
        if data[m]['liq']:
            t0, tp, rp = tmd({t: v for t, v in data[m]['liq'].items() if v[2]})
            md.append(f'- {LAB[m]}: ' + (f'TMD ≈ {t0:.0f} K, ρ_max ≈ {rp:.1f} kg/m³' if t0 else
                                         f'no interior maximum in range (largest at {tp:.0f} K, {rp:.1f} kg/m³)'))
    (H / 'density_vs_T.md').write_text('\n'.join(md) + '\n')
    print('\n'.join(md))


if __name__ == '__main__':
    main()
