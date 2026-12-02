#!/usr/bin/env python3
"""Pool the per-preparation analyses into CG training/validation targets.

    python postprocess/assemble_targets.py [--map o] [--t_star 270] [--out targets]

Reads runs/p<k>/T<T>/analysis_o.npz (--map o, the project's choice for ice: bead on the oxygen) or
analysis.npz (--map com) and writes, per temperature,
  <out>/tip4pice_ice_T<T>_osite.npz | _com.npz   (keys used by cg_model/train_*: rdf, box, r_init, pressure_bar)
plus <out>/manifest.json and <out>/SUMMARY.md.
`rdf` is smoothed with the trainer's own kernel and bins (--rdf_cut, --rdf_nbins; defaults = cg_model
RDF_CUT 1.0 nm, RDF_NBINS 300) so the DiffTRe loss is minimised by the atomistic g(r) itself; the raw
histogram is `rdf_hist`. Re-run with other --rdf_cut/--rdf_nbins if the trainer's discretisation changes.

Gates (a failing preparation is excluded from the pooled target and reported, never relabelled):
  phase:      O-based CHILL+ ice-like fraction (hexagonal + cubic + interfacial) >= ICE_MIN in every
              sampled frame (a changing mixture is not a pure-phase reference)
  mechanics:  |<P> - 1 bar| and |<P_aa> - <P>| reported; flagged above P_TOL (cell not at 1 bar /
              stored strain). The pressure target is always the measured NVT mean, never assumed.
Pooled uncertainty of a mean over preparations: max(between-preparation SE, pooled block SE).
"""
import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ICE_MIN = 0.90
P_TOL = 50.0  # bar
MODEL, PHASE = 'tip4pice', 'ice'
EXTRA_BINS = 10


def trainer_rdf(d, rdf_cut, nbins, bead):
    """Gaussian-smoothed RDF exactly as cg_model/train_*: frame_rdf (chemtrain init_rdf): per ordered
    pair a Gaussian of sigma = bin width times the bin width, summed / N, divided by the ideal-gas
    shell population N/V * 4/3 pi (r_hi^3 - r_lo^3). Built from the 0.0002 nm pair histogram
    (its box kernel adds <2% to sigma^2). Returns r grid, per-block g (B, len(r)).
    The grid is the trainer's bin centres extended by EXTRA_BINS beyond rdf_cut, with the exact point
    g(0) = 0 prepended: the trainer builds its centres in float32 and cubic-interpolates without
    extrapolation, so its last centre lies just past a float64 grid that stops at rdf_cut - dx/2."""
    dx = rdf_cut / nbins
    m = nbins + EXTRA_BINS
    bounds = dx * np.arange(m + 1)
    centres = dx * (np.arange(m) + 0.5)
    fe = d['pair_fine_edges']
    fc = 0.5 * (fe[1:] + fe[:-1])
    assert fe[-1] >= bounds[-1] + 5 * dx, 'pair histogram too short for this rdf_cut'
    kern = np.exp(-0.5 * (fc[:, None] - centres[None]) ** 2 / dx ** 2) / np.sqrt(2 * np.pi * dx ** 2) * dx
    n = int(d['n_beads'])
    norm = n * (n / float(d['volume_nvt'])) * 4.0 / 3.0 * np.pi * (bounds[1:] ** 3 - bounds[:-1] ** 3)
    g = 2.0 * (d[f'pair_fine_{bead}_blocks'] @ kern) / norm
    return np.concatenate([[0.0], centres]), np.concatenate([np.zeros((len(g), 1)), g], axis=1)


def role(dt):
    return {-15: 'training: stable ice structure (T*-15)',
            -10: 'held-out: free-energy transfer (T*-10)',
            -5: 'held-out: intermediate-temperature structure (T*-5)',
            0: 'retention / density / DiffTTC sampling at T*',
            5: 'held-out: free-energy transfer, superheated metastable ice (T*+5)',
            10: 'held-out: free-energy transfer, superheated metastable ice (T*+10)'}.get(int(round(dt)), 'extra')


def pooled(values, ses):
    values, ses = np.asarray(values, float), np.asarray(ses, float)
    mean = values.mean(0)
    within = np.sqrt((ses ** 2).sum(0)) / len(values)
    between = values.std(0, ddof=1) / np.sqrt(len(values)) if len(values) > 1 else np.zeros_like(mean)
    return mean, np.maximum(within, between)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--t_star', type=float, default=270.0,
                    help='provisional TIP4P/Ice melting temperature of this implementation / K')
    ap.add_argument('--rdf_cut', type=float, default=1.0, help='trainer RDF_CUT / nm')
    ap.add_argument('--rdf_nbins', type=int, default=300, help='trainer RDF_NBINS')
    ap.add_argument('--map', choices=['o', 'com'], default='o', help='CG bead: oxygen site or centre of mass')
    ap.add_argument('--out', default='targets', help='output directory relative to ice_ref/')
    a = ap.parse_args()
    out_dir = ROOT / a.out
    out_dir.mkdir(parents=True, exist_ok=True)
    mapping, suffix, label = {'o': ('o-site-v1', 'osite', 'O-site'), 'com': ('com-v1', 'com', 'COM')}[a.map]
    runs = {}
    for f in sorted(ROOT.glob(f'runs/p*/T*/analysis{"_o" if a.map == "o" else ""}.npz')):
        d = dict(np.load(f, allow_pickle=False))
        assert str(d['mapping']) == mapping, f'{f}: mapping {d["mapping"]} != {mapping}'
        runs.setdefault(float(d['temperature']), []).append((int(d['prep']), d))

    manifest = {'model': MODEL, 'phase': PHASE, 'mapping': mapping, 't_star_provisional_K': a.t_star,
                'gates': {'ice_like_min': ICE_MIN, 'pressure_tol_bar': P_TOL}, 'states': []}
    rows = []
    for T in sorted(runs):
        preps, excluded = [], []
        for p, d in sorted(runs[T], key=lambda x: x[0]):
            ice = d['chill_frac_o'][:, :3].sum(1)
            dp = float(d['pressure_bar'] - 1.0)
            aniso = float(np.max(np.abs([d['pxx_bar'], d['pyy_bar'], d['pzz_bar']] - d['pressure_bar'])))
            info = {'prep': p, 'ice_like_min': float(ice.min()), 'ice_like_mean': float(ice.mean()),
                    'pressure_bar': float(d['pressure_bar']), 'pressure_se': float(d['pressure_bar_se']),
                    'p_tensor_bar': [float(d[k]) for k in ('pxx_bar', 'pyy_bar', 'pzz_bar')],
                    'pressure_flag': bool(abs(dp) > P_TOL or aniso > P_TOL),
                    'q_mean': float(d['q_mean']), 'density_npt': float(d['density_npt_kg_m3'])}
            (preps if ice.min() >= ICE_MIN else excluded).append((p, d, info))
        state = {'temperature_K': T, 'dT_from_t_star': T - a.t_star, 'role': role(T - a.t_star),
                 'preps_used': [i['prep'] for _, _, i in preps],
                 'preps_excluded_phase': [i for _, _, i in excluded],
                 'per_prep': [i for _, _, i in preps]}
        if not preps:
            state['target'] = None
            manifest['states'].append(state)
            rows.append(f'| {T:.0f} | {T - a.t_star:+.0f} | - | all preparations failed the phase gate | | | | | |')
            continue
        D = [d for _, d, _ in preps]
        t = {'model': MODEL, 'phase': PHASE, 'mapping': mapping, 'temperature': T,
             't_star_provisional': a.t_star, 'role': state['role'],
             'preps': np.array([p for p, _, _ in preps])}
        r = D[0]['r']
        gc, gc_err = pooled([d['rdf_com'] for d in D], [d['rdf_com_se'] for d in D])
        goo, goo_err = pooled([d['rdf_oo'] for d in D], [d['rdf_oo_se'] for d in D])
        t['rdf_hist_com'], t['rdf_hist_com_err'] = np.column_stack([r, gc]), gc_err
        t['rdf_hist_o'], t['rdf_hist_o_err'] = np.column_stack([r, goo]), goo_err
        t['rdf_hist'], t['rdf_hist_err'] = t[f'rdf_hist_{a.map}'], t[f'rdf_hist_{a.map}_err']
        rc, tb = zip(*[trainer_rdf(d, a.rdf_cut, a.rdf_nbins, a.map) for d in D])
        gs, gs_err = pooled([b.mean(0) for b in tb], [b.std(0, ddof=1) / np.sqrt(len(b)) for b in tb])
        t['rdf'], t['rdf_err'] = np.column_stack([rc[0], gs]), gs_err
        t['rdf_definition'] = (f'rdf: trainer kernel (cg_model frame_rdf / chemtrain init_rdf), {a.rdf_nbins} bins '
                               f'on [0, {a.rdf_cut}] nm (+{EXTRA_BINS} bins beyond, g(0)=0 prepended), Gaussian sigma = bin width, normalised by N/V; '
                               'rdf_hist: hard histogram 0.002 nm on [0, 1.2] nm, N(N-1)/V')
        th = D[0]['adf_theta']
        for tag in ('r0318', 'r0335'):
            m, e = pooled([d[f'adf_{tag}'] for d in D], [d[f'adf_{tag}_se'] for d in D])
            t[f'adf_{tag}'], t[f'adf_{tag}_err'] = np.column_stack([th, m]), e
        t['adf'], t['adf_err'] = t['adf_r0318'], t['adf_r0318_err']
        t['adf_definition'] = ('chemtrain init_adf_nbrs: nbins 150 on [0, pi], Gaussian sigma pi/150, '
                               'trapezoid-normalised; both bead distances < r_outer; adf = r_outer 0.318 nm')
        for key in ('pressure_bar', 'pxx_bar', 'pyy_bar', 'pzz_bar', 'q_mean', 'density_npt_kg_m3',
                    'enthalpy_npt_kj_mol', 'epot_npt_kj_mol', 'epot_nvt_kj_mol', 'volume_npt_nm3',
                    'temperature_nvt'):
            m, e = pooled([d[key] for d in D], [d[key + '_se'] for d in D])
            t[key], t[key + '_err'] = m, e
        t['pressure_tensor_bar'] = np.array([t['pxx_bar'], t['pyy_bar'], t['pzz_bar']])
        t['q_hist'] = np.mean([d['q_hist'] for d in D], 0)
        t['q_edges'] = D[0]['q_edges']
        t['cn_hist'] = np.mean([d['cn_hist'] for d in D], 0)
        t['chill_classes'] = D[0]['chill_classes']
        t['chill_frac_o'] = np.mean([d['chill_frac_o'].mean(0) for d in D], 0)
        t['chill_frac_com'] = np.mean([d['chill_frac_com'].mean(0) for d in D], 0)
        # one continuous cell for the CG simulation: mean NVT cell; preparation 0 (first used)
        # bead configuration translated to it (relative change ~1e-4)
        box = np.mean([d['box'] for d in D], 0)
        t['box'] = box
        t['r_init'] = np.mod(D[0]['r_init'] * box / D[0]['box'], box)
        t['box_preps'] = np.array([d['box'] for d in D])
        t['r_init_preps'] = np.array([d['r_init'] for d in D])
        t['n_frames_per_prep'] = np.array([int(d['n_frames']) for d in D])
        t['frame_dt_ps'] = float(D[0]['frame_dt_ps'])
        t['discard_ps'] = float(D[0]['discard_ps'])
        name = f'{MODEL}_{PHASE}_T{T:.0f}_{suffix}'
        np.savez(out_dir / f'{name}.npz', **{k: np.asarray(v) for k, v in t.items()})
        state['target'] = f'{a.out}/{name}.npz'
        state['pressure_bar'] = [float(t['pressure_bar']), float(t['pressure_bar_err'])]
        state['density_kg_m3'] = [float(t['density_npt_kg_m3']), float(t['density_npt_kg_m3_err'])]
        state['enthalpy_kj_mol'] = [float(t['enthalpy_npt_kj_mol']), float(t['enthalpy_npt_kj_mol_err'])]
        state['box_nm'] = box.tolist()
        manifest['states'].append(state)
        flag = ' (P flag)' if any(i['pressure_flag'] for _, _, i in preps) else ''
        exc = f'; excluded {[i["prep"] for _, _, i in excluded]}' if excluded else ''
        rows.append(
            f'| {T:.0f} | {T - a.t_star:+.0f} | {len(D)}{exc} | {state["role"]} | '
            f'{t["density_npt_kg_m3"]:.2f} ± {t["density_npt_kg_m3_err"]:.2f} | '
            f'{t["enthalpy_npt_kj_mol"]:.3f} ± {t["enthalpy_npt_kj_mol_err"]:.3f} | '
            f'{t["pressure_bar"]:.1f} ± {t["pressure_bar_err"]:.1f}{flag} | '
            f'{" / ".join(f"{v:.0f}" for v in t["pressure_tensor_bar"])} | '
            f'{t["q_mean"]:.3f} | {t["chill_frac_o"][:3].sum():.3f} |')
        print(rows[-1])

    (out_dir / 'manifest.json').write_text(json.dumps(manifest, indent=1))
    head = ('| T (K) | T−T* | preps | role | ρ NPT (kg/m³) | H NPT (kJ/mol) | P NVT (bar) | '
            f'P_xx/yy/zz (bar) | q ({label}) | ice-like (CHILL+) |\n|' + '---|' * 10)
    (out_dir / 'SUMMARY.md').write_text(
        f'# TIP4P/Ice ice Ih reference, {label}-mapped (T* = {a.t_star:.0f} K provisional)\n\n'
        + head + '\n' + '\n'.join(rows) + '\n')


if __name__ == '__main__':
    main()
