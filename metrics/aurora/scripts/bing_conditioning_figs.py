"""Figures of the conditioning comparison (plain vs SST-anomaly vs multi-condition UC-S2S, fixed inputs), rules of briefs/2026-11-12_aurora_bing-figures-v2.md.

    python scripts/bing_conditioning_figs.py --scores DIR --out DIR [--only H1 ...]

Figure size 6.1 x 3.43 in, dpi 300, text >= 12 pt, no title, no baked-in footnote. Plain = black solid, SST-anomaly = black dash-dot, multi-condition = black dotted
(markers: filled circle / open square for contrasts), old-input runs grey dashed (``aurora_eval.sci.palette``). Each figure writes <ID>.png and one line to captions.md.
"""
from __future__ import annotations
import sys as _sys, pathlib as _pl
_A = next(q for q in _pl.Path(__file__).resolve().parents if (q / 'aurora_eval').is_dir())
_sys.path[:0] = [str(_A)] + [str(_A / d) for d in ('scripts', 'figures', 'figures/earlier_sets', 'figures/archive')]

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from aurora_eval.sci import palette as PAL

plt.rcParams.update({'font.size': 12, 'axes.labelsize': 13, 'xtick.labelsize': 12, 'ytick.labelsize': 12, 'legend.fontsize': 12, 'axes.spines.top': False,
                     'axes.spines.right': False, 'figure.dpi': 100, 'savefig.dpi': 300})
FIGSIZE = (6.1, 3.43)
FIELD_LABEL = {'t2m': '2 m temp.', 'tp24': 'rainfall', 'z500': 'z500', 'sst': 'SST', 'olr': 'OLR', 'u850': 'u850'}
CKPT = 'plain: rollout 1000 / pp 10800; SST-anomaly: rollout 650 / pp 11400; multi-condition: rollout 1050 / pp 12800 (own checkpoints)'
CONTRASTS = [('ucs2s_sstanom_v2c', 'ucs2s_v2b', 'SST-anomaly − plain', 'o', True), ('ucs2s_multicond_v2c', 'ucs2s_v2b', 'multi-condition − plain', 's', False)]


def read(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def save(fig, out, name, caption, captions):
    p = out / f'{name}.png'
    fig.savefig(p, dpi=300, bbox_inches='tight', pad_inches=0.05)
    plt.close(fig)
    captions.append(f'**{name}** — {caption} Checkpoints differ: {CKPT}.')
    print('wrote', p, p.stat().st_size // 1024, 'kB')


def fig_headline(scores, out, captions):
    """H1: weeks 3-4, drift-corrected CRPSS difference vs plain (trend-adjusted climatology), 6 fields x (globe, tropics), 95 % moving-block-bootstrap CI.
    Robust = CI excludes 0 and same sign in 2019-24 and 2025-26 (filled with a bold 'R' above); everything else open/exploratory."""
    rows = read(scores / 'headline_conditioning_v2c.csv')
    fields = [f for f in FIELD_LABEL if any(r['field'] == f for r in rows)]
    fig, axs = plt.subplots(1, 2, figsize=FIGSIZE, sharey=True)
    for ax, region in zip(axs, ('global', 'tropics')):
        for k, (a, b, lab, mk, _) in enumerate(CONTRASTS):
            for i, f in enumerate(fields):
                r = next((x for x in rows if x['field'] == f and x['region'] == region and x['metric'] == 'crpss' and x.get('a_system', x.get('system_a', a)) == a), None)
                if r is None:
                    continue
                d, lo, hi = (float(r[c]) for c in ('diff', 'ci_lo', 'ci_hi'))
                x = i + (k - 0.5) * 0.28
                rob = r['grade'] == 'robust'
                ax.plot([x, x], [lo, hi], color='k', lw=1.4)
                ax.plot(x, d, marker=mk, ms=7, mfc='k' if rob else 'white', mec='k', ls='none')
                if rob:
                    ax.text(x, hi + 0.001, 'R', ha='center', va='bottom', fontsize=11, fontweight='bold')
        ax.axhline(0, color=PAL.GREY, lw=1)
        ax.set_xticks(range(len(fields)))
        ax.set_xticklabels([FIELD_LABEL[f] for f in fields], rotation=45, ha='right')
        ax.set_title(region, fontsize=13, pad=14)
    axs[0].set_ylabel('CRPSS gain vs plain\n(> 0 = better)')
    axs[0].plot([], [], 'ko', label='SST-anomaly − plain')
    axs[0].plot([], [], 'ks', mfc='white', label='multi-condition − plain')
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc='upper center', ncol=2, frameon=False, fontsize=11, bbox_to_anchor=(0.55, 1.02))
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    save(fig, out, 'H1_headline', 'Pre-registered headline: weeks-3–4 CRPSS gain over the plain model (fixed inputs), drift-corrected, versus the trend-adjusted climatology, paired per start on the 201 subset starts, members 0–10; bars = 95 % moving-block bootstrap (blocks of 2 starts, 1,000 draws); filled marker with R = robust (CI excludes 0 and same sign in 2019–24 and 2025–26), open = exploratory.', captions)


FIGS = {'H1': fig_headline}


MODELS = [('ucs2s_v2b', 'plain'), ('ucs2s_sstanom_v2c', 'SST-anomaly'), ('ucs2s_multicond_v2c', 'multi-condition')]
WEEKS = ['w1', 'w2', 'w3', 'w4', 'w5', 'w6']
_SC = {}


def scores(scores_dir):
    """scores.csv of the tag (one level above the tables dir) -> list of dict, cached"""
    f = Path(scores_dir).parent / 'scores.csv'
    if f not in _SC:
        keep = {k for k, _ in MODELS} | {'ucs2s_plain', 'ucs2s_sstanom', 'fuxi', 'ifs_rf'}
        _SC[f] = [r for r in read(f) if r['system'] in keep and r['members'] == '11' and r['season'] == 'all' and r['period'] == 'pooled']
    return _SC[f]


def series(rows, system, var, region, metric, corr, ref=None, windows=WEEKS):
    out = []
    for w in windows:
        v = [float(r['value']) for r in rows if r['system'] == system and r['variable'] == var and r['region'] == region and r['window'] == w
             and r['metric'] == metric and r['correction'] == corr and (ref is None or r['reference'] == ref)]
        out.append(v[0] if v else np.nan)
    return np.array(out)


def lines_fig(scores_dir, out, captions, name, panels, metric, corr, ref, ylabel, caption, hline=None, diff=False):
    """panels: [(variable, region, header)]; one line per model (plain solid, SST-anomaly dash-dot, multi-condition dotted), x = lead week."""
    rows = scores(scores_dir)
    n = len(panels)
    fig, axs = plt.subplots(1, n, figsize=FIGSIZE, sharex=True) if n <= 2 else plt.subplots(2, 2, figsize=FIGSIZE, sharex=True)
    axs = np.atleast_1d(axs).ravel()
    for ax, (var, reg, hd) in zip(axs, panels):
        y0 = series(rows, MODELS[0][0], var, reg, metric, corr, ref)
        for key, lab in MODELS:
            y = series(rows, key, var, reg, metric, corr, ref) - (y0 if diff else 0)
            ax.plot(range(1, 7), y, lw=2, label=lab, **PAL.style(key))
        if hline is not None:
            ax.axhline(hline, color=PAL.GREY, lw=1)
        ax.set_title(hd, fontsize=13, pad=2)
        ax.set_xticks(range(1, 7))
    for ax in axs[-2:] if n > 2 else axs:
        ax.set_xlabel('lead (weeks)')
    fig.supylabel(ylabel, fontsize=13)
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc='upper center', ncol=3, frameon=False, fontsize=11, handlelength=2.6, bbox_to_anchor=(0.55, 1.03))
    fig.tight_layout(pad=0.4, rect=(0, 0, 1, 0.92))
    save(fig, out, name, caption, captions)


def fig_crpss_weeks(scores_dir, out, captions):
    base = ('Weekly CRPSS (0 = trend-adjusted climatology; > 0 = better), drift-corrected, 201 subset starts, members 0–10, three UC-S2S models with fixed inputs; ')
    base = base.replace('Weekly CRPSS (0 = trend-adjusted climatology; > 0 = better)', 'Weekly CRPSS minus the plain model\'s CRPSS (> 0 = better than plain; plain = the zero line; CRPSS is versus the trend-adjusted climatology)')
    lines_fig(scores_dir, out, captions, 'S1a_crpss_weeks_globe', [('t2m', 'global', '2 m temp., globe'), ('tp24', 'global', 'rainfall, globe'), ('z500', 'global', 'z500, globe'), ('sst', 'global', 'SST, globe')],
              'crpss', 'dc', 'trend', 'CRPSS − plain CRPSS', base + 'globe.', hline=None, diff=True)
    lines_fig(scores_dir, out, captions, 'S1b_crpss_weeks_tropics', [('t2m', 'tropics', '2 m temp., tropics'), ('tp24', 'tropics', 'rainfall, tropics'), ('olr', 'tropics', 'OLR, tropics'), ('u850', 'tropics', 'u850, tropics')],
              'crpss', 'dc', 'trend', 'CRPSS − plain CRPSS', base + 'tropics.', hline=None, diff=True)


def fig_ssr(scores_dir, out, captions):
    lines_fig(scores_dir, out, captions, 'S2_ssr_weeks', [('t2m', 'global', '2 m temp., globe'), ('tp24', 'global', 'rainfall, globe'), ('sst', 'global', 'SST, globe'), ('olr', 'tropics', 'OLR, tropics')],
              'ssr', 'dc', None, 'spread / error (1 = calibrated)', 'Spread–skill ratio by lead week (11 members, drift-corrected; < 1 = under-dispersive), 201 subset starts.', hline=1)


def fig_drift(scores_dir, out, captions):
    lines_fig(scores_dir, out, captions, 'S3_drift_weeks', [('sst', 'global', 'SST bias (K), globe'), ('t2m', 'tropics', 't2m bias (K), tropics'), ('tp24', 'tropics', 'rain bias (mm/day), tropics'), ('z500', 'global', 'z500 bias (m), globe')],
              'bias', 'raw', None, 'bias (forecast − ERA5)', 'Mean bias of the ensemble by lead week (forecast − ERA5; K for SST and t2m, mm/day for rainfall, m for z500; no drift correction), 201 subset starts, members 0–10.', hline=0)


def fig_mjo(scores_dir, out, captions):
    m = Path(scores_dir).parent / 'modes'
    rows = read(m / 'mjo_by_lead_2019-26.csv') if (m / 'mjo_by_lead_2019-26.csv').exists() else read(m / 'mjo_by_lead_all.csv')
    sd = read(m / 'mjo_skill_days_all.csv')
    fig, axs = plt.subplots(1, 2, figsize=FIGSIZE, gridspec_kw=dict(width_ratios=[1.5, 1]))
    for key, lab in MODELS:
        r = sorted([x for x in rows if x['system_key'] == key and x['index'] == 'full' and x['group'] == 'all' and x['correction'] == 'dc' and x['members'] == '11' and x['lead'] != 'w34'], key=lambda x: int(x['lead']))
        axs[0].plot([int(x['lead']) for x in r], [float(x['cor']) for x in r], lw=2, label=lab, **PAL.style(key))
    axs[0].axhline(0.5, color=PAL.GREY, lw=1)
    axs[0].text(44, 0.52, '0.5', ha='right', fontsize=12, color=PAL.GREY)
    axs[0].set_xlabel('lead (days)')
    axs[0].set_ylabel('MJO COR with ERA5')
    axs[0].legend(frameon=False, fontsize=11, handlelength=2.6)
    for i, (key, lab) in enumerate(MODELS):
        x = next((q for q in sd if q['system_key'] == key and q['group'] == 'all'), None)
        if x is None:
            continue
        v, lo, hi = float(x['skill_day']), float(x['ci_lo']), float(x['ci_hi'])
        axs[1].errorbar(i, v, yerr=[[v - lo], [hi - v]], fmt='o', color='k', capsize=4, mfc='k' if i == 0 else 'white')
    axs[1].set_xticks(range(3))
    axs[1].set_xticklabels(['plain', 'SST-\nanomaly', 'multi-\ncond.'], fontsize=11)
    axs[1].set_ylabel('MJO skill (days to COR = 0.5)')
    fig.tight_layout(pad=0.4)
    save(fig, out, 'M1_mjo', 'MJO (RMM) skill, ensemble mean of members 0–10, drift-corrected, all 201 subset starts: correlation by lead (left) and skill day (first lead with COR < 0.5) with 95 % moving-block bootstrap (blocks of 2 starts).', captions)


def fig_tele(scores_dir, out, captions):
    m = Path(scores_dir).parent / 'modes'
    t = [r for r in read(m / 'tele_scores_all.csv') if r['group'] == 'DJF' and r['window'] == 'w34' and r['correction'] == 'dc']
    idx = ['nao', 'pna', 'ao', 'sam']
    fig, ax = plt.subplots(figsize=FIGSIZE)
    for k, (key, lab) in enumerate(MODELS):
        y = [next((float(r['crpss']) for r in t if r['system_key'] == key and r['index'] == i), np.nan) for i in idx]
        ax.bar(np.arange(4) + (k - 1) * 0.26, y, 0.24, color='white' if k else '#9a9a9a', edgecolor='k', hatch=['', '//', '..'][k], label=lab)
    ax.axhline(0, color=PAL.GREY, lw=1)
    ax.set_xticks(range(4))
    ax.set_xticklabels([i.upper() for i in idx])
    ax.set_ylabel('CRPSS, weeks 3–4 (DJF)\n(0 = climatology)')
    ax.legend(frameon=False, fontsize=11, ncol=3, loc='upper center', bbox_to_anchor=(0.5, 1.15))
    fig.tight_layout(pad=0.4)
    save(fig, out, 'M2_teleconnections', 'Weeks-3–4 CRPSS of the NAO, PNA, AO and SAM window indices, December–February starts only (48 starts), 11 members, drift-corrected; three UC-S2S models with fixed inputs.', captions)


def fig_response(scores_dir, out, captions):
    d = Path(scores_dir).parent / 'response'
    fig, axs = plt.subplots(1, 2, figsize=FIGSIZE, sharey=True)
    for ax, (win, hd) in zip(axs, (('w12', 'weeks 1–2'), ('w34', 'weeks 3–4'))):
        for k, (f, lab, mk) in enumerate((('response_sstanom_v2c_vs_v2b.csv', 'SST-anomaly − plain', 'o'), ('response_multicond_v2c_vs_v2b.csv', 'multi-condition − plain', 's'))):
            rows = [r for r in read(d / f) if r['window'] == win and r['region'] == 'tropics']
            for i, fld in enumerate(['t2m', 'tp24', 'olr', 'z500']):
                r = next((x for x in rows if x['field'] == fld), None)
                if r is None:
                    continue
                m_, lo, hi = float(r['mean']), float(r['ci_lo']), float(r['ci_hi'])
                x = i + (k - 0.5) * 0.25
                ax.plot([x, x], [lo, hi], 'k', lw=1.4)
                ax.plot(x, m_, marker=mk, ms=7, mfc='k' if r['grade'] == 'robust' else 'white', mec='k', ls='none')
        ax.axhline(0, color=PAL.GREY, lw=1)
        ax.set_xticks(range(4))
        ax.set_xticklabels(['2 m temp.', 'rainfall', 'OLR', 'z500'], rotation=45, ha='right')
        ax.set_title(hd, fontsize=13)
    axs[0].set_ylabel('pattern correlation of the\nmodel difference with the\ninitial SST anomaly')
    axs[0].plot([], [], 'ko', label='SST-anomaly − plain')
    axs[0].plot([], [], 'ks', mfc='white', label='multi-condition − plain')
    axs[0].legend(frameon=False, fontsize=11, loc='lower left')
    fig.tight_layout(pad=0.4)
    save(fig, out, 'R1_response', 'Conditioning imprint: centred pattern correlation, over tropical ocean (20°S–20°N), between the difference of two ensemble means (conditioned − plain, drift-corrected) and the ERA5 SST anomaly of the start day, mean over the 201 subset starts with 95 % moving-block bootstrap (blocks of 2); filled = robust (same sign in 2019–24 and 2025–26), open = not.', captions)


FIGS.update({'S1': fig_crpss_weeks, 'S2': fig_ssr, 'S3': fig_drift, 'M1': fig_mjo, 'M2': fig_tele, 'R1': fig_response})


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--scores', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--only', nargs='*')
    a = p.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    captions = []
    for k, fn in FIGS.items():
        if not a.only or k in a.only:
            fn(Path(a.scores), out, captions)
    with open(out / 'captions.md', 'a') as f:
        f.write('\n'.join(captions) + '\n')


if __name__ == '__main__':
    main()
