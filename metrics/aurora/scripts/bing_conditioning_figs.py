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
                    ax.text(x, hi, 'R', ha='center', va='bottom', fontsize=12, fontweight='bold')
        ax.axhline(0, color=PAL.GREY, lw=1)
        ax.set_xticks(range(len(fields)))
        ax.set_xticklabels([FIELD_LABEL[f] for f in fields], rotation=45, ha='right')
        ax.set_title(region, fontsize=13)
    axs[0].set_ylabel('CRPSS gain vs plain\n(weeks 3–4; > 0 = better)')
    axs[0].plot([], [], 'ko', label='SST-anomaly − plain')
    axs[0].plot([], [], 'ks', mfc='white', label='multi-condition − plain')
    axs[0].legend(loc='best', frameon=False, fontsize=11)
    fig.tight_layout()
    save(fig, out, 'H1_headline', 'Pre-registered headline: weeks-3–4 CRPSS gain over the plain model (fixed inputs), drift-corrected, versus the trend-adjusted climatology, paired per start on the 201 subset starts, members 0–10; bars = 95 % moving-block bootstrap (blocks of 2 starts, 1,000 draws); filled marker with R = robust (CI excludes 0 and same sign in 2019–24 and 2025–26), open = exploratory.', captions)


FIGS = {'H1': fig_headline}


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
