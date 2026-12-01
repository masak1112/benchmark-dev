"""v5 copy of bing_itcz_figs_v4.py (baseline v2b: system key NEW = env AURORA_NEW, default ucs2s_v2b, drawn as "UC-S2S"). v4: UC-S2S SST-anomaly dropped; plain renamed UC-S2S; I03 = plain + FuXi. Original: Aurora ITCZ brief figures (exploratory): I01 Pacific rainfall profiles, I01b Atlantic, I01m Pacific MAM starts, I02 indices vs lead day,
I03 strip size vs SST / wind bias across starts. Figure rules of brief 2026-11-12_aurora_bing-figures-v2 (6.1 x 3.43 in, >= 12 pt,
labelled axes with units, <= 4 panels, no titles, fixed colours, no green). Reads the outputs of ``bing_itcz_analysis.py``.

    python figures/bing_itcz_figs.py --inp runs/bing/eval/itcz --out runs/bing/eval/v1.5/slides_itcz
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import os  # noqa: E402
from aurora_eval.sci import palette as PAL  # noqa: E402

NEW = os.environ.get('AURORA_NEW', 'ucs2s_v2b')
P4 = os.environ.get('V6_PLAIN', '1') == '1'       # 0 = v5 three-system path (blocking test)
SUF = '_4s' if P4 else ''
DASH = (0, (5, 2))

plt.rcParams.update({'font.size': 12, 'axes.labelsize': 13, 'xtick.labelsize': 12, 'ytick.labelsize': 12, 'legend.fontsize': 12,
                     'axes.titlesize': 13, 'axes.spines.top': False, 'axes.spines.right': False, 'savefig.dpi': 300})
FIG = (6.1, 3.43)
if P4:
    SYS = [(NEW, 'UC-S2S (fixed inputs)', PAL.CURRENT), ('ucs2s_plain', 'UC-S2S (old inputs)', PAL.OLD), ('fuxi', 'FuXi-S2S', PAL.FUXI),
           ('ifs', 'IFS reforecast', PAL.IFS)]
    ERA = PAL.ERA5
else:
    SYS = [(NEW, 'UC-S2S', PAL.CURRENT), ('fuxi', 'FuXi-S2S', PAL.FUXI), ('ifs', 'IFS', PAL.IFS)]      # v4: SST-anomaly dropped
    ERA = '0.5'
LS = lambda key: DASH if (P4 and key == 'ucs2s_plain') else '-'
WINS = ['day 1', 'week 2', 'weeks 3–4', 'weeks 5–6']


def check(fig, path):
    bad = []
    for ax in fig.axes:
        if not ax.get_visible() or not ax.has_data():
            continue
        if not ax.get_xlabel() and not getattr(ax, '_shared_xlabel', False):
            bad.append('xlabel missing')
        if not ax.get_ylabel() and not getattr(ax, '_shared_ylabel', False):
            bad.append('ylabel missing')
    for t in fig.findobj(matplotlib.text.Text):
        if t.get_text().strip() and t.get_visible() and t.get_fontsize() < 12:
            bad.append(f'font {t.get_fontsize()} "{t.get_text()[:20]}"')
    if fig._suptitle is not None:
        bad.append('suptitle')
    fig.savefig(path, dpi=300)
    from PIL import Image
    w, h = Image.open(path).size
    if abs(w - 1830) > 2 or abs(h - 1029) > 2:
        bad.append(f'size {w}x{h}')
    if path.stat().st_size >= 1e6:
        bad.append('file >= 1 MB')
    plt.close(fig)
    return bad


def lab(meta, key, short=False):
    m = meta[key]
    if key == 'ifs':
        pr = m['products']
        s = f"IFS, n = {pr.get('ifs_rf', 0)} refc. + {pr.get('ifs_rt', 0)} RT"
        return 'IFS' if short else s
    return dict((k, l) for k, l, _ in SYS)[key] + ('' if short else f", n = {m['n_starts']}")


def profiles(inp, meta, basin, season, path):
    P = defaultdict(dict)
    for r in csv.DictReader(open(inp / 'itcz_profiles.csv')):
        if r['basin'] == basin and r['season'] == season:
            P[(r['system'], r['window'])][float(r['lat'])] = (float(r['forecast']), float(r['era5']), int(r['n_starts']))
    fig, axs = plt.subplots(1, 4, figsize=FIG, sharey=True, constrained_layout=True)
    fig.get_layout_engine().set(w_pad=0.02, wspace=0.08)
    for i, (ax, wn) in enumerate(zip(axs, WINS)):
        era_drawn = False
        for key, _, col in SYS:
            d = P.get((key, wn))
            if not d:
                continue
            la = np.array(sorted(d))
            f = np.array([d[x][0] for x in la])
            o = np.array([d[x][1] for x in la])
            ax.plot(f, la, color=col, lw=1.8, ls=LS(key), label=lab(meta, key) if i == 0 else None)
            if key == NEW and not era_drawn:
                ax.plot(o, la, color=ERA, lw=2.6, ls='--')
                if i == 0:
                    j = int(np.nanargmax(o))
                    ax.annotate('ERA5', (o[j], la[j]), xytext=(4, 10), textcoords='offset points', color=ERA, fontsize=12)
                era_drawn = True
        ax.axhline(0, color='0.75', lw=0.8)
        ax.set_title(wn, fontsize=13)
        ax.set_xlabel('rain\n(mm/day)' if P4 else 'rain (mm/day)', fontsize=12)
        ax.set_ylim(-25, 25)
        if i:
            ax._shared_ylabel = True
    axs[0].set_ylabel('latitude (°N)')
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc='outside lower center', ncol=2, frameon=False, fontsize=12)
    return check(fig, path)


def indices(inp, meta, path):
    T = defaultdict(lambda: defaultdict(list))
    for r in csv.DictReader(open(inp / 'itcz_indices_by_lead.csv')):
        if r['season'] != 'all':
            continue
        for k in ('SI_pac', 'strip', 'SST_ct_bias', 'U850_ct_bias'):
            T[r['system']][k].append((int(r['lead']), float(r['ses' if False else k]) if r[k] not in ('', 'nan') else np.nan))
    panels = [('SI_pac', 'bias (mm/day)', 'SE-Pacific rain'), ('strip', 'bias (mm/day)', 'equator − flanks rain'),
              ('SST_ct_bias', 'bias (K)', 'cold-tongue SST'), ('U850_ct_bias', 'bias (m/s)', 'equatorial u850')]
    fig, axs = plt.subplots(2, 2, figsize=FIG, sharex=True, constrained_layout=True)
    for ax, (k, yl, hd) in zip(axs.ravel(), panels):
        for key, _, col in SYS:
            v = T.get(key, {}).get(k)
            if not v:
                continue
            x, y = np.array(v).T
            if np.isfinite(y).any():
                ax.plot(x, y, color=col, lw=1.6, ls=LS(key), label=lab(meta, key))
        ax.axhline(0, color='0.6', lw=0.8)
        ax.set_ylabel(yl, fontsize=12)
        ax.set_title(hd, fontsize=12, pad=2)
    for ax in axs[0]:
        ax._shared_xlabel = True
    for ax in axs[1]:
        ax.set_xlabel('lead (days)')
    h, l = axs[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc='outside lower center', ncol=2, frameon=False, fontsize=12)
    return check(fig, path)


def scatter(inp, meta, path):
    R = {(r['system'], r['y'], r['x']): r for r in csv.DictReader(open(inp / 'itcz_mechanism_r.csv'))}
    fig, axs = plt.subplots(1, 3, figsize=FIG, sharey=True, constrained_layout=True)
    xs = ('SST_jump_day1', 'SST_ct_bias_w34', 'U850_ct_bias_w34')
    xls = ('day-1 SST jump (K)', 'cold-tongue SST\nbias, wk 3–4 (K)', 'equatorial u850\nbias, wk 3–4 (m/s)')
    for key, name, col in SYS[:3 if P4 else 2]:
        z = np.load(inp / f'itcz_perstart_{key}.npz')
        strip34 = np.nanmean(z['strip'][:, 15:29], 1)
        vals = (z['SST_trop_bias'][:, 1] - z['SST_trop_bias'][:, 0], np.nanmean(z['SST_ct_bias'][:, 15:29], 1),
                np.nanmean(z['U850_ct_bias'][:, 15:29], 1))
        for i, (ax, x, xn) in enumerate(zip(axs, vals, xs)):
            ax.scatter(x, strip34, s=8, color=col, alpha=0.55 if key == NEW else 0.45, marker='x' if (P4 and key == 'ucs2s_plain') else 'o', lw=(0.9 if (P4 and key == 'ucs2s_plain') else 0), label=f"{name}, n = {meta[key]['n_starts']}" if i == 0 else None)
            r = R.get((key, 'strip_w34', xn))
            if r:
                ax.text(0.04, 0.96 - 0.11 * [k for k, _, _ in SYS].index(key) * (key != NEW), f"r = {float(r['r']):.2f}", transform=ax.transAxes, ha='left', va='top', fontsize=12, color=col, bbox=dict(fc='white', ec='none', alpha=0.8, pad=0.5) if P4 else None)
    for i, ax in enumerate(axs):
        ax.set_xlabel(xls[i], fontsize=12)
        ax.axhline(0, color='0.6', lw=0.8)
        if i:
            ax._shared_ylabel = True
    axs[0].set_ylabel('equator − flanks rain\nbias, wk 3–4 (mm/day)', fontsize=12)
    from matplotlib.lines import Line2D
    h = [Line2D([], [], marker='x' if (P4 and key == 'ucs2s_plain') else 'o', ls='', color=col, ms=6, label=f"{name}, n = {meta[key]['n_starts']}") for key, name, col in SYS[:3 if P4 else 2]]
    fig.legend(handles=h, loc='outside upper center', ncol=2, frameon=False, fontsize=12)
    return check(fig, path)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--inp', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--tag', default='')
    a = p.parse_args(argv)
    inp, out = Path(a.inp), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    meta = json.loads((inp / 'itcz_meta.json').read_text())
    res = {}
    res['I01'] = profiles(inp, meta, 'pacific', 'all', out / f'I01{SUF}_rain_profiles_pacific.png')
    res['I01m'] = profiles(inp, meta, 'pacific', 'MAM', out / f'I01m{SUF}_rain_profiles_pacific_MAM.png')
    res['I01b'] = profiles(inp, meta, 'atlantic', 'all', out / f'I01b{SUF}_rain_profiles_atlantic.png')
    res['I02'] = indices(inp, meta, out / f'I02{SUF}_itcz_indices_by_lead.png')
    res['I03'] = scatter(inp, meta, out / f'I03{SUF}_strip_vs_sst_wind_bias.png')
    (out / f'checks_itcz{SUF}.json').write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
    if any(res.values()):
        raise SystemExit('figure checks failed')


if __name__ == '__main__':
    main()
