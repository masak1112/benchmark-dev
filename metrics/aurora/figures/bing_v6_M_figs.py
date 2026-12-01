"""v6 M figures (login node, from work_M/res.pkl written by bing_v6_M_analysis.py all). IDs: M10 summary; M11-M16 rainfall CRPSS / ACC /
bias vs week per region; M21-M26 weeks 3-4 bias maps (4 systems); M31-M36 t2m and u850 CRPSS weeks 3-4 / 5-6."""
import sys as _sys, pathlib as _pl
_A = next(q for q in _pl.Path(__file__).resolve().parents if (q / 'aurora_eval').is_dir())
_sys.path[:0] = [str(_A)] + [str(_A / d) for d in ('scripts', 'figures', 'figures/earlier_sets', 'figures/archive')]
import os
import pickle
import sys
from pathlib import Path

import numpy as np  # noqa: E402

import bing_slides_v2_A as V2  # noqa: E402
import bing_v6_M_lib as L  # noqa: E402
from aurora_eval.sci import palette as PAL  # noqa: E402

V6 = L.R / 'runs/bing/eval/v1.5/slides_v6'
V2.OUT = V6
res = pickle.load(open(V6 / 'work_M/res.pkl', 'rb'))
SY = L.SYSTEMS
SHORT = {'sasia': 'S Asia', 'easia': 'E Asia', 'wafr': 'W Africa', 'namer': 'N Amer.', 'ausmar': 'Aus–Mar.', 'samer': 'S Amer.'}
FID = {'sasia': 1, 'easia': 2, 'wafr': 3, 'namer': 4, 'ausmar': 5, 'samer': 6}
LS = {'ucs2s_v2b': '-', 'ucs2s_plain': '--', 'fuxi': '-', 'ifs_rf': '-'}
MK = {'ucs2s_v2b': 'o', 'ucs2s_plain': 's', 'fuxi': '^', 'ifs_rf': 'D'}
WN = ['w1', 'w2', 'w3', 'w4', 'w5', 'w6']
NOTE = {}


def nrange(tag, rn, field, wins):
    ns = [res[tag][(rn, field, w, 'ucs2s_v2b')]['n'] if tag == 'sys' else res[tag][(rn, w, 'ucs2s_v2b')]['n'] for w in wins]
    return str(min(ns)) if min(ns) == max(ns) else f'{min(ns)}–{max(ns)}'


def legend(fig, ax_handles_from, ncol=2, y=1.0):
    h, l = ax_handles_from.get_legend_handles_labels()
    fig.legend(h, l, loc='upper center', ncol=ncol, frameon=False, bbox_to_anchor=(0.5, y), columnspacing=1.0, handlelength=1.8)


def lines(ax, tag, rn, field, key, ylabel, xlabel_n):
    off = np.linspace(-0.12, 0.12, 4)
    for k, s in enumerate(SY):
        v = np.array([res[tag][(rn, field, w, s)]['value'] if tag == 'sys' else res[tag][(rn, w, s)]['value'] for w in WN])
        lo = np.array([res[tag][(rn, field, w, s)]['lo'] if tag == 'sys' else res[tag][(rn, w, s)]['lo'] for w in WN])
        hi = np.array([res[tag][(rn, field, w, s)]['hi'] if tag == 'sys' else res[tag][(rn, w, s)]['hi'] for w in WN])
        x = np.arange(1, 7) + off[k]
        ax.errorbar(x, v, yerr=[v - lo, hi - v], color=L.COLOR[s], ls=LS[s], marker=MK[s], ms=3, lw=1.3, elinewidth=0.8, capsize=0,
                    label=L.LABEL[s])
    ax.set_xticks(range(1, 7))
    ax.set_xlabel(xlabel_n)
    ax.set_ylabel(ylabel)


def fig_skill(rn):
    p, fig = V2.new_fig()
    axs = fig.subplots(1, 3)
    n = nrange('sys', rn, 'tp24', WN)
    lines(axs[0], 'sys', rn, 'tp24', None, 'rain CRPSS', f'week (n={n})')
    lines(axs[1], 'acc', rn, None, None, 'rain ACC', f'week (n={n})')
    bias = {}
    lines(axs[2], 'bias', rn, None, None, 'rain bias (mm/day)', f'week (n={n})')
    for a in axs[:2]:
        pass
    axs[0].axhline(0, color='#b0b0b0', lw=0.8, zorder=0)
    axs[2].axhline(0, color='#b0b0b0', lw=0.8, zorder=0)
    axs[1].axhline(0, color='#b0b0b0', lw=0.8, zorder=0)
    for a in axs:
        a.margins(x=0.05)
    legend(fig, axs[0], 2, 1.01)
    fig.subplots_adjust(left=0.115, right=0.995, bottom=0.2, top=0.8, wspace=0.62)
    return p, fig


def pick_vlim(rn):
    m = np.concatenate([np.abs(res['biasmap'][(rn, s)]['map']).ravel() for s in SY])
    v = np.nanpercentile(m, 98)
    step = 0.5 if v < 3 else 1.0 if v < 6 else 2.0
    return max(step, np.ceil(v / step) * step)


def lsm_pad(rn):
    s, n, w, e = L.REGIONS[rn][:4]
    la, lo, lons = L.pad_index(s, n, w, e)
    m = np.load(L.R / 'data/era5_bing_1p5/lsm.npy')
    return L.LAT[la], lons, m[la][:, lo]


def fig_maps(rn):
    p, fig = V2.new_fig()
    axs = fig.subplots(2, 2, sharex=True, sharey=True)
    vm = pick_vlim(rn)
    s_, n_, w_, e_ = L.REGIONS[rn][:4]
    lat, lon, lsm = lsm_pad(rn)
    for ax, s in zip(axs.ravel(), SY):
        d = res['biasmap'][(rn, s)]
        im = ax.pcolormesh(d['lon'], d['lat'], d['map'], cmap='RdBu', vmin=-vm, vmax=vm, shading='nearest', rasterized=True)
        ax.contour(lon, lat, lsm, levels=[0.5], colors='#404040', linewidths=0.6)
        ax.plot([w_, e_, e_, w_, w_], [s_, s_, n_, n_, s_], color='k', lw=1.2, ls='--')
        ax.set_title(L.LABEL[s], fontsize=12, pad=2)
        ax.set_aspect('auto')
    cax = fig.add_axes([0.835, 0.2, 0.025, 0.73])
    cb = fig.colorbar(im, cax=cax)
    cb.set_label('bias (mm/day)')
    V2.role(cax, 'cbar')
    n = nrange('bias', rn, None, ['w34'])
    fig.supxlabel(f'longitude (°E; negative = °W), n = {n} starts', fontsize=13, y=0.0)
    fig.supylabel('latitude (°N)', fontsize=13, x=0.01)
    for a in axs[0]:
        a.tick_params(labelbottom=False)
    for a in axs[:, 1]:
        a.tick_params(labelleft=False)
    for a in axs.ravel():
        a.locator_params(nbins=3)
    fig.subplots_adjust(left=0.13, right=0.80, bottom=0.2, top=0.93, hspace=0.3, wspace=0.08)
    return p, fig


def fig_t2m_u850(rn):
    p, fig = V2.new_fig()
    ax = fig.subplots(1, 1)
    groups = [('t2m', 'w34'), ('t2m', 'w56'), ('u850', 'w34'), ('u850', 'w56')]
    wid = 0.2
    for k, s in enumerate(SY):
        v = np.array([res['sys'][(rn, f, w, s)]['value'] for f, w in groups])
        lo = np.array([res['sys'][(rn, f, w, s)]['lo'] for f, w in groups])
        hi = np.array([res['sys'][(rn, f, w, s)]['hi'] for f, w in groups])
        x = np.arange(4) + (k - 1.5) * wid
        ax.bar(x, v, wid * 0.92, color=L.COLOR[s], hatch='///' if s == 'ucs2s_plain' else None, edgecolor='white' if s != 'ucs2s_plain' else PAL.CURRENT,
               lw=0.4, label=L.LABEL[s])
        ax.errorbar(x, v, yerr=[v - lo, hi - v], fmt='none', ecolor='#555555', elinewidth=0.8, capsize=0)
    ax.axhline(0, color='#555555', lw=0.8)
    ax.set_xticks(range(4))
    ax.set_xticklabels(['t2m\nweeks 3–4', 't2m\nweeks 5–6', 'u850\nweeks 3–4', 'u850\nweeks 5–6'])
    n = res['sys'][(rn, 't2m', 'w34', 'ucs2s_v2b')]['n']
    n2 = res['sys'][(rn, 'u850', 'w56', 'ucs2s_v2b')]['n']
    ax.set_ylabel('CRPSS (trend-adj. clim.)')
    ax.set_xlabel(f'field and lead window (n = {n} starts)' if n == n2 else f'field and lead window (n = {n}–{n2} starts)')
    legend(fig, ax, 2, 1.01)
    fig.subplots_adjust(left=0.13, right=0.99, bottom=0.25, top=0.79)
    return p, fig


def gcell(g, d):
    return {'robust': 'R', 'suggestive': 'S', 'noise': 'N'}[g]


def fig_summary():
    import matplotlib.patches as mp
    p, fig = V2.new_fig()
    ax = fig.add_axes([0.13, 0.50, 0.865, 0.27])
    regs = list(L.REGIONS)
    wid = 0.2
    for k, s in enumerate(SY):
        v = np.array([res['sys'][(r, 'tp24', 'w34', s)]['value'] for r in regs])
        lo = np.array([res['sys'][(r, 'tp24', 'w34', s)]['lo'] for r in regs])
        hi = np.array([res['sys'][(r, 'tp24', 'w34', s)]['hi'] for r in regs])
        x = np.arange(6) + (k - 1.5) * wid
        ax.bar(x, v, wid * 0.92, color=L.COLOR[s], hatch='///' if s == 'ucs2s_plain' else None,
               edgecolor='white' if s != 'ucs2s_plain' else PAL.CURRENT, lw=0.4, label=L.LABEL[s])
        ax.errorbar(x, v, yerr=[v - lo, hi - v], fmt='none', ecolor='#555555', elinewidth=0.8, capsize=0)
    ax.axhline(0, color='#555555', lw=0.8)
    ax.set_xlim(-0.5, 5.5)
    ax.set_xticks([])
    ax.set_ylabel('rain CRPSS')
    h, l = ax.get_legend_handles_labels()
    fig.legend(h, l, loc='upper center', ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.0), columnspacing=1.0, handlelength=1.5)
    fig.text(0.5, 0.795, 'weeks 3–4; grades of fixed − other: R robust, S suggestive, N noise, † capped', ha='center', va='bottom', fontsize=12)
    ax2 = fig.add_axes([0.13, 0.20, 0.865, 0.26])
    rows = [('ifs_rf', 'vs IFS'), ('fuxi', 'vs FuXi'), ('ucs2s_plain', 'vs old')]
    for i, (o, lab) in enumerate(rows):
        for j, r in enumerate(regs):
            d = res['pair'][(r, o)]
            g = d['grade']
            better = d['diff'] > 0
            col = {'robust': ('#2166ac' if better else '#b2182b'), 'suggestive': ('#92c5de' if better else '#f4a582'),
                   'noise': '#f0f0f0'}[g]
            ax2.add_patch(mp.Rectangle((j - 0.5, i - 0.5), 1, 1, fc=col, ec='white', lw=1.5))
            txt = f"{d['diff'] * 100:+.1f} {gcell(g, d)}{'†' if d['capped'] and d['grade_rule'] != 'noise' else ''}"
            ax2.text(j, i, txt, ha='center', va='center', fontsize=12, color='white' if g == 'robust' else 'black')
    ax2.set_xlim(-0.5, 5.5)
    ax2.set_ylim(2.5, -0.5)
    ax2.set_yticks(range(3))
    ax2.set_yticklabels([r[1] for r in rows])
    ax2.set_xticks(range(6))
    ax2.set_xticklabels([f'{SHORT[r]}\n{res["n"][r]["ifs_common_w34"]}' for r in regs])
    ax2.tick_params(length=0)
    for sp in ax2.spines.values():
        sp.set_visible(False)
    ax2.set_xlabel('region and n starts (IFS-common)', fontsize=12, labelpad=1)
    ax2.set_ylabel('Δ×100', fontsize=12, labelpad=1)
    V2.role(ax2, 'plot')
    ax.set_ylabel('rain CRPSS', labelpad=1)
    return p, fig


def fmt(x, d=3):
    return f'{x:+.{d}f}'


def main():
    caps = {}
    nums = []
    figs = []
    for rn, i in FID.items():
        lab = L.REGIONS[rn][5]
        n_all, n_sys = res['n'][rn]['all7'], res['n'][rn]['ifs_common_w34']
        for fid, name, fn in ((f'M1{i}', f'{rn}_rain_skill', fig_skill), (f'M2{i}', f'{rn}_rain_bias_maps_w34', fig_maps),
                              (f'M3{i}', f'{rn}_t2m_u850_crpss', fig_t2m_u850)):
            p, fig = fn(rn)
            V2.save(fig, fid, name)
            figs.append((fid, name, rn))
    p, fig = fig_summary()
    V2.save(fig, 'M10', 'monsoon_summary')
    pickle.dump(V2.CHECKS, open(V6 / 'work_M/checks.pkl', 'wb'))


if __name__ == '__main__':
    main()
