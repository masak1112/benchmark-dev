"""v6 figures, family A: four-system versions (suffix ``_4s``) and weeks-5-6 versions (``_4s_w56``) of the v5 A-family figures
(code: bing_slides_v5_A.py, same style helpers of bing_slides_v2_A.py).  Systems: UC-S2S (fixed inputs) = ucs2s_v2b, UC-S2S (old inputs) =
ucs2s_plain, FuXi-S2S, IFS reforecast (11 members), all on the IFS-reforecast common starts (n = 307; OLR 185) unless stated.

    python bing_slides_v6_A.py [IDs]           # A03 A04 A07 A09 A02 A08 A08old A06 FIX6 (all by default)
Blocking test: ``BING_V6_BLOCK=1 python bing_slides_v6_A.py ...`` runs the same code with the three v5 systems, v5 labels/tables, window w34
and writes v5-named files to slides_v6/blocking_test_A/figs (compared pixel-wise with slides_v5 by bing_v6_A_check.py).
"""
from __future__ import annotations
import sys as _sys, pathlib as _pl
_A = next(q for q in _pl.Path(__file__).resolve().parents if (q / 'aurora_eval').is_dir())
_sys.path[:0] = [str(_A)] + [str(_A / d) for d in ('scripts', 'figures', 'figures/earlier_sets', 'figures/archive')]

import csv
import json
import os
import sys
from pathlib import Path

import numpy as np  # noqa: E402

import bing_slides_v5_A as V5  # noqa: E402  (imports v5 config; env BING_V5_SYS default = ucs2s_v2b)
import bing_slides_v2_A as V2  # noqa: E402
import bing_v5_cfg as CFG  # noqa: E402
from bing_slides_v2_A import FS_LABEL, FS_PANEL, FS_TICK, FIGSIZE, GREY, System, caption, fnum, new_fig, rows, save  # noqa: E402
from aurora_eval.sci import palette as PAL  # noqa: E402

BLOCK = os.environ.get('BING_V6_BLOCK') == '1'
V6 = CFG.V15 / 'slides_v6'
WK6 = V6 / 'work_A'
T4 = WK6 / 'tables_4s'
OUT = V6 / 'blocking_test_A/figs' if BLOCK else V6
V2.OUT = OUT
FIX = System('ucs2s_v2b', 'UC-S2S (fixed inputs)', 'UC-S2S fixed', PAL.CURRENT)
OLD = System('ucs2s_plain', 'UC-S2S (old inputs)', 'UC-S2S old', PAL.OLD)
FUXI = V5.FUXI
IFS = System('ifs_rf', 'IFS reforecast', 'IFS reforecast', PAL.IFS)
if BLOCK:
    S_ALL = [V5.PLAIN, V5.FUXI, V5.IFS]
else:
    S_ALL = [FIX, OLD, FUXI, IFS]
V2.SYS.clear()
V2.SYS.update({s.key: s for s in (FIX, OLD, FUXI, IFS)})
V2.SYS['ucs2s_v2b'] = S_ALL[0]
if BLOCK:
    V2.SYS['ifs_rf'] = V5.IFS
V2.LW = {}
WL = {'w34': '3–4', 'w56': '5–6'}
FNAME, RNAME, REFLAB = V2.FNAME, V2.RNAME, V2.REFLAB
NUMBERS = []          # (section, text) lines for numbers_v6_A.md
OLD_HATCH = '////'


def T(name):
    return _T(name, BLOCK)


@__import__('functools').lru_cache(maxsize=None)
def _T(name, block):
    if block:
        return rows(CFG.TABLES / f'{name}.csv')
    return rows(T4 / f'{name}_4s.csv')


def sysrow(sy, field, window, region, metric, ref):
    r = [x for x in T('system_common') if x['system'] == sy and x['field'] == field and x['window'] == window
         and x['region'] == region and x['metric'] == metric and x['reference'] == ref]
    return r[0] if r else None


def nstarts(field, window='w34'):
    r = sysrow('ucs2s_v2b', field, window, 'global', 'crpss', 'trend')
    return int(r['n_starts']) if r else 0


def is_old(s):
    return s.key == 'ucs2s_plain' and not BLOCK


def bar(ax, x, v, w, s, horizontal=False, **kw):
    kws = dict(color=s.color)
    if is_old(s):
        kws.update(hatch=OLD_HATCH, edgecolor='white', linewidth=0)
    kws.update(kw)
    return ax.barh(x, v, w, **kws) if horizontal else ax.bar(x, v, w, **kws)


def legend(f, systems, kind='line', y=1.015, x=0.56):
    import matplotlib.lines as ml
    import matplotlib.patches as mp
    if kind == 'line':
        hs = [ml.Line2D([], [], color=s.color, lw=2, ls='--' if is_old(s) else '-', marker='o', ms=3.5, label=s.label) for s in systems]
    else:
        hs = [mp.Patch(facecolor=s.color, edgecolor='white', hatch=OLD_HATCH, label=s.label, lw=0) if is_old(s) else mp.Patch(color=s.color, label=s.label)
              for s in systems]
    kw = {} if BLOCK else dict(handlelength=2.4)
    f.legend(handles=hs, loc='upper center', ncol=2 if len(hs) > 3 else len(hs), frameon=False, bbox_to_anchor=(x, y), fontsize=FS_TICK,
             columnspacing=1.2, **kw)


def fid_name(base, suffix_win):
    """(fid, name-prefix): v5 names in the blocking test, ``<ID>_4s[_w56]`` otherwise."""
    if BLOCK:
        return base, ''
    return f'{base}_4s' + ('_w56' if suffix_win == 'w56' else ''), ''


def ptxt(s, r):
    return f"{s.short} {fnum(r['value']):.3f} ({fnum(r['ci_lo']):.3f}…{fnum(r['ci_hi']):.3f})"


# ============================================================== A03
def fig_A03(field='t2m', win='w34'):
    S = [s for s in S_ALL if sysrow(s.key, field, 'w34', 'global', 'crpss', 'trend')]
    fid, _ = fid_name('A03', win)
    p, f = new_fig()
    gs = f.add_gridspec(2, 2, left=0.135, right=0.985, top=0.72, bottom=0.165, hspace=0.12, wspace=0.10)
    x = np.arange(1, 7)
    axs = {}
    for i, rn in enumerate(('global', 'tropics')):
        for j, ref in enumerate(('fixed', 'trend')):
            ax = f.add_subplot(gs[i, j], sharey=axs.get((0, 0)), sharex=axs.get((0, 0)))
            axs[(i, j)] = ax
            ax.axhline(0, color=GREY, lw=0.8)
            if not BLOCK:
                lo_, hi_ = (4.5, 6.5) if win == 'w56' else (2.5, 4.5)
                ax.axvspan(lo_, hi_, color='#000000', alpha=0.07, lw=0)
            for z, s in enumerate(S):
                rr = [sysrow(s.key, field, f'w{k}', rn, 'crpss', ref) for k in x]
                v = np.array([fnum(r['value']) for r in rr])
                lo = np.array([fnum(r['ci_lo']) for r in rr])
                hi = np.array([fnum(r['ci_hi']) for r in rr])
                ax.fill_between(x, lo, hi, color=s.color, alpha=0.18, lw=0)
                ax.plot(x, v, '-o', color=s.color, lw=1.7, ms=3.5, zorder=10 - z, ls='--' if is_old(s) else '-')
            ax.text(0.97, 0.93, f'{RNAME[rn]}, n = {nstarts(field)}', transform=ax.transAxes, ha='right', va='top', fontsize=FS_PANEL)
            if i == 0:
                ax.set_title(f'vs {REFLAB[ref]}', fontsize=FS_PANEL)
                ax.tick_params(labelbottom=False)
            else:
                ax.set_xlabel('lead (weeks)')
            if j == 1:
                ax.tick_params(labelleft=False)
            ax.set_xticks(x)
            ax.grid(axis='y', color='#e6e6e6', lw=0.6)
    axs[(0, 0)].set_ylim(-0.1, 0.8)
    axs[(0, 0)].set_yticks([0, 0.2, 0.4, 0.6])
    f.supylabel('CRPSS (0 = climatology)', fontsize=FS_LABEL, x=0.005)
    legend(f, S)
    save(f, fid, f'crpss_by_week_{field}')
    n = nstarts(field)
    wn = WL[win]
    wsel = win

    def cell(s, rn):
        r = sysrow(s.key, field, wsel, rn, 'crpss', 'trend')
        return ptxt(s, r)
    NUMBERS.append((fid, f'CRPSS vs trend-adj. clim., weeks {wn}, {FNAME[field]}, n = {n}; value (95 % CI) from system_common_4s.csv rows window {wsel}'))
    for rn in ('global', 'tropics'):
        NUMBERS.append((fid, f'{rn}: ' + ', '.join(cell(s, rn) for s in S)))
    cap = (f"{FNAME[field]} CRPSS of weekly means by lead week (lines, weeks 1…6; shaded band = weeks {wn}), {len(S)} systems on the IFS-reforecast common "
           f"starts (2019–24, n = {n}; IFS = reforecast model version 2025, 11 members; UC-S2S and FuXi-S2S 30 members; drift-corrected; band around each line = 95 % "
           f"block-bootstrap CI) · weeks {wn} (14-day mean) vs trend-adj. clim., globe: " + ', '.join(cell(s, 'global') for s in S) + '; tropics: ' +
           ', '.join(cell(s, 'tropics') for s in S) + ' · exploratory · `' + str(T4 if not BLOCK else CFG.TABLES) + '/system_common*.csv`')
    caption(fid, cap)


# ============================================================== A04
def fig_A04(field='t2m', fid0='A04a', win='w34'):
    S = S_ALL
    B = T('bss_common')
    n = nstarts(field)
    fid, _ = fid_name(fid0, win)
    p, f = new_fig()
    gs = f.add_gridspec(1, 2, left=0.165, right=0.965, top=0.72, bottom=0.265, wspace=0.09)
    lo_w, hi_w = ('cold', 'warm') if field == 't2m' else ('dry', 'wet')
    cats = [('rpss', None, 'RPSS\nterciles'), ('bss', 'lo', f'BSS\n{lo_w}\n10 %'), ('bss', 'hi', f'BSS\n{hi_w}\n10 %')]
    out = {}
    bw = 0.8 / len(S)
    ax0 = None
    for j, ref in enumerate(('fixed', 'trend')):
        ax = f.add_subplot(gs[0, j], sharey=ax0)
        ax0 = ax0 or ax
        ax.axhline(0, color=GREY, lw=0.8)
        for ci_, (m, ev, lab) in enumerate(cats):
            for k, s in enumerate(S):
                if m == 'rpss':
                    r = sysrow(s.key, field, win, 'global', 'rpss', ref)
                    v, lo, hi = (fnum(r['value']), fnum(r['ci_lo']), fnum(r['ci_hi'])) if r else (np.nan,) * 3
                else:
                    r = [r for r in B if r['system'] == s.key and r['field'] == field and r['window'] == win and r['reference'] == ref
                         and r['region'] == 'global' and r['event'] == ev]
                    v, lo, hi = (fnum(r[0]['bss_d']), fnum(r[0]['ci_lo']), fnum(r[0]['ci_hi'])) if r else (np.nan,) * 3
                xx = 1.2 * ci_ + (k - (len(S) - 1) / 2) * bw
                if np.isfinite(v):
                    bar(ax, xx, v, bw * 0.92, s)
                    ax.errorbar(xx, v, [[v - lo], [hi - v]], color=GREY if s.color == '#000000' else 'k', lw=1.0, capsize=2)
                out[(s.key, ref, m, ev)] = (v, lo, hi)
        ax.set_xticks([0, 1.2, 2.4])
        ax.set_xticklabels([c[2] for c in cats], linespacing=0.95)
        ax.set_title(f'vs {REFLAB[ref]}', fontsize=FS_PANEL)
        ax.set_xlabel(f'weeks {WL[win]}, globe, n = {n}', labelpad=1)
        if j == 0:
            ax.set_ylabel(f'{FNAME[field]} skill score\n(0 = climatology)', linespacing=1.0)
        else:
            ax.tick_params(labelleft=False)
        ax.grid(axis='y', color='#e6e6e6', lw=0.6)
    legend(f, S, kind='patch')
    save(f, fid, f'rpss_bss_{win}_{FNAME[field]}' if BLOCK else f'rpss_bss_{FNAME[field]}')

    def tx(m, ev, ref):
        return ', '.join(f'{s.short} {out[(s.key, ref, m, ev)][0]:.3f} ({out[(s.key, ref, m, ev)][1]:.3f}…{out[(s.key, ref, m, ev)][2]:.3f})'
                         for s in S)
    for ref in ('trend', 'fixed'):
        for m, ev, lab in (('rpss', None, 'RPSS terciles'), ('bss', 'hi', f'BSS > 90th pct'), ('bss', 'lo', 'BSS < 10th pct')):
            NUMBERS.append((fid, f"{FNAME[field]} weeks {WL[win]} globe, ref {ref}, {lab}: {tx(m, ev, ref)} (n = {n})"))
    caption(fid, f"Weeks {WL[win]} global {FNAME[field]} tercile RPSS and 10th/90th-percentile BSS (Weigel-debiased, drift-corrected, both refs, 95 % CI) on the "
            f"IFS-reforecast common starts (2019–24, n = {n}; IFS = reforecast, model version 2025, 11 members; UC-S2S and FuXi-S2S 30 members; "
            f"x labels: '{lo_w} 10 %' = event below the 10th percentile, '{hi_w} 10 %' = above the 90th) · vs trend-adj. clim.: RPSS "
            f"{tx('rpss', None, 'trend')}; BSS > 90th pct {tx('bss', 'hi', 'trend')}; BSS < 10th pct {tx('bss', 'lo', 'trend')}; vs 1991–2020 clim.: BSS > 90th pct "
            f"{tx('bss', 'hi', 'fixed')}; BSS < 10th pct {tx('bss', 'lo', 'fixed')} (event edges = q10/q90 of each system's own ERA5 reference ensemble; same edges/BSS code "
            f"for all systems) · exploratory · `{T4}/system_common_4s.csv` (RPSS), `{T4}/bss_common_4s.csv` (BSS)")


# ============================================================== A07 land / ocean
def fig_A07(win='w34'):
    L = [r for r in (T('landocean_common') if BLOCK else T('landocean_common')) if r['window'] == win]
    S = [s for s in S_ALL if any(r['system'] == s.key for r in L)]
    fid, _ = fid_name('A07', win)
    flds = ['t2m', 'tp24', 'z500']
    regs = [('global', 'land', 'globe, land'), ('global', 'ocean', 'globe, ocean'), ('tropics', 'land', 'tropics, land'),
            ('tropics', 'ocean', 'tropics, ocean'), ('nh_extratropics', 'land', '20–90°N, land'),
            ('nh_extratropics', 'ocean', '20–90°N, ocean'), ('sh_extratropics', 'land', '20–90°S, land'),
            ('sh_extratropics', 'ocean', '20–90°S, ocean'), ('conus', 'land', 'CONUS, land')]
    p, f = new_fig()
    gs = f.add_gridspec(1, 3, left=0.275, right=0.975, top=0.76, bottom=0.15, wspace=0.16)
    bh = 0.84 / len(S)
    g = {}
    ax0 = None
    for i, fl in enumerate(flds):
        ax = f.add_subplot(gs[0, i], sharey=ax0)
        ax0 = ax0 or ax
        ax.axvline(0, color=GREY, lw=0.8)
        for yy, (rn, sf, _) in enumerate(regs):
            for k, s in enumerate(S):
                r = [r for r in L if r['system'] == s.key and r['field'] == fl and r['reference'] == 'trend' and r['region'] == rn
                     and r['surface'] == sf]
                if not r:
                    continue
                v, lo, hi = fnum(r[0]['crpss']), fnum(r[0]['ci_lo']), fnum(r[0]['ci_hi'])
                y = yy + (k - (len(S) - 1) / 2) * bh
                bar(ax, y, v, bh * 0.92, s, horizontal=True)
                ax.errorbar(v, y, xerr=[[v - lo], [hi - v]], color=GREY if s.color == '#000000' else 'k', lw=0.7, capsize=1.2)
                g[(s.key, fl, rn, sf)] = (v, lo, hi, r[0]['n_starts'])
            if yy in (1, 3, 5, 7):
                ax.axhline(yy + 0.5, color='#d0d0d0', lw=0.6)
        ax.set_ylim(len(regs) - 0.5, -0.5)
        ax.set_yticks(range(len(regs)))
        if i == 0:
            ax.set_yticklabels([t for _, _, t in regs], fontsize=FS_TICK)
            ax.set_ylabel('region, surface', labelpad=1)
        else:
            ax.tick_params(labelleft=False)
        ax.tick_params(axis='y', length=0)
        ax.set_title(FNAME[fl], fontsize=FS_PANEL)
        ax.grid(axis='x', color='#e6e6e6', lw=0.6)
        ax.margins(x=0.08)
        tk = {'t2m': [0, 0.2], 'tp24': [-0.1, 0], 'z500': [0, 0.2]}[fl]
        ax.set_xticks(tk)
        ax.set_xticklabels([f'{t:g}'.replace('-', '−') for t in tk])
    f.supxlabel(f'CRPSS, weeks {WL[win]} (0 = trend-adj. clim.); n = 307', fontsize=FS_LABEL, x=0.6, y=0.005)
    legend(f, S, kind='patch', x=0.6)
    save(f, fid, 'land_ocean_crpss_w34' if BLOCK else 'land_ocean_crpss')
    n = g[('ifs_rf', 't2m', 'global', 'land')][3]
    for fl in flds:
        for rn, sf, lab in regs:
            NUMBERS.append((fid, f'{FNAME[fl]} {lab} weeks {WL[win]} (n = {n}): ' + ', '.join(
                f"{s.short} {g[(s.key, fl, rn, sf)][0]:+.3f} ({g[(s.key, fl, rn, sf)][1]:+.3f}…{g[(s.key, fl, rn, sf)][2]:+.3f})" for s in S if (s.key, fl, rn, sf) in g)))
    caption(fid, f"Weeks {WL[win]} CRPSS vs trend-adjusted climatology over land and ocean per region, t2m / rainfall / z500, {len(S)} systems on the IFS-reforecast "
            f"common starts (2019–24, n = {n}; IFS reforecast 11 members, AI systems 30) · t2m globe land / ocean: " +
            ', '.join(f"{s.short} {g[(s.key, 't2m', 'global', 'land')][0]:+.3f} / {g[(s.key, 't2m', 'global', 'ocean')][0]:+.3f}" for s in S) +
            '; rainfall globe land / ocean: ' + ', '.join(f"{s.short} {g[(s.key, 'tp24', 'global', 'land')][0]:+.3f} / {g[(s.key, 'tp24', 'global', 'ocean')][0]:+.3f}" for s in S) +
            f" · exploratory · `{T4}/landocean_common_4s.csv`")


# ============================================================== A09 summary bars
def fig_A09(win='w34'):
    S = S_ALL
    flds = ['t2m', 'tp24', 'z500', 'sst', 'olr', 'u850']
    fid, _ = fid_name('A09', win)
    p, f = new_fig()
    gs = f.add_gridspec(1, 2, left=0.115, right=0.99, top=0.76, bottom=0.215, wspace=0.07)
    bw = 0.84 / len(S)
    vals = {}
    ax0 = None
    for j, rn in enumerate(('global', 'tropics')):
        ax = f.add_subplot(gs[0, j], sharey=ax0)
        ax0 = ax0 or ax
        ax.axhline(0, color=GREY, lw=0.8)
        for i, fl in enumerate(flds):
            for k, s in enumerate(S):
                r = sysrow(s.key, fl, win, rn, 'crpss', 'trend')
                if not r:
                    continue
                v, lo, hi = fnum(r['value']), fnum(r['ci_lo']), fnum(r['ci_hi'])
                xx = i + (k - (len(S) - 1) / 2) * bw
                bar(ax, xx, v, bw * 0.92, s)
                ax.errorbar(xx, v, [[v - lo], [hi - v]], color=GREY if s.color == '#000000' else 'k', lw=0.9, capsize=1.5)
                vals[(s.key, fl, rn)] = (v, lo, hi, int(r['n_starts']))
        ax.set_xticks(range(len(flds)))
        ax.set_xticklabels(['t2m', 'rain', 'z500', 'SST', 'OLR', 'u850'])
        ax.set_title(RNAME[rn], fontsize=FS_PANEL)
        ax.set_xlabel('field; n = 307 (OLR 185)', labelpad=1)
        if j == 0:
            ax.set_ylabel(f'CRPSS, weeks {WL[win]}\n(0 = trend-adj. clim.)', linespacing=1.0)
        else:
            ax.tick_params(labelleft=False)
        ax.grid(axis='y', color='#e6e6e6', lw=0.6)
    legend(f, S, kind='patch')
    save(f, fid, 'summary_crpss_w34_3systems' if BLOCK else 'summary_crpss')

    def tx(rn):
        return '; '.join(f"{FNAME[fl]} " + ' / '.join(f"{vals[(s.key, fl, rn)][0]:.3f}" if (s.key, fl, rn) in vals else 'n/a' for s in S) for fl in flds)
    order = ' / '.join(s.short for s in S)
    for rn in ('global', 'tropics'):
        for fl in flds:
            NUMBERS.append((fid, f"{FNAME[fl]} {rn} weeks {WL[win]} CRPSS ({order}): " + '; '.join(
                f"{s.short} {vals[(s.key, fl, rn)][0]:.3f} ({vals[(s.key, fl, rn)][1]:.3f}…{vals[(s.key, fl, rn)][2]:.3f}), n = {vals[(s.key, fl, rn)][3]}"
                for s in S if (s.key, fl, rn) in vals)))
    caption(fid, f"Weeks {WL[win]} CRPSS (trend-adjusted ref., drift-corrected, 95 % block-bootstrap CI over starts, block 4, 1,000 draws) of {order} on the "
            f"IFS-reforecast common starts 2019–24 (n = 307; OLR n = 185; SST: the same 307 starts, no IFS SST so the IFS slot is empty; AI systems 30 members, IFS "
            f"reforecast model version 2025, 11 members); order in each group: {order} · globe: {tx('global')} · tropics: {tx('tropics')} · exploratory · `{T4}/system_common_4s.csv`")


# ============================================================== scorecards
def card_index_pairs(a, b):
    """fixed - old from the paired table of the v5 helper (403 common starts, all windows, globe/tropics rows)."""
    idx = {}
    p = CFG.V5 / 'tables_A' / 'paired_v2b_minus_plain.csv'
    for r in rows(p):
        if r['region'] in ('global', 'tropics'):
            idx[(r['field'], r['region'], r['metric'], r['reference'], r['window'])] = dict(r, src=str(p))
    return idx


def scorecard_cols(fid, name, idx, cols, cblabel, xlabel, vmax=0.10, rowlist=None):
    """scorecard with free columns cols = [(metric, ref, window, label)] (used for the weeks-5-6 versions)."""
    import matplotlib.colors as mc
    rowlist = rowlist or V2.CARD_ROWS
    p, f = new_fig()
    cmap = p.get_cmap(V2.DIVERGING)
    norm = mc.Normalize(-vmax, vmax)
    nr, nc = len(rowlist), len(cols)
    left, right = 1.62 / FIGSIZE[0], 1 - 1.02 / FIGSIZE[0]
    top, bottom = 1 - 0.10 / FIGSIZE[1], 0.78 / FIGSIZE[1]
    ax = V2.role(f.add_axes([left, bottom, right - left, top - bottom]), 'card')
    used = []
    for i, (fl, rn) in enumerate(rowlist):
        y = nr - 1 - i
        for j, (m, ref, w, _) in enumerate(cols):
            r = idx.get((fl, rn, m, ref, w))
            v = fnum(r['diff']) if r else float('nan')
            V2._cell(ax, j, y, v, r['grade'] if r else '', cmap, norm, 100)
            if r:
                used.append(dict(r, row=(fl, rn), ref=ref, w=w, metric_=m))
    ax.set_xlim(-0.5, nc - 0.5)
    ax.set_ylim(-0.5, nr - 0.5)
    ax.set_xticks(range(nc))
    ax.set_xticklabels([c[3] for c in cols], fontsize=FS_TICK, linespacing=0.95)
    ax.set_yticks([nr - 1 - i for i in range(nr)])
    ax.set_yticklabels([f'{FNAME[a_]}, {RNAME[b_]}' for a_, b_ in rowlist], fontsize=FS_TICK)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    for i in range(1, nr // 2):
        ax.axhline(nr - 0.5 - 2 * i, color='k', lw=0.6)
    ax.set_xlabel(xlabel, fontsize=FS_LABEL, labelpad=1, linespacing=1.0)
    ax.set_ylabel('field, region', fontsize=FS_LABEL, labelpad=2)
    cax = V2.role(f.add_axes([right + 0.16 / FIGSIZE[0], bottom + 0.05, 0.12 / FIGSIZE[0], top - bottom - 0.1]), 'cbar')
    cb = f.colorbar(p.cm.ScalarMappable(cmap=cmap, norm=norm), cax=cax)
    tk = [-vmax, -vmax / 2, 0, vmax / 2, vmax]
    cb.set_ticks(tk)
    cb.set_ticklabels([f'{t * 100:+.0f}'.replace('-', '−').replace('+0', '0') for t in tk])
    cb.ax.tick_params(labelsize=FS_TICK)
    cb.set_label(cblabel, fontsize=FS_TICK, labelpad=2, linespacing=1.0)
    f.text(0.005, 0.004, 'boxed = robust\nnormal = suggestive\nfaint = noise', fontsize=FS_TICK, ha='left', va='bottom', linespacing=1.0)
    save(f, fid, name)
    return used


def _tab(used, a_label, fid, what):
    for (fl, rn) in V2.CARD_ROWS:
        cells = [x for x in used if x['row'] == (fl, rn)]
        if cells:
            NUMBERS.append((fid, f'{what} {FNAME[fl]} {RNAME[rn]}: ' + '; '.join(
                f"{x.get('metric_', x.get('metric'))}/{x['ref']}/{x['w']} {fnum(x['diff']) * 100:+.1f} ({fnum(x['ci_lo']) * 100:+.1f}…{fnum(x['ci_hi']) * 100:+.1f}) {x['grade']}"
                for x in cells)))


def fig_scorecards(which):
    """which in ('A02', 'A08', 'A08old'): w12/w34/w56 scorecards (V2 layout; 4s names) + the weeks-5-6 versions."""
    sufx = '' if BLOCK else '_4s'
    A = 'ucs2s_v2b'
    if which == 'A02':
        V2.card_index = V5._CARD_ORIG
        pairs = [('A02a', 'scorecard_crpss_ucs2s_vs_fuxis2s', 'crpss', 'ΔCRPSS × 100 (trend-adj. clim.)\n> 0: UC-S2S fixed better' if not BLOCK else
                  'ΔCRPSS × 100 (trend-adj. clim.)\n> 0: UC-S2S better', 'fuxi', 'fixed inputs − FuXi-S2S'),
                 ('A02b', 'scorecard_acc_ucs2s_vs_fuxis2s', 'acc', 'Δ centred ACC × 100\n> 0: UC-S2S fixed better' if not BLOCK else 'Δ centred ACC × 100\n> 0: UC-S2S better',
                  'fuxi', 'fixed inputs − FuXi-S2S')]
        xl = 'lead window'
        idxf = lambda: V5._CARD_ORIG(A, 'fuxi')  # noqa: E731
    elif which == 'A08':
        pairs = [('A08a', 'scorecard_crpss_ucs2s_vs_ifsreforecast', 'crpss', 'ΔCRPSS × 100 vs IFS reforecast\n> 0: UC-S2S better' if BLOCK else
                  'ΔCRPSS × 100 vs IFS reforecast\n> 0: UC-S2S fixed better', 'ifs_rf', 'fixed inputs − IFS reforecast'),
                 ('A08b', 'scorecard_acc_ucs2s_vs_ifsreforecast', 'acc', 'Δ centred ACC × 100 vs IFS reforecast\n> 0: UC-S2S better' if BLOCK else
                  'Δ centred ACC × 100 vs IFS reforecast\n> 0: UC-S2S fixed better', 'ifs_rf', 'fixed inputs − IFS reforecast')]
        xl = 'lead window; n = 307 (OLR 185)'
        V2.card_index = V5.card_index_ifs
        idxf = lambda: V5.card_index_ifs(A, 'ifs_rf')  # noqa: E731
    else:
        pairs = [('A08c', 'scorecard_crpss_fixed_vs_old', 'crpss', 'ΔCRPSS × 100 (trend-adj. clim.)\n> 0: fixed inputs better', 'ucs2s_plain', 'fixed − old inputs'),
                 ('A08d', 'scorecard_acc_fixed_vs_old', 'acc', 'Δ centred ACC × 100\n> 0: fixed inputs better', 'ucs2s_plain', 'fixed − old inputs')]
        xl = 'lead window; paired, all 403 starts'
        V2.card_index = card_index_pairs
        idxf = lambda: card_index_pairs(A, 'ucs2s_plain')  # noqa: E731
    outs = {}
    for fid0, name, metric, cbl, b, what in pairs:
        fid = f'{fid0}{sufx}'
        u = V2.scorecard(fid, name.replace('ucs2s_vs', 'fixed_vs') if not BLOCK else name, A, b, metric, ('trend',), V2.CARD_ROWS, 0.10, cblabel=cbl, xlabel=xl,
                         extra_rows=('nino34', 'mjo') if (which == 'A02' and metric == 'acc') else ())
        outs[fid] = u
        if not u:
            continue
        _tab(u, what, fid, f'{what}, {metric}')
        t = {w: V2._count(u, w) for w, _ in V2.WCOL}
        nn = 'n = 307 (OLR 185) IFS-common starts' if which == 'A08' else ('all starts 2019–26' if which == 'A02' else 'n = 403 common starts of the pair')
        caption(fid, f"{what}, {'ΔCRPSS' if metric == 'crpss' else 'Δ centred ACC'} × 100 vs trend-adjusted climatology, {nn}; heat-map columns = lead windows "
                f"weeks 1–2 / 3–4 / 5–6 · robust better / worse of {len(V2.CARD_ROWS) - (2 if which == 'A08' else 0)} field cells: weeks 1–2 {t['w12'][0]}/{t['w12'][1]}, "
                f"weeks 3–4 {t['w34'][0]}/{t['w34'][1]}, weeks 5–6 {t['w56'][0]}/{t['w56'][1]}; weeks 3–4: " +
                '; '.join(f"{FNAME[f_]} {RNAME[r_]} {V2._cellv(u, (f_, r_), 'trend', 'w34')}" for f_, r_ in V2.CARD_ROWS if r_ == 'tropics' and not (which == 'A08' and f_ == 'sst')) +
                '; weeks 5–6: ' + '; '.join(f"{FNAME[f_]} {RNAME[r_]} {V2._cellv(u, (f_, r_), 'trend', 'w56')}" for f_, r_ in V2.CARD_ROWS
                                            if r_ == 'tropics' and not (which == 'A08' and f_ == 'sst')) +
                f" (tropics rows shown; all rows in numbers_v6_A.md) · grades: CI + same sign in 2019–21 and 2022–24 · exploratory · pair of {a_lab(which)}")
    if BLOCK:
        return outs
    # weeks 5-6 versions: four columns CRPSS/ACC x trend/fixed reference
    idx = idxf()
    wlab = {'A02': ('A02', 'fixed − FuXi-S2S', 'UC-S2S fixed better'), 'A08': ('A08', 'fixed − IFS reforecast', 'UC-S2S fixed better'),
            'A08old': ('A08', 'fixed − old inputs', 'fixed inputs better')}[which]
    cols = [('crpss', 'trend', 'w56', 'CRPSS\ntrend'), ('crpss', 'fixed', 'w56', 'CRPSS\n1991–2020'), ('acc', 'trend', 'w56', 'ACC\ntrend'),
            ('acc', 'fixed', 'w56', 'ACC\n1991–2020')]
    rl = [r for r in V2.CARD_ROWS if not (which == 'A08' and r[0] == 'sst')]
    fid = {'A02': 'A02e_4s_w56', 'A08': 'A08e_4s_w56', 'A08old': 'A08f_4s_w56'}[which]
    nm = {'A02': 'scorecard_w56_fixed_vs_fuxi', 'A08': 'scorecard_w56_fixed_vs_ifsreforecast', 'A08old': 'scorecard_w56_fixed_vs_old'}[which]
    xl2 = 'weeks 5–6; reference clim.' + ('; n = 307' if which == 'A08' else '')
    u = scorecard_cols(fid, nm, idx, cols, f'Δ score × 100\n> 0: {wlab[2]}', xl2, rowlist=rl)
    _tab(u, wlab[1], fid, f'{wlab[1]}, weeks 5–6')
    cnt = {m_: (sum(1 for x in u if x['metric_'] == m_ and x['ref'] == 'trend' and x['grade'] == 'robust' and fnum(x['diff']) > 0),
                sum(1 for x in u if x['metric_'] == m_ and x['ref'] == 'trend' and x['grade'] == 'robust' and fnum(x['diff']) < 0), len(rl)) for m_ in ('crpss', 'acc')}
    tr = '; '.join(f"{FNAME[f_]} {RNAME[r_]} {V2._cellv([dict(x, ref='trend', w='w56') for x in u if x['metric_'] == 'crpss' and x['ref'] == 'trend'], (f_, r_), 'trend', 'w56')}"
                   for f_, r_ in rl if r_ == 'tropics')
    caption(fid, f"{wlab[1]}, weeks 5–6, Δ × 100 of CRPSS and centred ACC against the trend-adjusted and the 1991–2020 reference · robust better / worse of {len(rl)} cells "
            f"(trend ref.): CRPSS {cnt['crpss'][0]}/{cnt['crpss'][1]}, ACC {cnt['acc'][0]}/{cnt['acc'][1]}; CRPSS (trend ref.) tropics: {tr} · grades: CI + same sign in "
            f"2019–21 and 2022–24 · exploratory · same pair file as the {wlab[0]} scorecard (window w56)")
    return outs


def a_lab(which):
    return {'A02': 'work_A paired_ucs2s_v2b_vs_fuxi_<field>.csv (weeks 3–4, 5–6) and tables_A/v2pairs (weeks 1–2)',
            'A08': 'ev_ifs/compare/ifs_paired_acc11_ucs2s_v2b_ifs_rf.csv (weeks 3–4, 5–6) and tables_A/paired_w12_ucs2s_v2b_ifs_rf.csv (weeks 1–2)',
            'A08old': 'tables_A/paired_v2b_minus_plain.csv'}[which]


# ============================================================== A06 diff maps
def _diffds(a, b, field):
    import xarray as xr
    for d in (WK6 / 'ha4' / 'diffmaps', CFG.WORK / 'diffmaps'):
        p = d / f'diff_{a}_vs_{b}_{field}.nc'
        if p.exists():
            return xr.open_dataset(p)
    raise FileNotFoundError(f'diff_{a}_vs_{b}_{field}.nc')


def _diffstat(ds, key_, win):
    sel = dict(subset='all', window=win)
    d = ds[f'{key_}_d'].sel(**sel).values
    sg = ds[f'{key_}_sig'].sel(**sel).values
    fin = np.isfinite(d)
    w = np.cos(np.deg2rad(ds.lat.values))[:, None] * fin
    pos = float((w * ((sg > 0) & (d > 0))).sum() / w.sum())
    neg = float((w * ((sg > 0) & (d < 0))).sum() / w.sum())
    return d, sg, pos, neg, int(ds['n_starts'].sel(**sel)), V2._amean(d, ds.lat.values)


def fig_A06_one(field, fid0, key_='crpss_trend', win='w34', a='ucs2s_v2b', b='fuxi'):
    """v5 layout, UC-S2S - FuXi-S2S only (blocking test)."""
    p, f = new_fig()
    W_, H_ = FIGSIZE
    mw = 3.8
    mh = mw * 165 / 360
    x0, y0 = 0.95, H_ - 0.30 - mh
    ds = _diffds(a, b, field)
    d, sg, pos, neg, n, _ = _diffstat(ds, key_, win)
    vm = 0.2
    ax = f.add_axes([x0 / W_, y0 / H_, mw / W_, mh / H_])
    im = V2._map(ax, d, vm, sig=sg)
    ax.set_title(f'{V2.SYS[a].short} − {V2.SYS[b].short}', fontsize=FS_PANEL, loc='left')
    cb = V2._cbar(f, im, [(x0 + 0.3) / W_, 0.58 / H_, (mw - 0.6) / W_, 0.10 / H_], f'{FNAME[field]} ΔCRPSS (> 0: {V2.SYS[a].short} better)',
                  ticks=[-vm, 0, vm], orientation='horizontal')
    cb.set_ticklabels(['−0.2', '0', '0.2'])
    save(f, fid0, f'diffmaps_{key_}_{FNAME[field]}_{win}')


def fig_A06_4s(field, fid0, win='w34', key_='crpss_trend'):
    p, f = new_fig()
    W_, H_ = FIGSIZE
    mw = 1.98
    mh = mw * 165 / 360
    x0s = [0.58, 2.62]
    y0s = [H_ - 0.30 - mh, H_ - 0.30 - mh - 0.53 - 0.30 - mh]
    pairs = [('ucs2s_v2b', 'ucs2s_plain', 'fixed − old'), ('ucs2s_v2b', 'fuxi', 'fixed − FuXi'), ('ucs2s_v2b', 'ifs_rf', 'fixed − IFS')]
    vm = 0.2
    fid = f'{fid0}_4s' + ('_w56' if win == 'w56' else '')
    stats = []
    for k, (a, b, lab) in enumerate(pairs):
        i, j = divmod(k, 2)
        ax = f.add_axes([x0s[j] / W_, y0s[i] / H_, mw / W_, mh / H_])
        ds = _diffds(a, b, field)
        d, sg, pos, neg, n, am = _diffstat(ds, key_, win)
        im = V2._map(ax, d, vm, sig=sg, ylabel=(j == 0))
        ax.set_title(lab, fontsize=FS_PANEL, loc='left')
        ax.text(0.015, 0.03, f'better {100 * pos:.0f} %\nworse {100 * neg:.0f} %'.replace('-', '−'), transform=ax.transAxes, ha='left', va='bottom', fontsize=FS_TICK,
                bbox=dict(fc='white', ec='none', alpha=0.85, pad=1.0), linespacing=1.0)
        stats.append((lab, b, n, pos, neg, am))
    cb = V2._cbar(f, im, [2.80 / W_, 1.00 / H_, 1.85 / W_, 0.10 / H_], f'{FNAME[field]} ΔCRPSS\n> 0: fixed inputs better\ndots: significant (FDR 0.1)',
                  ticks=[-vm, 0, vm], orientation='horizontal')
    cb.set_ticklabels(['−0.2', '0', '0.2'])
    save(f, fid, f'diffmaps_{key_}_{FNAME[field]}')
    for lab, b, n, pos, neg, am in stats:
        NUMBERS.append((fid, f'{FNAME[field]} weeks {WL[win]} {lab}: n = {n} starts, area significantly better {100 * pos:.1f} %, worse {100 * neg:.1f} %, cos-lat area mean ΔCRPSS {am:+.3f}'))
    caption(fid, f"Weeks {WL[win]} {FNAME[field]} ΔCRPSS (trend-adjusted ref.) per grid point: UC-S2S (fixed inputs) minus UC-S2S (old inputs) / FuXi-S2S / IFS reforecast "
            f"(11 members), paired by start; dots = significant at Wilks FDR α = 0.1 · share of area significantly better / worse: " +
            '; '.join(f"{lab} {100 * pos:.0f} % / {100 * neg:.0f} % (n = {n}, mean {am:+.3f})" for lab, b, n, pos, neg, am in stats) +
            f" · starts: old and FuXi pairs all common starts, IFS pair the 2019–24 common starts (each pair uses its own common set; n above) · exploratory · "
            f"`{WK6}/ha4/diffmaps/diff_ucs2s_v2b_vs_<system>_{field}.nc` and `{CFG.WORK}/diffmaps/diff_ucs2s_v2b_vs_fuxi_{field}.nc`")


# ============================================================== FIX6 old / fixed / FuXi
def fix6_rows4():
    import xarray as xr
    from aurora_eval.bing_eval import core as K
    from aurora_eval.bing_eval import stats as ST
    w = K.WK.index('w34')
    PT = [r for r in rows(CFG.V5 / 'tables_A' / 'paired_v2b_minus_plain.csv') if r['window'] == 'w34' and r['metric'] == 'crpss' and r['reference'] == 'trend']
    out = []
    for f in ['t2m', 'tp24', 'z500', 'sst', 'olr', 'u850']:
        P_ = {}
        for key in ('ucs2s_plain', 'ucs2s_v2b'):
            sd = CFG.OD5 / 'score' / key / f'{f}_g15'
            P_[key] = (json.loads((sd / 'done_dc.json').read_text())['starts'], xr.open_dataset(sd / 'perstart_dc.nc'))
        sd = CFG.OD5 / 'score' / 'fuxi' / f'{f}_g15'
        P_['fuxi'] = (json.loads((sd / 'done_dc.json').read_text())['starts'], xr.open_dataset(sd / 'perstart_dc.nc'))
        common = sorted(set(P_['ucs2s_plain'][0]) & set(P_['ucs2s_v2b'][0]))
        ix = {k: np.array([P_[k][0].index(c) for c in common]) for k in P_ if k != 'fuxi'}
        used = np.ones(len(common), bool)
        for k in ix:
            used &= P_[k][1]['used_dc'].values[ix[k], w].astype(bool)
        # FuXi on the same starts (those it scored)
        fx = P_['fuxi'][0]
        okf = np.array([c in fx for c in common])
        ixf = np.array([fx.index(c) if c in fx else 0 for c in common])
        usedf = P_['fuxi'][1]['used_dc'].values[ixf, w].astype(bool) & okf
        keep = np.flatnonzero(used)
        keepf = np.flatnonzero(used & usedf)
        for rn in ('global', 'tropics'):
            j = K.RK.index(rn)
            rec = dict(field=f, region=rn, n_starts=int(keep.size), n_starts_fuxi=int(keepf.size))
            for key, tag, kp, ixx in (('ucs2s_plain', 'old', keep, ix['ucs2s_plain']), ('ucs2s_v2b', 'new', keep, ix['ucs2s_v2b']), ('fuxi', 'fuxi', keepf, ixf)):
                ps = P_[key][1]
                c = ps['crps_dc'].values[ixx[kp], w, j].astype(np.float64)
                cr = ps['cc_trend_dc'].values[ixx[kp], w, j].astype(np.float64)

                def stat(q, c=c, cr=cr):
                    return 1 - np.nansum(c[q]) / np.nansum(cr[q])
                full, ci, _ = ST.boot_scalar(stat, kp.size, 4, 1000, 20261111)
                rec.update({f'{tag}': full, f'{tag}_lo': ci[0], f'{tag}_hi': ci[1]})
            pr = [r for r in PT if r['field'] == f and r['region'] == rn][0]
            rec.update(diff=fnum(pr['diff']), diff_lo=fnum(pr['ci_lo']), diff_hi=fnum(pr['ci_hi']), grade=pr['grade'], paired_n=int(pr['n_starts']))
            out.append(rec)
    with open(T4 / 'fix6_w34_old_new_fuxi_4s.csv', 'w', newline='') as fo:
        wr = csv.DictWriter(fo, fieldnames=list(out[0]))
        wr.writeheader()
        wr.writerows(out)
    return out


def fig_FIX6():
    import matplotlib.patches as mp
    R_ = fix6_rows4()
    flds = ['t2m', 'tp24', 'z500', 'sst', 'olr', 'u850']
    p, f = new_fig()
    boxes = [[0.125, 0.60, 0.865, 0.20], [0.125, 0.235, 0.865, 0.20]]
    cols = {'old': OLD.color, 'new': FIX.color, 'fuxi': PAL.FUXI}
    ax0 = None
    for i, rn in enumerate(('global', 'tropics')):
        ax = f.add_axes(boxes[i], sharey=ax0)
        ax0 = ax0 or ax
        ax.axhline(0, color=GREY, lw=0.8)
        labs = []
        for k, fl in enumerate(flds):
            r = [x for x in R_ if x['field'] == fl and x['region'] == rn][0]
            for d, tag in ((-0.27, 'old'), (0.0, 'new'), (0.27, 'fuxi')):
                kw = dict(hatch=OLD_HATCH, edgecolor='white', linewidth=0) if tag == 'old' else {}
                ax.bar(k + d, r[tag], 0.25, color=cols[tag], **kw)
                ax.errorbar(k + d, r[tag], [[r[tag] - r[f'{tag}_lo']], [r[f'{tag}_hi'] - r[tag]]], color=GREY if tag == 'fuxi' else 'k', lw=0.8, capsize=1.5)
            labs.append(f"{FNAME[fl]}\n{100 * r['diff']:+.1f}\n{r['grade']}".replace('-', '−'))
        ax.set_xticks(range(len(flds)))
        ax.set_xticklabels(labs, linespacing=0.9)
        ax.text(0.01, 0.97, RNAME[rn], transform=ax.transAxes, ha='left', va='top', fontsize=FS_PANEL)
        ax.grid(axis='y', color='#e6e6e6', lw=0.6)
        ax.set_xlim(-0.6, len(flds) - 0.4)
        ax.tick_params(axis='x', length=0)
    ax0.set_ylim(-0.1, 0.55)
    ax0.set_yticks([0, 0.2, 0.4])
    f.supylabel('CRPSS, weeks 3–4\n(0 = trend-adj. clim.)', fontsize=FS_LABEL, x=0.005, linespacing=1.0)
    f.legend(handles=[mp.Patch(facecolor=OLD.color, edgecolor='white', hatch=OLD_HATCH, label=OLD.label, lw=0), mp.Patch(color=FIX.color, label=FIX.label),
                      mp.Patch(color=PAL.FUXI, label=FUXI.label)], loc='upper center', ncol=2, frameon=False, bbox_to_anchor=(0.56, 1.02), fontsize=FS_TICK)
    f.supxlabel('field, Δ (fixed − old) CRPSS × 100, grade of the paired difference', fontsize=FS_LABEL, x=0.56, y=0.012)
    save(f, 'FIX6_4s', 'old_vs_fixed_vs_fuxi_crpss_w34')
    nn = sorted({x['n_starts'] for x in R_})
    nf = sorted({x['n_starts_fuxi'] for x in R_})

    def tx(rn):
        return '; '.join(f"{FNAME[x['field']]} {x['old']:.3f} → {x['new']:.3f} (Δ {100 * x['diff']:+.2f} ({100 * x['diff_lo']:+.2f}…{100 * x['diff_hi']:+.2f}) {x['grade']}), "
                         f"FuXi {x['fuxi']:.3f}" for x in R_ if x['region'] == rn)
    for x in R_:
        NUMBERS.append(('FIX6_4s', f"{FNAME[x['field']]} {x['region']} weeks 3–4 CRPSS: old {x['old']:.3f} ({x['old_lo']:.3f}…{x['old_hi']:.3f}), fixed {x['new']:.3f} "
                        f"({x['new_lo']:.3f}…{x['new_hi']:.3f}), FuXi {x['fuxi']:.3f} ({x['fuxi_lo']:.3f}…{x['fuxi_hi']:.3f}); paired fixed − old Δ×100 {100 * x['diff']:+.2f} "
                        f"({100 * x['diff_lo']:+.2f}…{100 * x['diff_hi']:+.2f}) {x['grade']}; n old/fixed {x['n_starts']}, FuXi {x['n_starts_fuxi']}"))
    caption('FIX6_4s', f"Weeks 3–4 CRPSS vs trend-adjusted climatology by field: UC-S2S (old inputs, hatched) vs UC-S2S (fixed inputs) vs FuXi-S2S (old = plain run with the day-1 "
            f"SST jump; fixed = v2b: corrected inputs, MC dropout on, independent seeds per start, i.e. the whole baseline change, not the input fix alone; all 30 members, "
            f"drift-corrected; old/fixed on the starts both runs used n = {'/'.join(map(str, nn))}, FuXi on those it also scored n = {'/'.join(map(str, nf))}; bars = CRPSS with 95 % "
            f"block-bootstrap CI; tick labels = Δ fixed − old × 100 and the grade of that paired difference (robust = CI excludes 0 and same sign in 2019–24 and 2025–26); "
            f"SST: the old score files are pre-mask, so the SST difference is not only the fix; the IFS reforecast covers only 2019–24 and is not in this figure, see "
            f"A09_4s) · globe: {tx('global')} · tropics: {tx('tropics')} · exploratory · `{T4}/fix6_w34_old_new_fuxi_4s.csv`, `{CFG.V5}/tables_A/paired_v2b_minus_plain.csv`")


def write_outputs():
    p = V6 / 'captions_v6_A.md' if not BLOCK else OUT / 'captions_block.md'
    old = {}
    if p.exists():
        for ln in p.read_text().splitlines():
            if ln.startswith('- **'):
                old[ln.split('**')[1]] = ln
    for fid, t in V2.CAPTIONS.items():
        old[fid] = f"- **{fid}** (`{Path(V2.CHECKS.get(fid, {}).get('file', '')).name}`): {t}"
    hdr = ('# v6 figures, family A (P1 + P3 weeks 5–6), four systems — captions (one line per figure: what it shows · key numbers for all systems · grade · IFS product, members, n)\n'
           'Systems: UC-S2S (fixed inputs) = `ucs2s_v2b` (#0072B2 solid), UC-S2S (old inputs) = `ucs2s_plain` (#56B4E9, dashed / hatched), FuXi-S2S (black), IFS reforecast (Bing, 2019–24, '
           'model version 2025, 11 members; #CC79A7). Caveat: "old vs fixed inputs" = whole baseline change (input fix + boundary-fix code 7ceed2a + independent per-start seeds), not '
           'the input fix alone. Generated by `figures/bing_slides_v6_A.py` (branch bing-figs-v6-A).\n\n')
    p.write_text(hdr + '\n'.join(old[k] for k in sorted(old)) + '\n')
    cj = OUT / ('checks_v6_A.json' if not BLOCK else 'checks_block.json')
    prev = json.loads(cj.read_text()) if cj.exists() else {}
    prev.update(V2.CHECKS)
    cj.write_text(json.dumps(prev, indent=1, ensure_ascii=False))
    nj = (WK6 if not BLOCK else OUT) / 'numbers_lines.json'
    prevn = json.loads(nj.read_text()) if nj.exists() else {}
    for sec, t in NUMBERS:
        prevn.setdefault(sec, [])
    for sec in {s for s, _ in NUMBERS}:
        prevn[sec] = [t for s, t in NUMBERS if s == sec]
    nj.write_text(json.dumps(prevn, indent=1, ensure_ascii=False))


def main(argv=None):
    OUT.mkdir(parents=True, exist_ok=True)
    want = (sys.argv[1:] if argv is None else argv) or ['A03', 'A04', 'A07', 'A09', 'A02', 'A08', 'A08old', 'A06', 'FIX6']
    for w in want:
        if w == 'A03':
            fig_A03()
            if not BLOCK:
                fig_A03(win='w56')
        elif w == 'A04':
            for win in (['w34'] if BLOCK else ['w34', 'w56']):
                fig_A04('t2m', 'A04a', win)
                fig_A04('tp24', 'A04b', win)
        elif w == 'A07':
            fig_A07()
            if not BLOCK:
                fig_A07('w56')
        elif w == 'A09':
            fig_A09()
            if not BLOCK:
                fig_A09('w56')
        elif w in ('A02', 'A08', 'A08old'):
            if BLOCK and w == 'A08old':
                continue
            fig_scorecards(w)
        elif w == 'A06':
            if BLOCK:
                fig_A06_one('t2m', 'A06a')
                fig_A06_one('tp24', 'A06b')
            else:
                for win in ('w34', 'w56'):
                    fig_A06_4s('t2m', 'A06a', win)
                    fig_A06_4s('tp24', 'A06b', win)
        elif w == 'FIX6' and not BLOCK:
            fig_FIX6()
    write_outputs()
    bad = {k: v['errors'] for k, v in V2.CHECKS.items() if v['errors']}
    print(f'{len(V2.CHECKS) - len(bad)}/{len(V2.CHECKS)} figures pass the checks')
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main())
