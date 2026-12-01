"""v5 slide figures (UC-S2S baseline v2b vs FuXi-S2S vs IFS), A family: copy of bing_slides_v4_A.py with the system configurable (bing_v5_cfg.py,
env BING_V5_SYS; default ucs2s_v2b = plain UC-S2S V2 with corrected inputs, MC dropout on, independent seeds per start; ucs2s_plain = blocking test).
v4 docstring follows. v4 slide figures (UC-S2S plain vs FuXi-S2S vs IFS), A family, copy of bing_slides_v3_A.py with the SST-anomaly system removed, for the Bing UC-S2S deck (brief ``2026-11-13_aurora_bing-ifs`` task 5; figure rules of the v2
brief). Reuses the style block, the blocking checks and the scorecard / map helpers of ``bing_slides_v2_A.py``.

    python figures/earlier_sets/bing_slides_v3_A_tables.py       # once: common-start tables (helperA/scorecard_v3/)
    python figures/earlier_sets/bing_slides_v3_A.py [IDs ...]    # A03 A04 A05 A07 A08 A09 M (default all)

IFS entry = the **IFS reforecast** (system ``ifs_rf``: Bing's 2019-24 reforecasts, model version 2025, 11 members). All systems are
scored on the IFS-reforecast common starts (2019-24; n = 307, OLR 185) except the A05 maps (AI: their own 2019-24 starts). The IFS real
time (``ifs_rt``, 2025-26, 101 members, n = 18-26) is not drawn: different start set, too few starts for a figure. The number of starts and
the IFS product are written on every figure (legend label, panel header or axis label).

Systems: ``SYSTEMS_V3``; per-system figures loop over it.
"""
from __future__ import annotations
import sys as _sys, pathlib as _pl
_A = next(q for q in _pl.Path(__file__).resolve().parents if (q / 'aurora_eval').is_dir())
_sys.path[:0] = [str(_A)] + [str(_A / d) for d in ('scripts', 'figures', 'figures/earlier_sets', 'figures/archive')]

import csv
import json
import shutil
import sys
from pathlib import Path

import numpy as np  # noqa: E402

import bing_v5_cfg as CFG  # noqa: E402

import bing_slides_v2_A as V2  # noqa: E402
from bing_slides_v2_A import (FIGSIZE, FS_LABEL, FS_PANEL, FS_TICK, GREY, System, caption, fnum, new_fig, role, rows,  # noqa: E402
                              save)
from aurora_eval.sci import palette as PAL  # noqa: E402

_CARD_ORIG = V2.card_index
OD = V2.OD
R = V2.R
EV = CFG.EV5                                             # v5: score/<sys> + work/reduce/<sys> symlink tree, compare/ written by bing_v5_A_run
T3 = CFG.TABLES                                          # v5 tables (bing_v5_A_tables.py): v4 code with the new baseline
V2.SC2 = T3 / 'v2pairs'                                   # plain - FuXi weeks-1-2 / pattern-ACC rows (bing_v4_A_tables_v2pairs.py)
V2.OUT = CFG.FIGOUT
V2.HA = CFG.WORK                                          # package-style paired / diffmap / mjo files of the new baseline
V2.OD = CFG.OD5                                           # score tree with ucs2s_v2b (A05s maps)
OUT = V2.OUT
OD = V2.OD
PLAIN = System(CFG.SYSKEY, 'UC-S2S', 'UC-S2S', CFG.COLOR)             # v5: new baseline ucs2s_v2b (plain UC-S2S V2, corrected inputs); colour as the plain run
FUXI = System('fuxi', 'FuXi-S2S', 'FuXi-S2S', PAL.FUXI)
IFS = System('ifs_rf', 'IFS reforecast (11 m.)', 'IFS reforecast', PAL.IFS)
V2.SYSTEMS = [PLAIN, FUXI]
V2.SYS.clear()
V2.SYS.update({s_.key: s_ for s_ in (PLAIN, FUXI, IFS)})
V2.LW = {}
SYSTEMS_V3 = V2.SYSTEMS + [IFS]
FNAME = V2.FNAME
RNAME = V2.RNAME
REFLAB = V2.REFLAB
NOTE_N = 'n = 307 starts 2019–24'
SYSDESC = ('UC-S2S baseline v2b (plain UC-S2S V2, corrected inputs, MC dropout on, independent seeds per start)' if not CFG.TEST
           else 'UC-S2S plain checkpoints (old run, blocking test)')


@__import__('functools').lru_cache(maxsize=None)
def T(name):
    return rows(T3 / name)


def sysrow(sy, field, window, region, metric, ref):
    r = [x for x in T('system_common.csv') if x['system'] == sy and x['field'] == field and x['window'] == window
         and x['region'] == region and x['metric'] == metric and x['reference'] == ref]
    return r[0] if r else None


def nstarts(field, window='w34'):
    r = sysrow(CFG.SYSKEY, field, window, 'global', 'crpss', 'trend')
    return int(r['n_starts']) if r else 0


def _legend(f, systems, kind='line', y=1.015, x=0.56):
    import matplotlib.lines as ml
    import matplotlib.patches as mp
    if kind == 'line':
        hs = [ml.Line2D([], [], color=s.color, lw=2, marker='o', ms=3.5, label=s.label) for s in systems]
    else:
        hs = [mp.Patch(color=s.color, label=s.label) for s in systems]
    f.legend(handles=hs, loc='upper center', ncol=2 if len(hs) > 3 else len(hs), frameon=False, bbox_to_anchor=(x, y),
             fontsize=FS_TICK, columnspacing=1.2)


# ============================================================== A03
def fig_A03(field='t2m'):
    S = [s for s in SYSTEMS_V3 if sysrow(s.key, field, 'w34', 'global', 'crpss', 'trend')]
    p, f = new_fig()
    gs = f.add_gridspec(2, 2, left=0.135, right=0.985, top=0.72, bottom=0.165, hspace=0.12, wspace=0.10)
    x = np.arange(1, 7)
    axs, vals = {}, {}
    for i, rn in enumerate(('global', 'tropics')):
        for j, ref in enumerate(('fixed', 'trend')):
            ax = f.add_subplot(gs[i, j], sharey=axs.get((0, 0)), sharex=axs.get((0, 0)))
            axs[(i, j)] = ax
            ax.axhline(0, color=GREY, lw=0.8)
            for z, s in enumerate(S):
                rr = [sysrow(s.key, field, f'w{k}', rn, 'crpss', ref) for k in x]
                v = np.array([fnum(r['value']) for r in rr])
                lo = np.array([fnum(r['ci_lo']) for r in rr])
                hi = np.array([fnum(r['ci_hi']) for r in rr])
                ax.fill_between(x, lo, hi, color=s.color, alpha=0.18, lw=0)
                ax.plot(x, v, '-o', color=s.color, lw=V2.LW.get(s.key, 1.7), ms=3.5, zorder=10 - z)
                vals[(s.key, rn, ref)] = v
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
    _legend(f, S)
    save(f, 'A03', f'crpss_by_week_{field}')
    n = nstarts(field)

    def w34(s, rn):
        r = sysrow(s.key, field, 'w34', rn, 'crpss', 'trend')
        return f"{s.short} {fnum(r['value']):.3f} ({fnum(r['ci_lo']):.3f}…{fnum(r['ci_hi']):.3f})"
    caption('A03', f"{FNAME[field]} CRPSS of weekly means by lead week, 3 systems on the IFS-reforecast common starts (2019–24, n = {n}; "
            f"IFS = reforecast model version 2025, 11 members; UC-S2S and FuXi-S2S 30 members; drift-corrected; band = 95 % block-bootstrap CI) · weeks 3–4 "
            f"vs trend-adj. clim., globe: " + ', '.join(w34(s, 'global') for s in S) + '; tropics: ' +
            ', '.join(w34(s, 'tropics') for s in S) + ' (CRPSS of weeks 3–4 = 14-day mean; lines = single weeks) · exploratory · '
            f"`{T3}/system_common.csv`")


# ============================================================== A04
def fig_A04(field='t2m', fid='A04a'):
    import matplotlib.patches as mp
    S = SYSTEMS_V3
    B = T('bss_common.csv')
    n = nstarts(field)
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
                    r = sysrow(s.key, field, 'w34', 'global', 'rpss', ref)
                    v, lo, hi = (fnum(r['value']), fnum(r['ci_lo']), fnum(r['ci_hi'])) if r else (np.nan,) * 3
                else:
                    r = [r for r in B if r['system'] == s.key and r['field'] == field and r['window'] == 'w34' and r['reference'] == ref
                         and r['region'] == 'global' and r['event'] == ev]
                    v, lo, hi = (fnum(r[0]['bss_d']), fnum(r[0]['ci_lo']), fnum(r[0]['ci_hi'])) if r else (np.nan,) * 3
                xx = 1.2 * ci_ + (k - (len(S) - 1) / 2) * bw
                if np.isfinite(v):
                    ax.bar(xx, v, bw * 0.92, color=s.color)
                    ax.errorbar(xx, v, [[v - lo], [hi - v]], color=GREY if s.color == '#000000' else 'k', lw=1.0, capsize=2)
                out[(s.key, ref, m, ev)] = (v, lo, hi)
        ax.set_xticks([0, 1.2, 2.4])
        ax.set_xticklabels([c[2] for c in cats], linespacing=0.95)
        ax.set_title(f'vs {REFLAB[ref]}', fontsize=FS_PANEL)
        ax.set_xlabel(f'weeks 3–4, globe, n = {n}', labelpad=1)
        if j == 0:
            ax.set_ylabel(f'{FNAME[field]} skill score\n(0 = climatology)', linespacing=1.0)
        else:
            ax.tick_params(labelleft=False)
        ax.grid(axis='y', color='#e6e6e6', lw=0.6)
    _legend(f, S, kind='patch')
    save(f, fid, f'rpss_bss_w34_{FNAME[field]}')

    def tx(m, ev, ref, sys_):
        return ', '.join(f'{s.short} {out[(s.key, ref, m, ev)][0]:.3f} ({out[(s.key, ref, m, ev)][1]:.3f}…{out[(s.key, ref, m, ev)][2]:.3f})'
                         for s in sys_)
    dry = ('; caveat: IFS is clearly worst for the dry tail (< 10th pct) although its observed base rate matches the AI rows (0.128 vs '
           '0.131, fixed ref.); unexplained, possibly IFS drizzle / dry-day frequency vs the ERA5-based edges [inferred], not checked'
           if field == 'tp24' else '')
    caption(fid, f"Weeks 3–4 global {FNAME[field]} tercile RPSS and 10th/90th-percentile BSS (Weigel-debiased, drift-corrected, both refs, "
            f"95 % CI) on the IFS-reforecast common starts (2019–24, n = {n}; IFS = reforecast, model version 2025, 11 members; UC-S2S and FuXi-S2S 30 "
            f"members; x labels: '{lo_w} 10 %' = event below the 10th percentile, '{hi_w} 10 %' = event above the 90th percentile) · "
            f"vs trend-adj. clim.: RPSS {tx('rpss', None, 'trend', S)}; BSS > 90th pct {tx('bss', 'hi', 'trend', S)}; BSS < 10th "
            f"pct {tx('bss', 'lo', 'trend', S)}; vs 1991–2020 clim.: BSS > 90th pct {tx('bss', 'hi', 'fixed', S)}; BSS < 10th pct "
            f"{tx('bss', 'lo', 'fixed', S)} (event edges = q10/q90 of each system's own ERA5 reference ensemble: IFS t2m daily mean of "
            f"the previous day, rainfall 24 h total; same edges/BSS code for all systems){dry}; the ECMWF literature band of v2 is dropped; UC-S2S SST-anomaly not shown · "
            f"exploratory · "
            f"`{T3}/system_common.csv` (RPSS), `{T3}/bss_common.csv` (BSS)")


# ============================================================== A05
def _n_maps(sy, field):
    dj = json.loads((EV / 'score' / sy / f'{field}_g15' / 'done_dc.json').read_text())
    return sum(1 for s in dj['starts'] if int(s[:4]) <= 2024)


def fig_A05(field='t2m', metric='crpss_trend', win='w34'):
    import xarray as xr
    S = [s for s in SYSTEMS_V3 if (EV / 'score' / s.key / f'{field}_g15' / 'maps_dc.nc').exists()][:4]
    p, f = new_fig()
    W_, H_ = FIGSIZE
    mw = 1.98
    mh = mw * 165 / 360
    x0s = [0.58, 2.62]
    y0s = [H_ - 0.30 - mh, H_ - 0.30 - mh - 0.53 - 0.30 - mh]
    vals, ns = {}, {}
    for k, s in enumerate(S):
        i, j = divmod(k, 2)
        ax = f.add_axes([x0s[j] / W_, y0s[i] / H_, mw / W_, mh / H_])
        ds = xr.open_dataset(EV / 'score' / s.key / f'{field}_g15' / 'maps_dc.nc')
        z = ds[f'{metric}_dc'].sel(subset='2019-24|all', window=win).values
        im = V2._map(ax, z, 0.5, ylabel=(j == 0))
        vals[s.key] = V2._amean(z, ds.lat.values)
        ns[s.key] = _n_maps(s.key, field)
        ax.set_title(s.label, fontsize=FS_PANEL, loc='left')
        ax.text(0.015, 0.03, f'n = {ns[s.key]}, mean {vals[s.key]:+.2f}'.replace('-', '−'), transform=ax.transAxes, ha='left',
                va='bottom', fontsize=FS_TICK, bbox=dict(fc='white', ec='none', alpha=0.85, pad=1.0))
    V2._cbar(f, im, [4.72 / W_, 0.42 / H_, 0.11 / W_, 2.6 / H_], 'CRPSS vs trend-adj. clim., 2019–24\n> 0: better than clim.',
             ticks=[-0.5, -0.25, 0, 0.25, 0.5])
    save(f, 'A05', f'maps_{metric}_{field}_{win}')
    caption('A05', f"Weeks 3–4 {FNAME[field]} CRPSS vs trend-adjusted climatology per grid point, starts 2019–24 (each system its own starts: "
            + ', '.join(f'{s.short} n = {ns[s.key]}' for s in S) + '; IFS = reforecast, model version 2025, 11 members) · cos-lat area mean '
            'of point CRPSS: ' + ', '.join(f'{s.short} {vals[s.key]:+.3f}' for s in S) +
            f" · exploratory · `{EV}/score/<system>/{field}_g15/maps_dc.nc` (crpss_trend_dc, subset 2019-24|all)")


# ============================================================== A07
def fig_A07():
    L = T('landocean_common.csv')
    S = [s for s in SYSTEMS_V3 if any(r['system'] == s.key for r in L)]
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
                ax.barh(y, v, bh * 0.92, color=s.color)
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
    f.supxlabel('CRPSS, weeks 3–4 (0 = trend-adj. clim.); n = 307', fontsize=FS_LABEL, x=0.6, y=0.005)
    _legend(f, S, kind='patch', x=0.6)
    save(f, 'A07', 'land_ocean_crpss_w34')
    caption('A07', f"Weeks 3–4 CRPSS vs trend-adjusted climatology over land and ocean per region, t2m / rainfall / z500, 3 systems on the "
            f"IFS-reforecast common starts (2019–24, n = {g[('ifs_rf', 't2m', 'global', 'land')][3]}; IFS reforecast 11 members) · t2m globe "
            "land / ocean: " + ', '.join(f"{s.short} {g[(s.key, 't2m', 'global', 'land')][0]:+.3f} / {g[(s.key, 't2m', 'global', 'ocean')][0]:+.3f}"
                                         for s in S) + '; rainfall globe land / ocean: ' +
            ', '.join(f"{s.short} {g[(s.key, 'tp24', 'global', 'land')][0]:+.3f} / {g[(s.key, 'tp24', 'global', 'ocean')][0]:+.3f}" for s in S) +
            f" · exploratory · `{T3}/landocean_common.csv`")


# ============================================================== A08 scorecards vs IFS reforecast
def card_index_ifs(a, b):
    idx = {}
    for p in (EV / 'compare' / f'ifs_paired_acc11_{a}_{b}.csv', T3 / f'paired_w12_{a}_{b}.csv'):
        for r in rows(p):
            if r['window'] in ('w12', 'w34', 'w56'):
                idx[(r['field'], r['region'], r['metric'], r['reference'], r['window'])] = dict(r, src=str(p))
    return idx


def fig_A08(a=CFG.SYSKEY, b='ifs_rf'):
    V2.card_index = card_index_ifs
    xl = 'lead window; n = 307 (OLR 185)'
    ua = V2.scorecard('A08a', 'scorecard_crpss_ucs2s_vs_ifsreforecast', a, b, 'crpss', ('trend',), V2.CARD_ROWS, 0.10,
                      cblabel='ΔCRPSS × 100 vs IFS reforecast\n> 0: UC-S2S better', xlabel=xl)
    ub = V2.scorecard('A08b', 'scorecard_acc_ucs2s_vs_ifsreforecast', a, b, 'acc', ('trend',), V2.CARD_ROWS, 0.10,
                      cblabel='Δ centred ACC × 100 vs IFS reforecast\n> 0: UC-S2S better', xlabel=xl)
    src = f'`{EV}/compare/ifs_paired_acc11_{a}_{b}.csv` (weeks 3–4, 5–6), `{T3}/paired_w12_{a}_{b}.csv` (weeks 1–2)'

    def tl(u, w):
        return '; '.join(f"{FNAME[f_]} {RNAME[r_]} {V2._cellv(u, (f_, r_), 'trend', w)}" for f_, r_ in V2.CARD_ROWS if f_ != 'sst')
    for fid, u, what in (('A08a', ua, 'ΔCRPSS × 100 (each vs its own trend-adjusted reference; weeks 1–2 = weekly CRPS of weeks 1 and 2 '
                                      'pooled)'),
                         ('A08b', ub, 'Δ centred ACC × 100 (11-member ensemble means for both; weeks 1–2 = 14-day mean)')):
        if not u:
            continue
        t = {w: V2._count(u, w) for w, _ in V2.WCOL}
        caption(fid, f"UC-S2S − IFS reforecast (model version 2025, 11 members; UC-S2S 30 members for CRPS), {what}; common starts "
                f"2019–24, n = 307 (OLR 185); SST row n/a (no IFS SST) · robust better / worse of 10 cells: weeks 1–2 {t['w12'][0]}/"
                f"{t['w12'][1]}, weeks 3–4 {t['w34'][0]}/{t['w34'][1]}, weeks 5–6 {t['w56'][0]}/{t['w56'][1]}; weeks 3–4: {tl(u, 'w34')} · "
                f"grades: CI + same sign in 2019–21 and 2022–24 · exploratory (pre-registered secondary comparison) · {src}")


# ============================================================== A02 scorecards UC-S2S - FuXi-S2S (v2 layout, plain only)
def fig_A02(a=CFG.SYSKEY, b='fuxi'):
    V2.card_index = _CARD_ORIG
    sb = V2.SYS[b]
    ua = V2.scorecard('A02a', 'scorecard_crpss_ucs2s_vs_fuxis2s', a, b, 'crpss', ('trend',), V2.CARD_ROWS, 0.10,
                      cblabel='ΔCRPSS × 100 (trend-adj. clim.)\n> 0: UC-S2S better')
    ub = V2.scorecard('A02b', 'scorecard_acc_ucs2s_vs_fuxis2s', a, b, 'acc', ('trend',), V2.CARD_ROWS, 0.10, extra_rows=('nino34', 'mjo'),
                      cblabel='Δ centred ACC × 100\n> 0: UC-S2S better')
    uc = V2.scorecard('A02c', 'scorecard_patternacc_ucs2s_vs_fuxis2s', a, b, 'acc_pattern', ('trend',), V2.CARD_ROWS, 0.10,
                      cblabel='Δ uncentred pattern ACC × 100\n> 0: UC-S2S better')
    HA, SC2 = V2.HA, V2.SC2
    src = (f'`{HA}/scorecard/paired_{a}_vs_{b}_<field>.csv` (weeks 3–4, 5–6), `{SC2}/paired_v2_{a}_vs_{b}.csv` (weeks 1–2; all '
           f'pattern-ACC rows)')

    def tlist(u, w):
        return '; '.join(f"{FNAME[f_]} {RNAME[r_]} {V2._cellv(u, (f_, r_), 'trend', w)}" for f_, r_ in V2.CARD_ROWS if r_ == 'tropics')
    for fid, u, txt in (
            ('A02a', ua, f"UC-S2S − {sb.label}, ΔCRPSS × 100 vs trend-adjusted climatology (each system vs its own ERA5 sampling: UC-S2S "
                         f"00 UTC, FuXi daily mean; weeks 1–2 = weekly CRPS of weeks 1 and 2 pooled; {SYSDESC}, 30 members, "
                         f"FuXi 30 members, all starts 2019–26)"),
            ('A02b', ub, f"UC-S2S − {sb.label}, Δ centred ACC × 100 (trend-adjusted climatology anomalies) + Niño-3.4 ΔACC, MJO Δ mean "
                         f"daily COR (weeks 1–2 = 14-day mean; {SYSDESC}, 30 members, FuXi 30 members)"),
            ('A02c', uc, f"UC-S2S − {sb.label}, Δ uncentred pattern ACC × 100 (per-start cos-lat pattern correlation of anomalies vs the "
                         f"trend-adjusted climatology, mean over starts = package metric acc_pattern; for comparison with the centred ACC "
                         f"in A02b)")):
        if not u:
            continue
        t = {w: V2._count(u, w) for w, _ in V2.WCOL}
        extra = ''
        if fid == 'A02b':
            extra = (f"; MJO weeks 3–4 {V2._cellv(u, ('mjo', 'mjo'), 'trend', 'w34')}; Niño-3.4 "
                     f"{V2._cellv(u, ('nino34', 'nino34'), 'trend', 'w34')}")
        caption(fid, f"{txt} · robust better / worse of 12 field cells: weeks 1–2 {t['w12'][0]}/{t['w12'][1]}, weeks 3–4 "
                f"{t['w34'][0]}/{t['w34'][1]}, weeks 5–6 {t['w56'][0]}/{t['w56'][1]}; weeks 3–4 tropics: {tlist(u, 'w34')}{extra} · "
                f"exploratory · {src}")


# ============================================================== A05s seasons (appendix; v2 IDs kept: A05sb = UC-S2S plain, A05sc = FuXi)
def fig_A05s(field='t2m', metric='crpss_trend', win='w34'):
    import xarray as xr
    ids = {CFG.SYSKEY: 'A05sb', 'fuxi': 'A05sc'}
    W_, H_ = FIGSIZE
    mw = 1.90
    mh = mw * 165 / 360
    x0s = [0.58, 2.62]
    y0s = [H_ - 0.30 - mh, H_ - 0.30 - mh - 0.53 - 0.30 - mh]
    allv = {}
    for s in V2.SYSTEMS:
        p, f = new_fig()
        ds = xr.open_dataset(OD / 'score' / s.key / f'{field}_g15' / 'maps_dc.nc')
        for k, sn in enumerate(V2.SEAS):
            i, j = divmod(k, 2)
            ax = f.add_axes([x0s[j] / W_, y0s[i] / H_, mw / W_, mh / H_])
            z = ds[f'{metric}_dc'].sel(subset=f'pooled|{sn}', window=win).values
            im = V2._map(ax, z, 0.5, ylabel=(j == 0))
            allv[(s.key, sn)] = V2._amean(z, ds.lat.values)
            ax.set_title(f'{sn} starts', fontsize=FS_PANEL, loc='left')
            V2._mean_label(ax, allv[(s.key, sn)])
        V2._cbar(f, im, [4.72 / W_, 0.42 / H_, 0.11 / W_, 2.6 / H_], f'{s.label}\nCRPSS vs trend-adj. clim.\n> 0: better than clim.',
                 ticks=[-0.5, -0.25, 0, 0.25, 0.5])
        fid = ids[s.key]
        save(f, fid, f'maps_{metric}_{field}_{win}_seasons_{s.short.lower().replace("-", "")}')
        caption(fid, f"Appendix: weeks 3–4 {FNAME[field]} CRPSS (trend-adjusted ref.) maps of {s.label} by start season "
                f"(≈ 100 starts each) · cos-lat area mean DJF/MAM/JJA/SON: " + ' / '.join(f'{allv[(s.key, sn)]:+.3f}' for sn in V2.SEAS) +
                f" · exploratory · `{OD}/score/{s.key}/{field}_g15/maps_dc.nc` (pooled|<season>)")
    return allv


# ============================================================== A06 difference maps (appendix): UC-S2S − FuXi only
def fig_A06_one(field, fid, key_='crpss_trend', win='w34', a=CFG.SYSKEY, b='fuxi'):
    """single difference map (UC-S2S - FuXi-S2S), centred and larger than the two-panel v2 layout."""
    import xarray as xr
    p, f = new_fig()
    W_, H_ = FIGSIZE
    mw = 3.8
    mh = mw * 165 / 360
    x0, y0 = 0.95, H_ - 0.30 - mh
    ds = xr.open_dataset(V2.HA / 'diffmaps' / f'diff_{a}_vs_{b}_{field}.nc')
    sel = dict(subset='all', window=win)
    d = ds[f'{key_}_d'].sel(**sel).values
    sg = ds[f'{key_}_sig'].sel(**sel).values
    vm = 0.2
    ax = f.add_axes([x0 / W_, y0 / H_, mw / W_, mh / H_])
    im = V2._map(ax, d, vm, sig=sg)
    ax.set_title(f'{V2.SYS[a].short} − {V2.SYS[b].short}', fontsize=FS_PANEL, loc='left')
    fin = np.isfinite(d)
    w = np.cos(np.deg2rad(ds.lat.values))[:, None] * fin
    pos = float((w * ((sg > 0) & (d > 0))).sum() / w.sum())
    neg = float((w * ((sg > 0) & (d < 0))).sum() / w.sum())
    n = int(ds['n_starts'].sel(**sel))
    cb = V2._cbar(f, im, [(x0 + 0.3) / W_, 0.58 / H_, (mw - 0.6) / W_, 0.10 / H_], f'{FNAME[field]} ΔCRPSS (> 0: {V2.SYS[a].short} better)',
                  ticks=[-vm, 0, vm], orientation='horizontal')
    cb.set_ticklabels(['−0.2', '0', '0.2'])
    save(f, fid, f'diffmaps_{key_}_{FNAME[field]}_{win}')
    caption(fid, f"Appendix: weeks 3–4 {FNAME[field]} ΔCRPSS (trend-adjusted ref.) per grid point, UC-S2S − FuXi-S2S, paired by start, all "
            f"starts (n = {n}); dots = significant at Wilks FDR α = 0.1 · {100 * pos:.0f} % of area significantly better, {100 * neg:.0f} % "
            f"worse · exploratory · `{V2.HA}/diffmaps/diff_{a}_vs_{b}_{field}.nc`")


def fig_A06():
    fig_A06_one('t2m', 'A06a')
    fig_A06_one('tp24', 'A06b')


# ============================================================== A09 summary
def fig_A09():
    S = SYSTEMS_V3
    flds = ['t2m', 'tp24', 'z500', 'sst', 'olr', 'u850']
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
                r = sysrow(s.key, fl, 'w34', rn, 'crpss', 'trend')
                if not r:
                    continue
                v, lo, hi = fnum(r['value']), fnum(r['ci_lo']), fnum(r['ci_hi'])
                xx = i + (k - (len(S) - 1) / 2) * bw
                ax.bar(xx, v, bw * 0.92, color=s.color)
                ax.errorbar(xx, v, [[v - lo], [hi - v]], color=GREY if s.color == '#000000' else 'k', lw=0.9, capsize=1.5)
                vals[(s.key, fl, rn)] = (v, lo, hi, int(r['n_starts']))
        ax.set_xticks(range(len(flds)))
        ax.set_xticklabels(['t2m', 'rain', 'z500', 'SST', 'OLR', 'u850'])
        ax.set_title(RNAME[rn], fontsize=FS_PANEL)
        ax.set_xlabel('field; n = 307 (OLR 185)', labelpad=1)
        if j == 0:
            ax.set_ylabel('CRPSS, weeks 3–4\n(0 = trend-adj. clim.)', linespacing=1.0)
        else:
            ax.tick_params(labelleft=False)
        ax.grid(axis='y', color='#e6e6e6', lw=0.6)
    _legend(f, S, kind='patch')
    save(f, 'A09', 'summary_crpss_w34_3systems')

    def tx(rn):
        return '; '.join(f"{FNAME[fl]} " + ' / '.join(f"{vals[(s.key, fl, rn)][0]:.3f}" if (s.key, fl, rn) in vals else 'n/a' for s in S)
                         for fl in flds)
    caption('A09', f"Weeks 3–4 CRPSS (trend-adjusted ref., drift-corrected, 95 % block-bootstrap CI over starts, block 4, 1,000 draws) of "
            f"UC-S2S / FuXi-S2S (30 members) / IFS reforecast (model version 2025, 11 members) on the IFS-reforecast "
            f"common starts 2019–24 (n = 307; OLR n = 185; SST: the same 307 starts, **no IFS SST, so the IFS slot is empty**) · globe: "
            f"{tx('global')} · tropics: {tx('tropics')} · exploratory · `{T3}/system_common.csv`")


# ============================================================== FIX6 old vs new weeks 3-4 CRPSS by field
def fix6_rows():
    """per field x region: CRPSS (trend-adj. ref.) of the old plain run and of the new baseline, each with a 95 % block-bootstrap CI, on the
    starts both runs used (all 403; same code and seed as the package tables), + the paired difference row of tables_A/paired_v2b_minus_plain.csv."""
    import xarray as xr
    from aurora_eval.bing_eval import core as K
    from aurora_eval.bing_eval import stats as ST
    w = K.WK.index('w34')
    PT = [r for r in rows(CFG.V5 / 'tables_A' / 'paired_v2b_minus_plain.csv') if r['window'] == 'w34' and r['metric'] == 'crpss'
          and r['reference'] == 'trend']
    out = []
    for f in ['t2m', 'tp24', 'z500', 'sst', 'olr', 'u850']:
        P_ = {}
        for key in ('ucs2s_plain', 'ucs2s_v2b'):
            sd = CFG.OD5 / 'score' / key / f'{f}_g15'
            dj = json.loads((sd / 'done_dc.json').read_text())
            ps = xr.open_dataset(sd / 'perstart_dc.nc')
            P_[key] = (dj['starts'], ps)
        common = sorted(set(P_['ucs2s_plain'][0]) & set(P_['ucs2s_v2b'][0]))
        ix = {k: np.array([P_[k][0].index(c) for c in common]) for k in P_}
        used = np.ones(len(common), bool)
        for k in P_:
            used &= P_[k][1]['used_dc'].values[ix[k], w].astype(bool)
        keep = np.flatnonzero(used)
        for rn in ('global', 'tropics'):
            j = K.RK.index(rn)
            rec = dict(field=f, region=rn, n_starts=int(keep.size))
            for key, tag in (('ucs2s_plain', 'old'), ('ucs2s_v2b', 'new')):
                ps = P_[key][1]
                c = ps['crps_dc'].values[ix[key][keep], w, j].astype(np.float64)
                cr = ps['cc_trend_dc'].values[ix[key][keep], w, j].astype(np.float64)

                def stat(q, c=c, cr=cr):
                    return 1 - np.nansum(c[q]) / np.nansum(cr[q])
                full, ci, _ = ST.boot_scalar(stat, keep.size, 4, 1000, 20261111)
                rec.update({f'{tag}': full, f'{tag}_lo': ci[0], f'{tag}_hi': ci[1]})
            pr = [r for r in PT if r['field'] == f and r['region'] == rn][0]
            rec.update(diff=fnum(pr['diff']), diff_lo=fnum(pr['ci_lo']), diff_hi=fnum(pr['ci_hi']), grade=pr['grade'], paired_n=int(pr['n_starts']),
                       paired_new=fnum(pr['a']), paired_old=fnum(pr['b']))
            out.append(rec)
    import csv as _csv
    with open(CFG.V5 / 'tables_A' / 'fix6_w34_old_new.csv', 'w', newline='') as fo:
        wr = _csv.DictWriter(fo, fieldnames=list(out[0]))
        wr.writeheader()
        wr.writerows(out)
    return out


def fig_FIX6():
    import matplotlib.patches as mp
    R_ = fix6_rows()
    flds = ['t2m', 'tp24', 'z500', 'sst', 'olr', 'u850']
    p, f = new_fig()
    boxes = [[0.125, 0.665, 0.865, 0.20], [0.125, 0.26, 0.865, 0.20]]
    OLD, NEW = '#9BC4E2', '#0072B2'
    gl = {'robust': 'robust', 'suggestive': 'suggestive', 'noise': 'noise'}
    ax0 = None
    for i, rn in enumerate(('global', 'tropics')):
        ax = f.add_axes(boxes[i], sharey=ax0)
        ax0 = ax0 or ax
        ax.axhline(0, color=GREY, lw=0.8)
        labs = []
        for k, fl in enumerate(flds):
            r = [x for x in R_ if x['field'] == fl and x['region'] == rn][0]
            for d, tag, col in ((-0.2, 'old', OLD), (0.2, 'new', NEW)):
                ax.bar(k + d, r[tag], 0.38, color=col)
                ax.errorbar(k + d, r[tag], [[r[tag] - r[f'{tag}_lo']], [r[f'{tag}_hi'] - r[tag]]], color='k', lw=0.8, capsize=1.5)
            labs.append(f"{FNAME[fl]}\n{100 * r['diff']:+.1f}\n{gl[r['grade']]}".replace('-', '−'))
        ax.set_xticks(range(len(flds)))
        ax.set_xticklabels(labs, linespacing=0.9)
        ax.text(0.01, 0.97, RNAME[rn], transform=ax.transAxes, ha='left', va='top', fontsize=FS_PANEL)
        ax.grid(axis='y', color='#e6e6e6', lw=0.6)
        ax.set_xlim(-0.6, len(flds) - 0.4)
        ax.tick_params(axis='x', length=0)
    ax0.set_ylim(-0.1, 0.55)
    ax0.set_yticks([0, 0.2, 0.4])
    f.supylabel('CRPSS, weeks 3–4\n(0 = trend-adj. clim.)', fontsize=FS_LABEL, x=0.005, linespacing=1.0)
    f.legend(handles=[mp.Patch(color=OLD, label='old run (plain, day-1 SST jump)'), mp.Patch(color=NEW, label='new baseline (v2b)')], loc='upper center',
             ncol=2, frameon=False, bbox_to_anchor=(0.56, 1.02), fontsize=FS_TICK)
    f.supxlabel('field, Δ (new − old) CRPSS × 100, grade of the paired difference', fontsize=FS_LABEL, x=0.56, y=0.012)
    save(f, 'FIX6', 'old_vs_new_crpss_w34')
    def tx(rn):
        return '; '.join(f"{FNAME[x['field']]} {x['old']:.3f} → {x['new']:.3f} (Δ {100 * x['diff']:+.2f} ({100 * x['diff_lo']:+.2f}…{100 * x['diff_hi']:+.2f}) "
                         f"{x['grade']})" for x in R_ if x['region'] == rn)
    n = sorted({x['n_starts'] for x in R_})
    caption('FIX6', f"Old vs new weeks 3–4 CRPSS vs trend-adjusted climatology by field (old = plain run with the day-1 SST jump, new = v2b with corrected "
            f"inputs, MC dropout on and independent seeds per start, i.e. the whole baseline change, not the input fix alone; both 30 members, drift-corrected, starts both runs used: n = {'/'.join(map(str, n))}; "
            f"bars = CRPSS with 95 % block-bootstrap CI, tick labels = Δ new − old × 100 and the grade of the paired difference: robust = CI excludes 0 and "
            f"same sign in 2019–24 and 2025–26; SST: the old score files are pre-mask, so the SST difference is not only the fix) · globe: {tx('global')} · "
            f"tropics: {tx('tropics')} · exploratory · `{CFG.V5}/tables_A/fix6_w34_old_new.csv`, `{CFG.V5}/tables_A/paired_v2b_minus_plain.csv`")


def write_captions():
    p = OUT / 'captions_v5_A.md'
    old = {}
    if p.exists():
        for ln in p.read_text().splitlines():
            if ln.startswith('- **'):
                old[ln.split('**')[1]] = ln
    for fid, t in V2.CAPTIONS.items():
        old[fid] = f"- **{fid}** (`{Path(V2.CHECKS.get(fid, {}).get('file', '')).name}`): {t}"
    order = sorted(old)
    p.write_text('# v5 slide figures (UC-S2S baseline v2b vs FuXi-S2S vs IFS), A family — captions (one line per figure: what it shows · key numbers · '
                 'grade · IFS product, members, n starts · source)\nGenerated by `figures/earlier_sets/bing_slides_v5_A.py` (s2storm branch bing-figs-v5-A; tables '
                 '`figures/earlier_sets/bing_v5_A_tables.py`, chain `figures/earlier_sets/bing_v5_A_run.py`). "UC-S2S" = the new baseline `' + CFG.SYSKEY + '` (plain UC-S2S V2 '
                 'checkpoints rollout_ckpt_1000 + pp_si_ckpt_10800, corrected input files [skin_temperature NaN over the ocean], MC dropout on, independent '
                 'seeds per start, 403 starts × 30 members, hc_v2); the old plain run (`ucs2s_plain`) is shown only in FIX6 and the old-vs-new table. '
                 'IFS = IFS reforecast (Bing, 2019–24, model version 2025, 11 members), system `ifs_rf`; IFS real time '
                 '(2025–26) is not drawn. FuXi-S2S and IFS entries are unchanged from v4. Scorecard cells: Δ × 100, bold + boxed = robust, normal = '
                 'suggestive, faint = noise; CI in parentheses.\n\n'
                 + '\n'.join(old[k] for k in order) + '\n')
    cj = OUT / 'checks_v5_A.json'
    prev = json.loads(cj.read_text()) if cj.exists() else {}
    prev.update(V2.CHECKS)
    cj.write_text(json.dumps(prev, indent=1, ensure_ascii=False))


def main(argv=None):
    OUT.mkdir(parents=True, exist_ok=True)
    want = (sys.argv[1:] if argv is None else argv) or ['A03', 'A04', 'A05', 'A07', 'A08', 'A09', 'A02', 'A05s', 'A06'] + ([] if CFG.TEST else ['FIX6'])
    for w in want:
        if w == 'A03':
            fig_A03()
        elif w == 'A04':
            fig_A04('t2m', 'A04a')
            fig_A04('tp24', 'A04b')
        elif w == 'A05':
            fig_A05()
        elif w == 'A07':
            fig_A07()
        elif w == 'A08':
            fig_A08()
        elif w == 'A09':
            fig_A09()
        elif w == 'A02':
            fig_A02()
        elif w == 'A05s':
            fig_A05s()
        elif w == 'A06':
            fig_A06()
        elif w == 'FIX6':
            fig_FIX6()
    write_captions()
    bad = {k: v['errors'] for k, v in V2.CHECKS.items() if v['errors']}
    print(f'{len(V2.CHECKS) - len(bad)}/{len(V2.CHECKS)} figures pass the checks')
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main())
