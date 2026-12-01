#!/usr/bin/env python
"""Aurora slide figures v5, B set: copy of bing_slides_v4_B.py with the baseline UC-S2S system configurable.

    V5_SYS=ucs2s_v2b|ucs2s_plain  [V5_OUT=<dir>]  python figures/earlier_sets/bing_slides_v5_B.py [b01 ... b07 fix5 fix5b b06b | all]

Default system = ucs2s_v2b (new baseline: hc_v2, corrected inputs, MC dropout on, independent seeds per start); caches per system:
v2b -> runs/bing/eval/v2b/helperB (cache/agg_ucs2s_v2b.npz, profile/ucs2s_v2b_<t|u>.npz), scores runs/bing/eval/v2b/score/ucs2s_v2b.
With V5_SYS=ucs2s_plain the old v1.5 caches/scores are used (blocking test: must reproduce slides_v4).
Curve / colour of "UC-S2S" is the plain-UC-S2S colour. FuXi and IFS entries are unchanged (see bing_slides_v4_B.py header for the sources).
FIX5 / FIX5b: SST / t2m by lead, old vs new vs ERA5 (data: figures/earlier_sets/bing_v5_B_sst_lead.py); B06b: rank histograms old vs new.
"""
from __future__ import annotations
import sys as _sys, pathlib as _pl
_A = next(q for q in _pl.Path(__file__).resolve().parents if (q / 'aurora_eval').is_dir())
_sys.path[:0] = [str(_A)] + [str(_A / d) for d in ('scripts', 'figures', 'figures/earlier_sets', 'figures/archive')]

import csv
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np

import bing_slides_v2_B as V                                         # noqa: E402
from bing_slides_v2_B import B, G, L42, LEADS, plt, matplotlib, Line2D, tag, save, lead_axis, mean_band   # noqa: E402,F401

R = V.R
SYS = os.environ.get('V5_SYS', 'ucs2s_v2b')
P4 = os.environ.get('V6_PLAIN', '1') == '1'          # 1: four systems (v2b, plain old inputs dashed, FuXi, IFS); 0: v5 three-system path (blocking test)
SUF = '_4s' if P4 else ''
PLAIN_C = '#56B4E9'
assert SYS in ('ucs2s_v2b', 'ucs2s_plain'), SYS
V.OUT = Path(os.environ.get('V5_OUT', R / 'runs/bing/eval/v1.5/slides_v6'))
V.CAPS = V.OUT / ('captions_v6_B.md' if P4 else 'captions_v6_B_3sys_test.md')
V2B = R / 'runs/bing/eval/v2b'
V.HB_SYS['ucs2s_v2b'] = V2B / 'helperB'
V.SC_SYS['ucs2s_v2b'] = V2B / 'score'
if P4:
    V.SYSTEMS = [V.System('ucs2s_v2b', 'UC-S2S (fixed inputs)', '#0072B2'), V.System('ucs2s_plain', 'UC-S2S (old inputs)', PLAIN_C),
                 V.System('fuxi', 'FuXi-S2S', '#000000')]
    V.ERA5_C = '#6B6B6B'
    V.ZERO_C = '#6B6B6B'
else:
    V.SYSTEMS = [V.System(SYS, 'UC-S2S', '#0072B2'), V.System('fuxi', 'FuXi-S2S', '#000000')]     # colour as v3/v4

# ---- dashed / hatched style for the old-inputs system (colour-keyed monkeypatches, active only with P4)
import matplotlib.axes as _max                                                                  # noqa: E402
_oplot, _obar = _max.Axes.plot, _max.Axes.bar


def _plot(self, *a, **k):
    if P4 and k.get('color') == PLAIN_C and 'ls' not in k and 'linestyle' not in k and 'marker' not in k.get('fmt', ''):
        k['ls'] = (0, (5, 2))
    return _oplot(self, *a, **k)


def _bar(self, *a, **k):
    if P4 and k.get('color') == PLAIN_C:
        k.update(hatch='///', edgecolor='white', linewidth=0)
    return _obar(self, *a, **k)


_max.Axes.plot, _max.Axes.bar = _plot, _bar
_omb = V.mean_band


def _mean_band(ax, x, Y, c, alpha=0.13):
    m = np.nanmean(Y, 0)
    ax.fill_between(x, np.nanpercentile(Y, 10, 0), np.nanpercentile(Y, 90, 0), color=c, alpha=alpha * (0.6 if c == PLAIN_C else 1), lw=0)
    ax.plot(x, m, color=c, lw=1.8)
    return m


V.mean_band = _mean_band
mean_band = _mean_band


def _sys_handles(systems, lw=2.5):
    return [Line2D([], [], color=s.color, lw=lw, ls=(0, (5, 2)) if (P4 and s.color == PLAIN_C) else '-', label=s.label) for s in systems]


V.sys_handles = _sys_handles
HEAD = '# Captions, figures v5 (UC-S2S baseline %s vs FuXi-S2S vs IFS; the SST-anomaly system is not shown), B set (one line per figure)\n\n' % SYS
IFSC = R / 'runs/bing/eval/ifs/score'
_VER = 'v2b' if SYS == 'ucs2s_v2b' else 'v1.5'
_orig_caption = V.caption


def _fix_src(src):
    """source paths in captions: UC-S2S caches / scores of the v5 system, FuXi caches stay in v1.5 (score copies are hard links in v2b)."""
    src = src.replace('runs/bing/eval/v1.5/helperB/cache/agg_<sys>.npz', f'runs/bing/eval/{_VER}/helperB/cache/agg_<sys>.npz (UC-S2S) / '
                      'runs/bing/eval/v1.5/helperB/cache/agg_fuxi.npz (FuXi)')
    src = src.replace('runs/bing/eval/v1.5/helperB/profile/<sys>_<t|u>.npz', f'runs/bing/eval/{_VER}/helperB/profile/<sys>_<t|u>.npz')
    src = src.replace('runs/bing/eval/v1.5/score/<sys>/', f'runs/bing/eval/{_VER}/score/<sys>/')
    return src


V.caption = lambda fid, png, text, grade, source: _orig_caption(fid + SUF, png, text, grade, _fix_src(source))
_orig_save = V.save
V.save = lambda f, fid, short: _orig_save(f, fid + SUF, short)
save = V.save
IFSD = V.HB / 'ifs'
AI = list(V.SYSTEMS)                     # UC-S2S (plain checkpoints), FuXi-S2S
IFS = V.System('ifs_rf', 'IFS reforecast', '#CC79A7')
IFS_PROD = 'IFS reforecast (model version 2025, 11 members, 2019–24)'
FS = V.FS_MIN


def caption(fid, png, text, grade, source, ifs_note):
    if not V.CAPS.exists():
        V.CAPS.parent.mkdir(parents=True, exist_ok=True)
        V.CAPS.write_text(HEAD)
    V.caption(fid, png, f'{text} · IFS: {ifs_note}', grade, source)


def legend4(f, handles, y=0.995):
    """<= 4 entries in 2 rows x 2 columns, read row-wise."""
    assert len(handles) <= 4
    order = [0, 2, 1, 3][:len(handles)] if len(handles) == 4 else list(range(len(handles)))
    f.legend(handles=[handles[i] for i in order], loc='upper center', ncol=len(handles) if len(handles) <= 3 else 2, frameon=False, bbox_to_anchor=(0.5, y),
             borderaxespad=0.1, fontsize=V.FS_LEGEND, columnspacing=1.2)


def ifs_label(n, m=11):
    return f'IFS reforecast (n = {n}, {m} m.)'


def handles(ifs_n, lw=2.5, bar=False):
    L = lambda c, l: Line2D([], [], color=c, lw=6 if bar else lw, ls=(0, (5, 2)) if (P4 and not bar and c == PLAIN_C) else '-', label=l)
    return [L(s.color, s.label) for s in AI] + ([L(IFS.color, ifs_label(*ifs_n))] if ifs_n else [])


def no_ifs(ax, what):
    ax.text(0.5, 0.5, f'no IFS {what}', transform=ax.transAxes, ha='center', va='center', fontsize=FS, color=IFS.color)


# ------------------------------------------------------------------ IFS data
def ifs_done(field, corr='raw'):
    p = IFSC / IFS.key / f'{field}_g15' / f'done_{corr}.json'
    if not p.exists():
        return None
    j = json.loads(p.read_text())
    return len(j['starts']), j['members']


def ifs_map(field):
    import xarray as xr
    p = IFSC / IFS.key / f'{field}_g15' / 'maps_raw.nc'
    if not p.exists():
        return None
    with xr.open_dataset(p) as ds:
        return ds['bias_raw'].sel(subset='pooled|all', window='w34').values * (G if field == 'z500' else 1.0)


def ifs_rows(field, corr):
    p = IFSC / IFS.key / f'{field}_g15' / f'rows_{corr}.csv'
    if not p.exists():
        return None
    with open(p) as fh:
        return list(csv.DictReader(fh))


_DIAG = {}


def ifs_diag():
    """per-start npz of bing_ifs_diag_B.py -> dict of stacked arrays (NaN where a field is missing)."""
    if 'x' in _DIAG:
        return _DIAG['x']
    files = sorted((IFSD / IFS.key).glob('*.npz'))
    out = {k: [] for k in ('bias_t2m', 'bias_tp24', 'bias_z500', 'hist_model', 'hist_era5')}
    nm = {}
    for p in files:
        z = np.load(p)
        for k in out:
            if k in z.files:
                out[k].append(z[k])
                nm.setdefault(k, set()).add(int(z['n_members_hist']) if k.startswith('hist') else int(z[f'n_mem_{k[5:]}']))
    res = {k: (np.stack(v) if v else None) for k, v in out.items()}
    res['members'] = {k: sorted(v) for k, v in nm.items()}
    _DIAG['x'] = res
    return res


def ai_n_maps(s):
    p = V.scdir(s.key) / 't2m_g15' / 'done_raw.json'
    return len(json.loads(p.read_text())['starts']) if p.exists() else None


# ------------------------------------------------------------------ B01 / B05 (no IFS input): v2 functions with the v4 system list
def _with_note(fn, note):
    orig = V.caption
    V.caption = lambda fid_, png, text, grade, source: orig(fid_, png, f'{text} · IFS: {note}', grade, source)
    try:
        fn()
    finally:
        V.caption = orig


def b01():
    _with_note(V.b01, 'no IFS SST in the reforecast or real-time archive, so no IFS line')


def b05():
    _with_note(V.b05, 'no IFS line: the archive has no 50 or 10 hPa levels (pressure levels 200, 500, 850 hPa only)')


# ------------------------------------------------------------------ B02 maps with an IFS column
def b02(fid, fields, short):
    cols = AI + [IFS]
    maps = {(s.key, fd): (V.bias_map(s, fd) if s is not IFS else ifs_map(fd)) for s in cols for fd in fields}
    ns = len(cols)
    f = plt.figure(figsize=V.FIGSIZE)
    L, Rr, gap = 0.045, 0.995, 0.008
    wcol = (Rr - L - gap * (ns - 1)) / ns
    top, hmap, hcb = 0.84, 0.225, 0.195
    lat = np.linspace(90, -90, 121)
    lon = np.arange(240) * 1.5
    stats = {}
    nI = {fd: ifs_done(fd) for fd in fields}
    nI_any = next((v for v in nI.values() if v), None)
    for i, fd in enumerate(fields):
        cfg = V.MAPF[fd]
        y0 = top - (i + 1) * hmap - i * hcb
        im = None
        for j, s in enumerate(cols):
            ax = tag(f.add_axes([L + j * (wcol + gap), y0, wcol, hmap]), 'map')
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)
            if i == 0:
                hdr = {'ucs2s_v2b': 'UC-S2S\n(fixed inputs)' if P4 else 'UC-S2S', 'ucs2s_plain': 'UC-S2S\n(old inputs)', 'ucs2s_plain_': '', 'fuxi': 'FuXi-S2S',
                       'ifs_rf': f'IFS reforecast\nn = {nI_any[0]}, {nI_any[1]} m.' if nI_any else 'IFS reforecast'}[s.key]
                ax.set_title(hdr, fontsize=V.FS_PANEL, linespacing=1.0)
            if j == 0:
                ax.text(-0.03, 0.5, cfg['name'], transform=ax.transAxes, rotation=90, ha='right', va='center', fontsize=V.FS_PANEL)
            m = maps[(s.key, fd)]
            if m is None:
                ax.set_xlim(0, 358.5)
                ax.set_ylim(-80, 85)
                no_ifs(ax, cfg['name'])
                continue
            im = ax.pcolormesh(lon, lat, m, vmin=-cfg['lim'], vmax=cfg['lim'], cmap=cfg['cmap'], shading='nearest', rasterized=True)
            V.coast(ax)
            ax.set_xlim(0, 358.5)
            ax.set_ylim(-80, 85)
            mu, rms = V.area_stats(m)
            stats[(s.key, fd)] = (mu, rms)
            txt = f'{mu:+.2f}'.replace('-', '−') if cfg['stat'] == 'mean' else f'RMS {rms:.0f} m'
            ax.text(0.02, 0.03, txt, transform=ax.transAxes, fontsize=FS, va='bottom', bbox=dict(fc='white', ec='none', alpha=0.85, pad=0.8))
        cax = tag(f.add_axes([0.2, y0 - 0.052, 0.6, 0.03]), 'cbar')
        cax._v2horiz = True
        cb = f.colorbar(im, cax=cax, orientation='horizontal', extend='both')
        cb.ax.tick_params(labelsize=V.FS_TICK, pad=1)
        cb.set_label(f'{cfg["name"]} bias ({cfg["unit"]}); {cfg["ends"]}', fontsize=V.FS_LABEL, labelpad=1)
    p = save(f, fid, short)
    parts = []
    for fd in fields:
        cfg = V.MAPF[fd]
        g = lambda k: ' / '.join((f'{stats[(s.key, fd)][k]:+.2f}' if k == 0 else f'{stats[(s.key, fd)][k]:.2f}') if (s.key, fd) in stats
                                 else 'n/a' for s in cols)
        parts.append(f'{cfg["name"]} area mean {g(0)} {cfg["unit"]}, RMS {g(1)} {cfg["unit"]}')
    nA = ' / '.join(str(ai_n_maps(s)) for s in AI)
    caption(fid, p, f'Weeks 3–4 (days 15–28) raw bias maps, ensemble mean − ERA5, all starts and seasons; columns '
            f'{" / ".join(s.label for s in cols)} (cos-lat area statistics over valid cells, same order): {"; ".join(parts)}. Number on '
            f'each map = area mean ({"z500: area RMS" if "z500" in fields else "K"}). Starts: AI {nA} (2019–26, 30 members), IFS '
            f'{" / ".join(f"{fd} {nI[fd][0]}" if nI[fd] else f"{fd} none" for fd in fields)} (2019–24)', 'exploratory',
            'runs/bing/eval/v1.5/score/<sys>/<field>_g15/maps_raw.nc and runs/bing/eval/ifs/score/ifs_rf/<field>_g15/maps_raw.nc '
            'bias_raw pooled|all w34', IFS_PROD + ('; IFS t2m verified against the ERA5 daily mean of the 24 h ending at the step (IFS daily-mean '
            '2t), UC-S2S against 00 UTC' if 't2m' in fields else '') + ('; no IFS SST in the archive' if 'sst' in fields else ''))


def b02a():
    b02('B02a', ['t2m', 'sst'], 'bias_maps_t2m_sst_w34')


def b02b():
    b02('B02b', ['tp24', 'z500'], 'bias_maps_rain_z500_w34')


# ------------------------------------------------------------------ B03 drift curves with IFS
def b03(reg=0):
    """v4 layout; if a wider y tick label pushes the axis label off the canvas (v2b numbers), retry with a larger left margin."""
    try:
        _b03(0.115, reg)
    except AssertionError as err:
        print('B03: retry with left margin 0.14:', str(err).splitlines()[1].strip())
        plt.close('all')
        _b03(0.14, reg)


def b03t():
    b03(1)


def _b03(left, reg=0):
    RN = ['globe', 'tropics'][reg]
    SSTN = ['global ocean', 'tropical ocean'][reg]
    panels = [('sfc', 't2m', f'2-m temperature, {RN}', 'bias (K)', 1.0),
              ('sfc', 'sst', f'SST, {SSTN}', 'bias (K)', 1.0),
              ('sfc', 'tp24', f'rainfall, {RN}', 'bias (mm/day)', 1.0),
              ('ua', ('z', 500), f'z500, {RN}', 'bias (m)', G)]
    f, axs = plt.subplots(2, 2, figsize=V.FIGSIZE, sharex=True, gridspec_kw=dict(left=left, right=0.985, top=0.79, bottom=0.14,
                                                                                   wspace=0.33, hspace=0.36))
    D = ifs_diag()
    num = {}
    nI = None
    for k, (kind, var, hdr, ylab, scl) in enumerate(panels):
        ax = tag(axs.flat[k], sharedx=axs[1, k % 2])
        for s in AI:
            if kind == 'sfc':
                Y = V.agg(s, 'sfc_bias')[:, :, B.SFC.index(var), reg] * scl
            else:
                Y = V.agg(s, 'ua_bias')[:, :, B.UA.index(var[0]), B.LEVELS.index(var[1]), reg] * scl
            Y = Y.astype(float).copy()
            if var == 'tp24':
                Y[:, 0] = np.nan
            num[(s.key, k)] = mean_band(ax, LEADS[L42], Y[:, L42], s.color)
        key = {'t2m': 'bias_t2m', 'tp24': 'bias_tp24', ('z', 500): 'bias_z500'}.get(var)
        if key and D[key] is not None:
            Y = D[key][:, :, reg].astype(float) * scl
            Y[:, 0] = np.nan if var != ('z', 500) else Y[:, 0]
            num[(IFS.key, k)] = mean_band(ax, LEADS[L42], Y[:, L42], IFS.color)
            nI = (Y.shape[0], D['members'][key][0] if len(D['members'][key]) == 1 else D['members'][key])
        elif var == 'sst':
            ax.text(0.97, 0.84, 'no IFS SST', transform=ax.transAxes, ha='right', va='center', fontsize=FS, color=IFS.color)
        lead_axis(ax)
        ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(4, steps=[1, 2, 2.5, 5, 10]))
        ax.set_title(hdr)
        ax.set_ylabel(ylab)
        if k >= 2:
            ax.set_xlabel('lead (days)')
    ns = {k: D[f'bias_{k}'].shape[0] for k in ('t2m', 'tp24', 'z500')}
    legend4(f, handles((ns['t2m'], 11)))
    if P4:
        axs[0, 0].text(0.03, 0.04, 'ERA5 = 0', transform=axs[0, 0].transAxes, fontsize=FS, color=V.ERA5_C, va='bottom')
    p = save(f, 'B03' + ('t' if reg else ''), 'global_drift_curves' if reg == 0 else 'tropics_drift_curves')
    cols = AI + [IFS]
    g = lambda k, d, nd=2: ' / '.join(f'{num[(s.key, k)][d]:+.{nd}f}' if (s.key, k) in num else 'n/a' for s in cols)
    caption('B03' + ('t' if reg else ''), p, f'{RN.capitalize()}-mean raw drift (ensemble mean − ERA5, cos-lat) by lead day; line = mean over starts, band = 10–90 % of starts; '
            f'{" / ".join(s.label for s in cols)}: t2m day 10 {g(0, 10)} K, day 28 {g(0, 28)} K; SST day 1 {g(1, 1)} K, day 28 '
            f'{g(1, 28)} K; rainfall day 1 {g(2, 1)} mm/day, day 28 {g(2, 28)} mm/day; z500 day 1 {g(3, 1, 1)} m, day 28 {g(3, 28, 1)} m. '
            f'Starts: ' + ' / '.join(f"{V.agg(s, 'sfc_bias').shape[0]}" for s in AI) + f' (2019–26), IFS t2m {ns["t2m"]}, rainfall {ns["tp24"]}, z500 {ns["z500"]} (2019–24)', 'exploratory',
            'runs/bing/eval/v1.5/helperB/cache/agg_<sys>.npz sfc_bias / ua_bias (global) and runs/bing/eval/v1.5/helperB/ifs/ifs_rf/<date>.npz '
            'bias_<field> (scripts/bing_ifs_diag_B.py)',
            IFS_PROD + f', ensemble mean of all {nI[1] if nI else 11} members; IFS t2m daily mean (24 h ending at the step) vs the ERA5 daily '
            'mean of the same 24 h, rainfall 24 h ending 00 UTC, z500 00 UTC; IFS lead-0 t2m/rainfall undefined; no IFS SST')


# ------------------------------------------------------------------ B04 profiles with IFS points (u 200 / 850 hPa)
def b04():
    lev = np.array(B.LEVELS)
    f, axs = plt.subplots(1, 4, figsize=V.FIGSIZE, sharey=True, gridspec_kw=dict(left=0.115, right=0.985, top=0.72, bottom=0.215,
                                                                                   wspace=0.12))
    panels = [('t', 'bias_raw', 'T bias (K)'), ('u', 'bias_raw', 'u bias (m/s)'), ('t', 'rmse_dc', 'T RMSE (K)'), ('u', 'rmse_dc', 'u RMSE (m/s)')]
    num = {}
    ifsnum = {}
    for k, (v, key, xlab) in enumerate(panels):
        ax = tag(axs[k], sharedy=axs[0])
        for s in AI:
            P = np.load(V.hbdir(s.key) / 'profile' / f'{s.key}_{v}.npz')
            wi = list(P['windows']).index('w34')
            y = P[key][0, wi, :, 0]
            ok = np.isfinite(y)
            ax.plot(y[ok], lev[ok], '-o', color=s.color, lw=1.8, ms=2.5, ls=(0, (5, 2)) if (P4 and s.color == PLAIN_C) else '-')
            num[(s.key, k)] = dict(zip(lev.tolist(), y.tolist()))
        if v == 'u':
            corr, met = ('raw', 'bias') if key == 'bias_raw' else ('dc', 'rmse')
            pts = []
            for L in (200, 850):
                rs = ifs_rows(f'u{L}', corr)
                q = [r for r in (rs or []) if r['metric'] == met and r['region'] == 'global' and r['season'] == 'all' and r['window'] == 'w34'
                     and r['period'] == 'pooled' and r['members'] == '11']
                if q:
                    pts.append((L, float(q[0]['value']), int(q[0]['n_starts'])))
            if pts:
                ax.plot([p[1] for p in pts], [p[0] for p in pts], 's', color=IFS.color, ms=6, zorder=4, mec='white', mew=0.6)
                ifsnum[k] = pts
        if key == 'bias_raw':
            ax.axvline(0, color=V.ZERO_C, lw=0.8, zorder=0)
        ax.set_xlabel(xlab)
        ax.set_title({0: 'bias', 1: 'bias', 2: 'RMSE, drift-\ncorrected', 3: 'RMSE, drift-\ncorrected'}[k], linespacing=1.0)
    ax = axs[0]
    ax.set_yscale('log')
    ax.set_ylim(1000, 5)
    ax.set_yticks([1000, 500, 250, 100, 50, 20, 10, 5], ['1000', '500', '250', '100', '50', '20', '10', '5'])
    ax.set_ylabel('pressure (hPa)')
    for a in axs:
        a.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        a.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(3))
    nI = ifsnum[1][0][2] if 1 in ifsnum else 0
    h = handles((nI, 11))
    h[-1] = Line2D([], [], color=IFS.color, marker='s', lw=0, ms=7, label=ifs_label(nI) + ', u only')
    legend4(f, h)
    p = save(f, 'B04', 'vertical_profiles_w34')
    g = lambda k, L, nd=2, sg=True: ' / '.join((f'{num[(s.key, k)][L]:+.{nd}f}' if sg else f'{num[(s.key, k)][L]:.{nd}f}') for s in AI)
    ip = lambda k, fmtp: ', '.join(f'{L} hPa {fmtp.format(v)}' for L, v, _ in ifsnum.get(k, []))
    caption('B04', p, f'Vertical profiles, weeks 3–4, globe: raw bias (left two) and drift-corrected RMSE (right two) of T and u; '
            f'{" / ".join(s.label for s in AI)}: T bias 50 hPa {g(0, 50)} K, 250 hPa {g(0, 250)} K; u bias 100 hPa {g(1, 100)} m/s, 250 hPa '
            f'{g(1, 250)} m/s, 850 hPa {g(1, 850)} m/s; drift-corrected RMSE u 250 hPa {g(3, 250, 2, False)} m/s, 850 hPa {g(3, 850, 2, False)} m/s '
            f'(30-member ensemble means; UC-S2S has no 200 hPa level, FuXi u 200 hPa bias {num[("fuxi", 1)][200]:+.2f}, RMSE '
            f'{num[("fuxi", 3)][200]:.2f} m/s). IFS reforecast (squares, 11-member ensemble mean, n = {nI}): u bias {ip(1, "{:+.2f}")} m/s; u RMSE '
            f'{ip(3, "{:.2f}")} m/s (an 11-member mean has a slightly larger RMSE than a 30-member one)', 'exploratory',
            'runs/bing/eval/v1.5/helperB/profile/<sys>_<t|u>.npz and runs/bing/eval/ifs/score/ifs_rf/u<200|850>_g15/rows_raw.csv (bias) / '
            'rows_dc.csv (rmse), period pooled, members 11',
            IFS_PROD + '; IFS pressure levels in the archive: 200, 500, 850 hPa (u, v, z only, no T), so only the two u points; 500 hPa '
            'is z only (see B03)')


# ------------------------------------------------------------------ B06a with IFS
def b06a():
    fields = [('t2m', 't2m'), ('z500', 'z500'), ('tp24', 'rainfall'), ('sst', 'SST')]
    f, axs = plt.subplots(1, 4, figsize=V.FIGSIZE, sharey=True, gridspec_kw=dict(left=0.145, right=0.985, top=0.79, bottom=0.15, wspace=0.1))
    num = {}
    nI = {}
    nA = {}
    for k, (fd, hdr) in enumerate(fields):
        ax = tag(axs[k], sharedy=axs[0])
        for s in AI + [IFS]:
            r = V.rows(s, fd, 'dc') if s is not IFS else ifs_rows(fd, 'dc')
            if r is None:
                if s is IFS:
                    ax.text(0.5, 0.5, 'no IFS SST', transform=ax.transAxes, ha='center', va='center', fontsize=FS, color=IFS.color)
                continue
            mem = 30 if s is not IFS else 11
            y, n = [], None
            for w in ('w1', 'w2', 'w3', 'w4', 'w5', 'w6', 'w34'):
                q = V.pick(r, period='pooled', season='all', region='global', window=w, metric='ssr', members=mem)
                y.append(float(q[0]['value']) if q else np.nan)
                n = int(q[0]['n_starts']) if q else n
            ax.plot(range(1, 7), y[:6], '-o', color=s.color, lw=1.8, ms=3.5, ls=(0, (5, 2)) if (P4 and s.color == PLAIN_C) else '-')
            num[(s.key, fd)] = y
            if s is IFS:
                nI[fd] = n
            elif fd == 't2m':
                nA[s.key] = n
        ax.axhline(1, color=V.ZERO_C, lw=0.8, zorder=0)
        ax.set_title(hdr)
        ax.set_xticks(range(1, 7))
        ax.set_xlim(0.6, 6.4)
        ax.set_xlabel('lead (weeks)')
    axs[0].set_ylim(0, 1.12)
    axs[0].set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    axs[0].set_ylabel('spread / error\n(1 = calibrated)', linespacing=1.0)
    legend4(f, handles((nI.get('t2m', 0), 11)))
    p = save(f, 'B06a', 'spread_error')
    cols = AI + [IFS]
    g = lambda fd, i: ' / '.join(f'{num[(s.key, fd)][i]:.2f}' if (s.key, fd) in num else 'n/a' for s in cols)
    # real-time IFS (not drawn): weeks 3-4 values for the caption
    rt = []
    for fd, _ in fields[:3]:
        pth = IFSC.parent / 'score_pass1_loyo' / 'ifs_rt' / f'{fd}_g15' / 'rows_dc.csv'     # moved there after v3 (11-13 03:11)
        if pth.exists():
            with open(pth) as fh:
                q = [r for r in csv.DictReader(fh) if r['metric'] == 'ssr' and r['region'] == 'global' and r['season'] == 'all'
                     and r['window'] == 'w34' and r['period'] == 'pooled']
            rt += [f'{fd} {float(r["value"]):.2f} ({r["members"]} m., n = {r["n_starts"]})' for r in q]
    caption('B06a', p, f'Spread/error ratio by lead week, globe, drift-corrected, sqrt((M+1)/M · mean ensemble variance) / RMSE of the '
            f'ensemble mean (1 = calibrated, < 1 = under-dispersed); {" / ".join(s.label for s in cols)}: week 1 t2m {g("t2m", 0)}, z500 '
            f'{g("z500", 0)}, rainfall {g("tp24", 0)}; weeks 3–4 t2m {g("t2m", 6)}, z500 {g("z500", 6)}, rainfall {g("tp24", 6)}, SST '
            f'{g("sst", 6)}. AI 30 members, n = {" / ".join(str(nA[s.key]) for s in AI)} (2019–26); IFS 11 members, n = '
            f'{", ".join(f"{k} {v}" for k, v in nI.items())} (2019–24). IFS real time (2025–26) not drawn (its score directory was moved to eval/ifs/score_pass1_loyo after v3 and is not re-checked here)',
            'exploratory', 'runs/bing/eval/v1.5/score/<sys>/<field>_g15/rows_dc.csv and runs/bing/eval/ifs/score/<ifs_rf|ifs_rt>/<field>_g15/'
            'rows_dc.csv metric=ssr period=pooled season=all region=global',
            IFS_PROD + ' (LOYO drift correction within 2019–24); real time = IFS ENS 2025–26 corrected with the reforecast drift; no IFS SST')


# ------------------------------------------------------------------ B07 with IFS bars
def b07():
    e = B.HEDGES
    regs = [('tropics', 'tropics'), ('nh_extratropics', 'NH extra-\ntropics'), ('land', 'land'), ('ocean', 'ocean')]
    iw = B.HWIN.index('w34')
    D = ifs_diag()
    cols = AI + [IFS]
    H = {}
    for s in AI:
        H[s.key] = (np.nansum(V.agg(s, 'hist_model'), 0), np.nansum(V.agg(s, 'hist_era5'), 0), int(V.agg(s, 'hist_model').shape[0]))
    H[IFS.key] = (D['hist_model'].sum(0), D['hist_era5'].sum(0), int(D['hist_model'].shape[0]))
    stats = {}
    for s in cols:
        Hm, He, _ = H[s.key]
        for rn, _ in regs:
            ir = B.HREG.index(rn)
            for src, Hh in (('model', Hm[iw, ir]), ('era5', He[iw, ir])):
                stats[(s.key, rn, src)] = (float(Hh[(e[:-1] >= 0.1 - 1e-9) & (e[1:] <= 1.0 + 1e-9)].sum() / Hh.sum()),
                                           float(Hh[e[:-1] >= 1.0 - 1e-9].sum() / Hh.sum()), float(B.hist_quantile(Hh, 0.99)))
    f, axs = plt.subplots(1, 3, figsize=V.FIGSIZE, gridspec_kw=dict(left=0.11, right=0.99, top=0.77, bottom=0.245, wspace=0.45))
    x = np.arange(len(regs))
    ns = len(cols)
    wd = 0.84 / ns
    pan = [('drizzle 0.1–1 mm/day', 'fraction of days', 0, (0, 0.5), [0, 0.2, 0.4]),
           ('wet ≥ 1 mm/day', 'fraction of days', 1, (0, 0.8), [0, 0.2, 0.4, 0.6, 0.8]),
           ('heavy-rain tail', '99th percentile (mm/day)', 2, (0, 50), [0, 15, 30, 45])]
    for k, (hdr, ylab, si, ylim, yt) in enumerate(pan):
        ax = tag(axs[k], cat=True)
        for j, s in enumerate(cols):
            xo = x + (j - (ns - 1) / 2) * wd
            ax.bar(xo, [stats[(s.key, r, 'model')][si] for r, _ in regs], wd * 0.92, color=s.color, zorder=2)
            ax.scatter(xo, [stats[(s.key, r, 'era5')][si] for r, _ in regs], marker='D', s=11, color=V.ERA5_C, edgecolor='white',
                       linewidth=0.5, zorder=3)
        ax.set_xticks(x, [lab for _, lab in regs], rotation=90, linespacing=0.95)
        ax.tick_params(axis='x', length=0)
        ax.set_ylim(*ylim)
        ax.set_yticks(yt)
        ax.set_ylabel(ylab)
        ax.set_title(hdr)
    ax = axs[2]
    xe = x[0] + (ns - 1) / 2 * wd
    ye = stats[(cols[-1].key, regs[0][0], 'era5')][2]
    ax.annotate('ERA5', xy=(xe, ye), xytext=(xe + 0.6, ye - 1), fontsize=FS, color=V.ERA5_C, va='center', ha='left',
                arrowprops=dict(arrowstyle='-', color=V.ERA5_C, lw=0.8, shrinkA=0, shrinkB=2))
    nI = H[IFS.key][2]
    mI = D['members'].get('hist_model', [10])
    h = handles((nI, 11), bar=True)
    h[-1] = Line2D([], [], color=IFS.color, lw=6, label=f'IFS reforecast (n = {nI}, {mI[0]} of 11 m.)')
    legend4(f, h)
    p = save(f, 'B07', 'precip_distribution_w34')
    g = lambda rn, src, si, nd: ' / '.join(f'{stats[(s.key, rn, src)][si]:.{nd}f}' for s in cols)
    caption('B07', p, f'Daily rainfall distribution, weeks 3–4 (days 15–28), members 0–9 of every system, 1.5° grid, cos-lat weighted '
            f'cell-days; bars = {" / ".join(s.label for s in cols)}, grey diamonds = ERA5 on the same days in each system\'s sampling. '
            f'Drizzle (0.1–1 mm/day) land {g("land", "model", 0, 2)} vs ERA5 {g("land", "era5", 0, 2)}; wet-day (≥ 1 mm/day) fraction '
            f'tropics {g("tropics", "model", 1, 2)} vs ERA5 {g("tropics", "era5", 1, 2)}, land {g("land", "model", 1, 2)} vs '
            f'{g("land", "era5", 1, 2)}; 99th percentile tropics {g("tropics", "model", 2, 0)} vs ERA5 {g("tropics", "era5", 2, 0)} mm/day, '
            f'NH extratropics {g("nh_extratropics", "model", 2, 0)} vs {g("nh_extratropics", "era5", 2, 0)} mm/day. Starts '
            f'{" / ".join(str(H[s.key][2]) for s in cols)} (AI 2019–26, IFS 2019–24)', 'exploratory',
            'runs/bing/eval/v1.5/helperB/cache/agg_<sys>.npz and runs/bing/eval/v1.5/helperB/ifs/ifs_rf/<date>.npz hist_model / hist_era5 '
            '[w34, region]', IFS_PROD + ', members 0–9 (control + 9 perturbed) of the daily 24-h totals from the GRIB parts, ending 00 UTC')


# ------------------------------------------------------------------ v5 additions: FIX5 (old vs new SST / t2m by lead), B06b (rank histograms)
OLD = V.System('ucs2s_plain', 'UC-S2S old run', '#E69F00')          # old plain run (day-1 SST jump), orange; new baseline keeps the plain-UC-S2S blue
NEW = V.System('ucs2s_v2b', 'UC-S2S new baseline', '#0072B2')
SSTD = V2B / 'helperB' / 'sst_lead'
LEADS43 = np.arange(43)


def sst_lead(sy, field):
    """per-start ensemble-mean curves from the member files (brev_compare reader / area means): -> (starts, model [S, 2 reg, 46], era5 [S, 2, 46],
    members [S])."""
    fi = ['sst', 't2m'].index(field)
    M, E, st, nm = [], [], [], []
    for p in sorted((SSTD / sy).glob('*.npz')):
        if p.name.endswith('.partial.npz'):
            continue
        z = np.load(p)
        M.append(np.nanmean(z['member'][fi], 1))            # [2, 46]: mean over members of the member area means = area mean of the ensemble mean
        E.append(z['era'][fi])
        st.append(p.stem)
        nm.append(int(z['n_members']))
    return st, np.stack(M).astype(float), np.stack(E).astype(float), np.array(nm)


def common_starts():
    """starts of the old and new run used for every paired old-vs-new number: both helper-B caches (old has no ensstats for 2026-09-21)."""
    a = set(np.load(V.hbdir(OLD.key) / 'cache' / f'agg_{OLD.key}.npz')['starts'])
    b = set(np.load(V.hbdir(NEW.key) / 'cache' / f'agg_{NEW.key}.npz')['starts'])
    return sorted(a & b)


def fix5_data(field):
    """-> dict with 'common' starts, change since day 0 curves [S, 2, 43] old / new / ERA5 (member-file reader), raw bias curves [S, 2, 43] old /
    new (ensstats cache, package region means, = B01), and the day-1 jump per start."""
    cs = common_starts()
    out = {'common': cs}
    j = B.SFC.index(field)
    for s in (OLD, NEW):
        st, M, E, nm = sst_lead(s.key, field)
        ix = [st.index(c) for c in cs]
        M, E = M[ix], E[ix]
        out[s.key] = dict(chg=M[:, :, :43] - M[:, :, :1], era=E[:, :, :43] - E[:, :, :1], jump=M[:, :, 1] - M[:, :, 0], jump_era=E[:, :, 1] - E[:, :, 0],
                          lead0_minus_era=M[:, :, 0] - E[:, :, 0], n_members=nm[ix])
        a = np.load(V.hbdir(s.key) / 'cache' / f'agg_{s.key}.npz')
        sa = list(a['starts'])
        out[s.key]['bias'] = a['sfc_bias'][[sa.index(c) for c in cs]][:, :43, j, :2].astype(float).transpose(0, 2, 1)     # [S, 2, 43]
    return out


def _band(ax, x, Y, c, ls='-', lw=1.8, alpha=0.13, band=True):
    m = np.nanmean(Y, 0)
    if band:      # 10-90 % of starts as thin lines (filled bands of orange and blue overlap into a greenish grey)
        for pc in (10, 90):
            ax.plot(x, np.nanpercentile(Y, pc, 0), color=c, lw=0.8, ls=ls, alpha=0.7)
    ax.plot(x, m, color=c, lw=lw, ls=ls)
    return m


def fix5_fig(field, fid, short, name):
    D = fix5_data(field)
    f, axs = plt.subplots(1, 2, figsize=V.FIGSIZE, gridspec_kw=dict(left=0.14, right=0.985, top=0.79, bottom=0.17, wspace=0.42))
    num = {}
    regs = [('global ocean' if field == 'sst' else 'globe', 0), ('tropical ocean, 20°S–20°N' if field == 'sst' else 'tropics, 20°S–20°N', 1)]
    for c, (hdr, ri) in enumerate(regs):
        ax = tag(axs[c])
        for s, ls in ((OLD, '--'), (NEW, '-')):
            num[('chg', s.key, ri)] = _band(ax, LEADS43, D[s.key]['chg'][:, ri], s.color, ls)
            num[('bias', s.key, ri)] = np.nanmean(D[s.key]['bias'][:, ri], 0)
        num[('chg', 'era5', ri)] = _band(ax, LEADS43, D[NEW.key]['era'][:, ri], V.ERA5_C, '-', 1.5, band=False)
        V.lead_axis(ax)
        ax.set_title(hdr)
        ax.set_xlabel('lead (days)')
        ax.set_ylabel(f'{name} change since day 0 (K)')
        ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(4, steps=[1, 2, 2.5, 5, 10]))
    h = [Line2D([], [], color=OLD.color, lw=2.5, ls='--', label=OLD.label), Line2D([], [], color=NEW.color, lw=2.5, label=NEW.label),
         Line2D([], [], color=V.ERA5_C, lw=2.0, label='ERA5')]
    f.legend(handles=h, loc='upper center', ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.995), borderaxespad=0.1, fontsize=V.FS_LEGEND, columnspacing=1.2)
    p = save(f, fid, short)
    S = len(D['common'])
    jmp = lambda s, ri: D[s.key]['jump'][:, ri]
    q = lambda x: f'{np.nanmean(x):+.2f} (10–90 % of starts {np.nanpercentile(x, 10):+.2f} … {np.nanpercentile(x, 90):+.2f})'
    d = lambda k, s, ri, dd: f'{num[(k, s.key, ri)][dd]:+.2f}'
    cap = (f'Raw {name} by lead day, old run (UC-S2S plain' + (', day-1 jump from our input files' if field == 'sst' else '') + f') vs new baseline (corrected inputs, MC dropout on) vs ERA5; '
           f'change since day 0 of the ensemble-mean area mean (30 members, member files, finite cells, cos-lat; ERA5 same cells at 00 UTC; ERA5 line = its own change); '
           f'line = mean over {S} common starts (old and new both; thin lines = 10–90 % of starts). Raw bias vs ERA5 (package masks, ensstats, B01 code) quoted from the same starts. Day-1 change old / new (10–90 % of starts) / ERA5: global {q(jmp(OLD, 0))} / {q(jmp(NEW, 0))} / '
           f'{np.nanmean(D[NEW.key]["jump_era"][:, 0]):+.2f} K, tropics {np.nanmean(jmp(OLD, 1)):+.2f} / {np.nanmean(jmp(NEW, 1)):+.2f} / '
           f'{np.nanmean(D[NEW.key]["jump_era"][:, 1]):+.2f} K; day-1 bias old / new: global {d("bias", OLD, 0, 1)} / {d("bias", NEW, 0, 1)} K, tropics '
           f'{d("bias", OLD, 1, 1)} / {d("bias", NEW, 1, 1)} K; day 28 bias global {d("bias", OLD, 0, 28)} / {d("bias", NEW, 0, 28)} K, tropics '
           f'{d("bias", OLD, 1, 28)} / {d("bias", NEW, 1, 28)} K; day 42 global {d("bias", OLD, 0, 42)} / {d("bias", NEW, 0, 42)} K, tropics '
           f'{d("bias", OLD, 1, 42)} / {d("bias", NEW, 1, 42)} K; change since day 0 at day 28 old / new / ERA5 global {d("chg", OLD, 0, 28)} / {d("chg", NEW, 0, 28)} / '
           f'{num[("chg", "era5", 0)][28]:+.2f} K')
    caption_v5(fid, p, cap, 'exploratory', 'runs/bing/eval/v2b/helperB/sst_lead/<system>/<date>.npz (member, era; figures/earlier_sets/bing_v5_B_sst_lead.py, brev_compare reader) and '
                'runs/bing/eval/{v1.5,v2b}/helperB/cache/agg_<system>.npz sfc_bias[:, lead, ' + field + ', region]')
    return D, num


def caption_v5(fid, png, text, grade, source):
    V.caption(fid, png, text, grade, source)


def fix5():
    return fix5_fig('sst', 'FIX5', 'sst_by_lead_old_vs_new', 'SST')


def fix5b():
    return fix5_fig('t2m', 'FIX5b', 't2m_by_lead_old_vs_new', 't2m')


def rank_counts(sy, fd, windows):
    import xarray as xr
    with xr.open_dataset(V.scdir(sy) / f'{fd}_g15' / 'perstart_dc.nc') as ds:
        h = sum(np.nansum(ds['rank_hist_dc'].sel(window=w, region='global').values, 0) for w in windows)
        return h, int(ds.sizes['start'])


def rank_fig(fid, short, windows, label):
    fields = [('t2m', 't2m'), ('sst', 'SST'), ('z500', 'z500')]
    f, axs = plt.subplots(1, 3, figsize=V.FIGSIZE, sharey=True, gridspec_kw=dict(left=0.145, right=0.985, top=0.80, bottom=0.2, wspace=0.1))
    num = {}
    for k, (fd, hdr) in enumerate(fields):
        ax = tag(axs[k], sharedy=axs[0])
        for s, ls in ((OLD, '--'), (NEW, '-')):
            h, n = rank_counts(s.key, fd, windows)
            pr, dl, u = B.rank_flatness(h)
            M1 = len(pr)
            ax.step(np.arange(M1), pr * M1, where='mid', color=s.color, lw=1.8, ls=ls)
            num[(s.key, fd)] = (float(pr[0] * M1), float(pr[-1] * M1), u, n)
        ax.axhline(1, color=V.ZERO_C, lw=0.8, zorder=0)
        ax.set_title(hdr)
        ax.set_xticks([0, 15, 30])
        ax.set_xlabel('ERA5 rank (0–30)')
        ax.set_yscale('log')
        ax.set_ylim(0.3, 30)
        ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        ax.set_yticks([0.5, 1, 2, 5, 10, 20], ['0.5', '1', '2', '5', '10', '20'])
    axs[0].set_ylabel('frequency / uniform\n(ratio)', linespacing=1.0)
    h = [Line2D([], [], color=OLD.color, lw=2.5, ls='--', label=OLD.label), Line2D([], [], color=NEW.color, lw=2.5, label=NEW.label)]
    f.legend(handles=h, loc='upper center', ncol=2, frameon=False, bbox_to_anchor=(0.5, 0.995), borderaxespad=0.1, fontsize=V.FS_LEGEND, columnspacing=1.2)
    p = save(f, fid, short)
    g = lambda fd, i, nd=2: f'{num[(OLD.key, fd)][i]:.{nd}f} / {num[(NEW.key, fd)][i]:.{nd}f}'
    cap = (f'Rank histograms of ERA5 among the 30 members, {label}, globe, drift-corrected (LOYO), cos-lat weighted, counts summed over {num[(NEW.key, "t2m")][3]} starts; '
           f'1 = flat. Old / new: outer-bin ratio (mean of first and last bin ÷ uniform) t2m {g("t2m", 2)}, SST {g("sst", 2)}, z500 {g("z500", 2)}; '
           f'first bin (ERA5 below all members) t2m {g("t2m", 0)}, SST {g("sst", 0)}, z500 {g("z500", 0)}; last bin t2m {g("t2m", 1)}, SST {g("sst", 1)}, '
           f'z500 {g("z500", 1)} × uniform. ERA5 without observation error (outer bins inflated for any ensemble)')
    caption_v5(fid, p, cap, 'exploratory', 'runs/bing/eval/v2b/score/<system>/<field>_g15/perstart_dc.nc rank_hist_dc [window ' + '+'.join(windows) + ', region global], summed over starts')
    return num


def b06b():
    return rank_fig('B06b', 'rank_hist_w34_old_vs_new', ['w34'], 'weeks 3–4 (days 15–28)')


def b06b12():
    return rank_fig('B06b12', 'rank_hist_w12_old_vs_new', ['w1', 'w2'], 'weeks 1–2 (days 1–14, windows w1 + w2 summed)')


# ------------------------------------------------------------------ "what changed vs v4": every quoted UC-S2S number, old -> new, with its file
def changes():
    rows = []
    iu = B.UA.index('u')
    FX = V.SYSTEMS[1]

    def src(sys_, kind):
        ver = 'v2b' if sys_.key == 'ucs2s_v2b' else 'v1.5'
        h, sc = f'runs/bing/eval/{ver}/helperB', f'runs/bing/eval/{ver}/score'
        return {'agg': f'{h}/cache/agg_{sys_.key}.npz', 'prof': f'{h}/profile/{sys_.key}_<t|u>.npz', 'sc': f'{sc}/{sys_.key}'}[kind]

    def add(fid, q, unit, fn, kind, detail, ifs=None):
        """fn(system) -> value; old = ucs2s_plain, new = ucs2s_v2b, FuXi for reference (ifs = optional zero-argument callable)."""
        a, b = fn(OLD), fn(NEW)
        try:
            fx = fn(FX)
        except Exception:                                                    # noqa: BLE001
            fx = None
        try:
            fi = ifs() if ifs else None
        except Exception:                                                    # noqa: BLE001
            fi = None
        rows.append(dict(figure=fid, quantity=q, unit=unit, old=a, new=b, delta=(b - a) if (a is not None and b is not None) else None, fuxi=fx, ifs=fi,
                         source_old=f'{src(OLD, kind)} {detail}', source_new=f'{src(NEW, kind)} {detail}'))

    j = B.SFC.index('sst')
    for ri, rn in ((0, 'global ocean'), (1, 'tropical ocean')):
        for d in (1, 28, 42):
            add('B01', f'SST bias day {d}, {rn}', 'K', lambda s_: float(np.nanmean(V.agg(s_, 'sfc_bias')[:, d, j, ri])), 'agg', f'sfc_bias[:, {d}, sst, {B.REG4[ri]}] mean over starts')
    for pc in (10, 90):
        add('B01', f'SST bias day 1 global, {pc}th percentile of starts', 'K', lambda s_: float(np.nanpercentile(V.agg(s_, 'sfc_bias')[:, 1, j, 0], pc)), 'agg', 'sfc_bias[:, 1, sst, global]')
    add('B01/B03', 'number of starts (helper-B cache)', 'count', lambda s_: float(V.agg(s_, 'sfc_bias').shape[0]), 'agg', 'starts')
    ifm = {}
    for fd in ('t2m', 'sst', 'tp24', 'z500'):
        ifm[fd] = ifs_map(fd)
        for k, nm in ((0, 'area mean'), (1, 'area RMS')):
            add('B02a' if fd in ('t2m', 'sst') else 'B02b', f'{fd} w34 raw bias map, {nm}', V.MAPF[fd]['unit'], lambda s_: V.area_stats(V.bias_map(s_, fd))[k], 'sc',
                f'{fd}_g15/maps_raw.nc bias_raw pooled|all w34', ifs=(lambda: V.area_stats(ifm[fd])[k]) if ifm[fd] is not None else None)
    D = ifs_diag()
    drift = [('t2m', 'sfc', 't2m', (10, 28), 1.0, 'K', 'bias_t2m'), ('SST', 'sfc', 'sst', (1, 28), 1.0, 'K', None), ('rainfall', 'sfc', 'tp24', (1, 28), 1.0, 'mm/day', 'bias_tp24'),
             ('z500', 'ua', ('z', 500), (1, 28), V.G, 'm', 'bias_z500')]
    for nm, kind, var, days, scl, unit, ik in drift:
        for d in days:
            def g(s_):
                if kind == 'sfc':
                    Y = V.agg(s_, 'sfc_bias')[:, :, B.SFC.index(var), 0] * scl
                else:
                    Y = V.agg(s_, 'ua_bias')[:, :, B.UA.index(var[0]), B.LEVELS.index(var[1]), 0] * scl
                return float(np.nanmean(Y[:, d].astype(float)))
            add('B03', f'{nm} global drift day {d}', unit, g, 'agg', 'sfc_bias / ua_bias global, mean over starts',
                ifs=(lambda: float(np.nanmean(D[ik][:, d, 0].astype(float) * scl))) if ik else None)
    lev = list(B.LEVELS)
    for v, key, lv, unit in (('t', 'bias_raw', 50, 'K'), ('t', 'bias_raw', 250, 'K'), ('u', 'bias_raw', 100, 'm/s'), ('u', 'bias_raw', 250, 'm/s'), ('u', 'bias_raw', 850, 'm/s'),
                             ('u', 'rmse_dc', 250, 'm/s'), ('u', 'rmse_dc', 850, 'm/s'), ('t', 'rmse_dc', 50, 'K')):
        def g(s_):
            P = np.load(V.hbdir(s_.key) / 'profile' / f'{s_.key}_{v}.npz')
            return float(P[key][0, list(P['windows']).index('w34'), lev.index(lv), 0])
        add('B04', f'{v} {key} {lv} hPa w34 globe', unit, g, 'prof', f'{key}[all, w34, {lv} hPa, global]')
    lat = np.linspace(-90, 90, 121)
    eq = (lat >= -5) & (lat <= 5)
    i60 = int(np.argmin(np.abs(lat - 60)))
    for (L, la, nm, months, days) in ((50, 'eq', 'equator 50 hPa', None, (28, 42)), (10, 'eq', 'equator 10 hPa', None, (42,)), (10, '60', '60N 10 hPa Nov-Mar', (11, 12, 1, 2, 3), (28, 42))):
        for d in days:
            def g(s_):
                st = V.agg_starts(s_)
                li = B.LEVELS.index(L)
                E = V.agg(s_, 'ua_zm_em')[:, d, iu, li]
                O = V.agg(s_, 'ua_zm_O')[:, d, iu, li]
                e, o = (np.nanmean(E[:, eq], -1), np.nanmean(O[:, eq], -1)) if la == 'eq' else (E[:, i60], O[:, i60])
                ix = np.array([i for i, dd in enumerate(st) if months is None or dd.month in months])
                return float(np.nanmean((e - o)[ix]))
            add('B05', f'zonal-mean u drift {nm} day {d}', 'm/s', g, 'agg', 'ua_zm_em - ua_zm_O (u)')
    for fd in ('t2m', 'z500', 'tp24', 'sst'):
        for w in ('w1', 'w34'):
            def g(s_):
                return float(V.pick(V.rows(s_, fd, 'dc'), period='pooled', season='all', region='global', window=w, metric='ssr', members=30)[0]['value'])

            def gi():
                r = ifs_rows(fd, 'dc')
                return float([x for x in r if x['metric'] == 'ssr' and x['region'] == 'global' and x['season'] == 'all' and x['window'] == w and x['period'] == 'pooled'
                              and x['members'] == '11'][0]['value'])
            add('B06a', f'spread/error {fd} {w} globe', 'ratio', g, 'sc', f'{fd}_g15/rows_dc.csv metric=ssr pooled all global {w} members=30', ifs=gi if fd != 'sst' else None)
    e = B.HEDGES
    iw = B.HWIN.index('w34')

    def hs(Hm, si):
        return (float(Hm[(e[:-1] >= 0.1 - 1e-9) & (e[1:] <= 1.0 + 1e-9)].sum() / Hm.sum()), float(Hm[e[:-1] >= 1.0 - 1e-9].sum() / Hm.sum()), float(B.hist_quantile(Hm, 0.99)))[si]
    for rn, si, nm, unit in (('land', 0, 'drizzle fraction land', 'fraction'), ('tropics', 1, 'wet-day fraction tropics', 'fraction'), ('land', 1, 'wet-day fraction land', 'fraction'),
                             ('tropics', 2, '99th percentile tropics', 'mm/day'), ('nh_extratropics', 2, '99th percentile NH extratropics', 'mm/day')):
        add('B07', f'{nm} w34', unit, lambda s_: hs(np.nansum(V.agg(s_, 'hist_model'), 0)[iw, B.HREG.index(rn)], si), 'agg', 'hist_model [w34, region]',
            ifs=lambda: hs(D['hist_model'].sum(0)[iw, B.HREG.index(rn)], si))
    for fid, field in (('FIX5', 'sst'), ('FIX5b', 't2m')):
        F5 = fix5_data(field)
        for ri, rn in ((0, 'global'), (1, 'tropics')):
            a, b = float(np.nanmean(F5[OLD.key]['jump'][:, ri])), float(np.nanmean(F5[NEW.key]['jump'][:, ri]))
            rows.append(dict(figure=fid, quantity=f'{field} {rn} day-1 minus day-0 change (member files, ensemble mean, mean over {len(F5["common"])} common starts)', unit='K', old=a, new=b,
                             delta=b - a, fuxi=None, ifs=None, source_old=f'runs/bing/eval/v2b/helperB/sst_lead/ucs2s_plain/*.npz member[{field}]',
                             source_new=f'runs/bing/eval/v2b/helperB/sst_lead/ucs2s_v2b/*.npz member[{field}]'))
            rows.append(dict(figure=fid, quantity=f'{field} {rn} day-1 minus day-0 change in ERA5 (same cells, mean over starts)', unit='K', old=float(np.nanmean(F5[OLD.key]['jump_era'][:, ri])),
                             new=float(np.nanmean(F5[NEW.key]['jump_era'][:, ri])), delta=None, fuxi=None, ifs=None, source_old='sst_lead/ucs2s_plain/*.npz era', source_new='sst_lead/ucs2s_v2b/*.npz era'))
            for d in (1, 14, 28, 42):
                a, b = float(np.nanmean(F5[OLD.key]['bias'][:, ri, d])), float(np.nanmean(F5[NEW.key]['bias'][:, ri, d]))
                rows.append(dict(figure=fid, quantity=f'{field} raw bias day {d} {rn} ({len(F5["common"])} common starts)', unit='K', old=a, new=b, delta=b - a, fuxi=None, ifs=None,
                                 source_old=f'{src(OLD, "agg")} sfc_bias[:, {d}, {field}, {B.REG4[ri]}]', source_new=f'{src(NEW, "agg")} same'))
    for fid, wins in (('B06b', ['w34']), ('B06b12', ['w1', 'w2'])):
        for fd in ('t2m', 'sst', 'z500'):
            hO, _ = rank_counts(OLD.key, fd, wins)
            hN, _ = rank_counts(NEW.key, fd, wins)
            try:
                hF, _ = rank_counts('fuxi', fd, wins)
                fx = B.rank_flatness(hF)[2]
            except Exception:                                                # noqa: BLE001
                fx = None
            a, b = B.rank_flatness(hO)[2], B.rank_flatness(hN)[2]
            rows.append(dict(figure=fid, quantity=f'rank histogram outer-bin ratio {fd} {"+".join(wins)} globe dc', unit='ratio', old=a, new=b, delta=b - a, fuxi=fx, ifs=None,
                             source_old=f'{src(OLD, "sc")}/{fd}_g15/perstart_dc.nc rank_hist_dc', source_new=f'{src(NEW, "sc")}/{fd}_g15/perstart_dc.nc rank_hist_dc'))
    out = V.OUT / 'tables_v5_B'
    out.mkdir(parents=True, exist_ok=True)
    with open(out / 'what_changed_vs_v4_B.csv', 'w', newline='') as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    md = ['# What changed vs v4, B family (UC-S2S old run = v4 `ucs2s_plain` -> new baseline `ucs2s_v2b`; FuXi and IFS entries unchanged, shown for reference)', '',
          '| figure | quantity | unit | old (v4) | new (v5) | new - old | FuXi | IFS ref. | file (new) |', '|---|---|---|---|---|---|---|---|---|']
    f4 = lambda x: 'n/a' if (x is None or x != x) else (f'{x:+.3f}' if abs(x) < 100 else f'{x:+.1f}')
    for r in rows:
        md.append(f'| {r["figure"]} | {r["quantity"]} | {r["unit"]} | {f4(r["old"])} | {f4(r["new"])} | {f4(r["delta"])} | {f4(r["fuxi"])} | {f4(r["ifs"])} | `{r["source_new"]}` |')
    (out / 'what_changed_vs_v4_B.md').write_text('\n'.join(md) + '\n')
    print(f'{len(rows)} rows -> {out}')
    return rows


ALL = ['b01', 'b02a', 'b02b', 'b03', 'b03t', 'b05', 'b06a', 'b07']
EXTRA = []

if __name__ == '__main__':
    V.style()
    if not V.CAPS.exists():
        V.OUT.mkdir(parents=True, exist_ok=True)
        V.CAPS.write_text(HEAD)
    todo = ALL if (len(sys.argv) < 2 or sys.argv[1:] == ['all']) else (ALL + EXTRA if sys.argv[1:] == ['everything'] else sys.argv[1:])
    for a in todo:
        globals()[a]()
    print('\n'.join(V.RESULTS))
