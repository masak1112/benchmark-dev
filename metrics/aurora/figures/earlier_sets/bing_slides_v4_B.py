#!/usr/bin/env python
"""Aurora slide figures v4, B set (UC-S2S plain vs FuXi-S2S vs IFS; SST-anomaly system removed, B09 dropped): copy of bing_slides_v3_B.py. v3 text: the v2 figures (``bing_slides_v2_B.py``) with IFS added (brief 2026-11-13_aurora_bing-ifs task 5).

    python figures/earlier_sets/bing_slides_v3_B.py [b01 b02a b02b b03 b04 b05 b06a b07 b09 | all]

Style, checks (blocking), map helpers and caption writer are imported from ``bing_slides_v2_B`` (output folder switched to
``slides_v3``). IFS entry = the IFS reforecast (model version 2025, 11 members, 2019-24; ``runs/bing/eval/ifs/score/ifs_rf``); the
real-time IFS ENS (101 members, 2025-26, few starts) is not drawn, its numbers are in the captions where noted.
Sources per IFS quantity:
  maps (B02)          runs/bing/eval/ifs/score/ifs_rf/<field>_g15/maps_raw.nc (bias_raw, pooled|all, w34)
  drift by lead (B03) runs/bing/eval/v1.5/helperB/ifs/ifs_rf/<date>.npz (scripts/bing_ifs_diag_B.py, daily GRIB parts)
  profiles (B04)      ifs_rf/u200_g15, u850_g15 rows_raw.csv (bias) / rows_dc.csv (rmse), global, w34, 11 members
  spread/error (B06a) ifs_rf/<field>_g15/rows_dc.csv metric ssr, 11 members
  rainfall (B07)      helperB/ifs/ifs_rf/<date>.npz hist_model / hist_era5 (members 0-9, as the AI systems)
B01, B05, B09 have no IFS input (no IFS SST, no 50/10 hPa; B09 is UC-S2S only): copied from slides_v2 with their caption lines.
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

import numpy as np

import bing_slides_v2_B as V                                         # noqa: E402
from bing_slides_v2_B import B, G, L42, LEADS, plt, matplotlib, Line2D, tag, save, lead_axis, mean_band   # noqa: E402,F401

R = V.R
V.OUT = R / 'runs/bing/eval/v1.5/slides_v4'
V.CAPS = V.OUT / 'captions_v4_B.md'
V.SYSTEMS = [V.System('ucs2s_plain', 'UC-S2S', '#0072B2'), V.System('fuxi', 'FuXi-S2S', '#000000')]     # plain renamed, colour as v3
IFSC = R / 'runs/bing/eval/ifs/score'
IFSD = V.HB / 'ifs'
AI = list(V.SYSTEMS)                     # UC-S2S (plain checkpoints), FuXi-S2S
IFS = V.System('ifs_rf', 'IFS reforecast', '#CC79A7')
IFS_PROD = 'IFS reforecast (model version 2025, 11 members, 2019–24)'
FS = V.FS_MIN


def caption(fid, png, text, grade, source, ifs_note):
    if not V.CAPS.exists():
        V.CAPS.parent.mkdir(parents=True, exist_ok=True)
        V.CAPS.write_text('# Captions, figures v4 (UC-S2S plain vs FuXi-S2S vs IFS; the SST-anomaly system is not shown), B set (one line per figure)\n\n')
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
    L = lambda c, l: Line2D([], [], color=c, lw=6 if bar else lw, label=l)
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
    p = V.SC / s.key / 't2m_g15' / 'done_raw.json'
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
                hdr = {'ucs2s_plain': 'UC-S2S', 'fuxi': 'FuXi-S2S',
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
def b03():
    panels = [('sfc', 't2m', '2-m temperature, globe', 'bias (K)', 1.0),
              ('sfc', 'sst', 'SST, global ocean', 'bias (K)', 1.0),
              ('sfc', 'tp24', 'rainfall, globe', 'bias (mm/day)', 1.0),
              ('ua', ('z', 500), 'z500, globe', 'bias (m)', G)]
    f, axs = plt.subplots(2, 2, figsize=V.FIGSIZE, sharex=True, gridspec_kw=dict(left=0.115, right=0.985, top=0.79, bottom=0.14,
                                                                                   wspace=0.33, hspace=0.36))
    D = ifs_diag()
    num = {}
    nI = None
    for k, (kind, var, hdr, ylab, scl) in enumerate(panels):
        ax = tag(axs.flat[k], sharedx=axs[1, k % 2])
        for s in AI:
            if kind == 'sfc':
                Y = V.agg(s, 'sfc_bias')[:, :, B.SFC.index(var), 0] * scl
            else:
                Y = V.agg(s, 'ua_bias')[:, :, B.UA.index(var[0]), B.LEVELS.index(var[1]), 0] * scl
            Y = Y.astype(float).copy()
            if var == 'tp24':
                Y[:, 0] = np.nan
            num[(s.key, k)] = mean_band(ax, LEADS[L42], Y[:, L42], s.color)
        key = {'t2m': 'bias_t2m', 'tp24': 'bias_tp24', ('z', 500): 'bias_z500'}.get(var)
        if key and D[key] is not None:
            Y = D[key][:, :, 0].astype(float) * scl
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
    p = save(f, 'B03', 'global_drift_curves')
    cols = AI + [IFS]
    g = lambda k, d, nd=2: ' / '.join(f'{num[(s.key, k)][d]:+.{nd}f}' if (s.key, k) in num else 'n/a' for s in cols)
    caption('B03', p, f'Global-mean raw drift (ensemble mean − ERA5, cos-lat) by lead day; line = mean over starts, band = 10–90 % of starts; '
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
            P = np.load(V.HB / 'profile' / f'{s.key}_{v}.npz')
            wi = list(P['windows']).index('w34')
            y = P[key][0, wi, :, 0]
            ok = np.isfinite(y)
            ax.plot(y[ok], lev[ok], '-o', color=s.color, lw=1.8, ms=2.5)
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
            ax.plot(range(1, 7), y[:6], '-o', color=s.color, lw=1.8, ms=3.5)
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


ALL = ['b01', 'b02a', 'b02b', 'b03', 'b04', 'b05', 'b06a', 'b07']

if __name__ == '__main__':
    V.style()
    if not V.CAPS.exists():
        V.OUT.mkdir(parents=True, exist_ok=True)
        V.CAPS.write_text('# Captions, figures v4 (UC-S2S plain vs FuXi-S2S vs IFS; the SST-anomaly system is not shown), B set (one line per figure)\n\n')
    todo = ALL if (len(sys.argv) < 2 or sys.argv[1:] == ['all']) else sys.argv[1:]
    for a in todo:
        globals()[a]()
    print('\n'.join(V.RESULTS))
