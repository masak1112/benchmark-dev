#!/usr/bin/env python
"""Aurora v1.5 slide figures, version 2, B set (raw-output weaknesses and ensemble quality), brief 2026-11-12_aurora_bing-figures-v2.

    python figures/earlier_sets/bing_slides_v2_B.py [b01 b02a b02b b03 b04 b05 b06a b07 b09 | all]

Light plotting from existing files only (helper-B cache/profile/memberdiag outputs and the v1.5 score package); no new metrics.
Every figure is drawn at its slide size (6.1 x 3.43 in, 300 dpi), passes ``check_figure`` before it is saved and ``check_png`` after,
and writes one caption line (numbers computed here from the arrays that are plotted) to ``slides_v2/captions_v2_B.md``.

Systems are a list: to add IFS later append ``System('ifs', 'IFS', '#CC79A7')`` to SYSTEMS once its diagnostics exist (same file layout
as the other systems: ``helperB/cache/agg_ifs.npz``, ``helperB/profile/ifs_<v>.npz``, ``score/ifs/<field>_g15/``,
``helperB/memberdiag/ifs_<field>.json``). Systems whose files are missing are skipped with a warning.
"""
from __future__ import annotations

import csv
import json
import sys
import warnings
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import numpy as np

warnings.filterwarnings('ignore')
import matplotlib                                                    # noqa: E402

matplotlib.use('Agg')
import matplotlib.pyplot as plt                                      # noqa: E402
from matplotlib.lines import Line2D                                  # noqa: E402

from aurora_eval import bing_weak as B                           # noqa: E402

# ------------------------------------------------------------------ style (blocking rules of the v2 brief)
FIGSIZE = (6.1, 3.43)
DPI = 300
FS_TICK, FS_LABEL, FS_PANEL, FS_LEGEND, FS_MIN = 12, 13, 13, 12, 12
ERA5_C = '#7a7a7a'
ZERO_C = '#7a7a7a'
DIV = 'RdBu_r'                     # red = positive; precipitation uses the reverse so that blue = too wet


@dataclass(frozen=True)
class System:
    key: str
    label: str
    color: str


SYSTEMS = [
    System('ucs2s_sstanom', 'UC-S2S SST-anomaly', '#D55E00'),
    System('ucs2s_plain', 'UC-S2S plain', '#0072B2'),
    System('fuxi', 'FuXi-S2S', '#000000'),
    # System('ifs', 'IFS', '#CC79A7'),      # append when helperB/cache/agg_ifs.npz etc. exist
]

R = Path(os.environ.get('AURORA_ROOT', '/lus/flare/projects/S2Storm/s2storm'))
V15 = R / 'runs/bing/eval/v1.5'
HB = V15 / 'helperB'
SC = V15 / 'score'
HB_SYS: dict = {}        # v5: system key -> helperB directory (default HB), e.g. ucs2s_v2b -> eval/v2b/helperB
SC_SYS: dict = {}        # v5: system key -> score directory (default SC)


def hbdir(key):
    return HB_SYS.get(key, HB)


def scdir(key):
    return SC_SYS.get(key, SC) / key


OUT = V15 / 'slides_v2'
CAPS = OUT / 'captions_v2_B.md'
LEADS = np.arange(46)
L42 = LEADS <= 42
G = 1 / 9.80665


def style():
    plt.rcParams.update({'font.family': ['Open Sans', 'DejaVu Sans'], 'font.size': FS_LABEL, 'axes.titlesize': FS_PANEL,
                         'axes.labelsize': FS_LABEL, 'xtick.labelsize': FS_TICK, 'ytick.labelsize': FS_TICK, 'legend.fontsize': FS_LEGEND,
                         'figure.facecolor': 'white', 'axes.facecolor': 'white', 'savefig.facecolor': 'white',
                         'axes.spines.top': False, 'axes.spines.right': False, 'axes.titlepad': 3, 'axes.labelpad': 2,
                         'xtick.major.pad': 2, 'ytick.major.pad': 2, 'legend.handlelength': 1.6, 'legend.columnspacing': 1.0,
                         'legend.handletextpad': 0.4, 'lines.linewidth': 1.8})


def warn(msg):
    print('WARNING:', msg, file=sys.stderr)


def top_legend(f, handles, y=0.995):
    """one-row legend above the panels (<= 4 entries)."""
    assert len(handles) <= 4, 'legend has more than 4 entries'
    f.legend(handles=handles, loc='upper center', ncol=len(handles), frameon=False, bbox_to_anchor=(0.5, y), borderaxespad=0.1,
             fontsize=FS_LEGEND)


def sys_handles(systems, lw=2.5):
    return [Line2D([], [], color=s.color, lw=lw, label=s.label) for s in systems]


# ------------------------------------------------------------------ checks (blocking)
UNITLESS_OK = ('fraction', 'share', 'ratio')


def _has_units(label):
    return ('(' in label and ')' in label) or any(w in label for w in UNITLESS_OK)


def check_figure(f):
    """assert the v2 rules before saving: labels with units on data axes, labelled colorbars, all text >= 12 pt, nothing outside
    the canvas, no overlapping text. Axes attributes used: ``_v2kind`` in {'data', 'map', 'cbar'}, ``_v2cat`` (categorical x axis,
    tick labels are the categories), ``_v2sharedx`` / ``_v2sharedy`` (label carried by the axes named there, same column / row)."""
    f.canvas.draw()
    rend = f.canvas.get_renderer()
    errs = []
    for ax in f.axes:
        kind = getattr(ax, '_v2kind', None)
        if kind is None:
            errs.append(f'axes {ax} has no _v2kind tag')
            continue
        if kind == 'data':
            xl = ax.get_xlabel() or (getattr(ax, '_v2sharedx', None) and ax._v2sharedx.get_xlabel())
            yl = ax.get_ylabel() or (getattr(ax, '_v2sharedy', None) and ax._v2sharedy.get_ylabel())
            if not getattr(ax, '_v2cat', False) and not (xl and _has_units(xl)):
                errs.append(f'x label missing / without units: {xl!r} (panel {ax.get_title()!r})')
            if not (yl and _has_units(yl)):
                errs.append(f'y label missing / without units: {yl!r} (panel {ax.get_title()!r})')
        elif kind == 'cbar':
            lab = ax.get_xlabel() if getattr(ax, '_v2horiz', False) else ax.get_ylabel()
            if not (lab and _has_units(lab)):
                errs.append(f'colorbar label missing / without units: {lab!r}')
    hidden = set()                                   # tick labels outside the view limits are not drawn
    for ax in f.axes:
        for axis in (ax.xaxis, ax.yaxis):
            drawn = {id(x) for tk in axis._update_ticks() for x in (tk.label1, tk.label2)}
            for tk in axis.get_major_ticks() + axis.get_minor_ticks():
                for x in (tk.label1, tk.label2):
                    if id(x) not in drawn:
                        hidden.add(id(x))
    texts = [t for t in f.findobj(matplotlib.text.Text) if t.get_visible() and t.get_text().strip() and id(t) not in hidden]
    W, H = f.canvas.get_width_height()
    boxes = []
    for t in texts:
        if t.get_fontsize() < FS_MIN - 1e-6:
            errs.append(f'text {t.get_text()!r} has fontsize {t.get_fontsize()}')
        bb = t.get_window_extent(rend)
        if bb.x0 < -1 or bb.y0 < -1 or bb.x1 > W + 1 or bb.y1 > H + 1:
            errs.append(f'text {t.get_text()!r} outside the canvas ({bb})')
        boxes.append((t, bb))
    # text must not run into another axes (e.g. a colorbar label into the next map row)
    for t, bb in boxes:
        for ax in f.axes:
            if ax is t.axes or not ax.get_visible():
                continue
            ab = ax.get_window_extent(rend)
            if min(bb.x1, ab.x1) - max(bb.x0, ab.x0) > 1.5 and min(bb.y1, ab.y1) - max(bb.y0, ab.y0) > 1.5:
                errs.append(f'text {t.get_text()!r} runs into another axes (panel {ax.get_title()!r}, kind {getattr(ax, "_v2kind", None)})')
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            a, b = boxes[i][1], boxes[j][1]
            ov = min(a.x1, b.x1) - max(a.x0, b.x0), min(a.y1, b.y1) - max(a.y0, b.y0)
            if ov[0] > 1.5 and ov[1] > 1.5:
                errs.append(f'overlapping text {boxes[i][0].get_text()!r} / {boxes[j][0].get_text()!r}')
    if errs:
        import os
        if os.environ.get('V2_DEBUG'):
            f.savefig(Path(os.environ['V2_DEBUG']) / 'failed.png', dpi=DPI)
        raise AssertionError('figure check failed:\n  ' + '\n  '.join(errs))
    return len(texts)


def check_png(path):
    from PIL import Image
    w, h = Image.open(path).size
    sz = path.stat().st_size
    assert abs(w - 1830) <= 2 and abs(h - 1029) <= 2, f'{path.name}: {w} x {h} px'
    assert sz < 1_000_000, f'{path.name}: {sz} bytes'
    return w, h, sz


RESULTS = []


def save(f, fid, short):
    n = check_figure(f)
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / f'{fid}_{short}.png'
    f.savefig(p, dpi=DPI)
    plt.close(f)
    w, h, sz = check_png(p)
    RESULTS.append(f'{p.name}: {w} x {h} px, {sz / 1e3:.0f} kB, {n} text objects, all checks passed')
    print(RESULTS[-1])
    return p


def caption(fid, png, text, grade, source):
    CAPS.parent.mkdir(parents=True, exist_ok=True)
    lines = CAPS.read_text().splitlines() if CAPS.exists() else ['# Captions, figures v2, B set (one line per figure)', '']
    lines = [l for l in lines if not l.startswith(f'- **{fid}** ')]
    lines.append(f'- **{fid}** ({png.name}): {text} · {grade} · source `{source}`')
    head = [l for l in lines if not l.startswith('- **')]
    body = sorted([l for l in lines if l.startswith('- **')])
    CAPS.write_text('\n'.join(head).rstrip('\n') + '\n\n' + '\n'.join(body) + '\n')


def tag(ax, kind='data', sharedx=None, sharedy=None, cat=False):
    ax._v2kind = kind
    if sharedx is not None:
        ax._v2sharedx = sharedx
    if sharedy is not None:
        ax._v2sharedy = sharedy
    ax._v2cat = cat
    return ax


# ------------------------------------------------------------------ data access (lazy; systems without files are skipped)
_AGG = {}


def agg(s, key):
    f = hbdir(s.key) / 'cache' / f'agg_{s.key}.npz'
    if not f.exists():
        warn(f'{s.label}: no {f}')
        return None
    if s.key not in _AGG:
        _AGG[s.key] = np.load(f, allow_pickle=False)
    return _AGG[s.key][key]


def agg_starts(s):
    z = agg(s, 'starts')
    return None if z is None else [date(int(x[:4]), int(x[4:6]), int(x[6:])) for x in z]


def rows(s, field, corr):
    f = scdir(s.key) / f'{field}_g15' / f'rows_{corr}.csv'
    if not f.exists():
        warn(f'{s.label}: no {f}')
        return None
    with open(f) as fh:
        return list(csv.DictReader(fh))


def pick(rs, **kw):
    return [r for r in rs if all(r[k] == str(v) for k, v in kw.items())]


def bias_map(s, field, window='w34'):
    import xarray as xr
    f = scdir(s.key) / f'{field}_g15' / 'maps_raw.nc'
    if not f.exists():
        warn(f'{s.label}: no {f}')
        return None
    with xr.open_dataset(f) as ds:
        return ds['bias_raw'].sel(subset='pooled|all', window=window).values * (G if field == 'z500' else 1.0)


def present(systems, test):
    out = [s for s in systems if test(s)]
    return out


def mean_band(ax, x, Y, c, alpha=0.13):
    m = np.nanmean(Y, 0)
    ax.fill_between(x, np.nanpercentile(Y, 10, 0), np.nanpercentile(Y, 90, 0), color=c, alpha=alpha, lw=0)
    ax.plot(x, m, color=c, lw=1.8)
    return m


def lead_axis(ax, ticks=(0, 7, 14, 21, 28, 35, 42)):
    ax.set_xticks(list(ticks))
    ax.set_xlim(0, 42)
    ax.axhline(0, color=ZERO_C, lw=0.8, zorder=0)


def fmt(v, nd=2):
    return f'{v:+.{nd}f}'


def per_sys(vals, nd=2, sign=True):
    """'a / b / c (labels)' string in SYSTEMS order."""
    return ' / '.join((f'{v:+.{nd}f}' if sign else f'{v:.{nd}f}') for v in vals)


# ------------------------------------------------------------------ B01 SST bias by lead
def b01():
    f, axs = plt.subplots(1, 2, figsize=FIGSIZE, sharey=True, gridspec_kw=dict(left=0.115, right=0.975, top=0.83, bottom=0.15, wspace=0.13))
    sysp = present(SYSTEMS, lambda s: agg(s, 'sfc_bias') is not None)
    j = B.SFC.index('sst')
    num = {}
    for i, (hdr, ri) in enumerate((('global ocean', 0), ('tropical ocean, 20°S–20°N', 1))):
        ax = tag(axs[i], sharedy=axs[0])
        for s in sysp:
            Y = agg(s, 'sfc_bias')[:, :, j, ri][:, L42]
            m = mean_band(ax, LEADS[L42], Y, s.color)
            num[(s.key, ri)] = (m, np.nanpercentile(Y[:, 1], 10), np.nanpercentile(Y[:, 1], 90), int(np.isfinite(Y[:, 1]).sum()))
        lead_axis(ax)
        ax.set_title(hdr)
        ax.set_xlabel('lead (days)')
    axs[0].set_ylabel('SST bias (K)')
    top_legend(f, sys_handles(sysp))
    p = save(f, 'B01', 'sst_bias_by_lead')
    g = lambda ri, d: per_sys([num[(s.key, ri)][0][d] for s in sysp])
    n = ', '.join(f'{s.label} {num[(s.key, 0)][3]}' for s in sysp)
    caption('B01', p, f'Raw SST bias of the ensemble mean vs ERA5 by lead day, global ocean (left) and tropical ocean (right); line = mean '
            f'over starts, band = 10–90 % of starts ({n} starts). {" / ".join(s.label for s in sysp)}: day 1 global {g(0, 1)} K, tropics '
            f'{g(1, 1)} K (10–90 % of starts, {sysp[0].label} global {num[(sysp[0].key, 0)][1]:+.2f} … {num[(sysp[0].key, 0)][2]:+.2f} K); '
            f'day 28 global {g(0, 28)} K; day 42 global {g(0, 42)} K. UC-S2S land masked at 1° before the remap (v1.5); FuXi vs daily-mean '
            'ERA5, UC-S2S vs 00 UTC', 'exploratory', 'runs/bing/eval/v1.5/helperB/cache/agg_<sys>.npz sfc_bias[:, lead, sst, region]')


# ------------------------------------------------------------------ B02 bias maps (weeks 3-4, raw)
MAPF = {
    't2m': dict(name='t2m', unit='K', lim=4, cmap=DIV, ends='red = too warm', stat='mean'),
    'sst': dict(name='SST', unit='K', lim=2, cmap=DIV, ends='red = too warm', stat='mean'),
    'tp24': dict(name='rainfall', unit='mm/day', lim=3, cmap='RdBu', ends='blue = too wet', stat='mean'),
    'z500': dict(name='z500', unit='m', lim=60, cmap=DIV, ends='red = too high', stat='rms'),
}


def area_stats(m):
    lat = np.linspace(90, -90, 121)
    w = np.cos(np.deg2rad(lat))[:, None] * np.ones((1, 240))
    ok = np.isfinite(m)
    return float((m[ok] * w[ok]).sum() / w[ok].sum()), float(np.sqrt((m[ok] ** 2 * w[ok]).sum() / w[ok].sum()))


def coast(ax):
    m = np.load(R / 'data/era5_bing_1p5/lsm.npy')
    ax.contour(np.arange(240) * 1.5, np.linspace(-90, 90, 121), m, levels=[0.5], colors='k', linewidths=0.45)


def b02(fid, fields, short):
    maps = {(s.key, fd): bias_map(s, fd) for s in SYSTEMS for fd in fields}
    sysp = [s for s in SYSTEMS if all(maps[(s.key, fd)] is not None for fd in fields)]
    ns = len(sysp)
    f = plt.figure(figsize=FIGSIZE)
    L, Rr, gap = 0.045, 0.995, 0.008
    wcol = (Rr - L - gap * (ns - 1)) / ns
    top, hmap, hcb = 0.87, 0.245, 0.195           # fractions of the figure height
    lat = np.linspace(90, -90, 121)
    lon = np.arange(240) * 1.5
    stats = {}
    for i, fd in enumerate(fields):
        cfg = MAPF[fd]
        y0 = top - (i + 1) * hmap - i * hcb
        for j, s in enumerate(sysp):
            ax = tag(f.add_axes([L + j * (wcol + gap), y0, wcol, hmap]), 'map')
            m = maps[(s.key, fd)]
            im = ax.pcolormesh(lon, lat, m, vmin=-cfg['lim'], vmax=cfg['lim'], cmap=cfg['cmap'], shading='nearest', rasterized=True)
            coast(ax)
            ax.set_xlim(0, 358.5)
            ax.set_ylim(-80, 85)
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)
            mu, rms = area_stats(m)
            stats[(s.key, fd)] = (mu, rms)
            txt = f'mean {mu:+.2f}'.replace('-', '−') if cfg['stat'] == 'mean' else f'RMS {rms:.0f} m'
            ax.text(0.015, 0.03, txt, transform=ax.transAxes, fontsize=FS_MIN, va='bottom',
                    bbox=dict(fc='white', ec='none', alpha=0.85, pad=0.8))
            if i == 0:
                ax.set_title(s.label.replace('UC-S2S ', 'UC-S2S\n') if ns >= 3 else s.label, fontsize=FS_PANEL, linespacing=1.0)
            if j == 0:
                ax.text(-0.02, 0.5, cfg['name'], transform=ax.transAxes, rotation=90, ha='right', va='center', fontsize=FS_PANEL)
        cax = tag(f.add_axes([0.2, y0 - 0.052, 0.6, 0.03]), 'cbar')
        cax._v2horiz = True
        cb = f.colorbar(im, cax=cax, orientation='horizontal', extend='both')
        cb.ax.tick_params(labelsize=FS_TICK, pad=1)
        cb.set_label(f'{cfg["name"]} bias ({cfg["unit"]}); {cfg["ends"]}', fontsize=FS_LABEL, labelpad=1)
    p = save(f, fid, short)
    parts = []
    for fd in fields:
        cfg = MAPF[fd]
        parts.append(f'{cfg["name"]} area mean {per_sys([stats[(s.key, fd)][0] for s in sysp])} {cfg["unit"]}, RMS '
                     f'{per_sys([stats[(s.key, fd)][1] for s in sysp], sign=False)} {cfg["unit"]}')
    caption(fid, p, f'Weeks 3–4 (days 15–28) raw bias maps, ensemble mean − ERA5, all starts and seasons, columns {" / ".join(s.label for s in sysp)}'
            f' (cos-lat area statistics over valid cells, same order): {"; ".join(parts)}. Number on each map = area mean'
            + (' (z500: area RMS)' if 'z500' in fields else ''), 'exploratory',
            'runs/bing/eval/v1.5/score/<sys>/<field>_g15/maps_raw.nc bias_raw subset pooled|all window w34')


def b02a():
    b02('B02a', ['t2m', 'sst'], 'bias_maps_t2m_sst_w34')


def b02b():
    b02('B02b', ['tp24', 'z500'], 'bias_maps_rain_z500_w34')


# ------------------------------------------------------------------ B03 global drift curves
def b03():
    panels = [('sfc', 't2m', '2-m temperature, globe', 'bias (K)', 1.0, 0),
              ('sfc', 'sst', 'SST, global ocean', 'bias (K)', 1.0, 0),
              ('sfc', 'tp24', 'rainfall, globe', 'bias (mm/day)', 1.0, 0),
              ('ua', ('z', 500), 'z500, globe', 'bias (m)', G, 0)]
    f, axs = plt.subplots(2, 2, figsize=FIGSIZE, sharex=True, gridspec_kw=dict(left=0.115, right=0.985, top=0.84, bottom=0.14,
                                                                                 wspace=0.33, hspace=0.32))
    sysp = present(SYSTEMS, lambda s: agg(s, 'sfc_bias') is not None)
    num = {}
    for k, (kind, var, hdr, ylab, scl, ri) in enumerate(panels):
        ax = tag(axs.flat[k], sharedx=axs[1, k % 2])
        for s in sysp:
            if kind == 'sfc':
                Y = agg(s, 'sfc_bias')[:, :, B.SFC.index(var), ri] * scl
            else:
                Y = agg(s, 'ua_bias')[:, :, B.UA.index(var[0]), B.LEVELS.index(var[1]), ri] * scl
            Y = Y.astype(float).copy()
            if var == 'tp24':
                Y[:, 0] = np.nan                    # no 24-h total at lead 0 in the UC-S2S files
            num[(s.key, k)] = mean_band(ax, LEADS[L42], Y[:, L42], s.color)
        lead_axis(ax)
        ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(4, steps=[1, 2, 2.5, 5, 10]))
        ax.set_title(hdr)
        ax.set_ylabel(ylab)
        if k >= 2:
            ax.set_xlabel('lead (days)')
    top_legend(f, sys_handles(sysp))
    p = save(f, 'B03', 'global_drift_curves')
    g = lambda k, d, nd=2: per_sys([num[(s.key, k)][d] for s in sysp], nd)
    caption('B03', p, f'Global-mean raw drift (ensemble mean − ERA5, cos-lat) by lead day; line = mean over starts, band = 10–90 % of starts; '
            f'{" / ".join(s.label for s in sysp)}: t2m day 10 {g(0, 10)} K, day 28 {g(0, 28)} K; SST day 1 {g(1, 1)} K, day 28 {g(1, 28)} K; '
            f'rainfall day 1 {g(2, 1)} mm/day, day 28 {g(2, 28)} mm/day; z500 day 28 {g(3, 28, 1)} m. Package samplings (UC-S2S 00 UTC / '
            '24 h ending 00 UTC, FuXi daily means)', 'exploratory',
            'runs/bing/eval/v1.5/helperB/cache/agg_<sys>.npz sfc_bias (t2m, sst, tp24) and ua_bias (z500), region global')


# ------------------------------------------------------------------ B04 vertical profiles
def b04():
    lev = np.array(B.LEVELS)
    f, axs = plt.subplots(1, 4, figsize=FIGSIZE, sharey=True, gridspec_kw=dict(left=0.115, right=0.985, top=0.78, bottom=0.215,
                                                                                 wspace=0.12))
    panels = [('t', 'bias_raw', 'T bias (K)', 'bias'), ('u', 'bias_raw', 'u bias (m/s)', 'bias'),
              ('t', 'rmse_dc', 'T RMSE (K)', 'RMSE'), ('u', 'rmse_dc', 'u RMSE (m/s)', 'RMSE')]
    sysp = present(SYSTEMS, lambda s: all((HB / 'profile' / f'{s.key}_{v}.npz').exists() for v in ('t', 'u')))
    num = {}
    for k, (v, key, xlab, hdr) in enumerate(panels):
        ax = tag(axs[k], sharedy=axs[0])
        for s in sysp:
            P = np.load(HB / 'profile' / f'{s.key}_{v}.npz')
            wi = list(P['windows']).index('w34')
            y = P[key][0, wi, :, 0]
            ok = np.isfinite(y)
            ax.plot(y[ok], lev[ok], '-o', color=s.color, lw=1.8, ms=2.5)
            num[(s.key, k)] = dict(zip(lev.tolist(), y.tolist()))
        if hdr == 'bias':
            ax.axvline(0, color=ZERO_C, lw=0.8, zorder=0)
        ax.set_xlabel(xlab)
        ax.set_title({0: 'bias', 1: 'bias', 2: 'RMSE, drift-\ncorrected', 3: 'RMSE, drift-\ncorrected'}[k], linespacing=1.0)
    ax = axs[0]
    ax.set_yscale('log')
    ax.set_ylim(1000, 5)
    ax.set_yticks([1000, 500, 250, 100, 50, 20, 10, 5], ['1000', '500', '250', '100', '50', '20', '10', '5'])
    ax.minorticks_off()
    ax.set_ylabel('pressure (hPa)')
    for a in axs:
        a.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        a.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(3))
    top_legend(f, sys_handles(sysp))
    p = save(f, 'B04', 'vertical_profiles_w34')
    g = lambda k, L, nd=2, sg=True: per_sys([num[(s.key, k)][L] for s in sysp], nd, sg)
    caption('B04', p, f'Vertical profiles, weeks 3–4, globe: raw bias (left two) and drift-corrected RMSE (right two) of T and u; '
            f'{" / ".join(s.label for s in sysp)}: T bias 50 hPa {g(0, 50)} K, 250 hPa {g(0, 250)} K, 1000 hPa {g(0, 1000)} K; u bias '
            f'100 hPa {g(1, 100)} m/s; drift-corrected RMSE T 50 hPa {g(2, 50, 2, False)} K, u 250 hPa {g(3, 250, 2, False)} m/s, '
            f'u 50 hPa {g(3, 50, 2, False)} m/s. FuXi (daily means, 13 levels) vs ERA5 00 UTC: caveat near the surface',
            'exploratory', 'runs/bing/eval/v1.5/helperB/profile/<sys>_<t|u>.npz bias_raw / rmse_dc [season all, w34, level, global]')


# ------------------------------------------------------------------ B05 QBO / vortex drift
def b05():
    lat = np.linspace(-90, 90, 121)
    eq = (lat >= -5) & (lat <= 5)
    i60 = int(np.argmin(np.abs(lat - 60)))
    iu = B.UA.index('u')
    pan = [(50, 'eq', 'equator, 50 hPa', None), (10, 'eq', 'equator, 10 hPa', None),
           (10, '60', '60°N, 10 hPa\n(Nov–Mar starts)', (11, 12, 1, 2, 3))]
    f, axs = plt.subplots(1, 3, figsize=FIGSIZE, sharey=True, gridspec_kw=dict(left=0.115, right=0.975, top=0.80, bottom=0.15, wspace=0.16))
    sysp = present(SYSTEMS, lambda s: agg(s, 'starts') is not None)
    num = {}
    for s in sysp:
        st = agg_starts(s)
        E = agg(s, 'ua_zm_em')[:, :, iu]                 # [S, 46, 18, 121], loaded once per system
        O = agg(s, 'ua_zm_O')[:, :, iu]
        for k, (L, la, hdr, months) in enumerate(pan):
            li = B.LEVELS.index(L)
            if la == 'eq':
                e, o = np.nanmean(E[:, :, li][..., eq], -1), np.nanmean(O[:, :, li][..., eq], -1)
            else:
                e, o = E[:, :, li, i60], O[:, :, li, i60]
            ix = np.array([i for i, d in enumerate(st) if months is None or d.month in months])
            Y = (e - o)[ix]
            if not np.isfinite(Y[:, 5:]).any():
                continue                                  # FuXi has no 10 hPa
            m = np.nanmean(Y[:, L42], 0)                  # mean only: the start-to-start spread at 60°N (±20 m/s) hides the drift
            axs[k].plot(LEADS[L42], m, color=s.color, lw=1.8)
            num[(s.key, k)] = (m, len(ix))
        del E, O
    for k, (L, la, hdr, months) in enumerate(pan):
        ax = tag(axs[k], sharedy=axs[0])
        lead_axis(ax, (0, 14, 28, 42))
        ax.set_title(hdr, linespacing=1.0)
        ax.set_xlabel('lead (days)')
    axs[0].set_ylabel('zonal-mean u bias (m/s)')
    top_legend(f, sys_handles(sysp))
    p = save(f, 'B05', 'qbo_vortex_drift')
    def g(k, d):
        return ' / '.join(f'{num[(s.key, k)][0][d]:+.1f}' if (s.key, k) in num else 'n/a' for s in sysp)
    caption('B05', p, f'Raw drift of the zonal-mean u (ensemble mean − ERA5 00 UTC) by lead day: equator (5°S–5°N) at 50 and 10 hPa, 60°N at '
            f'10 hPa (Nov–Mar starts); line = mean over starts; {" / ".join(s.label for s in sysp)}: equator 50 hPa day 28 '
            f'{g(0, 28)} m/s, day 42 {g(0, 42)} m/s; equator 10 hPa day 42 {g(1, 42)} m/s; 60°N 10 hPa day 28 {g(2, 28)} m/s, day 42 '
            f'{g(2, 42)} m/s (FuXi has no 10 hPa level)', 'exploratory',
            'runs/bing/eval/v1.5/helperB/cache/agg_<sys>.npz ua_zm_em − ua_zm_O (u)')


# ------------------------------------------------------------------ B06a spread / error
def b06a():
    fields = [('t2m', 't2m'), ('z500', 'z500'), ('tp24', 'rainfall'), ('sst', 'SST')]
    f, axs = plt.subplots(1, 4, figsize=FIGSIZE, sharey=True, gridspec_kw=dict(left=0.145, right=0.985, top=0.84, bottom=0.15, wspace=0.1))
    sysp = present(SYSTEMS, lambda s: all((SC / s.key / f'{fd}_g15' / 'rows_dc.csv').exists() for fd, _ in fields))
    num = {}
    for k, (fd, hdr) in enumerate(fields):
        ax = tag(axs[k], sharedy=axs[0])
        for s in sysp:
            r = rows(s, fd, 'dc')
            y = []
            for w in ('w1', 'w2', 'w3', 'w4', 'w5', 'w6', 'w34'):
                q = pick(r, period='pooled', season='all', region='global', window=w, metric='ssr', members=30)
                y.append(float(q[0]['value']) if q else np.nan)
            ax.plot(range(1, 7), y[:6], '-o', color=s.color, lw=1.8, ms=3.5)
            num[(s.key, fd)] = y
        ax.axhline(1, color=ZERO_C, lw=0.8, zorder=0)
        ax.set_title(hdr)
        ax.set_xticks(range(1, 7))
        ax.set_xlim(0.6, 6.4)
        ax.set_xlabel('lead (weeks)')
    axs[0].set_ylim(0, 1.12)
    axs[0].set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    axs[0].set_ylabel('spread / error\n(1 = calibrated)', linespacing=1.0)
    top_legend(f, sys_handles(sysp))
    p = save(f, 'B06a', 'spread_error')
    g = lambda fd, i: per_sys([num[(s.key, fd)][i] for s in sysp], 2, False)
    caption('B06a', p, f'Spread/error ratio by lead week, globe, drift-corrected, sqrt((M+1)/M · mean ensemble variance) / RMSE of the '
            f'ensemble mean (1 = calibrated, < 1 = under-dispersed); {" / ".join(s.label for s in sysp)}: week 1 t2m {g("t2m", 0)}, z500 '
            f'{g("z500", 0)}; weeks 3–4 t2m {g("t2m", 6)}, z500 {g("z500", 6)}, rainfall {g("tp24", 6)}, SST {g("sst", 6)}',
            'exploratory', 'runs/bing/eval/v1.5/score/<sys>/<field>_g15/rows_dc.csv metric=ssr period=pooled season=all region=global members=30')


# ------------------------------------------------------------------ B07 precipitation distribution
def b07():
    e = B.HEDGES
    regs = [('tropics', 'tropics'), ('nh_extratropics', 'NH extra-\ntropics'), ('land', 'land'), ('ocean', 'ocean')]
    sysp = present(SYSTEMS, lambda s: agg(s, 'hist_model') is not None)
    stats = {}
    iw = B.HWIN.index('w34')
    for s in sysp:
        Hm, He = np.nansum(agg(s, 'hist_model'), 0), np.nansum(agg(s, 'hist_era5'), 0)       # [3 win, 6 reg, nb]
        for rn, _ in regs:
            ir = B.HREG.index(rn)
            for src, Hh in (('model', Hm[iw, ir]), ('era5', He[iw, ir])):
                stats[(s.key, rn, src)] = (float(Hh[(e[:-1] >= 0.1 - 1e-9) & (e[1:] <= 1.0 + 1e-9)].sum() / Hh.sum()),
                                           float(Hh[e[:-1] >= 1.0 - 1e-9].sum() / Hh.sum()), float(B.hist_quantile(Hh, 0.99)))
    f, axs = plt.subplots(1, 3, figsize=FIGSIZE, gridspec_kw=dict(left=0.11, right=0.99, top=0.83, bottom=0.245, wspace=0.45))
    x = np.arange(len(regs))
    ns = len(sysp)
    wd = 0.8 / ns
    pan = [('drizzle 0.1–1 mm/day', 'fraction of days', 0, (0, 0.5), [0, 0.2, 0.4]),
           ('wet ≥ 1 mm/day', 'fraction of days', 1, (0, 0.8), [0, 0.2, 0.4, 0.6, 0.8]),
           ('heavy-rain tail', '99th percentile (mm/day)', 2, (0, 50), [0, 15, 30, 45])]
    for k, (hdr, ylab, si, ylim, yt) in enumerate(pan):
        ax = tag(axs[k], cat=True)
        for j, s in enumerate(sysp):
            xo = x + (j - (ns - 1) / 2) * wd
            ax.bar(xo, [stats[(s.key, r, 'model')][si] for r, _ in regs], wd * 0.92, color=s.color, zorder=2)
            ax.scatter(xo, [stats[(s.key, r, 'era5')][si] for r, _ in regs], marker='D', s=14, color=ERA5_C, edgecolor='white',
                       linewidth=0.6, zorder=3)
        ax.set_xticks(x, [lab for _, lab in regs], rotation=90, linespacing=0.95)
        ax.tick_params(axis='x', length=0)
        ax.set_ylim(*ylim)
        ax.set_yticks(yt)
        ax.set_ylabel(ylab)
        ax.set_title(hdr)
    # ERA5 marker labelled on the plot (keeps the legend for the systems, <= 4 entries incl. IFS later)
    ax = axs[2]
    xe = x[0] + (ns - 1) / 2 * wd
    ye = stats[(sysp[-1].key, regs[0][0], 'era5')][2]
    ax.annotate('ERA5', xy=(xe, ye), xytext=(xe + 0.6, ye - 1), fontsize=FS_MIN, color=ERA5_C, va='center', ha='left',
                arrowprops=dict(arrowstyle='-', color=ERA5_C, lw=0.8, shrinkA=0, shrinkB=2))
    top_legend(f, [Line2D([], [], color=s.color, lw=6, label=s.label) for s in sysp])
    p = save(f, 'B07', 'precip_distribution_w34')
    g = lambda rn, src, si, nd: ' / '.join(f'{stats[(s.key, rn, src)][si]:.{nd}f}' for s in sysp)
    caption('B07', p, f'Daily rainfall distribution, weeks 3–4 (days 15–28), members 0–9, 1.5° grid, cos-lat weighted cell-days; bars = '
            f'{" / ".join(s.label for s in sysp)}, grey diamonds = ERA5 on the same days in each system\'s sampling. Drizzle (0.1–1 '
            f'mm/day) land {g("land", "model", 0, 2)} vs ERA5 {g("land", "era5", 0, 2)}; wet-day (≥ 1 mm/day) fraction tropics '
            f'{g("tropics", "model", 1, 2)} vs ERA5 {g("tropics", "era5", 1, 2)}, land {g("land", "model", 1, 2)} vs '
            f'{g("land", "era5", 1, 2)}; 99th percentile tropics {g("tropics", "model", 2, 0)} vs ERA5 {g("tropics", "era5", 2, 0)} mm/day, '
            f'NH extratropics {g("nh_extratropics", "model", 2, 0)} vs {g("nh_extratropics", "era5", 2, 0)} mm/day', 'exploratory',
            'runs/bing/eval/v1.5/helperB/cache/agg_<sys>.npz hist_model / hist_era5 [window w34, region]')


# ------------------------------------------------------------------ B09 member offsets (appendix)
def b09():
    fields = [('sst', 'SST'), ('t2m', 't2m'), ('tp24', 'rain'), ('u850', 'u850'), ('z500', 'z500')]
    sysp = present(SYSTEMS, lambda s: all((HB / 'memberdiag' / f'{s.key}_{fd}.json').exists() for fd, _ in fields))
    D = {(s.key, fd): json.loads((HB / 'memberdiag' / f'{s.key}_{fd}.json').read_text()) for s in sysp for fd, _ in fields}
    f, axs = plt.subplots(1, 2, figsize=FIGSIZE, sharey=True, gridspec_kw=dict(left=0.13, right=0.985, top=0.84, bottom=0.11, wspace=0.08))
    x = np.arange(len(fields))
    ns = len(sysp)
    wd = 0.8 / ns
    for k, (reg, hdr) in enumerate((('global', 'globe'), ('tropics', 'tropics, 20°S–20°N'))):
        ax = tag(axs[k], sharedy=axs[0], cat=True)
        for j, s in enumerate(sysp):
            ax.bar(x + (j - (ns - 1) / 2) * wd, [D[(s.key, fd)][reg]['offset_frac'] for fd, _ in fields], wd * 0.92, color=s.color)
        ax.set_xticks(x, [lab for _, lab in fields])
        ax.tick_params(axis='x', length=0)
        ax.set_title(hdr)
    axs[0].set_ylim(0, 0.7)
    axs[0].set_ylabel('fixed member offsets,\nfraction of ens. variance', linespacing=1.0)
    top_legend(f, [Line2D([], [], color=s.color, lw=6, label=s.label) for s in sysp])
    p = save(f, 'B09', 'member_offsets_w34')
    g = lambda fd, reg, key, nd: ' / '.join(f'{D[(s.key, fd)][reg][key]:.{nd}f}' for s in sysp)
    caption('B09', p, f'Share of the weeks-3–4 ensemble variance that is a fixed, start-independent member offset (mean over starts of member − '
            f'ensemble mean), globe and tropics; {" / ".join(s.label for s in sysp)}: SST globe {g("sst", "global", "offset_frac", 3)}, '
            f'tropics {g("sst", "tropics", "offset_frac", 3)}; t2m globe {g("t2m", "global", "offset_frac", 3)}, tropics '
            f'{g("t2m", "tropics", "offset_frac", 3)}; rainfall globe {g("tp24", "global", "offset_frac", 3)} (exchangeable members ≈ 1/S = '
            f'{D[(sysp[0].key, "sst")]["global"]["noise_frac_expected"]:.4f}); odd/even-start pattern r of the offsets (globe, same file) '
            f'SST {g("sst", "global", "r_mean", 2)}, z500 {g("z500", "global", "r_mean", 2)}. Cause (main session, 11-12, not from this '
            'file): one start per run gave each member the same seed at every start; the per-start-seed rerun is in M04', 'exploratory (appendix)',
            'runs/bing/eval/v1.5/helperB/memberdiag/<sys>_<field>.json <region>.offset_frac, r_mean')


ALL = ['b01', 'b02a', 'b02b', 'b03', 'b04', 'b05', 'b06a', 'b07', 'b09']

if __name__ == '__main__':
    style()
    todo = ALL if (len(sys.argv) < 2 or sys.argv[1:] == ['all']) else sys.argv[1:]
    for a in todo:
        globals()[a]()
    print('\n'.join(RESULTS))
