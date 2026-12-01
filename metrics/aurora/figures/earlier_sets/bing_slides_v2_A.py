"""v2 slide figures, A family (scorecards, skill, maps) and M family (SST-conditioning diagnostics), for the Bing UC-S2S deck
(brief ``projects/s2storm/briefs/2026-11-12_aurora_bing-figures-v2.md``). Login-node plotting from existing v1.5 score files only.

    python figures/earlier_sets/bing_slides_v2_A_tables.py        # once: weeks-1-2 and uncentred-ACC scorecard rows (helperA/scorecard_v2/)
    python figures/earlier_sets/bing_slides_v2_A.py [IDs ...]     # A01a A01b A02a A02b A02c A03 A04 A05 A05s A06 A07 M01 M02 M03 M04 (default all)

Every figure is drawn at the slide size (6.1 x 3.43 in, 300 dpi), checked by ``check_figure`` before saving (axis labels, text >= 12 pt,
no figure title, no text overlaps, text inside the canvas) and by ``check_png`` after saving (1830 x 1029 px, < 1 MB, no green pixels).
A figure that fails a check is still written, and the failures are listed in ``slides_v2/checks_v2_A.json``; the run exits non-zero.

Systems: ``SYSTEMS`` below. To add IFS when its scores exist, append ``System('ifs', 'IFS', 'IFS', '#CC79A7')``: per-system figures pick
up every system whose score files exist (helperA/scorecard/system_<key>_<field>.csv, else rows of v1.5/scores.csv with column
``system`` = key; maps from score/<key>/<field>_g15/maps_dc.nc), and ``fig_A02(b=...)`` draws a scorecard against any reference system
once its paired rows exist.
"""
from __future__ import annotations

import csv
import json
import os
import sys
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

for _k, _v in (('OMP_NUM_THREADS', '4'), ('MKL_NUM_THREADS', '4'), ('OPENBLAS_NUM_THREADS', '4'), ('HDF5_USE_FILE_LOCKING', 'FALSE')):
    os.environ.setdefault(_k, _v)
import numpy as np  # noqa: E402

# ============================================================== shared style block (brief "Rules for every figure")
FIGSIZE = (6.1, 3.43)          # inches, the size placed on the slide
DPI = 300                      # -> 1830 x 1029 px
FS_TICK, FS_LABEL, FS_PANEL, FS_MIN = 12, 13, 13, 12
FONT = ['Open Sans', 'DejaVu Sans']
ERA5_COLOR = '#7a7a7a'
GREY, LGREY = '#7a7a7a', '#b0b0b0'
DIVERGING = 'RdBu_r'


@dataclass(frozen=True)
class System:
    key: str        # system name in the score files (scores.csv column ``system``)
    label: str      # legend label
    short: str      # short label for cell keys / colorbar ends
    color: str


SYSTEMS = [
    System('ucs2s_sstanom', 'UC-S2S SST-anomaly', 'SST-anomaly', '#D55E00'),
    System('ucs2s_plain', 'UC-S2S plain', 'plain', '#0072B2'),
    System('fuxi', 'FuXi-S2S', 'FuXi-S2S', '#000000'),
    # System('ifs', 'IFS', 'IFS', '#CC79A7'),    # append when IFS scores exist
]
SYS = {s.key: s for s in SYSTEMS}
LW = {'ucs2s_plain': 3.0}        # plain drawn wider underneath SST-anomaly so that both stay visible where they coincide
SYS.setdefault('ifs', System('ifs', 'IFS', 'IFS', '#CC79A7'))

# ============================================================== data locations
R = Path(os.environ.get('AURORA_ROOT', '/lus/flare/projects/S2Storm/s2storm'))
OD = R / 'runs/bing/eval/v1.5'
HA = OD / 'helperA'
SC2 = HA / 'scorecard_v2'
OUT = Path(os.environ.get('SLIDES_V2', OD / 'slides_v2'))
FNAME = {'t2m': 't2m', 'tp24': 'rainfall', 'z500': 'z500', 'sst': 'SST', 'olr': 'OLR', 'u850': 'u850'}
RNAME = {'global': 'globe', 'tropics': 'tropics'}
WCOL = [('w12', 'weeks\n1–2'), ('w34', 'weeks\n3–4'), ('w56', 'weeks\n5–6')]
REFLAB = {'fixed': '1991–2020 clim.', 'trend': 'trend-adjusted clim.'}
CARD_ROWS = [(f, r) for f in ['t2m', 'tp24', 'z500', 'sst', 'olr', 'u850'] for r in ('global', 'tropics')]
CAPTIONS: dict[str, str] = {}
CHECKS: dict[str, list] = {}


def plt():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as p
    p.rcParams.update({'font.family': FONT, 'font.size': FS_TICK, 'axes.titlesize': FS_PANEL, 'axes.labelsize': FS_LABEL,
                       'xtick.labelsize': FS_TICK, 'ytick.labelsize': FS_TICK, 'legend.fontsize': FS_TICK,
                       'figure.facecolor': 'white', 'axes.facecolor': 'white', 'savefig.facecolor': 'white',
                       'axes.spines.top': False, 'axes.spines.right': False, 'axes.titlepad': 4, 'axes.labelpad': 2,
                       'xtick.major.pad': 2, 'ytick.major.pad': 2, 'legend.handlelength': 1.5, 'legend.borderaxespad': 0.2,
                       'legend.columnspacing': 1.0, 'legend.handletextpad': 0.4, 'image.cmap': DIVERGING})
    return p


def new_fig():
    p = plt()
    return p, p.figure(figsize=FIGSIZE, dpi=DPI)


def role(ax, r):
    """tag an axes for the checker: 'plot' (default), 'cbar', 'card' (scorecard), 'blank'."""
    ax._v2_role = r
    return ax


# ============================================================== checks (blocking test)
def _text_artists(fig):
    """visible, non-empty Text artists that are drawn (tick labels of ticks outside the view limits are not drawn: skipped)."""
    import matplotlib.text as mt
    all_tick, drawn = set(), set()
    for ax in fig.axes:
        for axis in (ax.xaxis, ax.yaxis):
            for tk in axis.get_major_ticks() + axis.get_minor_ticks():
                all_tick.update((id(tk.label1), id(tk.label2)))
            for tk in axis._update_ticks():
                drawn.update((id(tk.label1), id(tk.label2)))
    out = []
    for t in fig.findobj(mt.Text):
        if not t.get_visible() or not t.get_text().strip():
            continue
        if id(t) in all_tick and id(t) not in drawn:
            continue
        if t.axes is not None and not t.axes.get_visible():
            continue
        out.append(t)
    return out


def check_figure(fig, fid, allow_overlap=()):
    """rules: axis labels on every data axes (a hidden-tick-label shared axis may take its label from a sibling or the figure's
    sup-label), colorbar labelled, every text >= 12 pt, no figure title, texts do not overlap each other and stay on the canvas."""
    fig.canvas.draw()
    ren = fig.canvas.get_renderer()
    errs = []
    if getattr(fig, '_suptitle', None) is not None and fig._suptitle.get_text().strip():
        errs.append('figure title present')
    supx = getattr(fig, '_supxlabel', None)
    supy = getattr(fig, '_supylabel', None)
    has_supx = supx is not None and supx.get_text().strip()
    has_supy = supy is not None and supy.get_text().strip()
    axs = [a for a in fig.axes if a.get_visible() and getattr(a, '_v2_role', 'plot') != 'blank']
    anyx = any(a.get_xlabel().strip() for a in axs)
    anyy = any(a.get_ylabel().strip() for a in axs)
    for i, a in enumerate(axs):
        rl = getattr(a, '_v2_role', 'plot')
        name = f'axes{i}({rl},{a.get_title()[:20]!r})'
        if rl == 'cbar':
            if not (a.get_ylabel().strip() or a.get_xlabel().strip()):
                errs.append(f'{name}: colorbar without label')
            continue
        for k, lab, anyk, sup in (('x', a.get_xlabel(), anyx, has_supx), ('y', a.get_ylabel(), anyy, has_supy)):
            if lab.strip():
                continue
            ticks = [t for t in (a.get_xticklabels() if k == 'x' else a.get_yticklabels()) if t.get_visible() and t.get_text().strip()]
            if rl == 'card':
                errs.append(f'{name}: scorecard without {k} label')
            elif ticks and not sup:
                errs.append(f'{name}: {k} tick labels but no {k} label')
            elif not ticks and not (anyk or sup):
                errs.append(f'{name}: no {k} label anywhere in the figure')
    W, H = fig.bbox.width, fig.bbox.height
    texts = _text_artists(fig)
    data_axes = [a for a in axs if getattr(a, '_v2_role', 'plot') in ('plot', 'cbar')]
    for t in texts:                                        # a text must not sit on another panel's data area
        bb = t.get_window_extent(ren)
        for a in data_axes:
            if a is t.axes:
                continue
            ab = a.get_window_extent(ren)
            ox = min(bb.x1, ab.x1) - max(bb.x0, ab.x0)
            oy = min(bb.y1, ab.y1) - max(bb.y0, ab.y0)
            if ox > 2 and oy > 2:
                errs.append(f'text {t.get_text()[:25]!r} lies on another panel ({ox:.0f}x{oy:.0f} px)')
    boxes = []
    for t in texts:
        fs = t.get_fontsize()
        if fs < FS_MIN - 1e-6:
            errs.append(f'text {t.get_text()[:30]!r} fontsize {fs:.1f} < {FS_MIN}')
        bb = t.get_window_extent(ren)
        if bb.x0 < -1 or bb.y0 < -1 or bb.x1 > W + 1 or bb.y1 > H + 1:
            errs.append(f'text {t.get_text()[:30]!r} outside the canvas ({bb.x0:.0f},{bb.y0:.0f},{bb.x1:.0f},{bb.y1:.0f})')
        boxes.append((t, bb))
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            (t1, b1), (t2, b2) = boxes[i], boxes[j]
            ox = min(b1.x1, b2.x1) - max(b1.x0, b2.x0)
            oy = min(b1.y1, b2.y1) - max(b1.y0, b2.y0)
            if ox > 2 and oy > 2:
                pair = (t1.get_text(), t2.get_text())
                if any(x in allow_overlap for x in pair):
                    continue
                errs.append(f'overlap {pair[0][:25]!r} / {pair[1][:25]!r} ({ox:.0f}x{oy:.0f} px)')
    return errs


def check_png(path):
    from PIL import Image
    errs = []
    im = Image.open(path)
    w, h = im.size
    if abs(w - 1830) > 2 or abs(h - 1029) > 2:
        errs.append(f'size {w}x{h} px')
    sz = path.stat().st_size
    if sz >= 1_000_000:
        errs.append(f'file {sz} B >= 1 MB')
    a = np.asarray(im.convert('RGB')).astype(np.float64) / 255
    mx, mn = a.max(-1), a.min(-1)
    sat = np.where(mx > 0, (mx - mn) / np.maximum(mx, 1e-9), 0)
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    green = (g == mx) & (g - np.maximum(r, b) > 0.12) & (sat > 0.25) & (mx > 0.2)
    if green.mean() > 1e-4:
        errs.append(f'green pixels {100 * green.mean():.3f} %')
    return errs, sz


def save(fig, fid, name, allow_overlap=()):
    import matplotlib.pyplot as p
    OUT.mkdir(parents=True, exist_ok=True)
    errs = check_figure(fig, fid, allow_overlap)
    path = OUT / f'{fid}_{name}.png'
    fig.savefig(path, dpi=DPI)
    if path.stat().st_size >= 1_000_000:                    # lossless palette PNG if the RGBA PNG is too large
        from PIL import Image
        Image.open(path).convert('RGB').quantize(256, method=Image.Quantize.MEDIANCUT).save(path, optimize=True)
    e2, sz = check_png(path)
    errs += e2
    p.close(fig)
    CHECKS[fid] = dict(file=str(path), bytes=sz, errors=errs)
    print(f'{"OK  " if not errs else "FAIL"} {fid} {path.name} {sz // 1024} kB' + ''.join(f'\n     - {e}' for e in errs), flush=True)
    return path


def caption(fid, text):
    CAPTIONS[fid] = text.strip()


# ============================================================== data helpers
def rows(path):
    return list(csv.DictReader(open(path)))


def fnum(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return float('nan')


@lru_cache(maxsize=None)
def scores_csv_rows(system):
    """fallback for systems without helper-A tables: pooled, all-season, drift-corrected rows of v1.5/scores.csv (no CI)."""
    out = []
    with open(OD / 'scores.csv') as fo:
        for r in csv.DictReader(fo):
            if r['system'] == system and r['grid'] == 'g15' and r['period'] == 'pooled' and r['season'] == 'all' \
                    and r['correction'] == 'dc':
                out.append(r)
    return out


def system_table(sy, field):
    """per-system rows [{window, region, metric, reference, value, ci_lo, ci_hi}] or None."""
    p = HA / 'scorecard' / f'system_{sy}_{field}.csv'
    if p.exists():
        return rows(p)
    rr = [r for r in scores_csv_rows(sy) if r['variable'] == field]
    if not rr:
        return None
    mmax = max(int(r['members']) for r in rr)
    return [dict(window=r['window'], region=r['region'], metric=r['metric'], reference=r['reference'], value=r['value'], ci_lo='nan',
                 ci_hi='nan') for r in rr if int(r['members']) == mmax]


def card_index(a, b):
    """{(field, region, metric, reference, window): row} from the package paired rows (w34, w56), the v2 rows (w12, acc_pattern)
    and the MJO rows."""
    idx = {}
    for f in ['t2m', 'tp24', 'z500', 'sst', 'olr', 'u850']:
        p = HA / 'scorecard' / f'paired_{a}_vs_{b}_{f}.csv'
        if p.exists():
            for r in rows(p):
                idx[(r['field'], r['region'], r['metric'], r['reference'], r['window'])] = dict(r, src=str(p))
    p = SC2 / f'paired_v2_{a}_vs_{b}.csv'
    if p.exists():
        for r in rows(p):
            idx[(r['field'], r['region'], r['metric'], r['reference'], r['window'])] = dict(r, src=str(p))
    for p in (HA / 'scorecard' / 'mjo_windows.csv', SC2 / f'mjo_v2_{a}_vs_{b}.csv'):
        if p.exists():
            for r in rows(p):
                if r['a_sys'] == a and r['b_sys'] == b and r['field'] == 'mjo_full':
                    for ref in ('fixed', 'trend'):
                        idx.setdefault(('mjo', 'mjo', 'acc', ref, r['window']), dict(r, src=str(p)))
    return idx


# ============================================================== scorecards (A01, A02)
def _cell(ax, x, y, v, g, cmap, norm, unit):
    from matplotlib.patches import Rectangle
    if not np.isfinite(v):
        ax.text(x, y, 'n/a', ha='center', va='center', fontsize=FS_TICK, color=LGREY)
        return
    ax.add_patch(Rectangle((x - 0.5, y - 0.5), 1, 1, fc=cmap(norm(v)), ec='white', lw=1.0))
    dark = abs(norm(v) - 0.5) > 0.36
    txt = f'{v * unit:+.1f}'.replace('-', '−')
    if g == 'robust':
        ax.add_patch(Rectangle((x - 0.45, y - 0.42), 0.90, 0.84, fill=False, ec='white' if dark else 'k', lw=1.3))
        ax.text(x, y, txt, ha='center', va='center', fontsize=FS_TICK, fontweight='bold', color='white' if dark else 'k')
    elif g == 'suggestive':
        ax.text(x, y, txt, ha='center', va='center', fontsize=FS_TICK, color='white' if dark else 'k')
    else:
        ax.text(x, y, txt, ha='center', va='center', fontsize=FS_TICK, color='#e8e8e8' if dark else '#9a9a9a')


def scorecard(fid, name, a, b, metric, refs, rowlist, vmax, unit=100, extra_rows=(), cblabel='', xlabel='lead window'):
    """one heat-map scorecard file: rows = rowlist [(field, region)] + extra_rows [('nino34'|'mjo')], columns = refs x WCOL."""
    import matplotlib.colors as mc
    idx = card_index(a, b)
    if not idx:
        print('skip', fid, '(no paired rows)')
        return None
    p, f = new_fig()
    cmap = p.get_cmap(DIVERGING)
    norm = mc.Normalize(-vmax, vmax)
    labels = []
    allr = list(rowlist) + [(e, e) for e in extra_rows]
    nr = len(allr)
    ncol = len(refs) * len(WCOL)
    left = 1.62 / FIGSIZE[0]
    right = 1 - 1.02 / FIGSIZE[0]
    top = 1 - (0.44 if len(refs) > 1 else 0.10) / FIGSIZE[1]
    bottom = 0.62 / FIGSIZE[1]
    ax = role(f.add_axes([left, bottom, right - left, top - bottom]), 'card')
    gap = 0.25
    xs = {}
    for k, ref in enumerate(refs):
        for j, (w, _) in enumerate(WCOL):
            xs[(ref, w)] = k * (len(WCOL) + gap) + j
    used = []
    for i, (fl, rn) in enumerate(allr):
        y = nr - 1 - i
        for ref in refs:
            for w, _ in WCOL:
                if fl == 'nino34':
                    r = idx.get(('nino34', 'nino34', 'acc', ref, w))
                elif fl == 'mjo':
                    r = idx.get(('mjo', 'mjo', 'acc', ref, w))
                else:
                    r = idx.get((fl, rn, metric, ref, w))
                v = fnum(r['diff']) if r else float('nan')
                _cell(ax, xs[(ref, w)], y, v, r['grade'] if r else '', cmap, norm, unit)
                if r:
                    used.append(dict(r, row=(fl, rn), ref=ref, w=w))
        labels.append((y, {'nino34': 'Niño-3.4 SST', 'mjo': 'MJO (RMM)'}.get(fl, f'{FNAME.get(fl, fl)}, {RNAME.get(rn, rn)}')))
    x1 = max(xs.values())
    ax.set_xlim(-0.5, x1 + 0.5)
    ax.set_ylim(-0.5, nr - 0.5)
    ax.set_xticks([xs[(ref, w)] for ref in refs for w, _ in WCOL])
    ax.set_xticklabels([lab for ref in refs for _, lab in WCOL], fontsize=FS_TICK, linespacing=0.95)
    ax.set_yticks([y for y, _ in labels])
    ax.set_yticklabels([t for _, t in labels], fontsize=FS_TICK)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    for i in range(1, len(rowlist) // 2):                       # separators between fields
        ax.axhline(nr - 0.5 - 2 * i, color='k', lw=0.6, xmin=0, xmax=1)
    if extra_rows:
        ax.axhline(nr - 0.5 - len(rowlist), color='k', lw=1.2)
    ax.set_xlabel(xlabel, fontsize=FS_LABEL, labelpad=1)
    ax.set_ylabel('field, region', fontsize=FS_LABEL, labelpad=2)
    if len(refs) > 1:
        for k, ref in enumerate(refs):
            xc = k * (len(WCOL) + gap) + 1
            ax.text(xc, nr - 0.5 + 0.15, {'fixed': 'vs 1991–2020 clim.', 'trend': 'vs trend-adj. clim.'}[ref], ha='center', va='bottom',
                    fontsize=FS_PANEL)
    cax = role(f.add_axes([right + 0.16 / FIGSIZE[0], bottom + 0.05, 0.12 / FIGSIZE[0], top - bottom - 0.1]), 'cbar')
    cb = f.colorbar(p.cm.ScalarMappable(cmap=cmap, norm=norm), cax=cax)
    tk = [-vmax, -vmax / 2, 0, vmax / 2, vmax]
    cb.set_ticks(tk)
    cb.set_ticklabels([f'{t * unit:+.0f}'.replace('-', '−').replace('+0', '0') for t in tk])
    cb.ax.tick_params(labelsize=FS_TICK)
    cb.set_label(cblabel, fontsize=FS_TICK, labelpad=2, linespacing=1.0)
    f.text(0.005, 0.004, 'boxed = robust\nnormal = suggestive\nfaint = noise', fontsize=FS_TICK, ha='left', va='bottom', linespacing=1.0)
    save(f, fid, name)
    return used


def _count(used, w, refs=('trend',), skip=('nino34', 'mjo')):
    u = [r for r in used if r['w'] == w and r['ref'] in refs and r['row'][0] not in skip]
    pos = sum(r['grade'] == 'robust' and fnum(r['diff']) > 0 for r in u)
    neg = sum(r['grade'] == 'robust' and fnum(r['diff']) < 0 for r in u)
    sug = sum(r['grade'] == 'suggestive' for r in u)
    return pos, neg, sug, len(u)


def _cellv(used, row, ref, w):
    r = [x for x in used if x['row'] == row and x['ref'] == ref and x['w'] == w]
    if not r:
        return 'n/a'
    r = r[0]
    return f"{fnum(r['diff']) * 100:+.1f} ({fnum(r['ci_lo']) * 100:+.1f} … {fnum(r['ci_hi']) * 100:+.1f}) {r['grade']}"


def fig_A01():
    a, b = 'ucs2s_sstanom', 'ucs2s_plain'
    ua = scorecard('A01a', 'scorecard_crpss_sstanom_vs_plain', a, b, 'crpss', ('fixed', 'trend'), CARD_ROWS, 0.02,
                   cblabel='ΔCRPSS × 100\n> 0: SST-anomaly better')
    ub = scorecard('A01b', 'scorecard_acc_sstanom_vs_plain', a, b, 'acc', ('fixed', 'trend'), CARD_ROWS, 0.02,
                   extra_rows=('nino34', 'mjo'), cblabel='Δ centred ACC × 100\n> 0: SST-anomaly better')
    src = f'`{HA}/scorecard/paired_{a}_vs_{b}_<field>.csv` (weeks 3–4, 5–6), `{SC2}/paired_v2_{a}_vs_{b}.csv` (weeks 1–2)'
    if ua:
        t = {w: _count(ua, w, ('fixed', 'trend')) for w, _ in WCOL}
        caption('A01a', f"UC-S2S SST-anomaly − plain, ΔCRPSS × 100 (drift-corrected; both references; globe/tropics × 6 fields; weeks 1–2 = "
                f"weeks 1 and 2 pooled) · weeks 3–4 (pre-registered): robust better {t['w34'][0]}, robust worse {t['w34'][1]}, suggestive "
                f"{t['w34'][2]} of {t['w34'][3]} cells; tropical SST {_cellv(ua, ('sst', 'tropics'), 'fixed', 'w34')} (fixed), "
                f"tropical t2m {_cellv(ua, ('t2m', 'tropics'), 'trend', 'w34')}, tropical rainfall "
                f"{_cellv(ua, ('tp24', 'tropics'), 'trend', 'w34')} (trend); weeks 5–6: {t['w56'][0]} better / {t['w56'][1]} worse "
                f"robust; weeks 1–2: {t['w12'][0]} / {t['w12'][1]} · grade: weeks 3–4 pre-registered, other columns exploratory · {src}")
    if ub:
        t = {w: _count(ub, w, ('fixed', 'trend')) for w, _ in WCOL}
        caption('A01b', f"UC-S2S SST-anomaly − plain, Δ centred ACC × 100 (both references) + Niño-3.4 ΔACC and MJO Δ mean daily RMM COR "
                f"(weeks 1–2 = 14-day mean) · weeks 3–4 (pre-registered): robust better {t['w34'][0]}, worse {t['w34'][1]} of {t['w34'][3]} "
                f"field cells; Niño-3.4 {_cellv(ub, ('nino34', 'nino34'), 'trend', 'w34')}; MJO {_cellv(ub, ('mjo', 'mjo'), 'trend', 'w34')}"
                f" · grade: weeks 3–4 pre-registered, other columns exploratory · {src}; MJO `{HA}/scorecard/mjo_windows.csv`, "
                f"`{SC2}/mjo_v2_{a}_vs_{b}.csv`")


def fig_A02(b='fuxi', ids=('A02a', 'A02b', 'A02c')):
    a = 'ucs2s_sstanom'
    sb = SYS[b]
    nm = sb.short.lower().replace('-', '').replace(' ', '')
    ua = scorecard(ids[0], f'scorecard_crpss_sstanom_vs_{nm}', a, b, 'crpss', ('trend',), CARD_ROWS, 0.10,
                   cblabel=f'ΔCRPSS × 100 (trend-adj. clim.)\n> 0: SST-anomaly better')
    ub = scorecard(ids[1], f'scorecard_acc_sstanom_vs_{nm}', a, b, 'acc', ('trend',), CARD_ROWS, 0.10, extra_rows=('nino34', 'mjo'),
                   cblabel=f'Δ centred ACC × 100\n> 0: SST-anomaly better')
    uc = scorecard(ids[2], f'scorecard_patternacc_sstanom_vs_{nm}', a, b, 'acc_pattern', ('trend',), CARD_ROWS, 0.10,
                   cblabel=f'Δ uncentred pattern ACC × 100\n> 0: SST-anomaly better')
    src = (f'`{HA}/scorecard/paired_{a}_vs_{b}_<field>.csv` (weeks 3–4, 5–6), `{SC2}/paired_v2_{a}_vs_{b}.csv` (weeks 1–2; all '
           f'pattern-ACC rows)')

    def tlist(u, w):
        return '; '.join(f"{FNAME[f]} {RNAME[r]} {_cellv(u, (f, r), 'trend', w)}" for f, r in CARD_ROWS if r == 'tropics')
    if ua:
        t = {w: _count(ua, w) for w, _ in WCOL}
        caption(ids[0], f"UC-S2S SST-anomaly − {sb.label}, ΔCRPSS × 100 vs trend-adjusted climatology (each system vs its own ERA5 "
                f"sampling: UC-S2S 00 UTC, FuXi daily mean; weeks 1–2 = weekly CRPS of weeks 1 and 2 pooled) · robust better / worse of 12 cells: weeks 1–2 {t['w12'][0]}/{t['w12'][1]}, "
                f"weeks 3–4 {t['w34'][0]}/{t['w34'][1]}, weeks 5–6 {t['w56'][0]}/{t['w56'][1]}; weeks 3–4 tropics: {tlist(ua, 'w34')} · "
                f"exploratory · {src}")
    if ub:
        t = {w: _count(ub, w) for w, _ in WCOL}
        caption(ids[1], f"UC-S2S SST-anomaly − {sb.label}, Δ centred ACC × 100 (trend-adjusted climatology anomalies) + Niño-3.4 ΔACC, "
                f"MJO Δ mean daily COR (weeks 1–2 = 14-day mean) · robust better / worse of 12 field cells: weeks 1–2 {t['w12'][0]}/{t['w12'][1]}, weeks 3–4 "
                f"{t['w34'][0]}/{t['w34'][1]}, weeks 5–6 {t['w56'][0]}/{t['w56'][1]}; weeks 3–4 tropics: {tlist(ub, 'w34')}; MJO weeks "
                f"3–4 {_cellv(ub, ('mjo', 'mjo'), 'trend', 'w34')}; Niño-3.4 {_cellv(ub, ('nino34', 'nino34'), 'trend', 'w34')} · "
                f"exploratory · {src}; MJO `{HA}/scorecard/mjo_windows.csv`, `{SC2}/mjo_v2_{a}_vs_{b}.csv`")
    if uc:
        t = {w: _count(uc, w) for w, _ in WCOL}
        caption(ids[2], f"UC-S2S SST-anomaly − {sb.label}, Δ uncentred pattern ACC × 100 (per-start cos-lat pattern correlation of "
                f"anomalies vs the trend-adjusted climatology, mean over starts = package metric acc_pattern; for comparison with the "
                f"centred ACC in {ids[1]}) · robust better / worse of 12 cells: weeks 1–2 {t['w12'][0]}/{t['w12'][1]}, weeks 3–4 "
                f"{t['w34'][0]}/{t['w34'][1]}, weeks 5–6 {t['w56'][0]}/{t['w56'][1]}; weeks 3–4 tropics: {tlist(uc, 'w34')} · "
                f"exploratory · `{SC2}/paired_v2_{a}_vs_{b}.csv`")


# ============================================================== A03 CRPSS by lead week
def fig_A03(field='t2m'):
    import matplotlib.lines as ml
    S = [(s, system_table(s.key, field)) for s in SYSTEMS]
    S = [(s, t) for s, t in S if t]
    p, f = new_fig()
    gs = f.add_gridspec(2, 2, left=0.135, right=0.985, top=0.80, bottom=0.165, hspace=0.12, wspace=0.10)
    x = np.arange(1, 7)
    vals = {}
    axs = {}
    for i, rn in enumerate(('global', 'tropics')):
        for j, ref in enumerate(('fixed', 'trend')):
            ax = f.add_subplot(gs[i, j], sharey=axs.get((0, 0)), sharex=axs.get((0, 0)))
            axs[(i, j)] = ax
            ax.axhline(0, color=GREY, lw=0.8)
            for z, (s, t) in enumerate(S):
                d = {r['window']: r for r in t if r['metric'] == 'crpss' and r['reference'] == ref and r['region'] == rn}
                ws = [f'w{k}' for k in x]
                v = np.array([fnum(d[w]['value']) if w in d else np.nan for w in ws])
                lo = np.array([fnum(d[w]['ci_lo']) if w in d else np.nan for w in ws])
                hi = np.array([fnum(d[w]['ci_hi']) if w in d else np.nan for w in ws])
                ax.fill_between(x, lo, hi, color=s.color, alpha=0.18, lw=0)
                ax.plot(x, v, '-o', color=s.color, lw=LW.get(s.key, 1.7), ms=3.5, zorder=10 - z)
                vals[(s.key, rn, ref)] = v
                if 'w34' in d:
                    vals[(s.key, rn, ref, 'w34')] = (fnum(d['w34']['value']), fnum(d['w34']['ci_lo']), fnum(d['w34']['ci_hi']))
            ax.text(0.97, 0.93, RNAME[rn], transform=ax.transAxes, ha='right', va='top', fontsize=FS_PANEL)
            if i == 0:
                ax.set_title(f'vs {REFLAB[ref]}', fontsize=FS_PANEL)
                ax.tick_params(labelbottom=False)
            else:
                ax.set_xlabel('lead (weeks)')
            if j == 1:
                ax.tick_params(labelleft=False)
            ax.set_xticks(x)
            ax.grid(axis='y', color='#e6e6e6', lw=0.6)
    axs[(0, 0)].set_ylim(-0.1, 0.75)
    axs[(0, 0)].set_yticks([0, 0.2, 0.4, 0.6])
    f.supylabel('CRPSS (0 = climatology)', fontsize=FS_LABEL, x=0.005)
    hs = [ml.Line2D([], [], color=s.color, lw=2, marker='o', ms=3.5, label=s.label) for s, _ in S]
    f.legend(handles=hs, loc='upper center', ncol=min(len(hs), 3), frameon=False, bbox_to_anchor=(0.56, 1.01), fontsize=FS_TICK)
    save(f, 'A03', f'crpss_by_week_{field}')
    src = f'`{HA}/scorecard/system_<system>_{field}.csv`'
    txt = []
    for rn in ('global', 'tropics'):
        txt.append(f'{RNAME[rn]} weeks 3–4 vs trend-adj.: ' + ', '.join(
            f"{s.short} {vals[(s.key, rn, 'trend', 'w34')][0]:.3f} ({vals[(s.key, rn, 'trend', 'w34')][1]:.3f}…"
            f"{vals[(s.key, rn, 'trend', 'w34')][2]:.3f})" for s, _ in S))
    txt.append('globe week 1 / week 6 vs trend-adj.: ' + ', '.join(
        f"{s.short} {vals[(s.key, 'global', 'trend')][0]:.2f}/{vals[(s.key, 'global', 'trend')][5]:.2f}" for s, _ in S))
    caption('A03', f"{FNAME[field]} CRPSS of weekly means by lead week (drift-corrected, pooled 2019–26, band = 95 % block-bootstrap CI; "
            f"globe and tropics × both references) · " + '; '.join(txt) + f" · exploratory · {src}")


# ============================================================== A04 RPSS / BSS
def fig_A04(field='t2m', fid='A04a'):
    import matplotlib.patches as mp
    B = rows(HA / 'scorecard' / 'bss_system.csv')
    S = [s for s in SYSTEMS if system_table(s.key, field)]
    p, f = new_fig()
    nleg = len(S) + (field == 't2m')
    gs = f.add_gridspec(1, 2, left=0.165, right=0.99, top=0.70 if nleg > 3 else 0.80, bottom=0.215, wspace=0.07)
    cats = [('rpss', None, 'RPSS\nterciles'), ('bss', 'lo', 'BSS\n< 10th pct'), ('bss', 'hi', 'BSS\n> 90th pct')]
    out = {}
    nS = len(S)
    bw = 0.8 / nS
    ax0 = None
    for j, ref in enumerate(('fixed', 'trend')):
        ax = f.add_subplot(gs[0, j], sharey=ax0)
        ax0 = ax0 or ax
        ax.axhline(0, color=GREY, lw=0.8)
        if field == 't2m':
            ax.add_patch(mp.Rectangle((-0.45, 0.07), 0.9, 0.03, color=SYS['ifs'].color, alpha=0.35, lw=0, zorder=0))
        for ci_, (m, ev, lab) in enumerate(cats):
            for k, s in enumerate(S):
                if m == 'rpss':
                    r = [r for r in system_table(s.key, field) if r['metric'] == 'rpss' and r['window'] == 'w34'
                         and r['reference'] == ref and r['region'] == 'global']
                    v, lo, hi = (fnum(r[0]['value']), fnum(r[0]['ci_lo']), fnum(r[0]['ci_hi'])) if r else (np.nan,) * 3
                else:
                    r = [r for r in B if r['system'] == s.key and r['field'] == field and r['window'] == 'w34' and r['reference'] == ref
                         and r['region'] == 'global' and r['event'] == ev]
                    v, lo, hi = (fnum(r[0]['bss_d']), fnum(r[0]['ci_lo']), fnum(r[0]['ci_hi'])) if r else (np.nan,) * 3
                xx = 1.25 * ci_ + (k - (nS - 1) / 2) * bw
                ax.bar(xx, v, bw * 0.92, color=s.color)
                if np.isfinite(lo):
                    ax.errorbar(xx, v, [[v - lo], [hi - v]], color=GREY if s.color == '#000000' else 'k', lw=1.0, capsize=2)
                out[(s.key, ref, m, ev)] = (v, lo, hi)
        ax.set_xticks([0, 1.25, 2.5])
        ax.set_xticklabels([c[2] for c in cats], linespacing=0.95)
        ax.set_title(f'vs {REFLAB[ref]}', fontsize=FS_PANEL)
        ax.set_xlabel(f'{FNAME[field]}, weeks 3–4, globe', labelpad=1)
        if j == 0:
            ax.set_ylabel('skill score\n(0 = climatology)', linespacing=1.0)
        else:
            ax.tick_params(labelleft=False)
        ax.grid(axis='y', color='#e6e6e6', lw=0.6)
    hs = [mp.Patch(color=s.color, label=s.label) for s in S]
    if field == 't2m':
        hs.append(mp.Patch(color=SYS['ifs'].color, alpha=0.35, label='ECMWF RPSS (Guan et al.)'))
    f.legend(handles=hs, loc='upper center', ncol=2 if len(hs) > 3 else len(hs), frameon=False, bbox_to_anchor=(0.57, 1.015),
             fontsize=FS_TICK)
    save(f, fid, f'rpss_bss_w34_{FNAME[field]}')
    src = f'`{HA}/scorecard/system_<system>_{field}.csv` (RPSS), `{HA}/scorecard/bss_system.csv` (BSS)'

    def tx(m, ev, ref):
        return ', '.join(f'{s.short} {out[(s.key, ref, m, ev)][0]:.3f} ({out[(s.key, ref, m, ev)][1]:.3f}…{out[(s.key, ref, m, ev)][2]:.3f})'
                         for s in S)
    extra = ('; band = debiased ECMWF t2m RPSS 0.07–0.10 from Guan et al. 2026 (different domain, years and ensemble)'
             if field == 't2m' else '')
    caption(fid, f"Weeks 3–4 global {FNAME[field]} tercile RPSS and BSS of 10th/90th-percentile events (Weigel-debiased, drift-corrected, "
            f"both references, 95 % CI) · vs trend-adj. clim.: RPSS {tx('rpss', None, 'trend')}; BSS above 90th pct {tx('bss', 'hi', 'trend')}"
            f"; BSS below 10th pct {tx('bss', 'lo', 'trend')}{extra} · exploratory · {src}")


# ============================================================== maps (A05, A05s, A06)
@lru_cache(maxsize=1)
def lsm():
    m = np.load(R / 'data/era5_bing_1p5/lsm.npy')           # [121, 240] lat ascending
    return np.linspace(-90, 90, 121), np.arange(240) * 1.5, m


def _map(ax, z, vmax, sig=None, lat_desc=True, xlabel=True, ylabel=True):
    la, lo, m = lsm()
    zz = z[::-1] if lat_desc else z
    lon = np.concatenate([lo, [360]])
    zz = np.concatenate([zz, zz[:, :1]], 1)
    im = ax.pcolormesh(lon, la, zz, cmap=DIVERGING, vmin=-vmax, vmax=vmax, shading='nearest', rasterized=True)
    ax.contour(lo, la, m, levels=[0.5], colors='k', linewidths=0.4)
    if sig is not None:
        s = sig[::-1] if lat_desc else sig
        yy, xx = np.nonzero(s[::2, ::2] > 0)
        ax.scatter(lo[::2][xx], la[::2][yy], s=0.5, c='k', marker='.', lw=0, rasterized=True)
    ax.set_xlim(0, 360)
    ax.set_ylim(-80, 85)
    ax.set_aspect('equal', adjustable='box')
    ax.set_xticks([60, 180, 300])
    ax.set_yticks([-60, 0, 60])
    if xlabel:
        ax.set_xlabel('longitude (°E)', labelpad=1)
    else:
        ax.tick_params(labelbottom=False)
    if ylabel:
        ax.set_ylabel('latitude (°N)', labelpad=1)
    else:
        ax.tick_params(labelleft=False)
    for s in ax.spines.values():
        s.set_visible(True)
        s.set_linewidth(0.5)
    return im


def _amean(z, lat):
    w = np.cos(np.deg2rad(lat))[:, None] * np.isfinite(z)
    return float(np.nansum(np.nan_to_num(z) * w) / w.sum())


def _mean_label(ax, v):
    ax.text(0.015, 0.03, f'area mean {v:+.2f}'.replace('-', '−'), transform=ax.transAxes, ha='left', va='bottom', fontsize=FS_TICK,
            bbox=dict(fc='white', ec='none', alpha=0.85, pad=1.0))


def _cbar(f, im, rect, label, ticks=None, orientation='vertical'):
    cax = role(f.add_axes(rect), 'cbar')
    cb = f.colorbar(im, cax=cax, orientation=orientation)
    if ticks is not None:
        cb.set_ticks(ticks)
    cb.ax.tick_params(labelsize=FS_TICK)
    cb.set_label(label, fontsize=FS_TICK, linespacing=1.0, labelpad=2)
    return cb


def fig_A05(field='t2m', metric='crpss_trend', win='w34'):
    import xarray as xr
    S = [s for s in SYSTEMS if (OD / 'score' / s.key / f'{field}_g15' / 'maps_dc.nc').exists()]
    p, f = new_fig()
    # 2 x 2 slots: systems fill the slots in order, the free slot(s) hold the colorbar
    pos = [(0, 0), (0, 1), (1, 0), (1, 1)]
    W_, H_ = FIGSIZE
    mw, mh = 2.06, 2.06 * 165 / 360
    x0s = [0.60, 3.62]
    y0s = [H_ - 0.27 - mh, H_ - 0.27 - mh - 0.53 - 0.27 - mh]
    vals = {}
    im = None
    for k, s in enumerate(S[:4]):
        i, j = pos[k]
        ax = f.add_axes([x0s[j] / W_, y0s[i] / H_, mw / W_, mh / H_])
        ds = xr.open_dataset(OD / 'score' / s.key / f'{field}_g15' / 'maps_dc.nc')
        z = ds[f'{metric}_dc'].sel(subset='pooled|all', window=win).values
        im = _map(ax, z, 0.5)
        vals[s.key] = _amean(z, ds.lat.values)
        ax.set_title(s.label, fontsize=FS_PANEL, color='k', loc='left')
        _mean_label(ax, vals[s.key])
    if len(S) < 4:
        i, j = pos[len(S)]
        _cbar(f, im, [(x0s[j] + 0.1) / W_, (y0s[i] + mh * 0.55) / H_, mw * 0.85 / W_, 0.11 / H_],
              'CRPSS vs trend-adjusted clim.\n> 0: better than climatology', ticks=[-0.5, 0, 0.5], orientation='horizontal')
    save(f, 'A05', f'maps_{metric}_{field}_{win}')
    caption('A05', f"Weeks 3–4 {FNAME[field]} CRPSS vs the trend-adjusted climatology per grid point, all starts pooled (drift-corrected), one "
            f"map per system · cos-lat area mean of point CRPSS: " + ', '.join(f'{s.short} {vals[s.key]:+.3f}' for s in S) +
            f" (all grid points, land and ocean; land / ocean split in A07) · exploratory · "
            f"`{OD}/score/<system>/{field}_g15/maps_dc.nc` (crpss_trend_dc, pooled|all, w34)")
    return vals


SEAS = ['DJF', 'MAM', 'JJA', 'SON']


def fig_A05s(field='t2m', metric='crpss_trend', win='w34'):
    import xarray as xr
    S = [s for s in SYSTEMS if (OD / 'score' / s.key / f'{field}_g15' / 'maps_dc.nc').exists()]
    letters = 'abcdefgh'
    W_, H_ = FIGSIZE
    mw = 1.90
    mh = mw * 165 / 360
    x0s = [0.58, 2.62]
    y0s = [H_ - 0.30 - mh, H_ - 0.30 - mh - 0.53 - 0.30 - mh]
    allv = {}
    for n, s in enumerate(S):
        p, f = new_fig()
        ds = xr.open_dataset(OD / 'score' / s.key / f'{field}_g15' / 'maps_dc.nc')
        for k, sn in enumerate(SEAS):
            i, j = divmod(k, 2)
            ax = f.add_axes([x0s[j] / W_, y0s[i] / H_, mw / W_, mh / H_])
            z = ds[f'{metric}_dc'].sel(subset=f'pooled|{sn}', window=win).values
            im = _map(ax, z, 0.5, ylabel=(j == 0))
            allv[(s.key, sn)] = _amean(z, ds.lat.values)
            ax.set_title(f'{sn} starts', fontsize=FS_PANEL, loc='left')
            _mean_label(ax, allv[(s.key, sn)])
        _cbar(f, im, [4.72 / W_, 0.42 / H_, 0.11 / W_, 2.6 / H_], f'{s.label}\nCRPSS vs trend-adj. clim.\n> 0: better than clim.',
              ticks=[-0.5, -0.25, 0, 0.25, 0.5])
        save(f, f'A05s{letters[n]}', f'maps_{metric}_{field}_{win}_seasons_{s.short.lower().replace("-", "")}')
        caption(f'A05s{letters[n]}', f"Appendix: weeks 3–4 {FNAME[field]} CRPSS (trend-adjusted ref.) maps of {s.label} by start season "
                f"(≈ 100 starts each) · cos-lat area mean DJF/MAM/JJA/SON: " + ' / '.join(f'{allv[(s.key, sn)]:+.3f}' for sn in SEAS) +
                f" · exploratory · `{OD}/score/{s.key}/{field}_g15/maps_dc.nc` (pooled|<season>)")
    return allv


def fig_A06(field, fid, key_='crpss_trend', win='w34', pairs=(('ucs2s_sstanom', 'ucs2s_plain'), ('ucs2s_sstanom', 'fuxi'))):
    import xarray as xr
    p, f = new_fig()
    W_, H_ = FIGSIZE
    mw = 2.62
    mh = mw * 165 / 360
    x0s = [0.58, 3.36]
    y0 = H_ - 0.30 - mh
    info = []
    for j, (a, b) in enumerate(pairs):
        pth = HA / 'diffmaps' / f'diff_{a}_vs_{b}_{field}.nc'
        if not pth.exists():
            continue
        ds = xr.open_dataset(pth)
        sel = dict(subset='all', window=win)
        d = ds[f'{key_}_d'].sel(**sel).values
        s = ds[f'{key_}_sig'].sel(**sel).values
        vm = 0.05 if b == 'ucs2s_plain' else 0.2
        ax = f.add_axes([x0s[j] / W_, y0 / H_, mw / W_, mh / H_])
        im = _map(ax, d, vm, sig=s, ylabel=(j == 0))
        ax.set_xticks([60, 180, 300])
        ax.set_title(f'{SYS[a].short} − {SYS[b].short}', fontsize=FS_PANEL, loc='left')
        fin = np.isfinite(d)
        w = np.cos(np.deg2rad(ds.lat.values))[:, None] * fin
        pos = float((w * ((s > 0) & (d > 0))).sum() / w.sum())
        neg = float((w * ((s > 0) & (d < 0))).sum() / w.sum())
        n = int(ds['n_starts'].sel(**sel))
        info.append(dict(a=a, b=b, pos=pos, neg=neg, n=n, vm=vm))
        cb = _cbar(f, im, [(x0s[j] + 0.1) / W_, (y0 - 0.90) / H_, (mw - 0.2) / W_, 0.10 / H_], f'{FNAME[field]} ΔCRPSS\n> 0: {SYS[a].short} better',
                   ticks=[-vm, 0, vm], orientation='horizontal')
        cb.set_ticklabels([f'{-vm:g}'.replace('-', '−'), '0', f'{vm:g}'])
    save(f, fid, f'diffmaps_{key_}_{FNAME[field]}_{win}')
    caption(fid, f"Appendix: weeks 3–4 {FNAME[field]} ΔCRPSS (trend-adjusted ref.) per grid point, paired by start, all starts; dots = "
            f"significant at Wilks FDR α = 0.1 · " + '; '.join(f"{SYS[x['a']].short} − {SYS[x['b']].short}: {100 * x['pos']:.0f} % of "
                                                              f"area significantly better, {100 * x['neg']:.0f} % worse (n = {x['n']})"
                                                              for x in info) +
            f" · exploratory · `{HA}/diffmaps/diff_<a>_vs_<b>_{field}.nc`")


# ============================================================== A07 land / ocean
def fig_A07():
    L = rows(HA / 'scorecard' / 'landocean_crpss.csv')
    S = [s for s in SYSTEMS if any(r['system'] == s.key for r in L)]
    flds = ['t2m', 'tp24', 'z500']
    regs = [('global', 'land', 'globe, land'), ('global', 'ocean', 'globe, ocean'), ('tropics', 'land', 'tropics, land'),
            ('tropics', 'ocean', 'tropics, ocean'), ('nh_extratropics', 'land', '20–90°N, land'),
            ('nh_extratropics', 'ocean', '20–90°N, ocean'), ('sh_extratropics', 'land', '20–90°S, land'),
            ('sh_extratropics', 'ocean', '20–90°S, ocean'), ('conus', 'land', 'CONUS, land')]
    p, f = new_fig()
    gs = f.add_gridspec(1, 3, left=0.275, right=0.975, top=0.84, bottom=0.15, wspace=0.16)
    nS = len(S)
    bh = 0.8 / nS
    g = {}
    ax0 = None
    for i, fl in enumerate(flds):
        ax = f.add_subplot(gs[0, i], sharey=ax0)
        ax0 = ax0 or ax
        ax.axvline(0, color=GREY, lw=0.8)
        for yy, (rn, sf, _) in enumerate(regs):
            for k, s in enumerate(S):
                r = [r for r in L if r['system'] == s.key and r['field'] == fl and r['window'] == 'w34' and r['reference'] == 'trend'
                     and r['region'] == rn and r['surface'] == sf]
                if not r:
                    continue
                v, lo, hi = fnum(r[0]['crpss']), fnum(r[0]['ci_lo']), fnum(r[0]['ci_hi'])
                y = yy + (k - (nS - 1) / 2) * bh
                ax.barh(y, v, bh * 0.92, color=s.color)
                ax.errorbar(v, y, xerr=[[v - lo], [hi - v]], color=GREY if s.color == '#000000' else 'k', lw=0.8, capsize=1.5)
                g[(s.key, fl, rn, sf)] = (v, lo, hi)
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
    f.supxlabel('CRPSS, weeks 3–4 (0 = trend-adjusted climatology)', fontsize=FS_LABEL, x=0.62, y=0.005)
    import matplotlib.patches as mp
    f.legend(handles=[mp.Patch(color=s.color, label=s.label) for s in S], loc='upper center', ncol=min(nS, 3), frameon=False,
             bbox_to_anchor=(0.62, 1.015), fontsize=FS_TICK)
    save(f, 'A07', 'land_ocean_crpss_w34')
    caption('A07', "Weeks 3–4 CRPSS vs the trend-adjusted climatology over land (ERA5 lsm ≥ 0.5) and ocean cells per region (N/S 20–90° = "
            "extratropics), t2m / rainfall / z500, 95 % CI · t2m globe land / ocean: " +
            ', '.join(f"{s.short} {g[(s.key, 't2m', 'global', 'land')][0]:+.3f} / {g[(s.key, 't2m', 'global', 'ocean')][0]:+.3f}" for s in S)
            + '; rainfall globe land / ocean: ' +
            ', '.join(f"{s.short} {g[(s.key, 'tp24', 'global', 'land')][0]:+.3f} / {g[(s.key, 'tp24', 'global', 'ocean')][0]:+.3f}"
                      for s in S) + f" · exploratory · `{HA}/scorecard/landocean_crpss.csv`")


# ============================================================== M family (rules only, same content as v1.5)
VAR = {'tp24': 'rainfall', 'olr': 'OLR', 't2m': 't2m', 'z500': 'z500', 'sst': 'SST', 'u850': 'u850'}


def fig_M01():
    import matplotlib.lines as ml
    src = OD / 'w7/response_test_sstanom_vs_plain.csv'
    rr = rows(src)
    p, f = new_fig()
    gs = f.add_gridspec(1, 2, left=0.155, right=0.885, top=0.80, bottom=0.215, wspace=0.42)
    fields = ['t2m', 'olr', 'tp24', 'z500']
    col = SYS['ucs2s_sstanom'].color
    ax0 = None
    for k, (rg, ttl) in enumerate((('tropics', 'tropics (20°S–20°N), ocean'), ('global60', '60°S–60°N, ocean'))):
        ax = f.add_subplot(gs[0, k], sharey=ax0)
        ax0 = ax0 or ax
        for j, w in enumerate(('w12', 'w34')):
            for i, fld in enumerate(fields):
                r = [x for x in rr if x['field'] == fld and x['window'] == w and x['region'] == rg][0]
                y = i + (-0.2 if j == 0 else 0.2)
                m, lo, hi = float(r['mean']), float(r['ci_lo']), float(r['ci_hi'])
                ax.errorbar(m, y, xerr=[[m - lo], [hi - m]], fmt='o' if j else 's', color=col, mfc=col if j else 'white', ms=5,
                            capsize=2, lw=1.4)
                ax.plot(float(r['era5_r_context']), y, marker='D', color=ERA5_COLOR, ms=4.5, ls='none')
                if w == 'w34':
                    gtxt = {'robust': 'robust', 'suggestive': 'sugg.', 'noise': 'noise'}[r['grade']]
                    ax.text(1.02, i, gtxt, transform=ax.get_yaxis_transform(), ha='left', va='center', clip_on=False,
                            fontsize=FS_TICK, color='k' if r['grade'] == 'robust' else GREY)
        ax.axvline(0, color='k', lw=0.8)
        ax.set_yticks(range(len(fields)))
        ax.set_yticklabels([VAR[x] for x in fields])
        if k:
            ax.tick_params(labelleft=False)
        else:
            ax.set_ylabel('field')
        ax.set_xlim(-0.5, 0.8)
        ax.set_xticks([-0.4, 0, 0.4, 0.8])
        ax.set_title(ttl, fontsize=FS_PANEL)
        ax.set_ylim(len(fields) - 0.5, -0.5)
    f.supxlabel('pattern correlation with start-day SST anomaly', fontsize=FS_LABEL, y=0.01, x=0.5)
    hs = [ml.Line2D([], [], color=col, marker='s', mfc='white', ls='', ms=5, label='weeks 1–2'),
          ml.Line2D([], [], color=col, marker='o', ls='', ms=5, label='weeks 3–4'),
          ml.Line2D([], [], color=ERA5_COLOR, marker='D', ls='', ms=4.5, label='ERA5 relation')]
    f.legend(handles=hs, loc='upper center', ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.015))
    save(f, 'M01', 'sst_conditioning_imprint')
    t = {(x['field'], x['window'], x['region']): x for x in rr}
    q = t[('t2m', 'w34', 'tropics')]
    o = t[('olr', 'w34', 'tropics')]
    pr = t[('tp24', 'w34', 'tropics')]
    nbh = sum(x['bh_q10'] == 'True' for x in rr)
    caption('M01', f"Pattern correlation of the (SST-anomaly − plain) drift-corrected ensemble-mean anomaly with the start-day SST anomaly "
            f"(ocean cells; grade text = weeks 3–4) · tropics weeks 3–4: t2m r = {float(q['mean']):+.3f} ({float(q['ci_lo']):+.3f} … "
            f"{float(q['ci_hi']):+.3f}, {q['grade']}; ERA5 relation {float(q['era5_r_context']):+.2f}), OLR {float(o['mean']):+.3f} "
            f"({o['grade']}; ERA5 {float(o['era5_r_context']):+.2f}), rainfall {float(pr['mean']):+.3f} ({pr['grade']}); {nbh}/{len(rr)} "
            f"tests pass BH q = 0.1 · pre-registered (confounded with the base checkpoint) · `{src}`")


def fig_M02():
    import matplotlib.lines as ml
    src = OD / 'w7/w7_4_ssta_persistence.csv'
    rr = rows(src)
    p, f = new_fig()
    gs = f.add_gridspec(1, 2, left=0.135, right=0.985, top=0.82, bottom=0.17, wspace=0.08)
    lab = [('ucs2s_sstanom', SYS['ucs2s_sstanom'].label, SYS['ucs2s_sstanom'].color),
           ('ucs2s_plain', SYS['ucs2s_plain'].label, SYS['ucs2s_plain'].color), ('era5', 'ERA5', ERA5_COLOR)]
    ax0 = None
    for k, (rg, ttl) in enumerate((('tropics', 'tropics (20°S–20°N)'), ('global', '60°S–60°N'))):
        ax = f.add_subplot(gs[0, k], sharey=ax0)
        ax0 = ax0 or ax
        for key_, nm, c in lab:
            q = [r for r in rr if r['region'] == rg and r['source'] == key_]
            x = np.arange(1, len(q) + 1)
            y = np.array([float(r['projection']) for r in q])
            lo = np.array([float(r['ci_lo']) for r in q])
            hi = np.array([float(r['ci_hi']) for r in q])
            ax.plot(x, y, '-o', color=c, lw=1.8, ms=3.5)
            ax.fill_between(x, lo, hi, color=c, alpha=0.18, lw=0)
        ax.set_xticks(range(1, 7))
        ax.set_ylim(0.4, 1.0)
        ax.set_title(ttl, fontsize=FS_PANEL)
        ax.set_xlabel('lead (weeks)')
        ax.grid(axis='y', color='#e6e6e6', lw=0.6)
        if k:
            ax.tick_params(labelleft=False)
        else:
            ax.set_ylabel('fraction of start-day\nSST anomaly retained', linespacing=1.0)
    f.legend(handles=[ml.Line2D([], [], color=c, lw=2, marker='o', ms=3.5, label=nm) for _, nm, c in lab], loc='upper center', ncol=3,
             frameon=False, bbox_to_anchor=(0.56, 1.015))
    save(f, 'M02', 'sst_anomaly_persistence')
    t = {(r['region'], r['source'], r['window']): float(r['projection']) for r in rr}
    caption('M02', f"Projection of the weekly SST anomaly (drift-corrected ensemble mean − 1991–2020 clim.) on the start-day ERA5 SST "
            f"anomaly, ocean cells, 95 % CI · tropics week 4: SST-anomaly {t[('tropics', 'ucs2s_sstanom', 'w4')]:.2f}, plain "
            f"{t[('tropics', 'ucs2s_plain', 'w4')]:.2f}, ERA5 {t[('tropics', 'era5', 'w4')]:.2f}; week 6: "
            f"{t[('tropics', 'ucs2s_sstanom', 'w6')]:.2f} / {t[('tropics', 'ucs2s_plain', 'w6')]:.2f} / {t[('tropics', 'era5', 'w6')]:.2f}"
            f"; 60°S–60°N week 4: {t[('global', 'ucs2s_sstanom', 'w4')]:.2f} / {t[('global', 'ucs2s_plain', 'w4')]:.2f} / "
            f"{t[('global', 'era5', 'w4')]:.2f} · exploratory · `{src}`")


def fig_M03():
    src = OD / 'w7/w7_3_dskill_vs_ssta.csv'
    rr = rows(src)
    p, f = new_fig()
    gs = f.add_gridspec(1, 3, left=0.375, right=0.975, top=0.90, bottom=0.215, wspace=0.16)
    subs = [('all', 'all starts (403)'), ('la_nina_2020_22', 'La Niña 2020–22 (130)'), ('el_nino_2023_24', 'El Niño 2023–24 (48)'),
            ('abs_nino34_ge_1', '|Niño-3.4| ≥ 1 K (97)'), ('top_decile_regional_ssta', 'top-10 % SST anom. (41)')]
    col = SYS['ucs2s_sstanom'].color
    ax0 = None
    for k, fld in enumerate(('sst', 't2m', 'tp24')):
        ax = f.add_subplot(gs[0, k], sharey=ax0)
        ax0 = ax0 or ax
        for i, (key_, _) in enumerate(subs):
            r = [x for x in rr if x['field'] == fld and x['region'] == 'tropics' and x['name'] == key_][0]
            m, lo, hi = float(r['value']), float(r['ci_lo']), float(r['ci_hi'])
            ax.errorbar(m * 100, i, xerr=[[(m - lo) * 100], [(hi - m) * 100]], fmt='o', color=col, ms=5, capsize=2, lw=1.4)
        ax.axvline(0, color='k', lw=0.8)
        ax.set_title(f'{VAR[fld]}, tropics', fontsize=FS_PANEL)
        ax.set_xticks([-3, -2, -1, 0] if fld != 'tp24' else [0, 0.5, 1, 1.5])
        ax.set_xticklabels(['−3', '−2', '−1', '0'] if fld != 'tp24' else ['0', '0.5', '1', '1.5'])
        ax.set_xlim(-4.1, 0.4) if fld != 'tp24' else ax.set_xlim(-0.25, 1.75)
        ax.grid(axis='x', color='#e6e6e6', lw=0.6)
        if k:
            ax.tick_params(labelleft=False)
    ax0.set_yticks(range(len(subs)))
    ax0.set_yticklabels([s[1] for s in subs])
    ax0.set_ylim(len(subs) - 0.5, -0.5)
    ax0.set_ylabel('start subset (n)', labelpad=1)
    f.supxlabel('ΔCRPSS × 100, weeks 3–4 (> 0: SST-anomaly better)', fontsize=FS_LABEL, x=0.62, y=0.01)
    save(f, 'M03', 'sst_effect_vs_anomaly_strength')
    t = {(r['field'], r['region'], r['name']): r for r in rr}

    def v(fl, nm):
        r = t[(fl, 'tropics', nm)]
        return f"{float(r['value']):+.4f} ({float(r['ci_lo']):+.4f} … {float(r['ci_hi']):+.4f})"
    caption('M03', f"Tropical weeks 3–4 ΔCRPSS (SST-anomaly − plain, trend-adjusted ref.) by start subset, 95 % CI · SST all {v('sst', 'all')}, "
            f"El Niño 2023–24 {v('sst', 'el_nino_2023_24')}; t2m all {v('t2m', 'all')}, El Niño {v('t2m', 'el_nino_2023_24')}; rainfall "
            f"all {v('tp24', 'all')}, top-10 % SST anomaly {v('tp24', 'top_decile_regional_ssta')}; slope of SST ΔCRPSS on |Niño-3.4| "
            f"{float(t[('sst', 'tropics', 'slope_vs_abs_nino34')]['value']):+.4f} per K · exploratory (subsets overlap) · `{src}`")


def fig_M04():
    import matplotlib.lines as ml
    import matplotlib.patches as mp
    d = R / 'runs/bing/eval/ablation/reseed_compare'
    diag = rows(d / 'reseed_member_diag.csv')
    pr = rows(d / 'reseed_vs_production_paired.csv')
    p, f = new_fig()
    gs = f.add_gridspec(1, 2, left=0.13, right=0.975, top=0.78, bottom=0.215, wspace=0.40, width_ratios=[1.15, 1])
    fl = ['sst', 't2m', 'tp24', 'olr', 'u850', 'z500']
    tick = ['SST', 't2m', 'rain', 'OLR', 'u850', 'z500']
    x = np.arange(len(fl))
    ax = f.add_subplot(gs[0, 0])
    cols = (('ab_control', SYS['ucs2s_sstanom'].color), ('rs_reseed', GREY))
    vals = {}
    for k, (sy, c) in enumerate(cols):
        v = [float([r for r in diag if r['field'] == q and r['system'] == sy and r['region'] == 'tropics'][0]['offset_frac']) for q in fl]
        vals[sy] = v
        ax.bar(x + (k - 0.5) * 0.4, v, 0.4, color=c)
    ax.axhline(1 / 82, color='k', lw=0.8, ls='--')
    ax.set_xticks(x)
    ax.set_xticklabels(['SST', 't2m', 'rain', 'OLR', 'u850', 'z500'], fontsize=FS_TICK)
    for k_, t_ in enumerate(ax.get_xticklabels()):
        t_.set_y(-0.0 if k_ % 2 == 0 else -0.09)
    ax.set_ylabel('member-offset share of\nensemble variance', linespacing=1.0)
    ax.set_xlabel('field (tropics, weeks 3–4)', labelpad=1)
    ax2 = f.add_subplot(gs[0, 1])
    for k, ref in enumerate(('fixed', 'trend')):
        for i, q in enumerate(fl):
            r = [z for z in pr if z['field'] == q and z['region'] == 'global' and z['metric'] == 'crpss' and z['reference'] == ref][0]
            m, lo, hi = float(r['diff']), float(r['ci_lo']), float(r['ci_hi'])
            y = i + (k - 0.5) * 0.36
            ax2.errorbar(m * 100, y, xerr=[[(m - lo) * 100], [(hi - m) * 100]], fmt='o' if k else 's', color='k',
                         mfc='k' if k else 'white', ms=4.5, capsize=2, lw=1.2)
    ax2.axvline(0, color='k', lw=0.8)
    ax2.set_yticks(range(len(fl)))
    ax2.set_yticklabels(tick)
    ax2.set_ylim(len(fl) - 0.5, -0.5)
    ax2.set_ylabel('field (globe)')
    ax2.set_xlabel('ΔCRPSS × 100 (per-start\nminus production seeds)', linespacing=1.0, labelpad=1)
    ax2.xaxis.set_major_locator(__import__('matplotlib').ticker.MaxNLocator(4))
    ax2.grid(axis='x', color='#e6e6e6', lw=0.6)
    hs = [mp.Patch(color=SYS['ucs2s_sstanom'].color, label='production seeds'), mp.Patch(color=GREY, label='per-start seeds'),
          ml.Line2D([], [], color='k', marker='s', mfc='white', ls='', label='vs 1991–2020 clim.'),
          ml.Line2D([], [], color='k', marker='o', ls='', label='vs trend-adj. clim.')]
    f.legend(handles=hs, loc='upper center', ncol=2, frameon=False, bbox_to_anchor=(0.56, 1.015))
    save(f, 'M04', 'seed_test')
    g = {(r['field'], r['reference']): r for r in pr if r['region'] == 'global' and r['metric'] == 'crpss'}
    caption('M04', f"Seed test (82 starts 2025–26, members 0–9, weeks 3–4, UC-S2S SST-anomaly): production (same seed per member at "
            f"every start) vs per-start seeds · tropical member-offset share SST {vals['ab_control'][0]:.3f} → {vals['rs_reseed'][0]:.3f}, "
            f"t2m {vals['ab_control'][1]:.3f} → {vals['rs_reseed'][1]:.3f} (dashed line 1/82 = independent members); global ΔCRPSS × 100: "
            + ', '.join(f"{VAR[q]} {float(g[(q, 'fixed')]['diff']) * 100:+.1f} ({g[(q, 'fixed')]['grade']})" for q in fl) +
            f" (fixed ref.) · PI-approved test, paired grades with halves 2025/2026 · `{d}`")


# ============================================================== main
ALL = ['A01', 'A02', 'A03', 'A04', 'A05', 'A05s', 'A06', 'A07', 'M01', 'M02', 'M03', 'M04']


def write_captions():
    p = OUT / 'captions_v2_A.md'
    old = {}
    if p.exists():
        for ln in p.read_text().splitlines():
            if ln.startswith('- **'):
                old[ln.split('**')[1]] = ln
    for fid, t in CAPTIONS.items():
        png = CHECKS.get(fid, {}).get('file', '')
        old[fid] = f'- **{fid}** (`{Path(png).name}`): {t}'
    order = sorted(old, key=lambda k: (k[0] != 'A', k))
    p.write_text('# v2 slide figures, A and M families — captions (one line per figure: what it shows · key numbers · grade · source)\n'
                 'Generated by `figures/earlier_sets/bing_slides_v2_A.py` (s2storm branch bing-figs-v2-A). Numbers are read from the plotted files. '
                 'Scorecard cells: Δ × 100 (first − second system), bold + boxed = robust, normal = suggestive, faint = noise (robust = '
                 '95 % block-bootstrap CI excludes 0 and same sign in 2019–24 and 2025–26). CI in parentheses.\n\n'
                 + '\n'.join(old[k] for k in order) + '\n')
    cj = OUT / 'checks_v2_A.json'
    prev = json.loads(cj.read_text()) if cj.exists() else {}
    prev.update(CHECKS)
    cj.write_text(json.dumps(prev, indent=1, ensure_ascii=False))


def main(argv=None):
    want = (sys.argv[1:] if argv is None else argv) or ALL
    for w in want:
        if w == 'A01':
            fig_A01()
        elif w == 'A02':
            fig_A02('fuxi')
        elif w == 'A03':
            fig_A03('t2m')
        elif w == 'A04':
            fig_A04('t2m', 'A04a')
            fig_A04('tp24', 'A04b')
        elif w == 'A05':
            fig_A05()
        elif w == 'A05s':
            fig_A05s()
        elif w == 'A06':
            fig_A06('t2m', 'A06a')
            fig_A06('tp24', 'A06b')
        elif w == 'A07':
            fig_A07()
        elif w in ('M01', 'M02', 'M03', 'M04'):
            globals()[f'fig_{w}']()
    write_captions()
    bad = {k: v['errors'] for k, v in CHECKS.items() if v['errors']}
    print(f'{len(CHECKS) - len(bad)}/{len(CHECKS)} figures pass the checks')
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main())
