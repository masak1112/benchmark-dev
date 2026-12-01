"""v6 family W figures (by-week CRPSS, single-week CRPSS maps, SSR by week, weeks 3-4 vs 5-6), four systems:
UC-S2S (fixed inputs) = ucs2s_v2b, UC-S2S (old inputs) = ucs2s_plain, FuXi-S2S, IFS reforecast (ifs_rf, 11 members).
Tables: slides_v6/tables_W (bing_v6_W_tables.py), maps: slides_v6/work_W/maps (bing_v6_W_maps.py).
    python figures/bing_v6_W_figs.py block | W01 | W02 | W03 | W06 | all
"""
from __future__ import annotations
import sys as _sys, pathlib as _pl
_A = next(q for q in _pl.Path(__file__).resolve().parents if (q / 'aurora_eval').is_dir())
_sys.path[:0] = [str(_A)] + [str(_A / d) for d in ('scripts', 'figures', 'figures/earlier_sets', 'figures/archive')]
import os
import csv, json, sys
from pathlib import Path
import numpy as np  # noqa: E402
import bing_slides_v2_A as V2  # noqa: E402
from bing_slides_v2_A import FS_LABEL, FS_PANEL, FS_TICK, GREY, fnum, new_fig, save  # noqa: E402
from aurora_eval.sci import palette as PAL  # noqa: E402

R = Path(os.environ.get('AURORA_ROOT', '/lus/flare/projects/S2Storm/s2storm'))
V6 = R / 'runs/bing/eval/v1.5/slides_v6'
TB = V6 / 'tables_W'
MP = V6 / 'work_W/maps'
BT = V6 / 'blocking_test_W'
SYS4 = [('ucs2s_v2b', 'UC-S2S (fixed inputs)', PAL.CURRENT, '-', 2.0, 5), ('ucs2s_plain', 'UC-S2S (old inputs)', PAL.OLD, '--', 1.7, 4),
        ('fuxi', 'FuXi-S2S', PAL.FUXI, '-', 1.7, 3), ('ifs_rf', 'IFS reforecast', PAL.IFS, '-', 1.7, 2)]
SHORT = {'ucs2s_v2b': 'fixed inputs', 'ucs2s_plain': 'old inputs', 'fuxi': 'FuXi-S2S', 'ifs_rf': 'IFS'}
FNAME = V2.FNAME
CAP: dict[str, str] = {}
RLAB = {'global': 'globe', 'tropics': 'tropics', 'nh_extratropics': '20–90°N', 'land': 'land', 'ocean': 'ocean'}
REFL = {'fixed': '1991–2020 clim.', 'trend': 'trend-adj. clim.'}
FIELDS = ['t2m', 'tp24', 'z500', 'u850', 'olr', 'sst']
V2.OUT = V6
_T: dict = {}


def regions(field):
    return ['global', 'tropics', 'nh_extratropics', 'ocean' if field == 'sst' else 'land']


def crpss_tab():
    if 'c' not in _T:
        _T['c'] = {(r['system'], r['field'], r['window'], r['region'], r['reference']): r
                   for r in csv.DictReader(open(TB / 'crpss_by_week_4sys.csv')) if r['metric'] == 'crpss'}
    return _T['c']


def crow(sy, f, w, rg, ref='trend'):
    return crpss_tab().get((sy, f, w, rg, ref))


def nst(f):
    return int(crow('ucs2s_v2b', f, 'w34', 'global')['n_starts'])


def legend(f, handles, ncol, x=0.56, y=1.015):
    f.legend(handles=handles, loc='upper center', ncol=ncol, frameon=False, bbox_to_anchor=(x, y), fontsize=FS_TICK, columnspacing=1.2)


def sys_handles(field=None, labels=None):
    import matplotlib.lines as ml
    hs = []
    for k, lab, col, ls, lw, z in SYS4:
        if k == 'ifs_rf' and field == 'sst':
            hs.append(ml.Line2D([], [], color=col, lw=2, marker='o', ms=3.5, ls=':', label='IFS: no SST'))
            continue
        hs.append(ml.Line2D([], [], color=col, lw=2, marker='o', ms=3.5, ls=ls, label=(labels or {}).get(k, lab)))
    return hs


def sig_wr(x, nd=2):
    return f'{x:+.{nd}f}'.replace('-', '−')


# ============================================================== W01
def fig_W01(field, ref='trend', fid='W01'):
    p, f = new_fig()
    gs = f.add_gridspec(2, 2, left=0.135, right=0.985, top=0.80, bottom=0.165, hspace=0.12, wspace=0.28)
    x = np.arange(1, 7)
    regs = regions(field)
    axs = {}
    for k, rg in enumerate(regs):
        i, j = divmod(k, 2)
        ax = f.add_subplot(gs[i, j], sharex=axs.get((0, 0)))
        axs[(i, j)] = ax
        ax.axhline(0, color=GREY, lw=0.8)
        lo_all, hi_all = [], []
        for sy, lab, col, ls, lw, z in SYS4:
            rr = [crow(sy, field, f'w{kk}', rg, ref) for kk in x]
            if any(r is None for r in rr):
                continue
            v = np.array([fnum(r['value']) for r in rr]); lo = np.array([fnum(r['ci_lo']) for r in rr]); hi = np.array([fnum(r['ci_hi']) for r in rr])
            ax.fill_between(x, lo, hi, color=col, alpha=0.18, lw=0)
            ax.plot(x, v, ls, marker='o', color=col, lw=lw, ms=3.5, zorder=z + 5)
            lo_all.append(lo.min()); hi_all.append(hi.max())
        a, b = min(lo_all + [0]), max(hi_all)
        ax.set_ylim(a - 0.04 * (b - a), b + 0.30 * (b - a))
        n = crow('ucs2s_v2b', field, 'w34', rg)['n_starts']
        ax.text(0.97, 0.97, f'{RLAB[rg]}, n = {n}', transform=ax.transAxes, ha='right', va='top', fontsize=FS_PANEL)
        if i == 0:
            ax.tick_params(labelbottom=False)
        else:
            ax.set_xlabel('lead (weeks)')
        ax.set_xticks(x)
        ax.grid(axis='y', color='#e6e6e6', lw=0.6)
    f.supylabel(f'CRPSS (0 = {REFL[ref]})', fontsize=FS_LABEL, x=0.005)
    legend(f, sys_handles(field), 2)
    save(f, fid, f'crpss_by_week_{field}')
    cell = lambda sy, w, rg: (lambda r: f"{fnum(r['value']):+.3f} ({fnum(r['ci_lo']):+.3f}…{fnum(r['ci_hi']):+.3f})" if r else 'n/a')(crow(sy, field, w, rg, ref))
    txt = '; '.join(f"{RLAB[rg]}: " + ', '.join(f"{SHORT[sy]} {cell(sy, 'w34', rg)}" for sy, *_ in SYS4 if crow(sy, field, 'w34', rg, ref)) for rg in regs[:2])
    CAP[f'{fid}_{field}'] = (f"- **{fid}** (`{fid}_crpss_by_week_{field}.png`): {FNAME[field]} CRPSS of weekly means by lead week (1–6), four systems, drift-corrected, "
        f"vs {REFL[ref]} reference, IFS-reforecast common starts 2019–24 (n = {nst(field)}{', OLR 185' if field != 'olr' else ''}; IFS reforecast 11 members, AI 30; "
        f"band = 95 % moving-block bootstrap CI of each system alone, not paired){'; SST has no IFS' if field == 'sst' else ''}; panels globe, tropics (20°S–20°N), 20–90°N, "
        f"{'ocean (SST has no land)' if field == 'sst' else 'land'} · CRPSS of weeks 3–4 (14-day mean) globe/tropics: {txt} · exploratory (unpaired CI; paired grades in `numbers_v6_W.md`) · "
        f"`{TB}/crpss_by_week_4sys.csv`")
    return fid


# ============================================================== blocking test: A03 with the W code path (three v5 systems)
def block_A03():
    import matplotlib.lines as ml
    from PIL import Image
    BT.mkdir(parents=True, exist_ok=True)
    V2.OUT = BT
    S = [('ucs2s_v2b', 'UC-S2S', PAL.CURRENT), ('fuxi', 'FuXi-S2S', PAL.FUXI), ('ifs_rf', 'IFS reforecast (11 m.)', PAL.IFS)]
    field = 't2m'
    p, f = new_fig()
    gs = f.add_gridspec(2, 2, left=0.135, right=0.985, top=0.72, bottom=0.165, hspace=0.12, wspace=0.10)
    x = np.arange(1, 7)
    axs = {}
    for i, rn in enumerate(('global', 'tropics')):
        for j, ref in enumerate(('fixed', 'trend')):
            ax = f.add_subplot(gs[i, j], sharey=axs.get((0, 0)), sharex=axs.get((0, 0)))
            axs[(i, j)] = ax
            ax.axhline(0, color=GREY, lw=0.8)
            for z, (sy, lab, col) in enumerate(S):
                rr = [crow(sy, field, f'w{k}', rn, ref) for k in x]
                v = np.array([fnum(r['value']) for r in rr]); lo = np.array([fnum(r['ci_lo']) for r in rr]); hi = np.array([fnum(r['ci_hi']) for r in rr])
                ax.fill_between(x, lo, hi, color=col, alpha=0.18, lw=0)
                ax.plot(x, v, '-o', color=col, lw=1.7, ms=3.5, zorder=10 - z)
            ax.text(0.97, 0.93, f'{V2.RNAME[rn]}, n = {nst(field)}', transform=ax.transAxes, ha='right', va='top', fontsize=FS_PANEL)
            if i == 0:
                ax.set_title(f'vs {V2.REFLAB[ref]}', fontsize=FS_PANEL)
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
    legend(f, [ml.Line2D([], [], color=c, lw=2, marker='o', ms=3.5, label=l) for _, l, c in S], 3)
    path = save(f, 'A03', 'crpss_by_week_t2m')
    a = np.asarray(Image.open(path).convert('RGBA'), np.int16)
    b = np.asarray(Image.open(V6.parent / 'slides_v5/A03_crpss_by_week_t2m.png').convert('RGBA'), np.int16)
    res = dict(shape_new=list(a.shape), shape_v5=list(b.shape), max_pixel_diff=int(np.abs(a - b).max()) if a.shape == b.shape else None,
               n_diff_pixels=int((np.abs(a - b).max(-1) > 0).sum()) if a.shape == b.shape else None)
    json.dump(res, open(BT / 'pixel_check_A03.json', 'w'), indent=1)
    print('blocking A03', res)
    V2.OUT = V6
    return res


# ============================================================== W02
def fig_W02(field, wk):
    d = np.load(MP / f'crpss_maps_{field}_w{wk}.npz')
    systems = list(d['systems'])
    p, f = new_fig()
    W_, H_ = V2.FIGSIZE
    mw = 1.98
    mh = mw * 165 / 360
    x0s = [0.58, 2.62]
    y0s = [H_ - 0.30 - mh, H_ - 0.30 - mh - 0.53 - 0.30 - mh]
    lat = np.linspace(90, -90, 121)
    stats = {}
    for k, (sy, lab, col, ls, lw, z) in enumerate(SYS4):
        i, j = divmod(k, 2)
        ax = f.add_axes([x0s[j] / W_, y0s[i] / H_, mw / W_, mh / H_])
        ax.set_facecolor('#d9d9d9')
        zz = d['crpss'][systems.index(sy)]
        sg = d['sig'][systems.index(sy)]
        im = V2._map(ax, np.where(sg, zz, np.nan), 0.5, ylabel=(j == 0), xlabel=(i == 1))
        w = np.cos(np.deg2rad(lat))[:, None] * np.isfinite(zz)
        mean = float((np.nan_to_num(zz) * w).sum() / w.sum())
        pos = float((w * (sg & (zz > 0))).sum() / w.sum()); neg = float((w * (sg & (zz < 0))).sum() / w.sum())
        stats[sy] = dict(mean=mean, sig_pos=pos, sig_neg=neg)
        ax.set_title(lab, fontsize=FS_PANEL, loc='left')
        ax.text(0.015, 0.03, f'mean {sig_wr(mean)}'.replace('-', '−'), transform=ax.transAxes, ha='left', va='bottom', fontsize=FS_TICK,
                bbox=dict(fc='white', ec='none', alpha=0.85, pad=1.0))
    V2._cbar(f, im, [4.72 / W_, 0.42 / H_, 0.11 / W_, 2.6 / H_], f'week {wk} CRPSS vs trend-adj. clim.\n> 0: better than clim.; grey = n.s.', ticks=[-0.5, -0.25, 0, 0.25, 0.5])
    save(f, 'W02', f'crps_maps_week{wk}_{FNAME[field]}')
    n = int(d['n_starts'])
    CAP[f'W02_{field}_{wk}'] = (f"- **W02** (`W02_crps_maps_week{wk}_{FNAME[field]}.png`): week-{wk} {FNAME[field]} CRPSS vs trend-adjusted climatology per grid point, four systems, "
        f"drift-corrected, common starts 2019–24 (n = {n}; IFS reforecast 11 members, AI 30); coloured = significant (CRPSS ≠ 0) at Wilks FDR α = 0.1 (moving-block bootstrap over starts, block 4, 1,000 draws), "
        f"grey = not significant · cos-lat area mean of point CRPSS (all points) / % area significantly better (worse): "
        + '; '.join(f"{SHORT[s]} {stats[s]['mean']:+.3f} / {100 * stats[s]['sig_pos']:.0f} % ({100 * stats[s]['sig_neg']:.0f} %)" for s, *_ in SYS4) +
        f" · exploratory · `{MP}/crpss_maps_{field}_w{wk}.npz`")
    return stats


# ============================================================== W03
def ssr_tab():
    if 's' not in _T:
        _T['s'] = {}
        for r in csv.DictReader(open(TB / 'ssr_by_week.csv')):
            if r['metric'] == 'ssr':
                _T['s'][(r['system'], r['variable'], r['window'], r['region'], int(r['members']))] = r
    return _T['s']


def ssr_row(sy, f, w, rg, M):
    return ssr_tab().get((sy, f, w, rg, M))


def fig_W03(field, fid='W03', ai_members=11):
    p, f = new_fig()
    gs = f.add_gridspec(2, 2, left=0.135, right=0.985, top=0.80, bottom=0.165, hspace=0.12, wspace=0.28)
    x = np.arange(1, 7)
    regs = regions(field)
    axs = {}
    for k, rg in enumerate(regs):
        i, j = divmod(k, 2)
        ax = f.add_subplot(gs[i, j], sharex=axs.get((0, 0)))
        axs[(i, j)] = ax
        ax.axhline(1.0, color=GREY, lw=0.8)
        vv = []
        for sy, lab, col, ls, lw, z in SYS4:
            M = 11 if sy == 'ifs_rf' else ai_members
            rr = [ssr_row(sy, field, f'w{kk}', rg, M) for kk in x]
            if any(r is None for r in rr):
                continue
            v = np.array([fnum(r['value']) for r in rr])
            ax.plot(x, v, ls, marker='o', color=col, lw=lw, ms=3.5, zorder=z + 5)
            vv.append(v)
        a, b = min(min(v.min() for v in vv), 1.0), max(max(v.max() for v in vv), 1.0)
        ax.set_ylim(a - 0.05 * (b - a), b + 0.50 * (b - a))
        ax.text(0.97, 0.97, RLAB[rg], transform=ax.transAxes, ha='right', va='top', fontsize=FS_PANEL)
        if i == 0:
            ax.tick_params(labelbottom=False)
        else:
            ax.set_xlabel('lead (weeks)')
        ax.set_xticks(x)
        ax.grid(axis='y', color='#e6e6e6', lw=0.6)
    f.supylabel('spread/error ratio (1 = reliable)', fontsize=FS_LABEL, x=0.005)
    legend(f, sys_handles(field), 2)
    save(f, fid, f'ssr_by_week_{field}')
    cell = lambda sy, w, rg: (lambda r: f"{fnum(r['value']):.2f}" if r else 'n/a')(ssr_row(sy, field, w, rg, 11 if sy == 'ifs_rf' else ai_members))
    txt = '; '.join(f"{RLAB[rg]}: " + ', '.join(f"{SHORT[sy]} {cell(sy, 'w34', rg)}" for sy, *_ in SYS4 if ssr_row(sy, field, 'w34', rg, 11 if sy == 'ifs_rf' else ai_members)) for rg in regs[:2])
    nai = ssr_row('ucs2s_v2b', field, 'w1', regs[0], ai_members)['n_starts']
    nif = ssr_row('ifs_rf', field, 'w1', regs[0], 11)['n_starts'] if field != 'sst' else 'n/a'
    CAP[f'{fid}_{field}'] = (f"- **{fid}** (`{fid}_ssr_by_week_{field}.png`): {FNAME[field]} spread/error ratio sqrt((M+1)/M · mean ensemble variance) / RMSE of the ensemble mean by lead week, "
        f"drift-corrected, pooled 2019–24, AI systems at {ai_members} members ({'average over 10 fixed random 11-member subsets of the 30, package `draws11`' if ai_members == 11 else 'all 30 members'}), IFS reforecast 11 members "
        f"(each system's own starts: AI n = {nai}, IFS n = {nif}; not the common-start set){'; SST has no IFS' if field == 'sst' else ''} · weeks 3–4 globe/tropics: {txt} · exploratory (no CI) · "
        f"`{TB}/ssr_by_week.csv` (rows of `eval/v2b/scores.csv` and `eval/ifs/scores.csv`)")


# ============================================================== W06
def fig_W06():
    import matplotlib.lines as ml
    p, f = new_fig()
    gs = f.add_gridspec(2, 2, left=0.14, right=0.985, top=0.76, bottom=0.185, hspace=0.12, wspace=0.08)
    MK = {'t2m': 'o', 'tp24': 's', 'z500': '^', 'u850': 'v', 'olr': 'D', 'sst': 'P'}
    regs = ['global', 'tropics', 'nh_extratropics', 'land']
    pts = []
    axs = {}
    for k, rg in enumerate(regs):
        i, j = divmod(k, 2)
        ax = f.add_subplot(gs[i, j], sharex=axs.get((0, 0)), sharey=axs.get((0, 0)))
        axs[(i, j)] = ax
        for fl in FIELDS:
            rgf = 'ocean' if (fl == 'sst' and rg == 'land') else rg
            if fl == 'sst' and rg == 'land':
                continue
            for sy, lab, col, ls, lw, z in SYS4:
                a, b = crow(sy, fl, 'w34', rgf), crow(sy, fl, 'w56', rgf)
                if not a or not b or not np.isfinite(fnum(a['value'])):
                    continue
                xv, yv = fnum(a['value']), fnum(b['value'])
                ax.plot(xv, yv, MK[fl], color=col, ms=5.2, mec='white', mew=0.4, zorder=z + 5, ls='')
                pts.append((sy, fl, rg, xv, yv))
        ax.text(0.03, 0.97, RLAB[rg], transform=ax.transAxes, ha='left', va='top', fontsize=FS_PANEL)
        if i == 0:
            ax.tick_params(labelbottom=False)
        if j == 1:
            ax.tick_params(labelleft=False)
    allv = [v for q in pts for v in q[3:]]
    lo, hi = min(allv + [0]) - 0.03, max(allv) + 0.03
    for ax in axs.values():
        ax.plot([lo, hi], [lo, hi], color=GREY, lw=0.8, zorder=1)
        ax.axhline(0, color='#cfcfcf', lw=0.6, zorder=0); ax.axvline(0, color='#cfcfcf', lw=0.6, zorder=0)
        ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
        ax.grid(color='#eeeeee', lw=0.5, zorder=0)
    f.supxlabel('CRPSS weeks 3–4 (0 = trend-adj. clim.)', fontsize=FS_LABEL, y=0.005)
    f.supylabel('CRPSS weeks 5–6', fontsize=FS_LABEL, x=0.005)
    hs = [ml.Line2D([], [], color=c, marker='o', ms=5, ls='', label=l) for _, l, c, *_ in SYS4]
    hf = [ml.Line2D([], [], color='#444444', marker=MK[fl], ms=5, ls='', label=FNAME[fl]) for fl in FIELDS]
    f.legend(handles=hs, loc='upper left', ncol=1, frameon=False, bbox_to_anchor=(0.02, 1.02), fontsize=FS_TICK, labelspacing=0.15, handletextpad=0.1)
    f.legend(handles=hf, loc='upper left', ncol=3, frameon=False, bbox_to_anchor=(0.50, 1.02), fontsize=FS_TICK, labelspacing=0.15, columnspacing=0.8, handletextpad=0.1)
    save(f, 'W06', 'w34_vs_w56')
    below = sum(1 for s, fl, rg, a, b in pts if b < a)
    CAP['W06'] = (f"- **W06** (`W06_w34_vs_w56.png`): CRPSS of weeks 3–4 (x) vs weeks 5–6 (y) vs trend-adjusted climatology, one marker per field (shape) and system (colour), panels globe, tropics, 20–90°N, land "
        f"(SST has no land cell and no IFS), drift-corrected, IFS-reforecast common starts 2019–24 (n = 307, OLR 185; IFS 11 members, AI 30); grey line = equal skill, points below it lose skill from weeks 3–4 to 5–6 "
        f"({below} of {len(pts)} points) · CIs and the full table in `numbers_v6_W.md` · exploratory · `{TB}/crpss_by_week_4sys.csv` (windows w34, w56)")
    return pts


def write_caps():
    (V6 / 'captions_v6_W.md').write_text('# v6 family W captions (by-week CRPSS, single-week maps, SSR by week, weeks 3–4 vs 5–6). UC-S2S (fixed inputs) = `ucs2s_v2b`, UC-S2S (old inputs) = `ucs2s_plain`; '
        '"old vs fixed inputs" is the whole baseline change (input fix + boundary-fix code 7ceed2a + independent per-start seeds), not the input fix alone. '
        'Code: s41 worktree figs_v6_W, branch bing-figs-v6-W.\n\n' + '\n'.join(v if v.startswith('-') else v for k, v in sorted(CAP.items()) if v.strip()).replace('\n\n', '\n') + '\n')
    json.dump(V2.CHECKS, open(V6 / 'checks_v6_W.json', 'w'), indent=1)


def main():
    want = sys.argv[1:] or ['all']
    if 'block' in want:
        block_A03()
    if 'W01' in want or 'all' in want:
        for fl in FIELDS:
            fig_W01(fl, 'trend', 'W01')
            fig_W01(fl, 'fixed', 'W01a')
    if 'W02' in want or 'all' in want:
        for fl in ('t2m', 'tp24'):
            for wk in (3, 4, 5, 6):
                fig_W02(fl, wk)
    if 'W03' in want or 'all' in want:
        for fl in FIELDS:
            fig_W03(fl, 'W03', 11)
            fig_W03(fl, 'W03a', 30)
    if 'W06' in want or 'all' in want:
        fig_W06()
    write_caps()
    bad = {k: v['errors'] for k, v in V2.CHECKS.items() if v['errors']}
    print(len(V2.CHECKS) - len(bad), '/', len(V2.CHECKS), 'pass'); print(bad)


if __name__ == '__main__':
    main()
