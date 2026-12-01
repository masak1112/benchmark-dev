#!/usr/bin/env python
"""v6 family C: four-system versions (suffix _4s) of C01, C01b, C01c, C02, C02s, C03a, C03c, C03p, C03r, C04, C06.
Systems: UC-S2S (fixed inputs) = ucs2s_v2b (#0072B2 solid), UC-S2S (old inputs) = ucs2s_plain (#56B4E9 dashed / hatched), FuXi-S2S (#000000), IFS reforecast (#CC79A7); ERA5 grey.
Base: bing_slides_v5_C.py (branch bing-figs-v5-C). Tables are read from slides_v5/tables_C_oldnew (v2b, plain, FuXi, IFS, same starts), WK spectra from the waves npz of each system
(CFG.waves_file), ENSO rows from modes/v2b/helperC/enso. Nothing in the v5 trees is written.
Blocking-test mode  S41_V6_3S=1: three systems (v2b drawn as "UC-S2S", FuXi, IFS), tables slides_v5/tables_C, output slides_v6/blocking_test_C/, v5 style -> must reproduce the v5 PNGs.
    python figures/bing_slides_v6_C.py [all | C01 C01b C01c C02 C03 C03r C04 C06]"""
import sys as _sys, pathlib as _pl
_A = next(q for q in _pl.Path(__file__).resolve().parents if (q / 'aurora_eval').is_dir())
_sys.path[:0] = [str(_A)] + [str(_A / d) for d in ('scripts', 'figures', 'figures/earlier_sets', 'figures/archive')]
import json
import os
import re
import sys
from pathlib import Path

import numpy as np

THREE = os.environ.get('S41_V6_3S') == '1'
R = Path(os.environ.get('AURORA_ROOT', '/lus/flare/projects/S2Storm/s2storm'))
EV = R / 'runs' / 'bing' / 'eval'
V6 = EV / 'v1.5' / 'slides_v6'
V5 = EV / 'v1.5' / 'slides_v5'
os.environ['AURORA_SLIDES'] = str(V6 / 'blocking_test_C' if THREE else V6)
os.environ['AURORA_TABLES'] = str(V5 / ('tables_C' if THREE else 'tables_C_oldnew'))
import bing_slides_v5_C as B5  # noqa: E402  (base: helpers, WK smoothing, loaders)
import bing_slides_v2_C as V2  # noqa: E402
import bing_v5_C_cfg as CFG  # noqa: E402
from aurora_eval.sci import palette as PAL  # noqa: E402

plt, rd, fl, save, ERA5_C, FIGSIZE = V2.plt, V2.rd, V2.fl, V2.save, V2.ERA5_C, V2.FIGSIZE
NEW, NL, OP = 'ucs2s_v2b', 'UC-S2S v2b', 'UC-S2S plain'
T3 = CFG.TABLES
OUT = V6 / 'blocking_test_C' if THREE else V6
TW = V6 / 'tables_C'
IFS_PRODUCT = B5.IFS_PRODUCT
SFX = '' if THREE else '_4s'

SYS = [dict(key=NEW, label=NL, name='UC-S2S' if THREE else 'UC-S2S (fixed inputs)', short='fixed inputs', color=PAL.CURRENT, ls='-', hatch=None, lw=1.8),
       dict(key='ucs2s_plain', label=OP, name='UC-S2S (old inputs)', short='old inputs', color=PAL.OLD, ls='--', hatch='////', lw=1.8),
       dict(key='fuxi', label='FuXi-S2S', name='FuXi-S2S', short='FuXi', color=PAL.FUXI, ls='-', hatch=None, lw=1.8),
       dict(key='ifs_rf', label='IFS reforecast', name='IFS reforecast', short='IFS', color=PAL.IFS, ls='-', hatch=None, lw=1.8)]
if THREE:
    SYS = [s for s in SYS if s['key'] != 'ucs2s_plain']
SK = {s['key']: s for s in SYS}
SL = {s['label']: s for s in SYS}
CAP = {}


def present(rows, col='system'):
    have = {r[col] for r in rows}
    return [s for s in SYS if s['label'] in have]


def leg(s, members=11):
    return f"{s['name']} ({members} m.)" if s['key'].startswith('ifs') else s['name']


def dash(v):
    return f'{v:+.1f}'.replace('-', '−')


def sg(v, nd=2):
    return f'{v:+.{nd}f}'.replace('-', '−')


def gtxt(grp, a, b, P):
    r = P[(grp, f'{a} - {b}')]
    return f"{dash(fl(r['diff']))} d [{dash(fl(r['ci_lo']))}, {dash(fl(r['ci_hi']))}], {r['grade']}"


def _pairs():
    return {(r['group'], r['pair']): r for r in rd(T3 / 'mjo' / 'v5_skill_day_pairs.csv')}


# ----------------------------------------------------------------------------------------------- C01 / C01c
def _c01(groups, glab, seps, xlabel):
    p = plt()
    rows = rd(T3 / 'mjo' / 'v5_skill_day_by_group.csv')
    A = {(r['group'], r['system']): r for r in rows}
    sysl = present(rows)
    f, ax = p.subplots(figsize=FIGSIZE)
    f.subplots_adjust(left=0.145, right=0.99, top=0.76 if THREE else 0.72, bottom=0.25)
    x = np.arange(len(groups), dtype=float)
    for s0 in seps:
        x[s0:] += 0.5
    ns = len(sysl)
    wd = 0.84 / ns
    for j, s in enumerate(sysl):
        for i, g in enumerate(groups):
            r = A[(g, s['label'])]
            v, lo, hi = fl(r['skill_day']), fl(r['ci_lo']), fl(r['ci_hi'])
            xx = x[i] + (j - (ns - 1) / 2) * wd
            kw = dict(hatch=s['hatch'], edgecolor='white', linewidth=0) if s['hatch'] else {}
            ax.bar(xx, v, wd * 0.9, color=s['color'], label=leg(s) if i == 0 else None, **kw)
            ax.plot([xx, xx], [lo, hi], color='#9a9a9a' if s['key'] == 'fuxi' else '#333333', lw=1.2)
            if v >= 44.99:
                ax.text(xx, 45.6, '≥45', ha='center', va='bottom', fontsize=12)
    n_all = A[('all', sysl[0]['label'])]['n']
    ax.set_xticks(x)
    ax.set_xticklabels([f'{a}\n{A[(g, sysl[0]["label"])]["n"]}' for a, g in zip(glab, groups)])
    ax.set_ylabel('MJO skill\n(days to COR = 0.5)')
    ax.set_xlabel(xlabel)
    ax.set_ylim(0, 50 if THREE else 74)
    ax.set_yticks([0, 10, 20, 30, 40])
    ax.set_xlim(x[0] - 0.55, x[-1] + 0.55)
    ax.legend(loc='lower center', bbox_to_anchor=(0.45, 1.0), ncol=2, handlelength=1.0, columnspacing=0.9, fontsize=12)
    return f, ax, A, sysl, n_all


def _grade_box(ax, grp, P, ref_label):
    parts = []
    for b, nm in ((OP, 'old inputs'), ('FuXi-S2S', 'FuXi'), ('IFS reforecast', 'IFS')):
        r = P[(grp, f'{NL} - {b}')]
        parts.append(f"− {nm}: {dash(fl(r['diff']))} d, {r['grade']}")
    ax.text(0.02, 0.985, f'{ref_label} (fixed inputs, paired)\n' + '\n'.join(parts), transform=ax.transAxes, ha='left', va='top', fontsize=12,
            bbox=dict(boxstyle='round,pad=0.15', fc='white', ec='none', alpha=0.9))


def c01():
    groups = ['all', 'DJF', 'MAM', 'JJA', 'SON', 'active', 'inactive']
    f, ax, A, sysl, n = _c01(groups, groups, [1, 5], 'start group (number of starts)')
    P = _pairs()
    if not THREE:
        _grade_box(ax, 'all', P, 'all starts')
    save(f, 'C01' + SFX, 'mjo_skill_season_activity')
    if THREE:
        return
    g = lambda grp, s: fl(A[(grp, s)]['skill_day'])  # noqa: E731
    U = NL
    CAP['C01'] = (
        f"MJO skill (days until the bivariate RMM COR of the 11-member ensemble mean, drift-corrected, falls to 0.5) by season and MJO activity at the start, "
        f"n = {n} starts common to the four systems (2019–24, where the {IFS_PRODUCT} has OLR; UC-S2S and FuXi: 11-member means averaged over 10 random draws of 30 members). "
        f"All starts: UC-S2S (fixed inputs) {g('all', U):.1f} d [{fl(A[('all', U)]['ci_lo']):.1f}, {fl(A[('all', U)]['ci_hi']):.1f}], UC-S2S (old inputs) {g('all', OP):.1f}, "
        f"FuXi-S2S {g('all', 'FuXi-S2S'):.1f}, IFS {g('all', 'IFS reforecast'):.1f}. Paired (fixed inputs minus …): old inputs {gtxt('all', U, OP, P)}; IFS {gtxt('all', U, 'IFS reforecast', P)}; "
        f"FuXi {gtxt('all', U, 'FuXi-S2S', P)}. Old inputs − IFS {gtxt('all', OP, 'IFS reforecast', P)}. Inactive starts {g('inactive', U):.1f} (fixed) / {g('inactive', OP):.1f} (old) / "
        f"{g('inactive', 'FuXi-S2S'):.1f} (FuXi) / {g('inactive', 'IFS reforecast'):.1f} (IFS) d; active starts {g('active', U):.1f} / {g('active', OP):.1f} / {g('active', 'FuXi-S2S'):.1f} / {g('active', 'IFS reforecast'):.1f}; "
        f"fixed − old: inactive {gtxt('inactive', U, OP, P)}, active {gtxt('active', U, OP, P)}. Bars 95 % block-bootstrap CI; grades: robust = CI excludes 0 and same sign in both halves of the starts (date order) · "
        f"exploratory · old vs fixed inputs = whole baseline change (input fix + boundary-fix code 7ceed2a + independent per-start seeds) · "
        f"`v1.5/slides_v5/tables_C_oldnew/mjo/v5_skill_day_by_group.csv`, `v5_skill_day_pairs.csv`")


def c01c():
    groups = ['active', 'P8-1', 'P2-3', 'P4-5', 'P6-7']
    glab = ['all active', 'P8–1', 'P2–3', 'P4–5', 'P6–7']
    f, ax, A, sysl, n = _c01(groups, glab, [1], 'MJO phase at start (number of starts)')
    P = _pairs()
    if not THREE:
        _grade_box(ax, 'active', P, 'all active')
    save(f, 'C01c' + SFX, 'mjo_skill_by_phase')
    if THREE:
        return
    parts = []
    for grp in groups[1:]:
        a, b = P[(grp, NL + ' - ' + OP)], P[(grp, NL + ' - IFS reforecast')]
        parts.append(f"{grp.replace('-', '–')} " + '/'.join(f"{fl(A[(grp, s['label'])]['skill_day']):.1f}" for s in sysl) +
                     f" d (fixed − old {dash(fl(a['diff']))}, {a['grade']}; fixed − IFS {dash(fl(b['diff']))}, {b['grade']})")
    CAP['C01c'] = (f"MJO skill (days to COR = 0.5, 11-member means) for active-MJO starts by phase at the start; {A[('active', NL)]['n']} active starts of the common set; "
                   "fixed inputs/old inputs/FuXi/IFS: " + '; '.join(parts) + f". {IFS_PRODUCT}. Groups have 26–30 starts, CIs wide; provisional fixed 37.5° EOF rotation · exploratory · "
                   "`v1.5/slides_v5/tables_C_oldnew/mjo/v5_skill_day_by_group.csv`, `v5_skill_day_pairs.csv`")


# ----------------------------------------------------------------------------------------------- C01b
def c01b():
    p = plt()
    rows = [r for r in rd(T3 / 'mjo' / 'v5_amp_phase_by_lead.csv') if r['group'] == 'active']
    sysl = present(rows)
    f, axs = p.subplots(1, 2, figsize=FIGSIZE)
    f.subplots_adjust(left=0.135, right=0.99, top=0.76 if THREE else 0.72, bottom=0.17, wspace=0.45)
    for s in sysl:
        rr = [r for r in rows if r['system'] == s['label']]
        L = np.array([int(r['lead']) for r in rr])
        for ax, k, lo, hi in ((axs[0], 'amp_ratio_members_raw', 'amp_ratio_lo', 'amp_ratio_hi'),
                              (axs[1], 'phase_err_members_raw', 'phase_err_mem_lo', 'phase_err_mem_hi')):
            ax.plot(L, [fl(r[k]) for r in rr], color=s['color'], lw=s['lw'], ls=s['ls'], label=leg(s))
            ax.fill_between(L, [fl(r[lo]) for r in rr], [fl(r[hi]) for r in rr], color=s['color'], alpha=0.12 if s['ls'] == '-' else 0.07, lw=0)
    axs[0].axhline(1, color=ERA5_C, lw=1, ls='--')
    axs[1].axhline(0, color=ERA5_C, lw=1, ls='--')
    axs[0].set_ylabel('MJO amplitude / ERA5\n(1 = right)')
    axs[1].set_ylabel('MJO phase error\n(degrees; < 0 = too slow)')
    n = rows[0]['n']
    for ax in axs:
        ax.set_xlabel('lead (days)')
        ax.set_xlim(1, 45)
        ax.set_xticks([1, 10, 20, 30, 40])
    axs[0].text(0.03, 0.97, f'{n} active starts', transform=axs[0].transAxes, fontsize=12, va='top')
    h, l_ = axs[0].get_legend_handles_labels()
    f.legend(h, l_, loc='upper center', ncol=2, bbox_to_anchor=(0.53, 1.0), handlelength=1.2 if THREE else 1.8, columnspacing=0.9)
    save(f, 'C01b' + SFX, 'mjo_amp_phase_error')
    if THREE:
        return
    A = {(r['system'], int(r['lead'])): r for r in rows}
    CAP['C01b'] = (
        f"MJO amplitude and phase of individual members (members 0–10 of every system, raw) vs ERA5, n = {n} active-MJO starts common to all systems. "
        "Amplitude ratio at day 7 (fixed / old / FuXi / IFS): " + ' / '.join(f"{fl(A[(s['label'], 7)]['amp_ratio_members_raw']):.2f}" for s in sysl) +
        "; phase error at day 28: " + ' / '.join(f"{fl(A[(s['label'], 28)]['phase_err_members_raw']):+.1f}° "
                                               f"[{fl(A[(s['label'], 28)]['phase_err_mem_lo']):+.1f}, {fl(A[(s['label'], 28)]['phase_err_mem_hi']):+.1f}]" for s in sysl) +
        f". {IFS_PRODUCT}. Shading 95 % block-bootstrap CI (no paired grades for these curves, exploratory); phases provisional (37.5° rotation) · "
        "`v1.5/slides_v5/tables_C_oldnew/mjo/v5_amp_phase_by_lead.csv` (group=active)")


# ----------------------------------------------------------------------------------------------- C02 (4 panels: 4 systems, ERA5 as black contours)
def c02(group='P4-5', fid='C02', name='mjo_hovmoller_P4-5'):
    p = plt()
    Z = np.load(T3 / 'hov' / 'v5_hov_composites.npz')
    sc = rd(T3 / 'hov' / 'v5_hov_scores.csv')
    lon, leads = Z['lon'], Z['leads']
    reg = (lon >= 40) & (lon <= 220)
    n = next(x['n'] for x in sc if x['group'] == group)
    S = {(x['group'], x['system'], x['window']): x for x in sc if x['field'] == 'olr'}
    cols = [s for s in SYS if f'{group}_olr_{s["key"]}' in Z.files]
    nc = len(cols)
    f, axs = p.subplots(1, nc, figsize=FIGSIZE, sharey=True)
    f.subplots_adjust(left=0.10, right=0.81 if THREE else 0.76, top=0.86 if THREE else 0.80, bottom=0.17, wspace=0.08)
    lev = np.arange(-20, 21, 4)
    for c, s in enumerate(cols):
        ax = axs[c]
        cf = ax.contourf(lon[reg], leads, Z[f'{group}_olr_{s["key"]}'][:, reg], levels=lev, cmap='RdBu_r', extend='both')
        if not THREE:
            ax.contour(lon[reg], leads, Z[f'{group}_olr_era5_00z'][:, reg], levels=[-8, 8], colors='k', linewidths=1.0)
            r_ = fl(S[(group, s['label'], 'w1-4')]['pattern_corr'])
            ax.text(0.97, 0.02, f'r = {r_:.2f}', transform=ax.transAxes, ha='right', va='bottom', fontsize=12, zorder=6,
                    bbox=dict(boxstyle='round,pad=0.1', fc='white', ec='none', alpha=0.85))
        ax.axvspan(100, 150, color='#555555', alpha=0.22, lw=0, zorder=3)
        ax.text(125, 0.6 if THREE else 5.0, 'Maritime Continent' if THREE else 'MC', rotation=90 if THREE else 0, ha='center', va='bottom', fontsize=12, color='k', zorder=4)
        ax.set_ylim(0, 28)
        ax.set_xlim(40, 220)
        ax.set_xticks([60, 180])
        ax.set_yticks([0, 7, 14, 21, 28])
        hdr = {'UC-S2S (fixed inputs)': 'UC-S2S\n(fixed inputs)', 'UC-S2S (old inputs)': 'UC-S2S\n(old inputs)', 'IFS reforecast': 'IFS\nreforecast', 'FuXi-S2S': 'FuXi-S2S\n', 'UC-S2S': 'UC-S2S\n'}[s['name']]
        ax.set_title(hdr, fontsize=13 if THREE else 12)
        if c == 0:
            ax.set_ylabel('lead (days)')
            ax.annotate('', xy=(214, 13), xytext=(143, 2), arrowprops=dict(arrowstyle='-|>', color='k', lw=2, mutation_scale=14), zorder=5)
            if THREE:
                ax.text(218, 23.5, 'eastward\npropagation', ha='right', va='center', fontsize=12, zorder=5, bbox=dict(boxstyle='round,pad=0.12', fc='white', ec='none', alpha=0.85))
    f.supxlabel('longitude (°E)', fontsize=13, x=0.455 if THREE else 0.43, y=0.01)
    cax = f.add_axes([0.835 if THREE else 0.79, 0.17, 0.022, 0.69 if THREE else 0.63])
    cb = f.colorbar(cf, cax=cax, ticks=[-20, -10, 0, 10, 20])
    cb.set_label('OLR anomaly (W m⁻²)\nblue = more convection' + ('' if THREE else '\nlines: ERA5 ±8'), fontsize=13 if THREE else 12)
    save(f, fid + SFX, name)
    return cols, S, n


def c02_all():
    pr = {(x['system'], x['group']): x for x in rd(T3 / 'hov' / 'v5_propagation.csv')}
    mc = {x['system']: x for x in rd(T3 / 'hov' / 'v5_propagation.csv') if x['group'].startswith('MC')}
    allsys = [s for s in SYS if (s['label'], 'active') in pr]
    for grp, fid, nm in (('P4-5', 'C02', 'mjo_hovmoller_P4-5'), ('P2-3', 'C02s', 'mjo_hovmoller_P2-3')):
        cols, S, n = c02(grp, fid, nm)
        if THREE:
            continue
        g = grp.replace('-', '–')
        rr = '; '.join(f"{s['name']} {fl(S[(grp, s['label'], 'w1-4')]['pattern_corr']):.2f} (week 4 {fl(S[(grp, s['label'], 'w4')]['pattern_corr']):.2f})" for s in cols)
        extra = ''
        if grp == 'P4-5':
            a0 = allsys[0]['label']
            extra = (" Across all active common starts (n = " + pr[(a0, 'active')]['n'] + "), RMM phase speed days 1–20: " +
                     '; '.join(f"{s['short']} {fl(pr[(s['label'], 'active')]['speed_members_deg_per_day']):.1f} ({pr[(s['label'], 'active')]['grade']})" for s in allsys) +
                     f" vs ERA5 {fl(pr[(a0, 'active')]['speed_obs_deg_per_day']):.1f} °/day; P3–4 starts (n = {mc[a0]['n']}) reaching P6–7 by day 20: " +
                     '; '.join(f"{s['short']} {100 * fl(mc[s['label']]['speed_members_deg_per_day']):.0f} % ({mc[s['label']]['grade']})" for s in allsys) +
                     f" of members vs ERA5 {100 * fl(mc[a0]['speed_obs_deg_per_day']):.0f} %.")
        CAP[fid] = (
            f"Hovmöller of 15°S–15°N OLR anomaly (RMM-input anomaly, 11-member mean, drift-corrected) after active-MJO starts in phase {g}, n = {n} starts common to all systems "
            f"(2019–24 starts with IFS OLR), leads 0–28 d. Four panels = four systems (shading); black contours = ERA5 (00 UTC sampling) composite at ±8 W m⁻² in every panel (a fifth ERA5 panel would exceed the 4-panel rule); "
            f"IFS = {IFS_PRODUCT}; shaded 100–150°E = Maritime Continent (MC). Pattern r with ERA5 (40–220°E, days 1–28; printed in each panel; no CI, n = {n}): {rr}.{extra} "
            f"Phases provisional (37.5° rotation) · exploratory · `v1.5/slides_v5/tables_C_oldnew/hov/v5_hov_composites.npz`, `v5_hov_scores.csv`, `v5_propagation.csv`")


# ----------------------------------------------------------------------------------------------- C03r (ratio, 2 x 4)
def c03r_fig(keys, fid, name, var='olr'):
    from aurora_eval import bing_waves as Wv
    p = plt()
    keys = [k for k in keys if CFG.waves_file(k).exists()]
    nc = len(keys)
    f, axs = p.subplots(2, nc, figsize=FIGSIZE, sharex=True, sharey=True, squeeze=False)
    f.subplots_adjust(left=0.13, right=0.81, top=0.86 if THREE else 0.77, bottom=0.17, wspace=0.08, hspace=0.12)
    lev = np.linspace(-1, 1, 11)
    for c, k in enumerate(keys):
        Z = np.load(CFG.waves_file(k))
        freq, ks = Z['freq'], Z['ks']
        sel = (ks >= -15) & (ks <= 15)
        nst = int(Z[f'nspec_{var}'])
        for r, comp in enumerate(('sym', 'anti')):
            ax = axs[r, c]
            ratio = np.log2(V2._sm(Z[f'spec_{var}_f_{comp}']) / V2._sm(Z[f'spec_{var}_o_{comp}']))
            cf = ax.contourf(ks[sel], freq[1:], ratio[1:][:, sel], levels=lev, cmap='RdBu_r', extend='both')
            kc = np.linspace(-15, 15, 301)
            bb = dict(boxstyle='round,pad=0.1', fc='white', ec='none', alpha=0.8)
            if comp == 'sym':
                kp, kn = kc[kc > 0], kc[kc < 0]
                for h in (12, 50):
                    ax.plot(kp, Wv.disp_freq(kp, h, 'kelvin'), color='k', lw=1)
                    ax.plot(kn, Wv.disp_freq(kn, h, 'er'), color='k', lw=1)
                ax.text(8.0, 0.12, 'Kelvin', fontsize=12, ha='center', va='center', bbox=bb)
                ax.text(-10, 0.14, 'ER', fontsize=12, ha='center', va='center', bbox=bb)
            else:
                for h in (12, 50):
                    ax.plot(kc, Wv.disp_freq(kc, h, 'mrg'), color='k', lw=1)
                ax.text(-9, 0.30, 'MRG', fontsize=12, ha='center', va='center', bbox=bb)
            ax.axvline(0, color=ERA5_C, lw=0.6)
            ax.set_ylim(freq[1], 0.5)
            ax.set_xlim(-15, 15)
            ax.set_xticks([-10, 0, 10] if nc <= 3 else [-10, 10])
            ax.set_yticks([0.1, 0.3, 0.5])
            if r == 0:
                if THREE:
                    ax.set_title(f"{SK[k]['name']}\n(n = {nst}, 10 m.)", fontsize=12)
                else:
                    nm = SK[k]['name'].replace(' (', '\n(')
                    if '\n' not in nm:
                        nm += '\n'
                    ax.set_title(f"{nm}\nn = {nst}", fontsize=12)
            if c == 0:
                ax.text(0.04, 0.95, 'sym.' if comp == 'sym' else 'antisym.', transform=ax.transAxes, ha='left', va='top', fontsize=12,
                        bbox=dict(boxstyle='round,pad=0.12', fc='white', ec='none', alpha=0.85))
    f.supxlabel('zonal wavenumber (eastward > 0)', fontsize=13, x=0.47, y=0.01)
    f.supylabel('frequency (cycles/day)', fontsize=13, x=0.01)
    cax = f.add_axes([0.835, 0.17, 0.022, 0.69 if THREE else 0.60])
    cb = f.colorbar(cf, cax=cax, ticks=[-1, -0.5, 0, 0.5, 1])
    cb.ax.set_yticklabels(['0.5', '0.71', '1', '1.41', '2'])
    cb.set_label('forecast / ERA5 power\n(1 = right)', fontsize=13)
    save(f, fid, name)
    return keys


def c03r_all():
    keys = c03r_fig([s['key'] for s in SYS], 'C03r' + SFX, 'wk_spectra_ratio_olr')
    if THREE:
        return
    sr = {(r['system'], r['field'], r['band']): r for r in rd(T3 / 'waves' / 'v5_spectral_band_ratio.csv')}
    sb = {(r['system'], r['field'], r['subband']): r for r in rd(T3 / 'waves' / 'v5_spectral_subbands.csv')}
    meta = json.loads((T3 / 'waves' / 'v5_waves_meta.json').read_text())
    hs, kc = 'periods < 3 d, |k| <= 15 (sym)', 'Kelvin core: k 2-8, periods 4-10 d, h 8-90 m (sym)'
    bl = {'mjo': 'MJO', 'kelvin': 'Kelvin', 'er': 'ER', 'mrg': 'MRG'}
    labs = [SK[k]['label'] for k in keys]
    band = '; '.join(f"{bl[b]} " + ' / '.join(f"{fl(sr[(l_, 'olr', b)]['spectral_power_ratio_d1_45']):.2f} ({sr[(l_, 'olr', b)]['grade_vs_1']})" for l_ in labs) for b in ('kelvin', 'er', 'mrg', 'mjo'))
    CAP['C03r'] = (
        f"Wheeler–Kiladis space–time power of 15°S–15°N OLR, forecast / ERA5 over the same 45-day windows (days 1–45, members 0–9, drift-corrected), symmetric (Kelvin, ER) and antisymmetric (MRG) parts, "
        f"columns fixed inputs / old inputs / FuXi / IFS; maps average all starts of each system (n = " + ', '.join(f"{int(meta['nspec'][k])}" for k in keys) +
        f"; IFS = {IFS_PRODUCT}, its 185 starts with OLR). Band power ratios on the {meta['common_starts']} common starts (fixed / old / FuXi / IFS; grade vs 1): {band}. "
        "Periods < 3 d (mean spectra, no CI): " + ' / '.join(f"×{fl(sb[(l_, 'olr', hs)]['power_ratio']):.2f}" for l_ in labs) + "; Kelvin core (k 2–8, 4–10 d): " +
        ' / '.join(f"{fl(sb[(l_, 'olr', kc)]['power_ratio']):.2f}" for l_ in labs) +
        " · exploratory · `modes/v2b/helperC/waves/ucs2s_v2b.npz` (old inputs, FuXi, IFS: `v1.5/helperC/waves/<system>.npz`), `v1.5/slides_v5/tables_C_oldnew/waves/v5_spectral_band_ratio.csv`, `v5_spectral_subbands.csv`")


# ----------------------------------------------------------------------------------------------- C03a / C03c / C03p
BG_LEV = B5.BG_LEV


def _wk_panel4(ax, key, comp):
    D = B5.wk_load(key)
    E = B5.wk_load(key, obs=True)
    nm = SK[key]['name'].replace(' (', '\n(')
    cf = B5._wk_panel(ax, D, comp, f"{nm}\nn = {D['n']}, 10 m.")
    sel = np.abs(E['ks']) <= B5.KMAX
    ax.contour(E['ks'][sel], E['freq'], E[comp][:, sel], levels=[1.4, 2.0], colors='k', linewidths=1.0, linestyles='-', zorder=7)
    return cf, D, E


def c03_bg(comp, fid, name):
    p = plt()
    f, axs = p.subplots(2, 2, figsize=FIGSIZE, sharex=True, sharey=True)
    f.subplots_adjust(left=0.115, right=0.68, top=0.98, bottom=0.17, wspace=0.07, hspace=0.1)
    for ax, s in zip(axs.ravel(), SYS):
        cf, D, E = _wk_panel4(ax, s['key'], comp)
    for ax in axs[:, 1]:
        B5._period_axis(ax)
    f.supxlabel('zonal wavenumber (eastward > 0)', fontsize=13, x=0.40, y=0.01)
    f.supylabel('frequency (cycles/day)', fontsize=13, x=0.01)
    cax = f.add_axes([0.825, 0.17, 0.022, 0.81])
    cb = f.colorbar(cf, cax=cax, ticks=BG_LEV)
    cb.set_label('power / background\n(> 1 = wave signal;\nlines: ERA5 1.4, 2.0)', fontsize=12)
    save(f, fid, name)


def c03_contours(fid='C03p', name='wk_power_background_plain'):
    """4-system C03p: ERA5 power/background shaded, the 1.2 contour of every system in its colour (sym | anti)."""
    p = plt()
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    f, axs = p.subplots(1, 2, figsize=FIGSIZE, sharey=True)
    f.subplots_adjust(left=0.115, right=0.68, top=0.66, bottom=0.2, wspace=0.07)
    E = B5.wk_load(NEW, obs=True)
    for ax, comp in zip(axs, ('sym', 'anti')):
        cf = B5._wk_panel(ax, E, comp, 'symmetric' if comp == 'sym' else 'antisymmetric')
        ax.set_xlabel('zonal wavenumber\n(eastward > 0)')
        sel = np.abs(E['ks']) <= B5.KMAX
        for s in SYS:
            D = B5.wk_load(s['key'])
            ax.contour(D['ks'][sel], D['freq'], D[comp][:, sel], levels=[1.2], colors=[s['color']], linewidths=2.0, linestyles=[s['ls']], zorder=9)
    axs[0].set_ylabel('frequency (cycles/day)')
    B5._period_axis(axs[1])
    cax = f.add_axes([0.825, 0.2, 0.022, 0.46])
    cb = f.colorbar(cf, cax=cax, ticks=BG_LEV)
    cb.set_label('ERA5 power / background\n(> 1 = wave signal)', fontsize=12)
    hand = [Patch(fc='#fdae6b', label='ERA5 (shading)')] + [Line2D([0], [0], color=s['color'], lw=2.0, ls=s['ls'], label=s['name']) for s in SYS]
    f.legend(handles=hand, loc='upper center', ncol=2, bbox_to_anchor=(0.40, 1.0), handlelength=1.8, columnspacing=0.9, title='lines: power / background = 1.2', title_fontsize=12)
    save(f, fid, name)


def wkbg_numbers():
    rows = []
    sets = []
    for s in SYS:
        sets += [(s['label'], s['key'], False), (f"ERA5 ({s['name']} windows)", s['key'], True)]
    for lab, key, obs in sets:
        D = B5.wk_load(key, obs=obs)
        M = B5.wk_regions(D['freq'], D['ks'])
        for reg, comp in (('kelvin', 'sym'), ('er', 'sym'), ('mjo', 'sym'), ('mrg', 'anti')):
            r = D[comp][M[reg]]
            rows.append(dict(dataset=lab, key=key, n=D['n'], region=reg, component=comp, peak=float(r.max()), mean=float(r.mean()), frac_gt_1p1=float((r > 1.1).mean())))
    extra = []
    for s in SYS:
        Z = np.load(CFG.waves_file(s['key']))
        freq, ks = Z['freq'], Z['ks']
        kk = np.abs(ks) <= 15
        for nm, fm in (('f < 0.1 cpd', (freq > 0) & (freq < 0.1)), ('0.1 <= f < 0.25', (freq >= 0.1) & (freq < 0.25)), ('f >= 0.25', freq >= 0.25)):
            for comp in ('sym', 'anti'):
                a = Z[f'spec_olr_f_{comp}'][fm][:, kk].sum() / Z[f'spec_olr_o_{comp}'][fm][:, kk].sum()
                extra.append(dict(system=s['label'], freq_band=nm, component=comp, raw_ratio_all_k=float(a)))
    if not THREE:
        TW.mkdir(parents=True, exist_ok=True)
        from aurora_eval import bing_helperc as HCm
        HCm.write_csv(rows, TW / 'v6_wk_power_background.csv')
        HCm.write_csv(extra, TW / 'v6_wk_raw_ratio_by_freq.csv')
    return rows, extra


def c03_bg_all():
    rows, extra = wkbg_numbers()
    c03_bg('sym', 'C03a' + SFX, 'wk_power_background_sym')
    c03_bg('anti', 'C03c' + SFX, 'wk_power_background_anti')
    if THREE:
        return
    c03_contours('C03p' + SFX)
    R_ = {(r['dataset'], r['region']): r for r in rows}
    E = {(r['system'], r['freq_band'], r['component']): r['raw_ratio_all_k'] for r in extra}
    srb = {(r['system'], r['field'], r['band']): r for r in rd(T3 / 'waves' / 'v5_spectral_band_ratio.csv')}
    era = lambda s: f"ERA5 ({s['name']} windows)"  # noqa: E731
    K3 = (('Kelvin', 'kelvin'), ('ER', 'er'), ('MJO', 'mjo'))
    K4 = K3 + (('MRG', 'mrg'),)
    pk = lambda ds, regs=K3: ', '.join(f"{nm} {R_[(ds, rg)]['peak']:.2f}" for nm, rg in regs)  # noqa: E731
    note = ("Power / background (Wheeler & Kiladis 1999 Fig. 3 style) of 15°S–15°N OLR: raw symmetric / antisymmetric power (days 1–45 of each start, members 0–9, drift-corrected, mean and trend removed, 10 % taper; "
            f"{B5.NSM_RAW_F} 1-2-1 pass in frequency) divided by each dataset's own background = mean of symmetric and antisymmetric power smoothed by {B5.NSM_BG_F} 1-2-1 passes in frequency and {B5.NSM_BG_K} in wavenumber; "
            "shading from 1.1 up. 45-day segments limit the frequency resolution to 1/45 cpd, so the MJO box (k 1–5, 30–96 d) is a single frequency row and coarse; ERA5 uses the same 45-day windows as the forecasts. "
            "Curves: Kelvin, ER (n = 1), MRG for h = 12, 25, 50 m; box = MJO. ")
    CAP['C03a'] = (note + "Symmetric component, four panels = four systems (n = 402 for UC-S2S and FuXi, 185 for IFS reforecast, model version 2025, members 0–9 of 11), black contours = ERA5 (1.4, 2.0) on the same windows as the panel's system (a 5th ERA5 panel would exceed 4 panels). "
                   f"Peak power/background in the Kelvin / ER / MJO boxes: ERA5 (402 UC-S2S windows) {pk(era(SYS[0]))}; " + '; '.join(f"{s['name']} {pk(s['label'])}" for s in SYS) +
                   f" (ERA5 on the IFS windows: {pk(era(SK['ifs_rf']), K4)}). IFS ER box mean {R_[('IFS reforecast', 'er')]['mean']:.2f} vs ERA5 same windows {R_[(era(SK['ifs_rf']), 'er')]['mean']:.2f}: its ER excess in the ratio view "
                   f"({fl(srb[('IFS reforecast', 'olr', 'er')]['spectral_power_ratio_d1_45']):.2f}) is a broadband low-frequency raw-power excess (f < 0.1 cpd: ×{E[('IFS reforecast', 'f < 0.1 cpd', 'sym')]:.2f} sym.) that the background absorbs (cause open) · "
                   "exploratory, no CI · `v1.5/slides_v6/tables_C/v6_wk_power_background.csv`, `v6_wk_raw_ratio_by_freq.csv`")
    CAP['C03c'] = (note + "Antisymmetric component, same panels. Peak power/background in the MRG box: " + '; '.join(f"{s['name']} {R_[(s['label'], 'mrg')]['peak']:.2f}" for s in SYS) +
                   f"; ERA5 {R_[(era(SYS[0]), 'mrg')]['peak']:.2f} (402 windows), {R_[(era(SK['ifs_rf']), 'mrg')]['peak']:.2f} (IFS windows) · exploratory, no CI · `v1.5/slides_v6/tables_C/v6_wk_power_background.csv`")
    CAP['C03p'] = (note + "Compact comparison: ERA5 power/background (402 UC-S2S windows) shaded, the power/background = 1.2 contour of each system in its colour; left symmetric, right antisymmetric. Peak values (Kelvin / ER / MJO / MRG): " +
                   '; '.join(f"{s['name']} {pk(s['label'], K4)}" for s in SYS) + f"; ERA5 {pk(era(SYS[0]), K4)} · exploratory, no CI · `v1.5/slides_v6/tables_C/v6_wk_power_background.csv`")


# ----------------------------------------------------------------------------------------------- C04
def c04(group='DJF'):
    p = plt()
    rows = [r for r in rd(T3 / 'tele' / 'v5_tele_cor.csv') if r['group'] == group]
    sysl = present(rows)
    A = {(r['index'], r['system'], r['window']): r for r in rows}
    pr = {(r['index'], r['window'], r['pair']): r for r in rd(T3 / 'tele' / 'v5_tele_pairs.csv') if r['group'] == group}
    wk = ['w1', 'w2', 'w3', 'w4', 'w5', 'w6']
    x = np.arange(1, 7)
    f, axs = p.subplots(1, 4, figsize=FIGSIZE, sharey=True)
    f.subplots_adjust(left=0.115, right=0.99, top=0.79 if THREE else 0.73, bottom=0.17 if THREE else 0.27, wspace=0.1)
    for ax, k in zip(axs, ['nao', 'pna', 'ao', 'sam']):
        for s in sysl[:4]:
            ax.plot(x, [fl(A[(k, s['label'], w)]['value']) for w in wk], color=s['color'], lw=1.7, ls=s['ls'], marker='o', ms=3, label=leg(s))
        ax.axhline(0.5, color=ERA5_C, lw=1, ls=':')
        ax.text(0.97, 0.47, k.upper(), transform=ax.transAxes, ha='right', va='bottom', fontsize=13)
        ax.set_xticks([1, 3, 5])
        ax.set_xlim(0.6, 6.4)
        ax.set_ylim(-0.2, 1.02)
        ax.set_xlabel('lead (weeks)')
    n = A[('nao', sysl[0]['label'], 'w1')]['n']
    axs[0].text(6.3, 0.53, '0.5', ha='right', va='bottom', fontsize=12, color='#555555')
    axs[0].text(0.05, 0.03, f'{group}\nn = {n}', transform=axs[0].transAxes, fontsize=12, va='bottom')
    axs[0].set_ylabel('correlation with ERA5')
    h, l_ = axs[0].get_legend_handles_labels()
    f.legend(h, l_, loc='upper center', ncol=2, bbox_to_anchor=(0.55, 1.0), handlelength=1.5 if THREE else 1.9, columnspacing=1.0)
    if not THREE:
        robust = []
        for k in ('nao', 'pna', 'ao', 'sam'):
            for b, nm in ((OP, 'old'), ('FuXi-S2S', 'FuXi'), ('IFS reforecast', 'IFS')):
                r = pr[(k, 'w3', f'{NL} - {b}')]
                if r['grade'] != 'noise':
                    robust.append(f"{k.upper()} vs {nm} {sg(fl(r['diff']))} {r['grade']}")
        f.text(0.55, 0.012, 'week 3, fixed − old / FuXi / IFS (paired): ' + ('; '.join(robust) if robust else 'all noise'), ha='center', va='bottom', fontsize=12)
    save(f, 'C04' + SFX, f'tele_indices_{group}')
    if THREE:
        return
    sd = lambda k, s: fl(A[(k, s, 'skill_day')]['value'])  # noqa: E731
    w3 = lambda k, s: fl(A[(k, s, 'w3')]['value'])  # noqa: E731
    pp = lambda b: ', '.join(f"{k.upper()} {sg(fl(pr[(k, 'w3', f'{NL} - {b}')]['diff']))} ({pr[(k, 'w3', f'{NL} - {b}')]['grade']})" for k in ('nao', 'pna', 'ao', 'sam'))  # noqa: E731
    CAP['C04'] = (
        f"Teleconnection indices (NAO, PNA, AO, SAM): correlation of the 11-member ensemble-mean index with ERA5 by lead week, {group} starts, n = {n} common to all systems (2019–24; IFS reforecast model version 2025, 11 members). "
        "Week 3 correlation (NAO/PNA/AO/SAM; fixed inputs / old inputs / FuXi / IFS): " + '; '.join(f"{s['short']} " + '/'.join(f"{w3(k, s['label']):.2f}" for k in ('nao', 'pna', 'ao', 'sam')) for s in sysl) +
        ". Lead where COR falls to 0.5 (days; NAO/PNA/AO/SAM): " + '; '.join(f"{k.upper()} " + '/'.join(f"{sd(k, s['label']):.0f}" for s in sysl) for k in ('nao', 'pna', 'ao', 'sam')) +
        f". Week-3 paired differences, fixed − old: {pp(OP)}; fixed − FuXi: {pp('FuXi-S2S')}; fixed − IFS: {pp('IFS reforecast')}. ERA5 persistence not drawn (≤ 4 legend entries). "
        "NAO/PNA/AO CPC reference test failed on all months (DJF r 0.88/0.88/0.91; value from the v3 caption, system-independent, not recomputed) · exploratory · "
        "`v1.5/slides_v5/tables_C_oldnew/tele/v5_tele_cor.csv`, `v5_tele_pairs.csv`")


# ----------------------------------------------------------------------------------------------- C06
def c06():
    p = plt()
    ER = CFG.ENSO_NEW
    rows = rd(ER / 'c06_nino34.csv')
    A = {(r['system'], r['window'], r['metric']): r for r in rows}
    P = {(r['pair'], r['window'], r['metric']): r for r in rd(ER / 'c06_nino34_pairs.csv')}
    C = {(r['field'], r['group'], r['system']): r for r in rd(ER / 'c06_enso_composites.csv')}
    rr = [r for r in rd(CFG.MODES_NEW / 'enso' / 'perstart_nino34.csv') if r['system_key'] == NEW and r['correction'] == 'dc']
    dm = {}
    for w in ('w1', 'w2', 'w3', 'w4', 'w5', 'w6'):
        d = np.array([fl(r[f'damped_{w}']) for r in rr])
        o = np.array([fl(r[f'obs_{w}']) for r in rr])
        a = np.array([fl(r['init_anom']) for r in rr])
        ok = np.isfinite(d) & np.isfinite(o)
        dm[w] = (float(np.sqrt(np.mean((d[ok] - o[ok]) ** 2))), float(np.corrcoef(d[ok] - a[ok], o[ok] - a[ok])[0, 1]))
    sysl = [s for s in SYS if s['key'] != 'ifs_rf']
    wk = ['w1', 'w2', 'w3', 'w4', 'w5', 'w6']
    x = np.arange(1, 7)
    f, axs = p.subplots(1, 3, figsize=FIGSIZE)
    f.subplots_adjust(left=0.095, right=0.995, top=0.70, bottom=0.235 if THREE else 0.34, wspace=0.66)
    for ax, met, yl, hd in ((axs[0], 'rmse', 'RMSE (K)', 'Niño-3.4 error'), (axs[1], 'tendency_acc', 'correlation with ERA5', 'Niño-3.4 change skill')):
        for s in sysl:
            ax.plot(x, [fl(A[(s['label'], w, met)]['value']) for w in wk], color=s['color'], lw=1.8, ls=s['ls'], marker='o', ms=3.5, label=s['name'])
        ax.plot(x, [dm[w][0 if met == 'rmse' else 1] for w in wk], color=ERA5_C, ls='--' if THREE else ':', lw=1.8, marker='o', ms=3, label='damped persistence')
        ax.set_xticks([1, 3, 5])
        ax.set_xlabel('lead (weeks)')
        ax.set_ylabel(yl)
        ax.set_title(hd, fontsize=13)
    axs[0].set_ylim(0, None)
    ax = axs[2]
    ns = len(sysl)
    wd = 0.8 / ns
    for j, s in enumerate(sysl):
        v = [fl(C[('tp24', 'all', s['label'])]['amp_ratio']), fl(C[('z500', 'all', s['label'])]['amp_ratio'])]
        kw = dict(hatch=s['hatch'], edgecolor='white', linewidth=0) if s['hatch'] else {}
        ax.bar(np.arange(2) + (j - (ns - 1) / 2) * wd, v, wd * 0.9, color=s['color'], **kw)
    ax.axhline(1, color=ERA5_C, lw=1, ls='--')
    ax.set_xticks([0, 1])
    ax.set_xticklabels(['rain', 'z500'])
    ax.set_ylim(0, 1.15)
    ax.set_yticks([0, 0.5, 1])
    ax.set_ylabel('forecast / ERA5\n(1 = right)')
    ax.set_xlabel('El Niño −\nLa Niña')
    ax.set_title('teleconnection\namplitude', fontsize=13)
    h, l_ = axs[0].get_legend_handles_labels()
    f.legend(h, l_, loc='upper center', ncol=2, bbox_to_anchor=(0.5, 1.0), handlelength=1.5 if THREE else 2.0, columnspacing=1.0)
    if not THREE:
        g = lambda a_, m: P[(f'{NL} - {a_}', 'w34', m)]  # noqa: E731
        f.text(0.5, 0.012, f"weeks 3–4, fixed − old / FuXi (paired): RMSE {g(OP, 'rmse')['grade']} / {g('FuXi-S2S', 'rmse')['grade']};\nchange skill {g(OP, 'tendency_acc')['grade']} / {g('FuXi-S2S', 'tendency_acc')['grade']}",
               ha='center', va='bottom', fontsize=12)
    save(f, 'C06' + SFX, 'enso_nino34_teleconnections')
    if THREE:
        return
    q = {m: {a_: P[(f'{NL} - {a_}', 'w34', m)] for a_ in (OP, 'FuXi-S2S')} for m in ('rmse', 'tendency_acc')}
    n = C[('tp24', 'all', NL)]
    cs = lambda fld, k: f"{fl(C[(fld, 'all', k)]['amp_ratio']):.2f} (pattern r {fl(C[(fld, 'all', k)]['pattern_corr']):.2f})"  # noqa: E731
    CAP['C06'] = (
        "ENSO: Niño-3.4 weekly SST anomaly RMSE and correlation of the change since the start (anomaly minus ERA5 init-day anomaly) with ERA5, 403 starts, 30-member mean, drift-corrected, vs damped persistence; "
        f"right: weeks 3–4 El Niño ({n['n_el_nino']}) − La Niña ({n['n_la_nina']}) composite amplitude / ERA5. "
        f"Weeks 3–4 RMSE fixed inputs {fl(A[(NL, 'w34', 'rmse')]['value']):.2f} / old inputs {fl(A[(OP, 'w34', 'rmse')]['value']):.2f} / FuXi {fl(A[('FuXi-S2S', 'w34', 'rmse')]['value']):.2f} K "
        f"(fixed − old {sg(fl(q['rmse'][OP]['diff']), 3)} K [{sg(fl(q['rmse'][OP]['ci_lo']), 3)}, {sg(fl(q['rmse'][OP]['ci_hi']), 3)}], {q['rmse'][OP]['grade']}; "
        f"fixed − FuXi {sg(fl(q['rmse']['FuXi-S2S']['diff']), 3)} [{sg(fl(q['rmse']['FuXi-S2S']['ci_lo']), 3)}, {sg(fl(q['rmse']['FuXi-S2S']['ci_hi']), 3)}], {q['rmse']['FuXi-S2S']['grade']}); "
        f"change-skill correlation {fl(A[(NL, 'w34', 'tendency_acc')]['value']):.2f} / {fl(A[(OP, 'w34', 'tendency_acc')]['value']):.2f} / {fl(A[('FuXi-S2S', 'w34', 'tendency_acc')]['value']):.2f} "
        f"(fixed − old {sg(fl(q['tendency_acc'][OP]['diff']))} [{sg(fl(q['tendency_acc'][OP]['ci_lo']))}, {sg(fl(q['tendency_acc'][OP]['ci_hi']))}], {q['tendency_acc'][OP]['grade']}; "
        f"fixed − FuXi {sg(fl(q['tendency_acc']['FuXi-S2S']['diff']))} [{sg(fl(q['tendency_acc']['FuXi-S2S']['ci_lo']))}, {sg(fl(q['tendency_acc']['FuXi-S2S']['ci_hi']))}], {q['tendency_acc']['FuXi-S2S']['grade']}); "
        f"week-1 RMSE {fl(A[(NL, 'w1', 'rmse')]['value']):.3f} / {fl(A[(OP, 'w1', 'rmse')]['value']):.3f} / {fl(A[('FuXi-S2S', 'w1', 'rmse')]['value']):.3f}; "
        f"rainfall (30°S–60°N) composite amplitude fixed / old / FuXi {cs('tp24', NL)} / {cs('tp24', OP)} / {cs('tp24', 'FuXi-S2S')}; z500 (20–90°N) {cs('z500', NL)} / {cs('z500', OP)} / {cs('z500', 'FuXi-S2S')} (noisy ERA5 composite, no CI) · "
        "exploratory · **No IFS entry:** the IFS reforecast archive has no SST · rows from `modes/v2b/helperC/enso/c06_nino34.csv`, `c06_nino34_pairs.csv`, `c06_enso_composites.csv`; damped persistence `modes/v2b/enso/perstart_nino34.csv` · "
        "old vs fixed inputs = whole baseline change, not the input fix alone")


RUN = {'C01': c01, 'C01c': c01c, 'C01b': c01b, 'C02': c02_all, 'C03': c03_bg_all, 'C03r': c03r_all, 'C04': c04, 'C06': c06}
ORDER = ['C01', 'C01c', 'C01b', 'C02', 'C02s', 'C03a', 'C03c', 'C03p', 'C03r', 'C04', 'C06']


def main(argv):
    V2.mark_colorbars()
    want = argv if argv and 'all' not in argv else list(RUN)
    for w in want:
        RUN[w]()
    bad, report = 0, {}
    for fid, (f, path) in V2.FIGS.items():
        errs, info = V2.check(fid, f, path)
        report[fid] = dict(file=path.name, px=info[:2], bytes=info[2], data_axes=info[3], colorbars=info[4], errors=errs)
        print(f'{fid:8s} {path.name:50s} {info[0]}x{info[1]} {info[2] / 1e3:6.0f} kB axes={info[3]} cbars={info[4]} ' + ('OK' if not errs else 'FAIL: ' + '; '.join(errs)), flush=True)
        bad += bool(errs)
    if not THREE:
        cp = OUT / 'captions_v6_C.md'
        old = {}
        if cp.exists():
            for ln in cp.read_text().splitlines():
                m = re.match(r'- \*\*(\S+)\*\*', ln)
                if m:
                    old[m.group(1).replace(SFX, '')] = ln
        for fid, txt in CAP.items():
            old[fid] = f'- **{fid}{SFX}** (`{V2.FIGS[fid + SFX][1].name}`): ' + txt
        hdr = ('# Captions v6, C set (modes, MJO, waves, ENSO), four systems: UC-S2S (fixed inputs) = `ucs2s_v2b`; UC-S2S (old inputs) = `ucs2s_plain`; FuXi-S2S; IFS reforecast (model version 2025, 11 members, 2019–24). '
               'Caveat: "old vs fixed inputs" = the whole baseline change (input fix + boundary-fix code 7ceed2a + independent per-start seeds), not the input fix alone. Paired on the starts common to all four systems, 11 members per system for ensemble means '
               '(UC-S2S and FuXi: 10 random 11-member draws; members 0–10 for member statistics; WK spectra members 0–9). Grades: robust = 95 % block-bootstrap CI excludes 0 and same sign in both halves of the common starts (date order); suggestive = CI only; noise. '
               'All exploratory. Producer: branch `bing-figs-v6-C`, `figures/bing_slides_v6_C.py` (base `bing_slides_v5_C.py`); tables `runs/bing/eval/v1.5/slides_v5/tables_C_oldnew/` and `slides_v6/tables_C/`.\n')
        cp.write_text(hdr + '\n'.join(old[k] for k in ORDER if k in old) + '\n')
        (V6 / 'logs_C' / 'checks_v6_C.json').write_text(json.dumps(report, indent=1, ensure_ascii=False))
    print('FAILED' if bad else 'ALL CHECKS PASSED', f'({len(V2.FIGS)} figures)')
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
