#!/usr/bin/env python
"""Slide figures v2, C set (modes, MJO, waves) for Bing's deck, following briefs/2026-11-12_aurora_bing-figures-v2.md.

Plots only from existing helper-C outputs (v1.5/helperC/{mjo,hov,waves,tele,enso}; modes/enso/perstart_nino34.csv for damped persistence);
nothing is recomputed and no input file is written. Every figure is 6.1 x 3.43 in at 300 dpi (1830 x 1029 px), text >= 12 pt, no title,
no footnote. Systems are taken from SYSTEMS in order and drawn only where the input files contain them, so an IFS entry (already listed,
#CC79A7) appears by itself once helper-C outputs carry an 'IFS' row / an 'ifs' key.

    python figures/earlier_sets/bing_slides_v2_C.py [all | C01 C01c C01b C02 C02s C03 C03s C03b C04 C06 | test]
"""
import sys as _sys, pathlib as _pl
_A = next(q for q in _pl.Path(__file__).resolve().parents if (q / 'aurora_eval').is_dir())
_sys.path[:0] = [str(_A)] + [str(_A / d) for d in ('scripts', 'figures', 'figures/earlier_sets', 'figures/archive')]
import os
import csv
import json
import re
import sys
from pathlib import Path

import numpy as np


R = Path(os.environ.get('AURORA_ROOT', '/lus/flare/projects/S2Storm/s2storm'))
V15 = R / 'runs' / 'bing' / 'eval' / 'v1.5'
HC = V15 / 'helperC'
OUT = V15 / 'slides_v2'
FIGSIZE, DPI = (6.1, 3.43), 300
ERA5_C = '#7a7a7a'

# ------------------------------------------------------------------------------------------------ systems (append-only; order = plot order)
SYSTEMS = [
    dict(key='ucs2s_sstanom', label='UC-S2S SST-anomaly', short='SST-anomaly', color='#D55E00'),
    dict(key='ucs2s_plain', label='UC-S2S plain', short='plain', color='#0072B2'),
    dict(key='fuxi', label='FuXi-S2S', short='FuXi', color='#000000'),
    dict(key='ifs', label='IFS', short='IFS', color='#CC79A7'),      # drawn only when its helper-C outputs exist
]
SYS_BY_KEY = {s['key']: s for s in SYSTEMS}
SYS_BY_LABEL = {s['label']: s for s in SYSTEMS}
# labels that are legitimately dimensionless / categorical (the test accepts them without a "(unit)")
NO_UNIT_OK = {'correlation with ERA5', 'El Niño − La Niña'}   # C06 right: categorical x (fields)

CAPTIONS = {}


def plt():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as p
    p.rcParams.update({'font.family': ['Open Sans', 'DejaVu Sans'], 'font.size': 12, 'axes.labelsize': 13, 'axes.titlesize': 13,
                       'xtick.labelsize': 12, 'ytick.labelsize': 12, 'legend.fontsize': 12, 'figure.facecolor': 'white',
                       'axes.facecolor': 'white', 'savefig.facecolor': 'white', 'axes.spines.top': False, 'axes.spines.right': False,
                       'legend.frameon': False, 'axes.titlepad': 4})
    return p


def rd(p):
    with open(p) as f:
        return list(csv.DictReader(f))


def fl(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return float('nan')


def present_labels(rows, col='system'):
    have = {r[col] for r in rows}
    return [s for s in SYSTEMS if s['label'] in have]


def save(f, fid, name):
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f'{fid}_{name}.png'
    f.savefig(path, dpi=DPI)
    FIGS[fid] = (f, path)
    return path


FIGS = {}


def dash(v):
    return f'{v:+.1f}'.replace('-', '−')


# ------------------------------------------------------------------------------------------------ C01 / C01c  MJO skill day by init state
def _c01(fid, name, groups, glab, seps):
    p = plt()
    rows = [r for r in rd(HC / 'mjo' / 'c01_skill_day_by_group.csv') if r['index'] == 'full']
    prs = {(r['group'], r['pair']): r for r in rd(HC / 'mjo' / 'c01_skill_day_pairs.csv') if r['index'] == 'full'}
    A = {(r['group'], r['system']): r for r in rows}
    sysl = present_labels(rows)
    f, ax = p.subplots(figsize=FIGSIZE)
    f.subplots_adjust(left=0.145, right=0.99, top=0.83, bottom=0.25)
    x = np.arange(len(groups), dtype=float)
    for s0 in seps:
        x[s0:] += 0.5
    ns = len(sysl)
    wd = 0.8 / ns
    for j, s in enumerate(sysl):
        for i, g in enumerate(groups):
            r = A[(g, s['label'])]
            v, lo, hi = fl(r['skill_day']), fl(r['ci_lo']), fl(r['ci_hi'])
            xx = x[i] + (j - (ns - 1) / 2) * wd
            ax.bar(xx, v, wd * 0.9, color=s['color'], label=s['label'] if i == 0 else None)
            ax.plot([xx, xx], [lo, hi], color='#9a9a9a' if s['key'] == 'fuxi' else '#333333', lw=1.3)
            if v >= 44.99:                                       # skill never fell to 0.5 within 45 days
                ax.text(xx, 45.6, '≥45', ha='center', va='bottom', fontsize=12)
    ax.set_xticks(x)
    ax.set_xticklabels([f'{a}\n{A[(g, sysl[0]["label"])]["n"]}' for a, g in zip(glab, groups)])
    ax.set_ylabel('MJO skill\n(days to COR = 0.5)')
    ax.set_xlabel('start group (number of starts)')
    ax.set_ylim(0, 50)
    ax.set_yticks([0, 10, 20, 30, 40])
    ax.set_xlim(x[0] - 0.55, x[-1] + 0.55)
    ax.legend(loc='lower center', bbox_to_anchor=(0.45, 1.0), ncol=min(ns, 3), handlelength=1.0, columnspacing=0.9, fontsize=12)
    return f, ax, A, prs, sysl


def c01():
    groups = ['all', 'DJF', 'MAM', 'JJA', 'SON', 'active', 'inactive']
    glab = ['all', 'DJF', 'MAM', 'JJA', 'SON', 'active', 'inactive']
    f, ax, A, P, sysl = _c01('C01', 'mjo_skill_season_activity', groups, glab, seps=[1, 5])
    save(f, 'C01', 'mjo_skill_season_activity')
    g = lambda grp, s: fl(A[(grp, s)]['skill_day'])  # noqa: E731
    pp = lambda grp, pr: P[(grp, pr)]  # noqa: E731
    sf, pf = 'UC-S2S SST-anomaly - FuXi-S2S', 'UC-S2S plain - FuXi-S2S'
    CAPTIONS['C01'] = (
        f"MJO skill (days until the bivariate RMM COR of the 30-member mean falls to 0.5) by season and by MJO activity at the start: all starts "
        f"SST-anomaly {g('all','UC-S2S SST-anomaly'):.1f} d, plain {g('all','UC-S2S plain'):.1f} d, FuXi {g('all','FuXi-S2S'):.1f} d "
        f"(SST-anomaly − FuXi {dash(fl(pp('all',sf)['diff']))} d, {pp('all',sf)['grade']}); the FuXi lead comes from inactive-MJO starts "
        f"({g('inactive','UC-S2S SST-anomaly'):.1f} vs {g('inactive','FuXi-S2S'):.1f} d, {dash(fl(pp('inactive',sf)['diff']))} d, {pp('inactive',sf)['grade']}) "
        f"and JJA ({g('JJA','UC-S2S SST-anomaly'):.1f} vs ≥ {g('JJA','FuXi-S2S'):.0f} d, {dash(fl(pp('JJA',sf)['diff']))} d, {pp('JJA',sf)['grade']}); "
        f"DJF {g('DJF','UC-S2S SST-anomaly'):.1f} vs {g('DJF','FuXi-S2S'):.1f} d ({pp('DJF',sf)['grade']}); active "
        f"{g('active','UC-S2S SST-anomaly'):.1f} vs {g('active','FuXi-S2S'):.1f} d ({dash(fl(pp('active',sf)['diff']))} d, {pp('active',sf)['grade']}); "
        f"SST-anomaly − plain {dash(fl(pp('all','UC-S2S SST-anomaly - UC-S2S plain')['diff']))} d ({pp('all','UC-S2S SST-anomaly - UC-S2S plain')['grade']}). "
        f"FuXi JJA is capped at 45 d (never falls to 0.5). Bars 95 % block-bootstrap CI · exploratory · "
        f"`v1.5/helperC/mjo/c01_skill_day_by_group.csv`, `c01_skill_day_pairs.csv`")


def c01c():
    groups = ['active', 'P8-1', 'P2-3', 'P4-5', 'P6-7']
    glab = ['all active', 'P8–1', 'P2–3', 'P4–5', 'P6–7']
    f, ax, A, P, sysl = _c01('C01c', 'mjo_skill_by_phase', groups, glab, seps=[1])
    ax.set_xlabel('MJO phase at start (number of starts)')
    save(f, 'C01c', 'mjo_skill_by_phase')
    sf = 'UC-S2S SST-anomaly - FuXi-S2S'
    parts = []
    for grp in ('P8-1', 'P2-3', 'P4-5', 'P6-7'):
        parts.append(f"{grp.replace('-', '–')} {fl(A[(grp,'UC-S2S SST-anomaly')]['skill_day']):.1f}/{fl(A[(grp,'UC-S2S plain')]['skill_day']):.1f}/"
                     f"{fl(A[(grp,'FuXi-S2S')]['skill_day']):.1f} d (SST-anomaly − FuXi {dash(fl(P[(grp,sf)]['diff']))}, {P[(grp,sf)]['grade']})")
    CAPTIONS['C01c'] = ("MJO skill (days to COR = 0.5) for active-MJO starts (ERA5 RMM amplitude ≥ 1) by phase at the start, SST-anomaly/plain/FuXi: "
                        + '; '.join(parts) + ". UC-S2S matches FuXi for Indian Ocean and Maritime Continent starts (P2–3, P4–5) and trails it after P6–7. "
                        "Phases use the provisional fixed 37.5° EOF rotation · exploratory · `v1.5/helperC/mjo/c01_skill_day_by_group.csv`, `c01_skill_day_pairs.csv`")


# ------------------------------------------------------------------------------------------------ C01b  amplitude / phase error
def c01b():
    p = plt()
    rows = [r for r in rd(HC / 'mjo' / 'c01_amp_phase_by_lead.csv') if r['group'] == 'active']
    sysl = present_labels(rows)
    f, axs = p.subplots(1, 2, figsize=FIGSIZE)
    f.subplots_adjust(left=0.135, right=0.99, top=0.83, bottom=0.17, wspace=0.45)
    for s in sysl:
        rr = [r for r in rows if r['system'] == s['label']]
        L = np.array([int(r['lead']) for r in rr])
        for ax, k, lo, hi in ((axs[0], 'amp_ratio_members_raw', 'amp_ratio_lo', 'amp_ratio_hi'),
                              (axs[1], 'phase_err_members_raw', 'phase_err_mem_lo', 'phase_err_mem_hi')):
            ax.plot(L, [fl(r[k]) for r in rr], color=s['color'], lw=2, label=s['label'])
            ax.fill_between(L, [fl(r[lo]) for r in rr], [fl(r[hi]) for r in rr], color=s['color'], alpha=0.15, lw=0)
    axs[0].axhline(1, color=ERA5_C, lw=1, ls='--')
    axs[1].axhline(0, color=ERA5_C, lw=1, ls='--')
    axs[0].set_ylabel('MJO amplitude / ERA5\n(1 = right)')
    axs[1].set_ylabel('MJO phase error\n(degrees; < 0 = too slow)')
    for ax in axs:
        ax.set_xlabel('lead (days)')
        ax.set_xlim(1, 45)
        ax.set_xticks([1, 10, 20, 30, 40])
    h, l_ = axs[0].get_legend_handles_labels()
    f.legend(h, l_, loc='upper center', ncol=min(len(sysl), 3), bbox_to_anchor=(0.53, 1.0), handlelength=1.2, columnspacing=0.9)
    save(f, 'C01b', 'mjo_amp_phase_error')
    A = {(r['system'], int(r['lead'])): r for r in rows}
    CAPTIONS['C01b'] = (
        f"MJO amplitude and phase of individual members vs ERA5, starts with an active MJO (n = {A[('UC-S2S SST-anomaly', 7)]['n']}), raw members: "
        f"amplitude ratio at day 7 {fl(A[('UC-S2S SST-anomaly',7)]['amp_ratio_members_raw']):.2f}/{fl(A[('UC-S2S plain',7)]['amp_ratio_members_raw']):.2f} "
        f"(FuXi {fl(A[('FuXi-S2S',7)]['amp_ratio_members_raw']):.2f}); phase error at day 28 {fl(A[('UC-S2S SST-anomaly',28)]['phase_err_members_raw']):+.1f}° "
        f"[{fl(A[('UC-S2S SST-anomaly',28)]['phase_err_mem_lo']):+.1f}, {fl(A[('UC-S2S SST-anomaly',28)]['phase_err_mem_hi']):+.1f}] / "
        f"{fl(A[('UC-S2S plain',28)]['phase_err_members_raw']):+.1f}° (FuXi {fl(A[('FuXi-S2S',28)]['phase_err_members_raw']):+.1f}°): UC-S2S MJO too weak early "
        f"and too slow (CI excludes 0 for UC-S2S; grades not computed for this curve). Shading 95 % block-bootstrap CI; phases provisional (37.5° rotation) "
        f"· exploratory · `v1.5/helperC/mjo/c01_amp_phase_by_lead.csv` (group=active)")


# ------------------------------------------------------------------------------------------------ C02 / C02s  MJO Hovmöller
C02_SYSTEMS = ['ucs2s_sstanom', 'fuxi', 'ifs']     # ERA5 first, then these when present


def c02(group='P4-5', fid='C02', name='mjo_hovmoller_P4-5'):
    p = plt()
    Z = np.load(HC / 'hov' / 'c02_hov_composites.npz')
    sc = rd(HC / 'hov' / 'c02_hov_scores.csv')
    lon, leads = Z['lon'], Z['leads']
    reg = (lon >= 40) & (lon <= 220)
    cols = [('ERA5', 'era5_00z', ERA5_C)] + [(SYS_BY_KEY[k]['label'], k, SYS_BY_KEY[k]['color']) for k in C02_SYSTEMS
                                             if f'{group}_olr_{k}' in Z.files]
    nc = len(cols)
    f, axs = p.subplots(1, nc, figsize=FIGSIZE, sharey=True)
    f.subplots_adjust(left=0.105, right=0.80, top=0.87, bottom=0.17, wspace=0.09)
    lev = np.arange(-20, 21, 4)
    for c, (lab, key, col) in enumerate(cols):
        ax = axs[c]
        o = Z[f'{group}_olr_{key}'][:, reg]
        cf = ax.contourf(lon[reg], leads, o, levels=lev, cmap='RdBu_r', extend='both')
        ax.axvspan(100, 150, color='#555555', alpha=0.22, lw=0, zorder=3)
        ax.text(125, 0.6, 'Maritime Continent', rotation=90, ha='center', va='bottom', fontsize=12, color='k', zorder=4)
        ax.set_ylim(0, 28)
        ax.set_xlim(40, 220)
        ax.set_xticks([60, 120, 180])
        ax.set_yticks([0, 7, 14, 21, 28])
        ax.set_xlabel('longitude (°E)')
        hdr = lab if lab != 'UC-S2S SST-anomaly' else 'UC-S2S\nSST-anomaly'
        ax.set_title(hdr, fontsize=13, color='k', loc='center')
        if c == 0:
            ax.set_ylabel('lead (days)')
            ax.annotate('', xy=(212, 13), xytext=(141, 2), arrowprops=dict(arrowstyle='-|>', color='k', lw=2, mutation_scale=16), zorder=5)
            ax.text(217, 22.5, 'eastward\npropagation', ha='right', va='center', fontsize=12, zorder=5,
                    bbox=dict(boxstyle='round,pad=0.15', fc='white', ec='none', alpha=0.85))
    cax = f.add_axes([0.83, 0.17, 0.022, 0.70])
    cb = f.colorbar(cf, cax=cax, ticks=[-20, -10, 0, 10, 20])
    cb.set_label('OLR anomaly (W m⁻²)\nblue = more convection', fontsize=13)
    save(f, fid, name)
    S = {(x['group'], x['system'], x['window']): x for x in sc if x['field'] == 'olr'}
    n = next(x['n'] for x in sc if x['group'] == group)
    return cols, S, n


def c02_all():
    pr = {(x['system'], x['group']): x for x in rd(HC / 'hov' / 'c02_propagation.csv')}
    mc = {x['system']: x for x in rd(HC / 'hov' / 'c02_propagation.csv') if x['group'].startswith('MC')}
    for grp, fid, nm in (('P4-5', 'C02', 'mjo_hovmoller_P4-5'), ('P2-3', 'C02s', 'mjo_hovmoller_P2-3')):
        cols, S, n = c02(grp, fid, nm)
        g = grp.replace('-', '–')
        sysl = [c[0] for c in cols[1:]]
        rr = '; '.join(f"{s} {fl(S[(grp, s, 'w1-4')]['pattern_corr']):.2f} (week 4 {fl(S[(grp, s, 'w4')]['pattern_corr']):.2f})" for s in sysl)
        sp = '; '.join(f"{s} {fl(pr[(s, grp)]['speed_members_deg_per_day']):.1f} vs ERA5 {fl(pr[(s, grp)]['speed_obs_deg_per_day']):.1f} °/day "
                       f"({pr[(s, grp)]['grade']})" for s in sysl)
        extra = ''
        if grp == 'P4-5':
            extra = (f" Across all active starts the RMM phase speed (days 1–20) is {fl(pr[('UC-S2S SST-anomaly','active')]['speed_members_deg_per_day']):.1f} "
                     f"(SST-anomaly), {fl(pr[('UC-S2S plain','active')]['speed_members_deg_per_day']):.1f} (plain), "
                     f"{fl(pr[('FuXi-S2S','active')]['speed_members_deg_per_day']):.1f} (FuXi) vs ERA5 {fl(pr[('UC-S2S SST-anomaly','active')]['speed_obs_deg_per_day']):.1f} °/day "
                     f"({pr[('UC-S2S SST-anomaly','active')]['grade']} / {pr[('UC-S2S plain','active')]['grade']} / {pr[('FuXi-S2S','active')]['grade']}); P3–4 starts "
                     f"reaching P6–7 by day 20: {100*fl(mc['UC-S2S SST-anomaly']['speed_members_deg_per_day']):.0f} % / {100*fl(mc['UC-S2S plain']['speed_members_deg_per_day']):.0f} % "
                     f"of UC-S2S members, {100*fl(mc['FuXi-S2S']['speed_members_deg_per_day']):.0f} % FuXi, {100*fl(mc['UC-S2S SST-anomaly']['speed_obs_deg_per_day']):.0f} % ERA5 "
                     f"({mc['UC-S2S SST-anomaly']['grade']} / {mc['UC-S2S plain']['grade']} / {mc['FuXi-S2S']['grade']}).")
        CAPTIONS[fid] = (
            f"Hovmöller of 15°S–15°N OLR anomaly (RMM-input anomaly, 30-member mean, drift-corrected) after active-MJO starts in phase {g} (n = {n}), leads 0–28 d, "
            f"ERA5 vs {', '.join(sysl)}; shaded 100–150°E = Maritime Continent; ERA5 panel = 00 UTC samples (the UC-S2S reference; FuXi's r and speeds use "
            f"ERA5 daily means, as in `c02_meta.json`). Pattern r with ERA5 (40–220°E, days 1–28): {rr}. RMM phase speed days 1–20, "
            f"{g} starts: {sp}.{extra} Phases provisional (37.5° rotation) · exploratory · `v1.5/helperC/hov/c02_hov_composites.npz`, "
            f"`c02_hov_scores.csv`, `c02_propagation.csv`")


# ------------------------------------------------------------------------------------------------ C03 / C03s  WK spectra ratio
C03_MAIN = ['ucs2s_sstanom', 'fuxi']
C03_APPX = ['ucs2s_plain', 'ifs']


def _sm(P):
    Q = P.copy()
    Q[:, 1:-1] = 0.25 * P[:, :-2] + 0.5 * P[:, 1:-1] + 0.25 * P[:, 2:]
    R_ = Q.copy()
    R_[1:-1] = 0.25 * Q[:-2] + 0.5 * Q[1:-1] + 0.25 * Q[2:]
    return R_


def c03(keys, fid, name, var='olr'):
    from aurora_eval import bing_waves as Wv
    p = plt()
    keys = [k for k in keys if (HC / 'waves' / f'{k}.npz').exists()]
    nc = len(keys)
    f, axs = p.subplots(2, nc, figsize=FIGSIZE, sharex=True, sharey=True, squeeze=False)
    f.subplots_adjust(left=0.13, right=0.80, top=0.92, bottom=0.17, wspace=0.08, hspace=0.12)
    lev = np.linspace(-1, 1, 11)
    for c, k in enumerate(keys):
        Z = np.load(HC / 'waves' / f'{k}.npz')
        freq, ks = Z['freq'], Z['ks']
        sel = (ks >= -15) & (ks <= 15)
        for r, comp in enumerate(('sym', 'anti')):
            ax = axs[r, c]
            ratio = np.log2(_sm(Z[f'spec_{var}_f_{comp}']) / _sm(Z[f'spec_{var}_o_{comp}']))
            cf = ax.contourf(ks[sel], freq[1:], ratio[1:][:, sel], levels=lev, cmap='RdBu_r', extend='both')
            kc = np.linspace(-15, 15, 301)
            if comp == 'sym':
                kp, kn = kc[kc > 0], kc[kc < 0]
                for h in (12, 50):
                    ax.plot(kp, Wv.disp_freq(kp, h, 'kelvin'), color='k', lw=1)
                    ax.plot(kn, Wv.disp_freq(kn, h, 'er'), color='k', lw=1)
                ax.text(11.5, 0.12, 'Kelvin', fontsize=12, ha='center', va='center', bbox=dict(boxstyle='round,pad=0.1', fc='white', ec='none', alpha=0.8))
                ax.text(-10.5, 0.13, 'ER', fontsize=12, ha='center', va='center', bbox=dict(boxstyle='round,pad=0.1', fc='white', ec='none', alpha=0.8))
            else:
                for h in (12, 50):
                    ax.plot(kc, Wv.disp_freq(kc, h, 'mrg'), color='k', lw=1)
                ax.text(-9.5, 0.30, 'MRG', fontsize=12, ha='center', va='center', bbox=dict(boxstyle='round,pad=0.1', fc='white', ec='none', alpha=0.8))
            ax.axvline(0, color=ERA5_C, lw=0.6)
            ax.set_ylim(freq[1], 0.5)
            ax.set_xlim(-15, 15)
            ax.set_xticks([-10, 0, 10])
            ax.set_yticks([0.1, 0.3, 0.5])
            if r == 0:
                ax.set_title(SYS_BY_KEY[k]['label'], fontsize=13)
            ax.text(0.03, 0.95, 'symmetric' if comp == 'sym' else 'antisymmetric', transform=ax.transAxes, ha='left', va='top', fontsize=12,
                    bbox=dict(boxstyle='round,pad=0.12', fc='white', ec='none', alpha=0.85))
    f.supxlabel('zonal wavenumber (eastward > 0)', fontsize=13, x=0.465, y=0.01)
    f.supylabel('frequency (cycles/day)', fontsize=13, x=0.01)
    cax = f.add_axes([0.83, 0.17, 0.022, 0.75])
    cb = f.colorbar(cf, cax=cax, ticks=[-1, -0.5, 0, 0.5, 1])
    cb.ax.set_yticklabels(['0.5', '0.71', '1', '1.41', '2'])
    cb.set_label('forecast / ERA5 power\n(1 = right)', fontsize=13)
    save(f, fid, name)
    return keys


def c03_all():
    sr = {(r['system'], r['field'], r['band']): r for r in rd(HC / 'waves' / 'c03_spectral_band_ratio.csv')}
    sb = {(r['system'], r['field'], r['subband']): fl(r['power_ratio']) for r in rd(HC / 'waves' / 'c03_spectral_subbands.csv')}
    hs, kc = 'periods < 3 d, |k| <= 15 (sym)', 'Kelvin core: k 2-8, periods 4-10 d, h 8-90 m (sym)'
    bl = {'mjo': 'MJO', 'kelvin': 'Kelvin', 'er': 'ER', 'mrg': 'MRG'}
    for keys, fid, nm in ((C03_MAIN, 'C03', 'wk_spectra_ratio_olr'), (C03_APPX, 'C03s', 'wk_spectra_ratio_olr_plain')):
        ks = c03(keys, fid, nm)
        labs = [SYS_BY_KEY[k]['label'] for k in ks]
        band = '; '.join(f"{bl[b]} " + ' / '.join(f"{fl(sr[(l_, 'olr', b)]['spectral_power_ratio_d1_45']):.2f} ({sr[(l_, 'olr', b)]['grade_vs_1']})" for l_ in labs)
                         for b in ('kelvin', 'er', 'mrg', 'mjo'))
        CAPTIONS[fid] = (
            f"Wheeler–Kiladis space–time power of 15°S–15°N OLR, forecast / ERA5 (same 45-day windows; days 1–45, 10 members, drift-corrected), symmetric "
            f"(Kelvin, ER) and antisymmetric (MRG) parts, {', '.join(labs)}; black: dispersion curves h = 12 and 50 m. Band power ratios "
            f"({' / '.join(labs)}; grade vs 1): {band}. Periods < 3 d: " + ' / '.join(f"×{sb[(l_, 'olr', hs)]:.2f}" for l_ in labs) +
            f"; Kelvin core (k 2–8, 4–10 d): " + ' / '.join(f"{sb[(l_, 'olr', kc)]:.2f}" for l_ in labs) +
            " (sub-band ratios from mean spectra, no CI). The UC-S2S high-frequency OLR excess may partly be the OLR averaging definition (open) · exploratory · "
            "`v1.5/helperC/waves/<system>.npz`, `c03_spectral_band_ratio.csv`, `c03_spectral_subbands.csv`")


# ------------------------------------------------------------------------------------------------ C03b  band variance by lead (OLR)
def c03b():
    p = plt()
    rows = [r for r in rd(HC / 'waves' / 'c03_filtered_by_lead.csv') if r['field'] == 'olr' and r['metric'] == 'var_ratio']
    sysl = present_labels(rows)
    A = {(r['system'], r['band'], r['window']): r for r in rows}
    wins = ['days 1–15', 'days 16–30', 'days 31–45']
    f, axs = p.subplots(2, 2, figsize=FIGSIZE, sharex=True)
    f.subplots_adjust(left=0.15, right=0.99, top=0.86, bottom=0.17, wspace=0.25, hspace=0.32)
    x = np.arange(3)
    ns = len(sysl)
    bl = {'mjo': 'MJO', 'kelvin': 'Kelvin', 'er': 'ER', 'mrg': 'MRG'}
    for ax, b in zip(axs.ravel(), ('mjo', 'kelvin', 'er', 'mrg')):
        for j, s in enumerate(sysl):
            v = np.array([fl(A[(s['label'], b, w)]['value']) for w in wins])
            lo = np.array([fl(A[(s['label'], b, w)]['ci_lo']) for w in wins])
            hi = np.array([fl(A[(s['label'], b, w)]['ci_hi']) for w in wins])
            ax.errorbar(x + (j - (ns - 1) / 2) * 0.14, v, yerr=[v - lo, hi - v], color=s['color'], marker='o', ms=5, lw=1.8, label=s['label'])
        ax.axhline(1, color=ERA5_C, lw=1, ls='--')
        ax.text(0.03, 0.93, bl[b], transform=ax.transAxes, fontsize=13, va='top', ha='left')
        ax.set_xticks(x)
        ax.set_xticklabels(['1–15', '16–30', '31–45'])
        ax.set_ylim(0.6, 1.25)
        ax.set_yticks([0.7, 1.0, 1.2])
    for ax in axs[1]:
        ax.set_xlabel('lead (days)')
    f.supylabel('OLR wave variance / ERA5 (1 = right)', fontsize=13, x=0.01)
    h, l_ = axs[0, 0].get_legend_handles_labels()
    f.legend(h, l_, loc='upper center', ncol=min(ns, 3), bbox_to_anchor=(0.56, 1.0), handlelength=1.2, columnspacing=0.9)
    save(f, 'C03b', 'wave_band_variance_by_lead')
    parts = []
    for b in ('mjo', 'kelvin', 'er', 'mrg'):
        parts.append(f"{bl[b]} " + '; '.join(f"{s['short']} " + '/'.join(f"{fl(A[(s['label'], b, w)]['value']):.2f}" for w in wins) for s in sysl))
    CAPTIONS['C03b'] = ("Variance of WK-filtered 15°S–15°N OLR by lead window (days 1–15 / 16–30 / 31–45), forecast members / ERA5 with the same edge "
                        "treatment; " + ' · '.join(parts) + f". UC-S2S ER ({A[('UC-S2S SST-anomaly','er','days 31–45')]['grade_vs_1']}) and MRG "
                        f"({A[('UC-S2S SST-anomaly','mrg','days 31–45')]['grade_vs_1']}) variance decays with lead; FuXi stays flat. Bars 95 % block-bootstrap CI "
                        "(u850 version not redrawn; see v1 C03b) · exploratory · `v1.5/helperC/waves/c03_filtered_by_lead.csv`")


# ------------------------------------------------------------------------------------------------ C04  teleconnection indices
def c04(group='DJF'):
    p = plt()
    rows = [r for r in rd(HC / 'tele' / 'c04_tele_cor.csv') if r['group'] == group]
    sysl = present_labels(rows)
    A = {(r['index'], r['system'], r['window']): r for r in rows}
    wk = ['w1', 'w2', 'w3', 'w4', 'w5', 'w6']
    x = np.arange(1, 7)
    f, axs = p.subplots(1, 4, figsize=FIGSIZE, sharey=True)
    f.subplots_adjust(left=0.115, right=0.99, top=0.79, bottom=0.17, wspace=0.1)
    lines = [(s['label'], s['label'], s['color'], '-') for s in sysl][:3] + [('persistence_00z', 'ERA5 persistence', ERA5_C, '--')]
    for ax, k in zip(axs, ['nao', 'pna', 'ao', 'sam']):
        for key, lab, col, ls in lines:
            v = [fl(A[(k, key, w)]['value']) for w in wk]
            ax.plot(x, v, color=col, ls=ls, lw=1.8, marker='o', ms=3.5, label=lab)
        ax.axhline(0.5, color=ERA5_C, lw=1, ls=':')
        ax.text(0.97, 0.47, k.upper(), transform=ax.transAxes, ha='right', va='bottom', fontsize=13)
        ax.set_xticks([1, 3, 5])
        ax.set_xlim(0.6, 6.4)
        ax.set_ylim(-0.2, 1.02)
        ax.set_xlabel('lead (weeks)')
    axs[0].text(6.3, 0.53, '0.5', ha='right', va='bottom', fontsize=12, color='#555555')
    axs[0].set_ylabel('correlation with ERA5')
    h, l_ = axs[0].get_legend_handles_labels()
    f.legend(h, l_, loc='upper center', ncol=2, bbox_to_anchor=(0.55, 1.0), handlelength=1.5, columnspacing=1.0)
    save(f, 'C04', f'tele_indices_{group}')
    pr = {(r['index'], r['window'], r['pair']): r for r in rd(HC / 'tele' / 'c04_tele_pairs.csv') if r['group'] == group}
    sd = lambda k, s: fl(A[(k, s, 'skill_day')]['value'])  # noqa: E731
    w3 = lambda k, s: fl(A[(k, s, 'w3')]['value'])  # noqa: E731
    CAPTIONS['C04'] = (
        f"Correlation of weekly NAO, PNA, AO and SAM indices with ERA5, {group} starts (n = {A[('nao', 'UC-S2S SST-anomaly', 'w1')]['n']}), 30-member mean, "
        f"drift-corrected, vs ERA5 persistence. Week 3: " + '; '.join(
            f"{k.upper()} {w3(k,'UC-S2S SST-anomaly'):.2f}/{w3(k,'UC-S2S plain'):.2f}/{w3(k,'FuXi-S2S'):.2f}/{w3(k,'persistence_00z'):.2f}" for k in ('nao', 'pna', 'ao', 'sam'))
        + " (SST-anomaly/plain/FuXi/persistence). Lead where COR falls to 0.5 (days): " + '; '.join(
            f"{k.upper()} {sd(k,'UC-S2S SST-anomaly'):.0f}/{sd(k,'UC-S2S plain'):.0f}/{sd(k,'FuXi-S2S'):.0f}" for k in ('nao', 'pna', 'ao', 'sam'))
        + ". Week 3 SST-anomaly − persistence: " + ', '.join(f"{k.upper()} {pr[(k,'w3','UC-S2S SST-anomaly - persistence_00z')]['grade']}" for k in ('nao', 'pna', 'ao', 'sam'))
        + "; SST-anomaly − FuXi: " + ', '.join(f"{k.upper()} {pr[(k,'w3','UC-S2S SST-anomaly - FuXi-S2S')]['grade']}" for k in ('nao', 'pna', 'ao', 'sam'))
        + ". NAO/PNA/AO reference test vs CPC failed on all months (DJF r 0.88/0.88/0.91) · exploratory · `v1.5/helperC/tele/c04_tele_cor.csv`, `c04_tele_pairs.csv`")


# ------------------------------------------------------------------------------------------------ C06  ENSO
def c06():
    import helperc_figs as HF                                        # read-only helper: damped persistence from modes/enso/perstart_nino34.csv
    p = plt()
    rows = rd(HC / 'enso' / 'c06_nino34.csv')
    sysl = present_labels(rows)
    A = {(r['system'], r['window'], r['metric']): r for r in rows}
    P = {(r['pair'], r['window'], r['metric']): r for r in rd(HC / 'enso' / 'c06_nino34_pairs.csv')}
    C = {(r['field'], r['group'], r['system']): r for r in rd(HC / 'enso' / 'c06_enso_composites.csv')}
    dm = HF._damped_from_modes()
    wk = ['w1', 'w2', 'w3', 'w4', 'w5', 'w6']
    x = np.arange(1, 7)
    f, axs = p.subplots(1, 3, figsize=FIGSIZE)
    f.subplots_adjust(left=0.095, right=0.995, top=0.70, bottom=0.235, wspace=0.66)
    for ax, met, yl, hd in ((axs[0], 'rmse', 'RMSE (K)', 'Niño-3.4 error'), (axs[1], 'tendency_acc', 'correlation with ERA5',
                                                                              'Niño-3.4 change skill')):
        for s in sysl[:3]:
            ax.plot(x, [fl(A[(s['label'], w, met)]['value']) for w in wk], color=s['color'], lw=1.8, marker='o', ms=3.5, label=s['label'])
        ax.plot(x, [dm[w][0 if met == 'rmse' else 1] for w in wk], color=ERA5_C, ls='--', lw=1.8, marker='o', ms=3, label='damped persistence')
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
        ax.bar(np.arange(2) + (j - (ns - 1) / 2) * wd, v, wd * 0.9, color=s['color'])
    ax.axhline(1, color=ERA5_C, lw=1, ls='--')
    ax.set_xticks([0, 1])
    ax.set_xticklabels(['rain', 'z500'])
    ax.set_ylim(0, 1.15)
    ax.set_yticks([0, 0.5, 1])
    ax.set_ylabel('forecast / ERA5\n(1 = right)')
    ax.set_xlabel('El Niño −\nLa Niña')
    ax.set_title('teleconnection\namplitude', fontsize=13)
    h, l_ = axs[0].get_legend_handles_labels()
    f.legend(h, l_, loc='upper center', ncol=2, bbox_to_anchor=(0.5, 1.0), handlelength=1.5, columnspacing=1.0)
    save(f, 'C06', 'enso_nino34_teleconnections')
    q, q2 = P[('UC-S2S SST-anomaly - UC-S2S plain', 'w34', 'rmse')], P[('UC-S2S SST-anomaly - UC-S2S plain', 'w34', 'tendency_acc')]
    n = C[('tp24', 'all', 'UC-S2S SST-anomaly')]
    CAPTIONS['C06'] = (
        f"ENSO: Niño-3.4 weekly SST-anomaly RMSE and correlation of the change since the start (anomaly minus ERA5 init-day anomaly) with ERA5, 403 starts, "
        f"30-member mean, drift-corrected, vs damped persistence; right: weeks 3–4 El Niño ({n['n_el_nino']}) − La Niña ({n['n_la_nina']}) composite amplitude / ERA5. "
        f"Weeks 3–4 RMSE {fl(A[('UC-S2S SST-anomaly','w34','rmse')]['value']):.2f}/{fl(A[('UC-S2S plain','w34','rmse')]['value']):.2f}/{fl(A[('FuXi-S2S','w34','rmse')]['value']):.2f} K "
        f"(SST-anomaly/plain/FuXi; SST-anomaly − plain {fl(q['diff']):+.3f} K, {q['grade']}); change-skill correlation "
        f"{fl(A[('UC-S2S SST-anomaly','w34','tendency_acc')]['value']):.2f}/{fl(A[('UC-S2S plain','w34','tendency_acc')]['value']):.2f}/{fl(A[('FuXi-S2S','w34','tendency_acc')]['value']):.2f} "
        f"(SST-anomaly − plain {fl(q2['diff']):+.2f}, {q2['grade']}); rainfall (30°S–60°N) amplitude "
        f"{fl(C[('tp24','all','UC-S2S SST-anomaly')]['amp_ratio']):.2f}/{fl(C[('tp24','all','UC-S2S plain')]['amp_ratio']):.2f}/{fl(C[('tp24','all','FuXi-S2S')]['amp_ratio']):.2f} "
        f"(pattern r {fl(C[('tp24','all','UC-S2S SST-anomaly')]['pattern_corr']):.2f}/{fl(C[('tp24','all','UC-S2S plain')]['pattern_corr']):.2f}/"
        f"{fl(C[('tp24','all','FuXi-S2S')]['pattern_corr']):.2f}); z500 (20–90°N) amplitude {fl(C[('z500','all','UC-S2S SST-anomaly')]['amp_ratio']):.2f}/"
        f"{fl(C[('z500','all','UC-S2S plain')]['amp_ratio']):.2f}/{fl(C[('z500','all','FuXi-S2S')]['amp_ratio']):.2f} (pattern r ≈ 0.3, noisy ERA5 composite; amplitudes no CI) · "
        f"exploratory · `v1.5/helperC/enso/c06_nino34.csv`, `c06_nino34_pairs.csv`, `c06_enso_composites.csv`; damped persistence `modes/enso/perstart_nino34.csv`")


# ------------------------------------------------------------------------------------------------ test (blocking)
UNIT_RE = re.compile(r'\(.+\)')


def check(fid, f, path):
    import matplotlib.text as mt
    from PIL import Image
    errs = []
    f.canvas.draw()
    cbar_axes = set()
    for ax in f.axes:
        if getattr(ax, '_colorbar', None) is not None or ax.get_label() == '<colorbar>':
            cbar_axes.add(ax)
    for ax in f.axes:
        if ax in cbar_axes:
            continue
        # colorbar detection fallback: axes that host a colorbar have no lines/collections drawn by us and carry a 'colorbar' attribute
        if hasattr(ax, '_colorbar_info') or ax.get_navigate() is False:
            pass
    sx = f._supxlabel.get_text() if getattr(f, '_supxlabel', None) else ''
    sy = f._supylabel.get_text() if getattr(f, '_supylabel', None) else ''
    data_axes = [ax for ax in f.axes if ax not in cbar_axes]
    for i, ax in enumerate(data_axes):
        xl = ax.get_xlabel() or sx
        yl = ax.get_ylabel() or sy
        if not yl:   # shared y within a row: the labelled neighbour covers it
            yl = next((a.get_ylabel() for a in data_axes if a is not ax and ax.get_shared_y_axes().joined(ax, a) and a.get_ylabel()), '')
        if not xl:
            xl = next((a.get_xlabel() for a in data_axes if a is not ax and ax.get_shared_x_axes().joined(ax, a) and a.get_xlabel()), '')
        for nm, lab in (('xlabel', xl), ('ylabel', yl)):
            flat = lab.replace('\n', ' ')
            if not flat.strip():
                errs.append(f'axes {i}: empty {nm}')
            elif not UNIT_RE.search(flat) and flat not in NO_UNIT_OK:
                errs.append(f'axes {i}: {nm} without units: {flat!r}')
    for ax in cbar_axes:
        lab = ax.get_ylabel() or ax.get_xlabel()
        if not lab.strip():
            errs.append('colorbar without label')
    for t in f.findobj(mt.Text):
        if t.get_visible() and t.get_text().strip() and t.get_fontsize() < 12 - 1e-6:
            errs.append(f'text {t.get_text()[:30]!r} fontsize {t.get_fontsize():.1f} < 12')
    if f.get_suptitle():
        errs.append('suptitle present')
    w, h = Image.open(path).size
    if abs(w - 1830) > 2 or abs(h - 1029) > 2:
        errs.append(f'png size {w}x{h}')
    sz = path.stat().st_size
    if sz >= 1_000_000:
        errs.append(f'png {sz} bytes >= 1 MB')
    return errs, (w, h, sz, len(data_axes), len(cbar_axes))


def mark_colorbars():
    """tag colorbar axes so check() can tell them apart (matplotlib keeps a reference on the Colorbar object)."""
    import matplotlib.colorbar as mcb
    orig = mcb.Colorbar.__init__

    def init(self, ax, *a, **k):
        orig(self, ax, *a, **k)
        ax._colorbar = self
    mcb.Colorbar.__init__ = init


ORDER = ['C01', 'C01c', 'C01b', 'C02', 'C03', 'C03b', 'C04', 'C06']
RUN = {'C01': c01, 'C01c': c01c, 'C01b': c01b, 'C02': c02_all, 'C02s': c02_all, 'C03': c03_all, 'C03s': c03_all, 'C03b': c03b, 'C04': c04, 'C06': c06}


def main(argv):
    mark_colorbars()
    want = argv or ['all']
    if 'all' in want:
        want = list(dict.fromkeys(ORDER))
    done = set()
    for w in want:
        fn = RUN[w]
        if fn in done:
            continue
        fn()
        done.add(fn)
    bad = 0
    report = {}
    for fid, (f, path) in FIGS.items():
        errs, info = check(fid, f, path)
        report[fid] = dict(file=path.name, px=info[:2], bytes=info[2], data_axes=info[3], colorbars=info[4], errors=errs)
        print(f'{fid:5s} {path.name:45s} {info[0]}x{info[1]} {info[2] / 1e3:6.0f} kB axes={info[3]} cbars={info[4]} '
              + ('OK' if not errs else 'FAIL: ' + '; '.join(errs)))
        bad += bool(errs)
    if CAPTIONS:
        cp = OUT / 'captions_v2_C.md'
        old = {}
        if cp.exists():
            for ln in cp.read_text().splitlines():
                m = re.match(r'- \*\*(\S+)\*\*', ln)
                if m:
                    old[m.group(1)] = ln
        files = {fid: FIGS[fid][1].name for fid in FIGS}
        for fid, txt in CAPTIONS.items():
            old[fid] = f'- **{fid}** (`{files[fid]}`): {txt}'
        order = ['C01', 'C01c', 'C01b', 'C02', 'C02s', 'C03', 'C03s', 'C03b', 'C04', 'C06']
        hdr = ('# Captions v2, C set (modes, MJO, waves) — one line per figure: what it shows · key numbers with grades · source files under '
               '`runs/bing/eval/v1.5/` (and `runs/bing/eval/modes/`). All exploratory (none is a pre-registered row). Grades: robust = 95 % '
               'block-bootstrap CI excludes 0 and same sign in 2019–24 and 2025–26; suggestive = CI only; noise. IFS: not yet in (slot reserved). '
               'Producer: s2storm branch `bing-figs-v2-C`, `figures/earlier_sets/bing_slides_v2_C.py`. C07 dropped (brief).\n')
        cp.write_text(hdr + '\n'.join(old[k] for k in order if k in old) + '\n')
    (OUT / 'test_v2_C.json').write_text(json.dumps(report, indent=1, ensure_ascii=False))
    print('FAILED' if bad else 'ALL CHECKS PASSED', f'({len(FIGS)} figures)')
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
