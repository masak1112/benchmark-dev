#!/usr/bin/env python
"""v5 copy of bing_slides_v4_C.py (baseline v2b): the system drawn as "UC-S2S" is NEW (env AURORA_NEW, default ucs2s_v2b; blocking test ucs2s_plain), tables from CFG.TABLES (slides_v5/tables_C).
v4: UC-S2S SST-anomaly dropped (UC-S2S plain shown as "UC-S2S").
Original docstring: Slide figures v3, C set (modes, MJO, waves) with the IFS reforecast, following briefs/2026-11-13_aurora_bing-ifs.md task 5 and the
v2 figure rules (6.1 x 3.43 in, 300 dpi, >= 12 pt, units on every axis, <= 4 panels / legend entries, no titles or footnotes).
Reads the v3 tables of ``scripts/helperc_v5_tables.py`` (v1.5/slides_v5/tables_C/: paired on the starts common to all systems, 11-member
ensemble means for every system) and the WK spectra ``modes/v2b/helperC/waves/ucs2s_v2b.npz` (FuXi, IFS: `v1.5/helperC/waves/<system>.npz`)`; C06 has no IFS entry (no IFS SST in the
reforecast archive) and is redrawn from the v2 code. Figure code, style and the blocking check come from ``bing_slides_v2_C.py``.
    python figures/earlier_sets/bing_slides_v5_C.py [all | C01 C01c C01b C02 C03 C03b C04 C06]"""
import sys as _sys, pathlib as _pl
_A = next(q for q in _pl.Path(__file__).resolve().parents if (q / 'aurora_eval').is_dir())
_sys.path[:0] = [str(_A)] + [str(_A / d) for d in ('scripts', 'figures', 'figures/earlier_sets', 'figures/archive')]
import re
import sys
from pathlib import Path

import numpy as np

import bing_slides_v2_C as V2  # noqa: E402
import bing_v5_C_cfg as CFG  # noqa: E402
from aurora_eval.sci import palette as PAL  # noqa: E402

NEW, NL = CFG.NEW, CFG.NEW_LABEL          # system drawn as "UC-S2S" (v5: ucs2s_v2b; blocking test: ucs2s_plain) and its label in the tables
V2.OUT = CFG.SLIDES
OUT = V2.OUT
T3 = CFG.TABLES
plt, rd, fl, save, ERA5_C, FIGSIZE = V2.plt, V2.rd, V2.fl, V2.save, V2.ERA5_C, V2.FIGSIZE
IFS_PRODUCT = 'IFS reforecast (model version 2025, 11 members)'

# append-only; 'ifs_rf' = IFS reforecasts 2019-24. An IFS real-time entry ('ifs_rt', 'IFS real time') can be appended when its tables exist.
SYSTEMS = [
    dict(key=NEW, label=NL, short='UC-S2S', color=PAL.CURRENT),      # label = name in the tables; shown as "UC-S2S"
    # (UC-S2S SST-anomaly dropped in v4)
    dict(key='fuxi', label='FuXi-S2S', short='FuXi', color=PAL.FUXI),
    dict(key='ifs_rf', label='IFS reforecast', short='IFS', color=PAL.IFS),
]
SK = {s['key']: s for s in SYSTEMS}
SL = {s['label']: s for s in SYSTEMS}
CAP = {}


def present(rows, col='system'):
    have = {r[col] for r in rows}
    return [s for s in SYSTEMS if s['label'] in have]


def disp(label):
    return label.replace(NL, 'UC-S2S')


def leg(s, members=11):
    return f"{disp(s['label'])} ({members} m.)" if s['key'].startswith('ifs') else disp(s['label'])


def dash(v):
    return f'{v:+.1f}'.replace('-', '−')


# ------------------------------------------------------------------------------------------------ C01 / C01c
def _c01(groups, glab, seps, xlabel):
    p = plt()
    rows = rd(T3 / 'mjo' / 'v5_skill_day_by_group.csv')
    A = {(r['group'], r['system']): r for r in rows}
    sysl = present(rows)
    f, ax = p.subplots(figsize=FIGSIZE)
    f.subplots_adjust(left=0.145, right=0.99, top=0.76, bottom=0.25)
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
            ax.bar(xx, v, wd * 0.9, color=s['color'], label=leg(s) if i == 0 else None)
            ax.plot([xx, xx], [lo, hi], color='#9a9a9a' if s['key'] == 'fuxi' else '#333333', lw=1.2)
            if v >= 44.99:
                ax.text(xx, 45.6, '≥45', ha='center', va='bottom', fontsize=12)
    n_all = A[('all', sysl[0]['label'])]['n'] if ('all', sysl[0]['label']) in A else ''
    ax.set_xticks(x)
    ax.set_xticklabels([f'{a}\n{A[(g, sysl[0]["label"])]["n"]}' for a, g in zip(glab, groups)])
    ax.set_ylabel('MJO skill\n(days to COR = 0.5)')
    ax.set_xlabel(xlabel)
    ax.set_ylim(0, 50)
    ax.set_yticks([0, 10, 20, 30, 40])
    ax.set_xlim(x[0] - 0.55, x[-1] + 0.55)
    ax.legend(loc='lower center', bbox_to_anchor=(0.45, 1.0), ncol=2, handlelength=1.0, columnspacing=0.9, fontsize=12)
    return f, ax, A, sysl, n_all


def _pairs():
    return {(r['group'], r['pair']): r for r in rd(T3 / 'mjo' / 'v5_skill_day_pairs.csv')}


def c01():
    groups = ['all', 'DJF', 'MAM', 'JJA', 'SON', 'active', 'inactive']
    f, ax, A, sysl, n = _c01(groups, groups, [1, 5], 'start group (number of starts)')
    save(f, 'C01', 'mjo_skill_season_activity')
    P = _pairs()
    g = lambda grp, s: fl(A[(grp, s)]['skill_day'])  # noqa: E731
    q = lambda grp, a, b='IFS reforecast': P[(grp, f'{a} - {b}')]  # noqa: E731
    def pr(grp, a, b='IFS reforecast'):
        r = q(grp, a, b)
        return f"{dash(fl(r['diff']))} d [{dash(fl(r['ci_lo']))}, {dash(fl(r['ci_hi']))}], {r['grade']}"
    U, FX, IF = NL, 'FuXi-S2S', 'IFS reforecast'
    CAP['C01'] = (
        f"MJO skill (days until the bivariate RMM COR of the 11-member ensemble mean, drift-corrected, falls to 0.5) by season and MJO activity at the "
        f"start, on the {n} starts common to the three systems (2019–24 where the {IFS_PRODUCT} has OLR; UC-S2S and FuXi: 11-member means averaged over 10 "
        f"random draws of their 30 members). All starts: UC-S2S {g('all', U):.1f} d, FuXi {g('all', FX):.1f}, "
        f"IFS {g('all', IF):.1f}. UC-S2S − IFS {pr('all', U)}; FuXi − IFS {pr('all', FX)}; UC-S2S − FuXi {pr('all', U, FX)}. By activity at the start: "
        f"inactive starts UC-S2S {g('inactive', U):.1f} vs IFS {g('inactive', IF):.1f} d (UC-S2S − IFS {pr('inactive', U)}) and vs FuXi {g('inactive', FX):.1f} d "
        f"({pr('inactive', U, FX)}); active starts {g('active', U):.1f} vs IFS {g('active', IF):.1f} d ({pr('active', U)}), vs FuXi {g('active', FX):.1f} d "
        f"({pr('active', U, FX)}); DJF {g('DJF', U):.1f} vs IFS {g('DJF', IF):.1f} d ({q('DJF', U)['grade']}). Bars 95 % block-bootstrap CI; "
        f"grades: robust = CI excludes 0 and same sign in the first and second half of the starts (date order) · exploratory · "
        f"`v1.5/slides_v5/tables_C/mjo/v5_skill_day_by_group.csv`, `v5_skill_day_pairs.csv`")


def c01c():
    groups = ['active', 'P8-1', 'P2-3', 'P4-5', 'P6-7']
    glab = ['all active', 'P8–1', 'P2–3', 'P4–5', 'P6–7']
    f, ax, A, sysl, n = _c01(groups, glab, [1], 'MJO phase at start (number of starts)')
    save(f, 'C01c', 'mjo_skill_by_phase')
    P = _pairs()
    parts = []
    for grp in groups[1:]:
        r = P[(grp, NL + ' - IFS reforecast')]
        r2 = P[(grp, NL + ' - FuXi-S2S')]
        parts.append(f"{grp.replace('-', '–')} " + '/'.join(f"{fl(A[(grp, s['label'])]['skill_day']):.1f}" for s in sysl) +
                     f" d (UC-S2S − IFS {dash(fl(r['diff']))}, {r['grade']}; UC-S2S − FuXi {dash(fl(r2['diff']))}, {r2['grade']})")
    CAP['C01c'] = (f"MJO skill (days to COR = 0.5, 11-member means) for active-MJO starts by phase at the start, {n} common starts of which "
                   f"{A[('active', sysl[0]['label'])]['n']} active; UC-S2S/FuXi/IFS: " + '; '.join(parts) +
                   f". {IFS_PRODUCT}. Groups have 26–30 starts, so CIs are wide; phases use the provisional fixed 37.5° EOF rotation · exploratory · "
                   "`v1.5/slides_v5/tables_C/mjo/v5_skill_day_by_group.csv`, `v5_skill_day_pairs.csv`")


# ------------------------------------------------------------------------------------------------ C01b
def c01b():
    p = plt()
    rows = [r for r in rd(T3 / 'mjo' / 'v5_amp_phase_by_lead.csv') if r['group'] == 'active']
    sysl = present(rows)
    f, axs = p.subplots(1, 2, figsize=FIGSIZE)
    f.subplots_adjust(left=0.135, right=0.99, top=0.76, bottom=0.17, wspace=0.45)
    for s in sysl:
        rr = [r for r in rows if r['system'] == s['label']]
        L = np.array([int(r['lead']) for r in rr])
        for ax, k, lo, hi in ((axs[0], 'amp_ratio_members_raw', 'amp_ratio_lo', 'amp_ratio_hi'),
                              (axs[1], 'phase_err_members_raw', 'phase_err_mem_lo', 'phase_err_mem_hi')):
            ax.plot(L, [fl(r[k]) for r in rr], color=s['color'], lw=1.8, label=leg(s))
            ax.fill_between(L, [fl(r[lo]) for r in rr], [fl(r[hi]) for r in rr], color=s['color'], alpha=0.12, lw=0)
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
    f.legend(h, l_, loc='upper center', ncol=2, bbox_to_anchor=(0.53, 1.0), handlelength=1.2, columnspacing=0.9)
    save(f, 'C01b', 'mjo_amp_phase_error')
    A = {(r['system'], int(r['lead'])): r for r in rows}
    CAP['C01b'] = (
        f"MJO amplitude and phase of individual members (members 0–10 of every system, raw) vs ERA5, {n} active-MJO starts common to all systems. "
        "Amplitude ratio at day 7: " + ' / '.join(f"{s['short']} {fl(A[(s['label'], 7)]['amp_ratio_members_raw']):.2f}" for s in sysl) +
        "; phase error at day 28: " + ' / '.join(f"{s['short']} {fl(A[(s['label'], 28)]['phase_err_members_raw']):+.1f}° "
                                               f"[{fl(A[(s['label'], 28)]['phase_err_mem_lo']):+.1f}, {fl(A[(s['label'], 28)]['phase_err_mem_hi']):+.1f}]" for s in sysl) +
        f". {IFS_PRODUCT}. Shading 95 % block-bootstrap CI (no grades for these curves); phases provisional (37.5° rotation) · exploratory · "
        "`v1.5/slides_v5/tables_C/mjo/v5_amp_phase_by_lead.csv` (group=active)")


# ------------------------------------------------------------------------------------------------ C02
C02_SYSTEMS = [NEW, 'fuxi', 'ifs_rf']


def c02(group='P4-5', fid='C02', name='mjo_hovmoller_P4-5'):
    p = plt()
    Z = np.load(T3 / 'hov' / 'v5_hov_composites.npz')
    sc = rd(T3 / 'hov' / 'v5_hov_scores.csv')
    lon, leads = Z['lon'], Z['leads']
    reg = (lon >= 40) & (lon <= 220)
    n = next(x['n'] for x in sc if x['group'] == group)
    cols = [(f'ERA5\n(n = {n})', 'era5_00z')] + [(SK[k]['label'], k) for k in C02_SYSTEMS if f'{group}_olr_{k}' in Z.files]
    nc = len(cols)
    f, axs = p.subplots(1, nc, figsize=FIGSIZE, sharey=True)
    f.subplots_adjust(left=0.10, right=0.81, top=0.86, bottom=0.17, wspace=0.08)
    lev = np.arange(-20, 21, 4)
    for c, (lab, key) in enumerate(cols):
        ax = axs[c]
        cf = ax.contourf(lon[reg], leads, Z[f'{group}_olr_{key}'][:, reg], levels=lev, cmap='RdBu_r', extend='both')
        ax.axvspan(100, 150, color='#555555', alpha=0.22, lw=0, zorder=3)
        ax.text(125, 0.6, 'Maritime Continent', rotation=90, ha='center', va='bottom', fontsize=12, color='k', zorder=4)
        ax.set_ylim(0, 28)
        ax.set_xlim(40, 220)
        ax.set_xticks([60, 180])
        ax.set_yticks([0, 7, 14, 21, 28])
        hdr = {NL: 'UC-S2S\n', 'IFS reforecast': 'IFS\nreforecast', 'FuXi-S2S': 'FuXi-S2S\n'}.get(lab, lab)
        ax.set_title(hdr, fontsize=13)
        if c == 0:
            ax.set_ylabel('lead (days)')
            ax.annotate('', xy=(214, 13), xytext=(143, 2), arrowprops=dict(arrowstyle='-|>', color='k', lw=2, mutation_scale=14), zorder=5)
            ax.text(218, 23.5, 'eastward\npropagation', ha='right', va='center', fontsize=12, zorder=5,
                    bbox=dict(boxstyle='round,pad=0.12', fc='white', ec='none', alpha=0.85))
    f.supxlabel('longitude (°E)', fontsize=13, x=0.455, y=0.01)
    cax = f.add_axes([0.835, 0.17, 0.022, 0.69])
    cb = f.colorbar(cf, cax=cax, ticks=[-20, -10, 0, 10, 20])
    cb.set_label('OLR anomaly (W m⁻²)\nblue = more convection', fontsize=13)
    save(f, fid, name)
    S = {(x['group'], x['system'], x['window']): x for x in sc if x['field'] == 'olr'}
    return [c[0] for c in cols[1:]], S, n


def c02_all():
    pr = {(x['system'], x['group']): x for x in rd(T3 / 'hov' / 'v5_propagation.csv')}
    mc = {x['system']: x for x in rd(T3 / 'hov' / 'v5_propagation.csv') if x['group'].startswith('MC')}
    allsys = [s['label'] for s in SYSTEMS if (s['label'], 'active') in pr]
    for grp, fid, nm in (('P4-5', 'C02', 'mjo_hovmoller_P4-5'), ('P2-3', 'C02s', 'mjo_hovmoller_P2-3')):
        sysl, S, n = c02(grp, fid, nm)
        g = grp.replace('-', '–')
        rr = '; '.join(f"{s} {fl(S[(grp, s, 'w1-4')]['pattern_corr']):.2f} (week 4 {fl(S[(grp, s, 'w4')]['pattern_corr']):.2f})" for s in sysl)
        extra = ''
        if grp == 'P4-5':
            extra = (" Across all active common starts (n = " + pr[(allsys[0], 'active')]['n'] + "), RMM phase speed days 1–20: " +
                     '; '.join(f"{SL[s]['short']} {fl(pr[(s, 'active')]['speed_members_deg_per_day']):.1f} ({pr[(s, 'active')]['grade']})" for s in allsys) +
                     f" vs ERA5 {fl(pr[(allsys[0], 'active')]['speed_obs_deg_per_day']):.1f} °/day; P3–4 starts (n = {mc[allsys[0]]['n']}) reaching P6–7 by day 20: " +
                     '; '.join(f"{SL[s]['short']} {100 * fl(mc[s]['speed_members_deg_per_day']):.0f} % ({mc[s]['grade']})" for s in allsys) +
                     f" of members vs ERA5 {100 * fl(mc[allsys[0]]['speed_obs_deg_per_day']):.0f} %.")
        CAP[fid] = (
            f"Hovmöller of 15°S–15°N OLR anomaly (RMM-input anomaly, 11-member mean, drift-corrected) after active-MJO starts in phase {g}, "
            f"n = {n} starts common to all systems (2019–24 starts with IFS OLR), leads 0–28 d: ERA5 (00 UTC sampling) vs {', '.join(sysl)}; "
            f"IFS = {IFS_PRODUCT}; shaded 100–150°E = Maritime Continent. Pattern r with ERA5 (40–220°E, days 1–28): {rr}.{extra} "
            f"Phases provisional (37.5° rotation) · exploratory · `v1.5/slides_v5/tables_C/hov/v5_hov_composites.npz`, `v5_hov_scores.csv`, `v5_propagation.csv`")


# ------------------------------------------------------------------------------------------------ C03
C03_MAIN = [NEW, 'fuxi', 'ifs_rf']
C03_APPX = []        # v4: C03s (plain ratio) is the plain column of C03r -> redundant, not drawn


def c03(keys, fid, name, var='olr'):
    from aurora_eval import bing_waves as Wv
    p = plt()
    keys = [k for k in keys if (CFG.waves_file(k)).exists()]
    nc = len(keys)
    f, axs = p.subplots(2, nc, figsize=FIGSIZE, sharex=True, sharey=True, squeeze=False)
    f.subplots_adjust(left=0.13, right=0.81, top=0.86, bottom=0.17, wspace=0.08, hspace=0.12)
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
            ax.set_xticks([-10, 0, 10])
            ax.set_yticks([0.1, 0.3, 0.5])
            if r == 0:
                lab = disp(SK[k]['label'])
                ax.set_title(f"{lab}\n(n = {nst}, 10 m.)", fontsize=12 if nc > 2 else 13)
            if c == 0:
                ax.text(0.04, 0.95, 'sym.' if comp == 'sym' else 'antisym.', transform=ax.transAxes, ha='left', va='top', fontsize=12,
                        bbox=dict(boxstyle='round,pad=0.12', fc='white', ec='none', alpha=0.85))
    f.supxlabel('zonal wavenumber (eastward > 0)', fontsize=13, x=0.47, y=0.01)
    f.supylabel('frequency (cycles/day)', fontsize=13, x=0.01)
    cax = f.add_axes([0.835, 0.17, 0.022, 0.69])
    cb = f.colorbar(cf, cax=cax, ticks=[-1, -0.5, 0, 0.5, 1])
    cb.ax.set_yticklabels(['0.5', '0.71', '1', '1.41', '2'])
    cb.set_label('forecast / ERA5 power\n(1 = right)', fontsize=13)
    save(f, fid, name)
    return keys


def c03_all():
    sr = {(r['system'], r['field'], r['band']): r for r in rd(T3 / 'waves' / 'v5_spectral_band_ratio.csv')}
    sb = {(r['system'], r['field'], r['subband']): r for r in rd(T3 / 'waves' / 'v5_spectral_subbands.csv')}
    import json
    meta = json.loads((T3 / 'waves' / 'v5_waves_meta.json').read_text())
    hs, kc = 'periods < 3 d, |k| <= 15 (sym)', 'Kelvin core: k 2-8, periods 4-10 d, h 8-90 m (sym)'
    bl = {'mjo': 'MJO', 'kelvin': 'Kelvin', 'er': 'ER', 'mrg': 'MRG'}
    for keys, fid, nm in ((C03_MAIN, 'C03r', 'wk_spectra_ratio_olr'), (C03_APPX, 'C03s', 'wk_spectra_ratio_olr_plain')):
        if not keys:
            continue
        ks = c03(keys, fid, nm)
        labs = [SK[k]['label'] for k in ks]
        band = '; '.join(f"{bl[b]} " + ' / '.join(f"{fl(sr[(l_, 'olr', b)]['spectral_power_ratio_d1_45']):.2f} ({sr[(l_, 'olr', b)]['grade_vs_1']})" for l_ in labs)
                         for b in ('kelvin', 'er', 'mrg', 'mjo'))
        CAP[fid] = (
            f"Wheeler–Kiladis space–time power of 15°S–15°N OLR, forecast / ERA5 over the same 45-day windows (days 1–45, members 0–9, drift-corrected), "
            f"symmetric (Kelvin, ER) and antisymmetric (MRG) parts, {', '.join(disp(l) for l in labs)}; maps average all starts of each system (n = "
            + ', '.join(f"{int(meta['nspec'][k])}" for k in ks) + f"; IFS = {IFS_PRODUCT}, its 185 starts with OLR). Band power ratios on the "
            f"{meta['common_starts']} starts common to all systems ({' / '.join(disp(l) for l in labs)}; grade vs 1): {band}. Periods < 3 d (mean spectra, no CI): "
            + ' / '.join(f"×{fl(sb[(l_, 'olr', hs)]['power_ratio']):.2f}" for l_ in labs) + "; Kelvin core (k 2–8, 4–10 d): "
            + ' / '.join(f"{fl(sb[(l_, 'olr', kc)]['power_ratio']):.2f}" for l_ in labs) +
            " · exploratory · `modes/v2b/helperC/waves/ucs2s_v2b.npz` (FuXi, IFS: `v1.5/helperC/waves/<system>.npz`), `v1.5/slides_v5/tables_C/waves/v5_spectral_band_ratio.csv`, `v5_spectral_subbands.csv`")


# ------------------------------------------------------------------------------------------------ C03b
def c03b():
    p = plt()
    rows = [r for r in rd(T3 / 'waves' / 'v5_filtered_by_lead.csv') if r['field'] == 'olr' and r['metric'] == 'var_ratio']
    sysl = present(rows)
    A = {(r['system'], r['band'], r['window']): r for r in rows}
    wins = ['days 1-15', 'days 16-30', 'days 31-45']
    f, axs = p.subplots(2, 2, figsize=FIGSIZE, sharex=True)
    f.subplots_adjust(left=0.15, right=0.99, top=0.80, bottom=0.17, wspace=0.25, hspace=0.32)
    x = np.arange(3)
    ns = len(sysl)
    bl = {'mjo': 'MJO', 'kelvin': 'Kelvin', 'er': 'ER', 'mrg': 'MRG'}
    for ax, b in zip(axs.ravel(), ('mjo', 'kelvin', 'er', 'mrg')):
        for j, s in enumerate(sysl):
            v = np.array([fl(A[(s['label'], b, w)]['value']) for w in wins])
            lo = np.array([fl(A[(s['label'], b, w)]['ci_lo']) for w in wins])
            hi = np.array([fl(A[(s['label'], b, w)]['ci_hi']) for w in wins])
            ax.errorbar(x + (j - (ns - 1) / 2) * 0.12, v, yerr=[v - lo, hi - v], color=s['color'], marker='o', ms=4, lw=1.6, label=leg(s, 10))
        ax.axhline(1, color=ERA5_C, lw=1, ls='--')
        ax.text(0.03, 0.93, bl[b] + (f"  (n = {rows[0]['n']} starts)" if b == 'mjo' else ''), transform=ax.transAxes, fontsize=13, va='top', ha='left')
        ax.set_xticks(x)
        ax.set_xticklabels(['1–15', '16–30', '31–45'])
    top = max(1.3, max(fl(r['ci_hi']) for r in rows) + 0.05)
    for ax in axs.ravel():
        ax.set_ylim(0.55, top)
        ax.set_yticks([0.7, 1.0, 1.3] if top < 1.5 else [0.7, 1.0, 1.4])
    for ax in axs[1]:
        ax.set_xlabel('lead (days)')
    f.supylabel('OLR wave variance / ERA5 (1 = right)', fontsize=13, x=0.01)
    h, l_ = axs[0, 0].get_legend_handles_labels()
    f.legend(h, l_, loc='upper center', ncol=2, bbox_to_anchor=(0.56, 1.0), handlelength=1.2, columnspacing=0.9)
    save(f, 'C03b', 'wave_band_variance_by_lead')
    n = rows[0]['n']
    SRB = {(r['system'], r['field'], r['band']): r for r in rd(T3 / 'waves' / 'v5_spectral_band_ratio.csv')}
    parts = [f"{bl[b]} " + '; '.join(f"{s['short']} " + '/'.join(f"{fl(A[(s['label'], b, w)]['value']):.2f}" for w in wins) for s in sysl)
             for b in ('mjo', 'kelvin', 'er', 'mrg')]
    CAP['C03b'] = (f"Variance of WK-filtered 15°S–15°N OLR by lead window (days 1–15 / 16–30 / 31–45), forecast members 0–9 / ERA5 with the same "
                   f"edge treatment, n = {n} starts common to all systems ({IFS_PRODUCT}, members 0–9): " + ' · '.join(parts) +
                   ". IFS days-31–45 grades vs 1: " + ', '.join(f"{bl[b]} {A[('IFS reforecast', b, 'days 31-45')]['grade_vs_1']}" for b in bl if ('IFS reforecast', b, 'days 31-45') in A) +
                   f". The IFS ER variance ratio ({min(fl(A[('IFS reforecast', 'er', w)]['value']) for w in wins):.2f}–{max(fl(A[('IFS reforecast', 'er', w)]['value']) for w in wins):.2f}, "
                   f"also in the C03r band ratio {fl(SRB[('IFS reforecast', 'olr', 'er')]['spectral_power_ratio_d1_45']):.2f}) is unexplained so far; it may partly reflect the drift correction from only 185 "
                   "IFS starts [inferred], open. Bars 95 % block-bootstrap CI · exploratory · `v1.5/slides_v5/tables_C/waves/v5_filtered_by_lead.csv`")


# ------------------------------------------------------------------------------------------------ C04
def c04(group='DJF'):
    p = plt()
    rows = [r for r in rd(T3 / 'tele' / 'v5_tele_cor.csv') if r['group'] == group]
    sysl = present(rows)
    A = {(r['index'], r['system'], r['window']): r for r in rows}
    wk = ['w1', 'w2', 'w3', 'w4', 'w5', 'w6']
    x = np.arange(1, 7)
    f, axs = p.subplots(1, 4, figsize=FIGSIZE, sharey=True)
    f.subplots_adjust(left=0.115, right=0.99, top=0.79, bottom=0.17, wspace=0.1)
    for ax, k in zip(axs, ['nao', 'pna', 'ao', 'sam']):
        for s in sysl[:4]:
            ax.plot(x, [fl(A[(k, s['label'], w)]['value']) for w in wk], color=s['color'], lw=1.7, marker='o', ms=3, label=leg(s))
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
    f.legend(h, l_, loc='upper center', ncol=2, bbox_to_anchor=(0.55, 1.0), handlelength=1.5, columnspacing=1.0)
    save(f, 'C04', f'tele_indices_{group}')
    allr = {(r['index'], r['system'], r['window']): r for r in rows}
    pr = {(r['index'], r['window'], r['pair']): r for r in rd(T3 / 'tele' / 'v5_tele_pairs.csv') if r['group'] == group}
    w3 = lambda k, s: fl(allr[(k, s, 'w3')]['value'])  # noqa: E731
    sd = lambda k, s: fl(allr[(k, s, 'skill_day')]['value'])  # noqa: E731
    U = NL
    CAP['C04'] = (
        f"Correlation of weekly NAO, PNA, AO and SAM indices with ERA5, {group} starts common to the three systems (n = {n}, 2019–24), 11-member means, "
        f"drift-corrected; {IFS_PRODUCT}. Week 3 UC-S2S/FuXi/IFS (persistence): " + '; '.join(
            f"{k.upper()} " + '/'.join(f"{w3(k, s['label']):.2f}" for s in sysl) + f" ({w3(k, 'persistence_00z'):.2f})" for k in ('nao', 'pna', 'ao', 'sam')) +
        ". Lead where COR falls to 0.5 (days): " + '; '.join(f"{k.upper()} " + '/'.join(f"{sd(k, s['label']):.0f}" for s in sysl) for k in ('nao', 'pna', 'ao', 'sam')) +
        ". Week 3 UC-S2S − IFS: " + ', '.join(f"{k.upper()} {fl(pr[(k, 'w3', U + ' - IFS reforecast')]['diff']):+.2f} "
                                            f"({pr[(k, 'w3', U + ' - IFS reforecast')]['grade']})" for k in ('nao', 'pna', 'ao', 'sam')) +
        "; UC-S2S − FuXi: " + ', '.join(f"{k.upper()} {fl(pr[(k, 'w3', U + ' - FuXi-S2S')]['diff']):+.2f} "
                                       f"({pr[(k, 'w3', U + ' - FuXi-S2S')]['grade']})" for k in ('nao', 'pna', 'ao', 'sam')) +
        ". ERA5 persistence not drawn (≤ 4 legend entries). NAO/PNA/AO reference test vs CPC failed on all months (DJF r 0.88/0.88/0.91; value from the v3 caption, system-independent, not recomputed in v4/v5) · exploratory · "
        "`v1.5/slides_v5/tables_C/tele/v5_tele_cor.csv`, `v5_tele_pairs.csv`")


# ------------------------------------------------------------------------------------------------ C06 (no IFS)
def c06():
    """C06 for UC-S2S plain vs FuXi-S2S (no IFS SST). Code of bing_slides_v2_C.c06 with the SST-anomaly system removed; the system rows and the
    plain - FuXi pairs are the v1.5/helperC/enso rows (independent of the SST-anomaly run); damped persistence from the plain rows of
    modes/enso/perstart_nino34.csv (identical to the SST-anomaly rows: max |diff| = 0)."""
    import csv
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
    sysl = [SK[NEW], SK['fuxi']]
    wk = ['w1', 'w2', 'w3', 'w4', 'w5', 'w6']
    x = np.arange(1, 7)
    f, axs = p.subplots(1, 3, figsize=FIGSIZE)
    f.subplots_adjust(left=0.095, right=0.995, top=0.70, bottom=0.235, wspace=0.66)
    for ax, met, yl, hd in ((axs[0], 'rmse', 'RMSE (K)', 'Niño-3.4 error'), (axs[1], 'tendency_acc', 'correlation with ERA5', 'Niño-3.4 change skill')):
        for s in sysl:
            ax.plot(x, [fl(A[(s['label'], w, met)]['value']) for w in wk], color=s['color'], lw=1.8, marker='o', ms=3.5, label=disp(s['label']))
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
    pu = NL + ' - FuXi-S2S'
    q, q2 = P[(pu, 'w34', 'rmse')], P[(pu, 'w34', 'tendency_acc')]
    n = C[('tp24', 'all', NL)]
    U, FX = NL, 'FuXi-S2S'
    CAP['C06'] = (
        f"ENSO: Niño-3.4 weekly SST anomaly RMSE and correlation of the change since the start (anomaly minus ERA5 init-day anomaly) with ERA5, 403 starts, "
        f"30-member mean, drift-corrected, vs damped persistence ; right: weeks 3–4 El Niño ({n['n_el_nino']}) − La Niña ({n['n_la_nina']}) composite amplitude / ERA5. "
        f"Weeks 3–4 RMSE UC-S2S {fl(A[(U, 'w34', 'rmse')]['value']):.2f} / FuXi {fl(A[(FX, 'w34', 'rmse')]['value']):.2f} K "
        f"(UC-S2S − FuXi {fl(q['diff']):+.3f} K [{fl(q['ci_lo']):+.3f}, {fl(q['ci_hi']):+.3f}], {q['grade']}); change-skill correlation "
        f"{fl(A[(U, 'w34', 'tendency_acc')]['value']):.2f} / {fl(A[(FX, 'w34', 'tendency_acc')]['value']):.2f} "
        f"(UC-S2S − FuXi {fl(q2['diff']):+.2f} [{fl(q2['ci_lo']):+.2f}, {fl(q2['ci_hi']):+.2f}], {q2['grade']}); rainfall (30°S–60°N) amplitude "
        f"{fl(C[('tp24', 'all', U)]['amp_ratio']):.2f} / {fl(C[('tp24', 'all', FX)]['amp_ratio']):.2f} "
        f"(pattern r {fl(C[('tp24', 'all', U)]['pattern_corr']):.2f} / {fl(C[('tp24', 'all', FX)]['pattern_corr']):.2f}); z500 (20–90°N) amplitude "
        f"{fl(C[('z500', 'all', U)]['amp_ratio']):.2f} / {fl(C[('z500', 'all', FX)]['amp_ratio']):.2f} "
        f"(pattern r {fl(C[('z500', 'all', U)]['pattern_corr']):.2f} / {fl(C[('z500', 'all', FX)]['pattern_corr']):.2f}; noisy ERA5 composite; amplitudes no CI) · "
        f"exploratory · **No IFS entry:** the IFS reforecast archive has no SST, so Niño-3.4 and the ENSO composites cannot be computed for IFS · rows reused from "
        f"`modes/v2b/helperC/enso/c06_nino34.csv`, `c06_nino34_pairs.csv`, `c06_enso_composites.csv` (rows of all systems on the 403 common starts, recomputed in v5 with `figures/earlier_sets/bing_v5_C_enso.py`, package tree `runs/bing/eval/v2b`); "
        f"damped persistence `modes/v2b/enso/perstart_nino34.csv` (system_key ucs2s_v2b, dc; identical init-day anomalies to the old runs)")


# ------------------------------------------------------------------------------------------------ C03a / C03c / C03p  power / background (WK99 Fig. 3 style)
NSM_RAW_F = 1          # 1-2-1 passes in frequency on the raw symmetric / antisymmetric power (as NCL wkSpaceTime)
NSM_BG_F, NSM_BG_K = 10, 10   # 1-2-1 passes of the background (mean of sym + anti) in frequency and in wavenumber
BG_LEV = [1.1, 1.2, 1.3, 1.4, 1.6, 1.8, 2.0, 2.4]
KMAX = 15


def _p121(x, axis, n):
    x = np.array(x, float)
    for _ in range(n):
        y = x.copy()
        sl = [slice(None)] * x.ndim
        a, b, c = list(sl), list(sl), list(sl)
        a[axis], b[axis], c[axis] = slice(0, -2), slice(1, -1), slice(2, None)
        y[tuple(b)] = 0.25 * x[tuple(a)] + 0.5 * x[tuple(b)] + 0.25 * x[tuple(c)]
        x = y
    return x


def wk_bg(Psym, Panti):
    """[nf, nk] raw powers (freq >= 0 incl. 0) -> power/background for sym and anti (frequency 0 row excluded from the smoothing)."""
    S = _p121(Psym[1:], 0, NSM_RAW_F)
    A = _p121(Panti[1:], 0, NSM_RAW_F)
    bg = 0.5 * (Psym[1:] + Panti[1:])
    bg = _p121(_p121(bg, 0, NSM_BG_F), 1, NSM_BG_K)
    return S / bg, A / bg


def wk_load(key, var='olr', obs=False):
    Z = np.load(CFG.waves_file(key))
    w = 'o' if obs else 'f'
    rs, ra = wk_bg(Z[f'spec_{var}_{w}_sym'], Z[f'spec_{var}_{w}_anti'])
    return dict(freq=Z['freq'][1:], ks=Z['ks'], sym=rs, anti=ra, n=int(Z[f'nspec_{var}']), raw_sym=Z[f'spec_{var}_{w}_sym'][1:],
                raw_anti=Z[f'spec_{var}_{w}_anti'][1:])


def wk_regions(freq, ks):
    from aurora_eval import bing_waves as Wv
    F = np.concatenate([[0.0], freq])
    m = {b: Wv.band_mask(F, ks, b)[1:] for b in ('kelvin', 'er', 'mrg')}
    Fq, K = np.meshgrid(freq, ks, indexing='ij')
    m['mjo'] = (K >= 1) & (K <= 5) & (Fq >= 1 / 96) & (Fq <= 1 / 30 + 1e-9)        # 30-96 d: with 45-day segments only the 1/45 cpd row
    return m


def _wk_panel(ax, D, comp, lab, show_lab=True):
    from aurora_eval import bing_waves as Wv
    sel = np.abs(D['ks']) <= KMAX
    import matplotlib.colors as mc
    cmap = plt().get_cmap('Oranges')
    cf = ax.contourf(D['ks'][sel], D['freq'], D[comp][:, sel], levels=BG_LEV + [10], cmap=cmap, norm=mc.BoundaryNorm(BG_LEV + [10], cmap.N), extend='neither')
    ax.contour(D['ks'][sel], D['freq'], D[comp][:, sel], levels=[1.1], colors='#7a3b00', linewidths=0.6)
    kc = np.linspace(-KMAX, KMAX, 301)
    kp, kn = kc[kc > 0], kc[kc < 0]
    for h in (12, 25, 50):
        if comp == 'sym':
            ax.plot(kp, Wv.disp_freq(kp, h, 'kelvin'), color='k', lw=0.8)
            ax.plot(kn, Wv.disp_freq(kn, h, 'er'), color='k', lw=0.8)
        else:
            ax.plot(kc, Wv.disp_freq(kc, h, 'mrg'), color='k', lw=0.8)
    bb = dict(boxstyle='round,pad=0.08', fc='white', ec='none', alpha=0.85)
    if show_lab:
        if comp == 'sym':
            ax.text(10.8, 0.15, 'Kelvin', fontsize=12, ha='center', va='center', bbox=bb)
            ax.text(-10.5, 0.15, 'ER', fontsize=12, ha='center', va='center', bbox=bb)
            ax.text(9.5, 0.026, 'MJO', fontsize=12, ha='center', va='center', bbox=bb)
        else:
            ax.text(-9, 0.30, 'MRG', fontsize=12, ha='center', va='center', bbox=bb)
    if comp == 'sym':
        ax.add_patch(plt().Rectangle((0.5, 1 / 96), 5, 1 / 30 - 1 / 96, fill=False, ec='#4b0082', lw=1.6, zorder=6))
    ax.axvline(0, color=ERA5_C, lw=0.6, ls=':')
    ax.set_xlim(-KMAX, KMAX)
    ax.set_ylim(0, 0.48)
    ax.set_xticks([-10, 0, 10])
    ax.set_yticks([0, 0.2, 0.4])
    ax.text(0.03, 0.97, lab, transform=ax.transAxes, ha='left', va='top', fontsize=12, bbox=dict(boxstyle='round,pad=0.12', fc='white', ec='none', alpha=0.9))
    return cf


def _period_axis(ax):
    sec = ax.secondary_yaxis('right', functions=(lambda f: f, lambda f: f))
    per = [30, 10, 5, 3]
    sec.set_yticks([1 / p for p in per])
    sec.set_yticklabels([f'{p:g}' for p in per])
    sec.tick_params(labelsize=12)
    sec.set_ylabel('period (days)', fontsize=13)
    return sec


C03BG = [('era5', NEW), (NEW, None), ('fuxi', None), ('ifs_rf', None)]


def _hdr(key, D):
    if key == 'era5':
        return f"ERA5\nn = {D['n']}"
    s = SK[key]
    m = '10 m.'
    return f"{disp(s['label'])}\nn = {D['n']}, {m}"


def c03_bg(panels, comps, fid, name):
    p = plt()
    f, axs = p.subplots(2, 2, figsize=FIGSIZE, sharex=True, sharey=True)
    f.subplots_adjust(left=0.115, right=0.68, top=0.98, bottom=0.17, wspace=0.07, hspace=0.1)
    cf = None
    for ax, (key, src), comp in zip(axs.ravel(), panels, comps):
        D = wk_load(src or key, obs=(key == 'era5'))
        lab = _hdr(key, D)
        cf = _wk_panel(ax, D, comp, lab)
    for ax in axs[:, 1]:
        _period_axis(ax)
    f.supxlabel('zonal wavenumber (eastward > 0)', fontsize=13, x=0.40, y=0.01)
    f.supylabel('frequency (cycles/day)', fontsize=13, x=0.01)
    cax = f.add_axes([0.825, 0.17, 0.022, 0.81])
    cb = f.colorbar(cf, cax=cax, ticks=BG_LEV)
    cb.set_label('power / background\n(> 1 = wave signal)', fontsize=13)
    save(f, fid, name)


def c03_bg_p(fid='C03p', name='wk_power_background_plain'):
    p = plt()
    f, axs = p.subplots(1, 2, figsize=FIGSIZE, sharey=True)
    f.subplots_adjust(left=0.115, right=0.68, top=0.97, bottom=0.2, wspace=0.07)
    D = wk_load(NEW)
    for ax, comp in zip(axs, ('sym', 'anti')):
        cf = _wk_panel(ax, D, comp, f"{'symmetric' if comp == 'sym' else 'antisymmetric'}")
        ax.set_xlabel('zonal wavenumber\n(eastward > 0)')
    axs[0].set_ylabel('frequency (cycles/day)')
    _period_axis(axs[1])
    axs[1].text(0.03, 0.82, f"UC-S2S\nn = {D['n']}, 10 m.", transform=axs[1].transAxes, fontsize=12, va='top',
                bbox=dict(boxstyle='round,pad=0.12', fc='white', ec='none', alpha=0.9))
    cax = f.add_axes([0.825, 0.2, 0.022, 0.77])
    cb = f.colorbar(cf, cax=cax, ticks=BG_LEV)
    cb.set_label('power / background\n(> 1 = wave signal)', fontsize=13)
    save(f, fid, name)


def wkbg_numbers():
    """peak and mean power/background per region, per dataset; ER-band detail by frequency (< 0.1 / >= 0.1 cpd) for IFS vs its ERA5."""
    rows = []
    sets = [('ERA5 (UC-S2S windows)', NEW, True), (NL, NEW, False),
            ('FuXi-S2S', 'fuxi', False), ('ERA5 (FuXi windows)', 'fuxi', True), ('IFS reforecast', 'ifs_rf', False), ('ERA5 (IFS windows)', 'ifs_rf', True)]
    for lab, key, obs in sets:
        D = wk_load(key, obs=obs)
        M = wk_regions(D['freq'], D['ks'])
        Fq = np.meshgrid(D['freq'], D['ks'], indexing='ij')[0]
        for reg, comp in (('kelvin', 'sym'), ('er', 'sym'), ('mjo', 'sym'), ('mrg', 'anti')):
            r = D[comp][M[reg]]
            row = dict(dataset=lab, key=key, n=D['n'], region=reg, component=comp, peak=float(r.max()), mean=float(r.mean()),
                       frac_gt_1p1=float((r > 1.1).mean()))
            if reg == 'er':
                lo, hi = M[reg] & (Fq < 0.1), M[reg] & (Fq >= 0.1)
                row.update(mean_lt_0p1cpd=float(D[comp][lo].mean()) if lo.any() else np.nan, mean_ge_0p1cpd=float(D[comp][hi].mean()) if hi.any() else np.nan,
                           raw_power_lt_0p1=float(D['raw_sym'][lo].sum()), raw_power_ge_0p1=float(D['raw_sym'][hi].sum()))
            rows.append(row)
    # broad low-frequency check: raw forecast/ERA5 power of the whole k range |k|<=15 by frequency band, sym + anti (IFS vs its windows)
    extra = []
    for key in (NEW, 'fuxi', 'ifs_rf'):
        Z = np.load(CFG.waves_file(key))
        freq, ks = Z['freq'], Z['ks']
        kk = np.abs(ks) <= 15
        for nm, fm in (('f < 0.1 cpd', (freq > 0) & (freq < 0.1)), ('0.1 <= f < 0.25', (freq >= 0.1) & (freq < 0.25)), ('f >= 0.25', freq >= 0.25)):
            for comp in ('sym', 'anti'):
                a = Z[f'spec_olr_f_{comp}'][fm][:, kk].sum() / Z[f'spec_olr_o_{comp}'][fm][:, kk].sum()
                w = Z[f'spec_olr_f_{comp}'][fm][:, (ks <= -1) & (ks >= -10)].sum() / Z[f'spec_olr_o_{comp}'][fm][:, (ks <= -1) & (ks >= -10)].sum()
                extra.append(dict(system=SK[key]['label'], freq_band=nm, component=comp, raw_ratio_all_k=float(a), raw_ratio_westward_k1_10=float(w)))
    out = T3 / 'waves'
    out.mkdir(parents=True, exist_ok=True)
    from aurora_eval import bing_helperc as HCm
    HCm.write_csv(rows, out / 'v5_wk_power_background.csv')
    HCm.write_csv(extra, out / 'v5_wk_raw_ratio_by_freq.csv')
    (out / 'v5_wk_power_background_meta.json').write_text(__import__('json').dumps(dict(
        raw_freq_passes=NSM_RAW_F, background_freq_passes=NSM_BG_F, background_k_passes=NSM_BG_K,
        background='mean of symmetric and antisymmetric power of the same dataset, 1-2-1 smoothed (frequency 0 excluded)',
        segments='45 days (days 1-45 of each start), df = 1/45 cpd; ERA5 = the same windows', members='0-9',
        regions='kelvin/er/mrg = bing_waves.BANDS boxes (h 8-90 m); mjo = k 1-5, periods 30-96 d (only the 1/45 cpd row)'), indent=1))
    return rows, extra


def c03_bg_all():
    rows, extra = wkbg_numbers()
    c03_bg(C03BG, ['sym'] * 4, 'C03a', 'wk_power_background_sym')
    c03_bg(C03BG, ['anti'] * 4, 'C03c', 'wk_power_background_anti')
    c03_bg_p()
    R = {(r['dataset'], r['region']): r for r in rows}
    E = {(r['system'], r['freq_band'], r['component']): r['raw_ratio_all_k'] for r in extra}
    def pk(ds):
        return ', '.join(f"{nm} {R[(ds, rg)]['peak']:.2f}" for nm, rg in (('Kelvin', 'kelvin'), ('ER', 'er'), ('MJO', 'mjo'), ('MRG', 'mrg')))
    note = ("Power / background (Wheeler & Kiladis 1999 Fig. 3 style) of 15°S–15°N OLR: raw symmetric / antisymmetric power (days 1–45 of each start, "
            f"members 0–9, drift-corrected, mean and trend removed, 10 % taper; {NSM_RAW_F} 1-2-1 pass in frequency) divided by each dataset's own "
            f"background = mean of symmetric and antisymmetric power smoothed by {NSM_BG_F} 1-2-1 passes in frequency and {NSM_BG_K} in wavenumber; "
            "shading from 1.1 up. 45-day segments limit the frequency resolution to 1/45 cpd, so the MJO box (k 1–5, 30–96 d) is a single frequency "
            "row (45 d) and coarse; ERA5 uses the same 45-day windows as the forecasts (not the classic 96-day segments). Curves: Kelvin, ER (n = 1), "
            "MRG for h = 12, 25, 50 m; box = MJO. ")
    srb = {(r['system'], r['field'], r['band']): r for r in rd(T3 / 'waves' / 'v5_spectral_band_ratio.csv')}
    CAP['C03a'] = (note + "Symmetric component; ERA5 (the 402 UC-S2S windows), UC-S2S (n = 402, members 0–9 of 30), FuXi-S2S (402), IFS reforecast (model "
                   "version 2025, n = 185, members 0–9 of 11). Peak power/background in the Kelvin / ER / MJO boxes: ERA5 " +
                   ', '.join(f"{nm} {R[('ERA5 (UC-S2S windows)', rg)]['peak']:.2f}" for nm, rg in (('Kelvin', 'kelvin'), ('ER', 'er'), ('MJO', 'mjo'))) +
                   '; ' + '; '.join(f"{ds} " + ', '.join(f"{nm} {R[(ds, rg)]['peak']:.2f}" for nm, rg in (('Kelvin', 'kelvin'), ('ER', 'er'), ('MJO', 'mjo')))
                                     for ds in (NL, 'FuXi-S2S', 'IFS reforecast')) +
                   f" (ERA5 on the IFS windows: {pk('ERA5 (IFS windows)')}). IFS ER: power/background in the ER box mean "
                   f"{R[('IFS reforecast', 'er')]['mean']:.2f} vs ERA5 same windows {R[('ERA5 (IFS windows)', 'er')]['mean']:.2f} (peak "
                   f"{R[('IFS reforecast', 'er')]['peak']:.2f} vs {R[('ERA5 (IFS windows)', 'er')]['peak']:.2f}): the ER excess of the ratio view ({fl(srb[('IFS reforecast', 'olr', 'er')]['spectral_power_ratio_d1_45']):.2f}) is not "
                   f"a sharper ER signal; it is a broadband low-frequency excess of IFS raw OLR power (f < 0.1 cpd, |k| ≤ 15: ×{E[('IFS reforecast', 'f < 0.1 cpd', 'sym')]:.2f} "
                   f"symmetric, ×{E[('IFS reforecast', 'f < 0.1 cpd', 'anti')]:.2f} antisymmetric; ≥ 0.25 cpd ×{E[('IFS reforecast', 'f >= 0.25', 'sym')]:.2f}) that the "
                   "background absorbs (cause open: drift correction from 185 starts or IFS low-frequency variance) · exploratory, no CI · `modes/v2b/helperC/waves/ucs2s_v2b.npz` (FuXi, IFS: `v1.5/helperC/waves/<system>.npz`), "
                   "`v1.5/slides_v5/tables_C/waves/v5_wk_power_background.csv`, `v5_wk_raw_ratio_by_freq.csv`")
    CAP['C03c'] = (note + "Antisymmetric component, same panels and n . Peak power/background in the MRG box: " +
                   '; '.join(f"{ds} {R[(ds, 'mrg')]['peak']:.2f}" for ds in ('ERA5 (UC-S2S windows)', NL, 'FuXi-S2S', 'IFS reforecast', 'ERA5 (IFS windows)')) +
                   " · exploratory, no CI · `v1.5/slides_v5/tables_C/waves/v5_wk_power_background.csv`")
    CAP['C03p'] = (note + f"UC-S2S (v2b; n = 402, members 0–9 of 30), symmetric and antisymmetric: {pk(NL)} (ERA5 same windows: "
                   f"{pk('ERA5 (UC-S2S windows)')}) · exploratory, no CI · `v1.5/slides_v5/tables_C/waves/v5_wk_power_background.csv`")
    return rows, extra



# ------------------------------------------------------------------------------------------------ old plain (v4) numbers from tables_C_oldnew
def oldnew_caps():
    """append 'old plain (v4)' numbers (same starts, same code) to the captions; source: slides_v5/tables_C_oldnew/ (v5_* files)."""
    import json
    D = T3.parent / 'tables_C_oldnew'
    if NEW != 'ucs2s_v2b' or not (D / 'mjo' / 'v5_skill_day_by_group.csv').exists():
        return
    OP = 'UC-S2S plain'
    sk = {(r['group'], r['system']): r for r in rd(D / 'mjo' / 'v5_skill_day_by_group.csv')}
    pp = {(r['group'], r['pair']): r for r in rd(D / 'mjo' / 'v5_skill_day_pairs.csv')}
    def pr(g, a, b):
        r = pp[(g, f'{a} - {b}')]
        return f"{dash(fl(r['diff']))} d [{dash(fl(r['ci_lo']))}, {dash(fl(r['ci_hi']))}], {r['grade']}"
    CAP['C01'] += (f" **Old plain (v4), same starts and code:** all {fl(sk[('all', OP)]['skill_day']):.1f} d, inactive {fl(sk[('inactive', OP)]['skill_day']):.1f}, active {fl(sk[('active', OP)]['skill_day']):.1f}; "
                   f"old plain − IFS {pr('all', OP, 'IFS reforecast')}; **v2b − old plain** all {pr('all', NL, OP)}, inactive {pr('inactive', NL, OP)}, active {pr('active', NL, OP)}, "
                   f"DJF {pr('DJF', NL, OP)}, MAM {pr('MAM', NL, OP)}, JJA {pr('JJA', NL, OP)}, SON {pr('SON', NL, OP)} · `v1.5/slides_v5/tables_C_oldnew/mjo/v5_skill_day_by_group.csv`, `v5_skill_day_pairs.csv`")
    CAP['C01c'] += ' **Old plain (v4):** ' + '; '.join(f"{g.replace('-', '–')} {fl(sk[(g, OP)]['skill_day']):.1f} d (v2b − old plain {pr(g, NL, OP)})" for g in ('P8-1', 'P2-3', 'P4-5', 'P6-7')) + ' · `tables_C_oldnew/mjo/`'
    ap = {(r['system'], int(r['lead'])): r for r in rd(D / 'mjo' / 'v5_amp_phase_by_lead.csv') if r['group'] == 'active'}
    CAP['C01b'] += (f" **Old plain (v4):** amplitude ratio day 7 {fl(ap[(OP, 7)]['amp_ratio_members_raw']):.2f}, phase error day 28 {fl(ap[(OP, 28)]['phase_err_members_raw']):+.1f}° "
                    f"[{fl(ap[(OP, 28)]['phase_err_mem_lo']):+.1f}, {fl(ap[(OP, 28)]['phase_err_mem_hi']):+.1f}] · `tables_C_oldnew/mjo/v5_amp_phase_by_lead.csv`")
    hs = {(r['group'], r['field'], r['system'], r['window']): r for r in rd(D / 'hov' / 'v5_hov_scores.csv')}
    pv = {(r['system'], r['group']): r for r in rd(D / 'hov' / 'v5_propagation.csv')}
    for fid, g in (('C02', 'P4-5'), ('C02s', 'P2-3')):
        CAP[fid] += f" **Old plain (v4):** pattern r {fl(hs[(g, 'olr', OP, 'w1-4')]['pattern_corr']):.2f} (week 4 {fl(hs[(g, 'olr', OP, 'w4')]['pattern_corr']):.2f}) · `tables_C_oldnew/hov/v5_hov_scores.csv`"
    CAP['C02'] += f" Old plain phase speed days 1–20 {fl(pv[(OP, 'active')]['speed_members_deg_per_day']):.1f} °/day ({pv[(OP, 'active')]['grade']})."
    br = {(r['system'], r['field'], r['band']): r for r in rd(D / 'waves' / 'v5_spectral_band_ratio.csv')}
    CAP['C03r'] += (" **Old plain (v4) band ratios (grade vs 1):** " + '; '.join(f"{b} {fl(br[(OP, 'olr', k)]['spectral_power_ratio_d1_45']):.2f} ({br[(OP, 'olr', k)]['grade_vs_1']})"
                                                                              for b, k in (('Kelvin', 'kelvin'), ('ER', 'er'), ('MRG', 'mrg'), ('MJO', 'mjo'))) + ' · `tables_C_oldnew/waves/v5_spectral_band_ratio.csv`')
    fb = {(r['system'], r['band'], r['window']): r for r in rd(D / 'waves' / 'v5_filtered_by_lead.csv') if r['field'] == 'olr'}
    CAP['C03b'] += (" **Old plain (v4):** " + ' · '.join(f"{b} " + '/'.join(f"{fl(fb[(OP, k, w)]['value']):.2f}" for w in ('days 1-15', 'days 16-30', 'days 31-45'))
                                                      for b, k in (('MJO', 'mjo'), ('Kelvin', 'kelvin'), ('ER', 'er'), ('MRG', 'mrg'))) + ' · `tables_C_oldnew/waves/v5_filtered_by_lead.csv`')
    tc = {(r['group'], r['index'], r['system'], r['window']): r for r in rd(D / 'tele' / 'v5_tele_cor.csv')}
    CAP['C04'] += (" **Old plain (v4) week 3:** " + ', '.join(f"{k.upper()} {fl(tc[('DJF', k, OP, 'w3')]['value']):.2f}" for k in ('nao', 'pna', 'ao', 'sam')) +
                   "; v2b − old plain (week 3): " + ', '.join(f"{k.upper()} {fl(r['diff']):+.2f} ({r['grade']})" for k in ('nao', 'pna', 'ao', 'sam')
                                                         for r in [next(x for x in rd(D / 'tele' / 'v5_tele_pairs.csv') if x['group'] == 'DJF' and x['index'] == k and x['window'] == 'w3' and x['pair'] == f'{NL} - {OP}')]) +
                   " · `tables_C_oldnew/tele/v5_tele_pairs.csv`")
    Do, Dn = wk_load('ucs2s_plain'), wk_load(NEW)
    Mo = wk_regions(Do['freq'], Do['ks'])
    pkold = {rg: float(Do[comp][Mo[rg]].max()) for rg, comp in (('kelvin', 'sym'), ('er', 'sym'), ('mjo', 'sym'), ('mrg', 'anti'))}
    CAP['C03a'] += f" **Old plain (v4) peaks:** Kelvin {pkold['kelvin']:.2f}, ER {pkold['er']:.2f}, MJO {pkold['mjo']:.2f} (n = {Do['n']}) · `v1.5/helperC/waves/ucs2s_plain.npz`."
    CAP['C03c'] += f" Old plain (v4) MRG peak {pkold['mrg']:.2f}."
    CAP['C03p'] += f" Old plain (v4): Kelvin {pkold['kelvin']:.2f}, ER {pkold['er']:.2f}, MJO {pkold['mjo']:.2f}, MRG {pkold['mrg']:.2f}."
    en = {(r['system'], r['window'], r['metric']): r for r in rd(CFG.ENSO_NEW / 'c06_nino34.csv')}
    ep = {(r['pair'], r['window'], r['metric']): r for r in rd(CFG.ENSO_NEW / 'c06_nino34_pairs.csv')}
    ec = {(r['field'], r['group'], r['system']): r for r in rd(CFG.ENSO_NEW / 'c06_enso_composites.csv')}
    q1, q2 = ep[(f'{NL} - {OP}', 'w34', 'rmse')], ep[(f'{NL} - {OP}', 'w34', 'tendency_acc')]
    CAP['C06'] += (f" **Old plain (v4):** weeks 3–4 RMSE {fl(en[(OP, 'w34', 'rmse')]['value']):.2f} K, change-skill correlation {fl(en[(OP, 'w34', 'tendency_acc')]['value']):.2f}; "
                   f"week-1 RMSE {fl(en[(OP, 'w1', 'rmse')]['value']):.3f} (v2b {fl(en[(NL, 'w1', 'rmse')]['value']):.3f}); v2b − old plain: RMSE {fl(q1['diff']):+.3f} K [{fl(q1['ci_lo']):+.3f}, {fl(q1['ci_hi']):+.3f}], {q1['grade']}; "
                   f"change-skill {fl(q2['diff']):+.2f} [{fl(q2['ci_lo']):+.2f}, {fl(q2['ci_hi']):+.2f}], {q2['grade']}; composites rain amplitude {fl(ec[('tp24', 'all', OP)]['amp_ratio']):.2f} (pattern r {fl(ec[('tp24', 'all', OP)]['pattern_corr']):.2f}), "
                   f"z500 amplitude {fl(ec[('z500', 'all', OP)]['amp_ratio']):.2f} (pattern r {fl(ec[('z500', 'all', OP)]['pattern_corr']):.2f}).")



RUN = {'C01': c01, 'C01c': c01c, 'C01b': c01b, 'C02': c02_all, 'C03': c03_bg_all, 'C03r': c03_all, 'C03b': c03b, 'C04': c04, 'C06': c06}
ORDER = ['C01', 'C01c', 'C01b', 'C02', 'C02s', 'C03a', 'C03c', 'C03p', 'C03r', 'C03b', 'C04', 'C06']


def main(argv):
    import json
    V2.mark_colorbars()
    want = argv if argv and 'all' not in argv else list(RUN)
    for w in want:
        RUN[w]()
    bad, report = 0, {}
    for fid, (f, path) in V2.FIGS.items():
        errs, info = V2.check(fid, f, path)
        report[fid] = dict(file=path.name, px=info[:2], bytes=info[2], data_axes=info[3], colorbars=info[4], errors=errs)
        print(f'{fid:5s} {path.name:45s} {info[0]}x{info[1]} {info[2] / 1e3:6.0f} kB axes={info[3]} cbars={info[4]} '
              + ('OK' if not errs else 'FAIL: ' + '; '.join(errs)))
        bad += bool(errs)
    oldnew_caps()
    cp = OUT / 'captions_v5_C.md'
    old = {}
    if cp.exists():
        for ln in cp.read_text().splitlines():
            m = re.match(r'- \*\*(\S+)\*\*', ln)
            if m:
                old[m.group(1)] = ln
    for fid, txt in CAP.items():
        old[fid] = f'- **{fid}** (`{V2.FIGS[fid][1].name}`): ' + txt.replace(NL, 'UC-S2S')
    hdr = ('# Captions v5, C set (modes, MJO, waves): UC-S2S **baseline v2b** (`ucs2s_v2b`: plain UC-S2S V2, corrected inputs, MC dropout on, independent seeds per start; 30 members, 403 starts) vs FuXi-S2S vs IFS reforecast. '
           'One line per figure: what it shows · key numbers with grades · system versions, members, n starts · source files under `runs/bing/eval/`. All exploratory. FuXi-S2S 30 members; '
           'IFS = **IFS reforecast** (model version 2025, 11 members = 1 control + 10 perturbed, 2019–24; modes extraction bing-modes 55c0608); IFS real time not drawn. The old plain run (`ucs2s_plain`, day-1 SST jump +1.1 K from the input files) is given in the text as "old plain (v4)". '
           'Every comparison is paired on the starts common to the three systems, at 11 members per system (UC-S2S and FuXi: 10 random 11-member draws for ensemble means, members 0–10 for member statistics; WK spectra members 0–9). '
           'Grades: robust = 95 % block-bootstrap CI excludes 0 and same sign in the first and second half of the common starts (date order; all starts are 2019–24); suggestive = CI only; noise. '
           'Producer: s2storm branch `bing-figs-v5-C`, `figures/earlier_sets/bing_v5_C_tables.py` + `figures/earlier_sets/bing_slides_v5_C.py` (+ `bing_v5_C_modes_score.py`, `bing_v5_C_waves.py`, `bing_v5_C_enso.py`); tables `runs/bing/eval/v1.5/slides_v5/tables_C/` (v2b, FuXi, IFS) and `tables_C_oldnew/` (v2b, old plain, FuXi, IFS on the same starts). '
           'v2b scoring tree: `runs/bing/eval/modes/v2b/` (MJO/tele/ENSO per-start files; the extraction `modes/extract/ucs2s_v2b` applies the native sst/swvl1/stl1 masks, the old `modes/extract/ucs2s_plain` is pre-fix: only Niño-3.4-type coastal fields differ for that reason, MJO/tele/WK use OLR, u850, z500 only). '
           'C07 dropped, C03s dropped (redundant with C03r). Blocking test and what changed vs v4: see `slides_v5/HELPER_C_v5_summary.md`.\n')
    cp.write_text(hdr + '\n'.join(old[k] for k in ORDER if k in old) + '\n')
    (OUT / 'checks_v5_C.json').write_text(json.dumps(report, indent=1, ensure_ascii=False))
    print('FAILED' if bad else 'ALL CHECKS PASSED', f'({len(V2.FIGS)} figures)')
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
