#!/usr/bin/env python
"""numbers_v6_C.md: every number a slide may quote from the v6 C figures (four systems). Sources: slides_v5/tables_C_oldnew (paired 4-system tables), slides_v6/tables_C (WK power/background, 4 systems),
modes/v2b/helperC/enso (C06)."""
import os
import csv
from pathlib import Path
R = Path(os.environ.get('AURORA_ROOT', '/lus/flare/projects/S2Storm/s2storm') + '/runs/bing/eval')
T = R / 'v1.5' / 'slides_v5' / 'tables_C_oldnew'
W = R / 'v1.5' / 'slides_v6' / 'tables_C'
E = R / 'modes' / 'v2b' / 'helperC' / 'enso'
OUT = R / 'v1.5' / 'slides_v6' / 'numbers_v6_C.md'
rd = lambda p: list(csv.DictReader(open(p)))  # noqa: E731
f = lambda x, n=1: f'{float(x):.{n}f}'  # noqa: E731
SY = ['UC-S2S v2b', 'UC-S2S plain', 'FuXi-S2S', 'IFS reforecast']
NM = {'UC-S2S v2b': 'UC-S2S (fixed inputs)', 'UC-S2S plain': 'UC-S2S (old inputs)', 'FuXi-S2S': 'FuXi-S2S', 'IFS reforecast': 'IFS reforecast'}
L = ['# numbers_v6_C: family C (modes, MJO, waves, ENSO), four systems', '',
     'Systems: fixed inputs = `ucs2s_v2b`, old inputs = `ucs2s_plain`, FuXi-S2S, IFS reforecast (2019-24, model version 2025, 11 members). Ensemble means at 11 members per system; grades = paired block bootstrap (robust / suggestive / noise), exploratory. '
     'Old vs fixed inputs = whole baseline change (input fix + boundary-fix code 7ceed2a + independent per-start seeds).', '']
# MJO skill days
sk = {(r['group'], r['system']): r for r in rd(T / 'mjo' / 'v5_skill_day_by_group.csv')}
pp = {(r['group'], r['pair']): r for r in rd(T / 'mjo' / 'v5_skill_day_pairs.csv')}
L += ['## MJO skill: days until bivariate RMM COR (11-member ensemble mean, drift-corrected) falls to 0.5 (C01, C01c)',
      'Source: `v1.5/slides_v5/tables_C_oldnew/mjo/v5_skill_day_by_group.csv` (cols skill_day, ci_lo, ci_hi, n), pairs `v5_skill_day_pairs.csv`. 185 common starts (2019-24); CI = 95 % block bootstrap (blocks of 4, 1000 draws).', '',
      '| group | n | fixed inputs [CI] | old inputs [CI] | FuXi [CI] | IFS [CI] |', '|---|---|---|---|---|---|']
for g in ['all', 'DJF', 'MAM', 'JJA', 'SON', 'active', 'inactive', 'P8-1', 'P2-3', 'P4-5', 'P6-7']:
    L.append(f"| {g} | {sk[(g, SY[0])]['n']} | " + ' | '.join(f"{f(sk[(g, s)]['skill_day'])} [{f(sk[(g, s)]['ci_lo'])}, {f(sk[(g, s)]['ci_hi'])}]" for s in SY) + ' |')
L += ['', 'Paired differences of skill days (A - B, 95 % CI, grade):', '', '| group | fixed - old | fixed - IFS | fixed - FuXi | old - IFS | old - FuXi | FuXi - IFS |', '|---|---|---|---|---|---|---|']
pairs = ['UC-S2S v2b - UC-S2S plain', 'UC-S2S v2b - IFS reforecast', 'UC-S2S v2b - FuXi-S2S', 'UC-S2S plain - IFS reforecast', 'UC-S2S plain - FuXi-S2S', 'FuXi-S2S - IFS reforecast']
for g in ['all', 'DJF', 'MAM', 'JJA', 'SON', 'active', 'inactive', 'P8-1', 'P2-3', 'P4-5', 'P6-7']:
    L.append(f'| {g} | ' + ' | '.join(f"{float(pp[(g, p)]['diff']):+.1f} [{float(pp[(g, p)]['ci_lo']):+.1f}, {float(pp[(g, p)]['ci_hi']):+.1f}] {pp[(g, p)]['grade']}" for p in pairs) + ' |')
# amp/phase
ap = {(r['group'], r['system'], int(r['lead'])): r for r in rd(T / 'mjo' / 'v5_amp_phase_by_lead.csv')}
L += ['', '## MJO amplitude ratio and phase error of members (C01b; members 0-10 raw, active starts n = ' + ap[('active', SY[0], 1)]['n'] + ')',
      'Source: `tables_C_oldnew/mjo/v5_amp_phase_by_lead.csv` (group=active); phase error < 0 = too slow; CI 95 % block bootstrap.', '',
      '| lead (d) | metric | fixed | old | FuXi | IFS |', '|---|---|---|---|---|---|']
for ld in (7, 14, 21, 28, 35, 45):
    L.append(f'| {ld} | amplitude / ERA5 | ' + ' | '.join(f"{f(ap[('active', s, ld)]['amp_ratio_members_raw'], 2)} [{f(ap[('active', s, ld)]['amp_ratio_lo'], 2)}, {f(ap[('active', s, ld)]['amp_ratio_hi'], 2)}]" for s in SY) + ' |')
    L.append(f'| {ld} | phase error (deg) | ' + ' | '.join(f"{float(ap[('active', s, ld)]['phase_err_members_raw']):+.1f} [{float(ap[('active', s, ld)]['phase_err_mem_lo']):+.1f}, {float(ap[('active', s, ld)]['phase_err_mem_hi']):+.1f}]" for s in SY) + ' |')
# hov
hs = {(r['group'], r['field'], r['system'], r['window']): r for r in rd(T / 'hov' / 'v5_hov_scores.csv')}
pv = {(r['system'], r['group']): r for r in rd(T / 'hov' / 'v5_propagation.csv')}
L += ['', '## Hovmoller (C02 P4-5, C02s P2-3): pattern correlation with ERA5, OLR, 40-220E (no CI)', 'Source: `tables_C_oldnew/hov/v5_hov_scores.csv`.', '',
      '| group | n | window | fixed | old | FuXi | IFS |', '|---|---|---|---|---|---|---|']
for g in ('P4-5', 'P2-3'):
    for w in ('w1-4', 'w4'):
        L.append(f"| {g} | {hs[(g, 'olr', SY[0], w)]['n']} | days 1-28 / week 4: {w} | " + ' | '.join(f"{float(hs[(g, 'olr', s, w)]['pattern_corr']):.2f}" for s in SY) + ' |')
L += ['', 'RMM phase speed days 1-20, all active starts (ERA5 ' + f(pv[(SY[0], 'active')]['speed_obs_deg_per_day']) + ' deg/day), `v5_propagation.csv`:', '',
      '| fixed | old | FuXi | IFS |', '|---|---|---|---|', '| ' + ' | '.join(f"{f(pv[(s, 'active')]['speed_members_deg_per_day'])} ({pv[(s, 'active')]['grade']})" for s in SY) + ' |']
# waves ratio
sr = {(r['system'], r['field'], r['band']): r for r in rd(T / 'waves' / 'v5_spectral_band_ratio.csv')}
L += ['', '## WK band power ratio forecast / ERA5, OLR, days 1-45, members 0-9 (C03r): summary', 'Source: `tables_C_oldnew/waves/v5_spectral_band_ratio.csv` (col spectral_power_ratio_d1_45, grade_vs_1); 185 common starts; 1 = right.', '',
      '| band | fixed | old | FuXi | IFS |', '|---|---|---|---|---|']
for b in ('kelvin', 'er', 'mrg', 'mjo'):
    L.append(f'| {b} | ' + ' | '.join(f"{float(sr[(s, 'olr', b)]['spectral_power_ratio_d1_45']):.2f} ({sr[(s, 'olr', b)]['grade_vs_1']})" for s in SY) + ' |')
sb = {(r['system'], r['field'], r['subband']): r for r in rd(T / 'waves' / 'v5_spectral_subbands.csv')}
hs_, kc = 'periods < 3 d, |k| <= 15 (sym)', 'Kelvin core: k 2-8, periods 4-10 d, h 8-90 m (sym)'
L += ['', f"Periods < 3 d, |k| <= 15 (sym) power ratio: " + ' / '.join(f"{float(sb[(s, 'olr', hs_)]['power_ratio']):.2f}" for s in SY) + f"; Kelvin core (k 2-8, 4-10 d): " + ' / '.join(f"{float(sb[(s, 'olr', kc)]['power_ratio']):.2f}" for s in SY) + ' (fixed / old / FuXi / IFS).']
fb = {(r['system'], r['band'], r['window']): r for r in rd(T / 'waves' / 'v5_filtered_by_lead.csv') if r['field'] == 'olr' and r['metric'] == 'var_ratio'}
L += ['', 'Filtered wave variance ratio, days 31-45 (`v5_filtered_by_lead.csv`; fixed / old / FuXi / IFS): ' + '; '.join(f"{b} " + ' / '.join(f"{float(fb[(s, b, 'days 31-45')]['value']):.2f}" for s in SY) for b in ('mjo', 'kelvin', 'er', 'mrg'))]
# WK power/background
wb = {(r['dataset'], r['region']): r for r in rd(W / 'v6_wk_power_background.csv')}
L += ['', '## WK power / background (C03a sym, C03c anti, C03p): peak and mean inside the Kelvin / ER / MJO (sym) and MRG (anti) boxes',
      'Source: `v1.5/slides_v6/tables_C/v6_wk_power_background.csv` (script `bing_slides_v6_C.py`: wkbg_numbers). Raw power days 1-45, members 0-9, background = own mean(sym, anti) smoothed (10 x 1-2-1 in f and k); 402 windows (IFS 185); ERA5 on each system\'s own windows. No CI.', '',
      '| dataset | n | Kelvin peak (mean) | ER peak (mean) | MJO peak (mean) | MRG peak (mean) |', '|---|---|---|---|---|---|']
rows = [(NM[s], s) for s in SY]
for s in SY:
    rows.append((f"ERA5 ({NM[s]} windows)", f"ERA5 ({NM[s]} windows)"))
order = []
for s in SY:
    order += [(NM[s], s), (f"ERA5 ({NM[s]} windows)", f"ERA5 ({NM[s]} windows)")]
for nm, key in order:
    L.append(f"| {nm} | {wb[(key, 'kelvin')]['n']} | " + ' | '.join(f"{float(wb[(key, r)]['peak']):.2f} ({float(wb[(key, r)]['mean']):.2f})" for r in ('kelvin', 'er', 'mjo', 'mrg')) + ' |')
L += ['', 'Power-ratio view of the same data (peak model / peak ERA5 on the same windows):', '', '| system | Kelvin | ER | MJO | MRG |', '|---|---|---|---|---|']
for s in SY:
    L.append(f'| {NM[s]} | ' + ' | '.join(f"{float(wb[(s, r)]['peak']) / float(wb[(f'ERA5 ({NM[s]} windows)', r)]['peak']):.2f}" for r in ('kelvin', 'er', 'mjo', 'mrg')) + ' |')
wr = {(r['system'], r['freq_band'], r['component']): r for r in rd(W / 'v6_wk_raw_ratio_by_freq.csv')}
L += ['', 'Raw OLR power ratio forecast/ERA5, |k| <= 15, by frequency band (`v6_wk_raw_ratio_by_freq.csv`; sym / anti):', '', '| system | f < 0.1 cpd | 0.1-0.25 | >= 0.25 |', '|---|---|---|---|']
for s in SY:
    L.append(f'| {NM[s]} | ' + ' | '.join(f"{float(wr[(s, b, 'sym')]['raw_ratio_all_k']):.2f} / {float(wr[(s, b, 'anti')]['raw_ratio_all_k']):.2f}" for b in ('f < 0.1 cpd', '0.1 <= f < 0.25', 'f >= 0.25')) + ' |')
# tele
tc = {(r['group'], r['index'], r['system'], r['window']): r for r in rd(T / 'tele' / 'v5_tele_cor.csv')}
tp = {(r['group'], r['index'], r['window'], r['pair']): r for r in rd(T / 'tele' / 'v5_tele_pairs.csv')}
L += ['', '## Teleconnection indices (C04), DJF, n = ' + tc[('DJF', 'nao', SY[0], 'w3')]['n'], 'Source: `tables_C_oldnew/tele/v5_tele_cor.csv`, `v5_tele_pairs.csv`.', '',
      '| index | week | fixed | old | FuXi | IFS |', '|---|---|---|---|---|---|']
for k in ('nao', 'pna', 'ao', 'sam'):
    for w in ('w3', 'w4', 'skill_day'):
        L.append(f"| {k.upper()} | {'lead (d) of COR 0.5' if w == 'skill_day' else w} | " + ' | '.join(f"{float(tc[('DJF', k, s, w)]['value']):.2f}" if w != 'skill_day' else f"{float(tc[('DJF', k, s, w)]['value']):.1f}" for s in SY) + ' |')
L += ['', 'Week-3 paired differences (fixed - X):', '', '| index | - old | - FuXi | - IFS |', '|---|---|---|---|']
for k in ('nao', 'pna', 'ao', 'sam'):
    L.append(f'| {k.upper()} | ' + ' | '.join(f"{float(tp[('DJF', k, 'w3', 'UC-S2S v2b - ' + b)]['diff']):+.2f} {tp[('DJF', k, 'w3', 'UC-S2S v2b - ' + b)]['grade']}" for b in ('UC-S2S plain', 'FuXi-S2S', 'IFS reforecast')) + ' |')
# enso
en = {(r['system'], r['window'], r['metric']): r for r in rd(E / 'c06_nino34.csv')}
ep = {(r['pair'], r['window'], r['metric']): r for r in rd(E / 'c06_nino34_pairs.csv')}
ec = {(r['field'], r['group'], r['system']): r for r in rd(E / 'c06_enso_composites.csv')}
S3 = SY[:3]
L += ['', '## ENSO / Nino-3.4 (C06), 403 starts, no IFS (no SST in the reforecast archive)', 'Source: `modes/v2b/helperC/enso/c06_nino34.csv`, `c06_nino34_pairs.csv`, `c06_enso_composites.csv`.', '',
      '| metric | window | fixed | old | FuXi |', '|---|---|---|---|---|']
for m in ('rmse', 'tendency_acc'):
    for w in ('w1', 'w34'):
        L.append(f'| {m} | {w} | ' + ' | '.join(f"{float(en[(s, w, m)]['value']):.3f}" for s in S3) + ' |')
for m in ('rmse', 'tendency_acc'):
    for a in ('UC-S2S plain', 'FuXi-S2S'):
        r = ep[(f'UC-S2S v2b - {a}', 'w34', m)]
        L.append(f"| fixed - {a} {m} | w34 | {float(r['diff']):+.3f} [{float(r['ci_lo']):+.3f}, {float(r['ci_hi']):+.3f}] {r['grade']} | | |")
for fld in ('tp24', 'z500'):
    L.append(f'| composite amplitude / ERA5 {fld} (pattern r) | El Nino - La Nina | ' + ' | '.join(f"{float(ec[(fld, 'all', s)]['amp_ratio']):.2f} ({float(ec[(fld, 'all', s)]['pattern_corr']):.2f})" for s in S3) + ' |')
OUT.write_text('\n'.join(L) + '\n')
print('wrote', OUT)
