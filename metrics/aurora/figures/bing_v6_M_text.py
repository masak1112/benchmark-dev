"""v6 M: numbers_v6_M.md and captions_v6_M.md from work_M/res.pkl (every number comes from tables_M/*.csv = res.pkl)."""
import sys as _sys, pathlib as _pl
_A = next(q for q in _pl.Path(__file__).resolve().parents if (q / 'aurora_eval').is_dir())
_sys.path[:0] = [str(_A)] + [str(_A / d) for d in ('scripts', 'figures', 'figures/earlier_sets', 'figures/archive')]
import pickle
import sys
from pathlib import Path

import numpy as np  # noqa: E402

import bing_v6_M_lib as L  # noqa: E402

V6 = L.R / 'runs/bing/eval/v1.5/slides_v6'
res = pickle.load(open(V6 / 'work_M/res.pkl', 'rb'))
SY = L.SYSTEMS
SH = {'ucs2s_v2b': 'UC-S2S fixed', 'ucs2s_plain': 'UC-S2S old', 'fuxi': 'FuXi', 'ifs_rf': 'IFS rf'}
FID = {'sasia': 1, 'easia': 2, 'wafr': 3, 'namer': 4, 'ausmar': 5, 'samer': 6}
WN = ['w1', 'w2', 'w3', 'w4', 'w5', 'w6', 'w34', 'w56']
T = 'tables_M/monsoon_crpss_ifscommon.csv'


def f(x, d=3):
    return f'{x:+.{d}f}'


def ci(d, k=3):
    return f'{d["value"]:+.{k}f} [{d["lo"]:+.{k}f}, {d["hi"]:+.{k}f}]'


out = ['# numbers_v6_M: monsoon regions (family M), v6, 2026-11-25', '',
       'Helper M. Code: worktree `R/code/s41/figs_v6_M` (branch `bing-figs-v6-M`): `scripts/bing_v6_M_{lib,extract,analysis,figs,text}.py`. R = /lus/flare/projects/S2Storm/s2storm. '
       'Tables: `R/runs/bing/eval/v1.5/slides_v6/tables_M/*.csv` (all numbers below). Blocking test: `blocking_test_M/check_report.md` (PASS).', '',
       '## Definitions', '',
       '- Systems: `ucs2s_v2b` = UC-S2S (fixed inputs; 30 members), `ucs2s_plain` = UC-S2S (old inputs; 30), `fuxi` = FuXi-S2S (30), `ifs_rf` = IFS reforecast (11 members, 2019-24 starts only). "Old vs fixed" = whole baseline change, not the input fix alone.',
       '- Region boxes (g15 cells whose centre lies in the box, cos-lat weights, the package area mean `core.amean`): South Asian 5-30N 65-100E JJAS; East Asian 20-40N 100-140E JJA; West African 0-20N 20W-30E JJAS; North American 10-30N 115-90W JAS; Australian-Maritime 20S-0 110-150E DJF; South American 25-5S 70-40W DJF.',
       '- Start selection: a start is in the season if all 7 valid days of week 3 (start + 15 ... start + 21 d) fall in the season months (rule "all7"). The same starts are used for weeks 1-6 (lead windows follow the start, not the season). Weeks 3-4 (w34) = days 15-28, so its second week can fall up to 7 days outside the season. Alternative rule (at least 4 of 7 days, "maj") gives only slightly more starts (table below; not used).',
       '- Four-system figures/tables: starts scored and used by all four systems in that window and in the season = IFS-reforecast common starts (2019-24 only). Pair grades vs FuXi and vs old use all starts both systems scored in the season (2019-26; halves 2019-24 | 2025-26 = the package rule); pair vs IFS uses the IFS-common starts with halves 2019-21 | 2022-24 (v5 convention, `bing_ifs_compare.py`).',
       '- CRPSS = 1 - sum_starts(area-mean fair CRPS) / sum_starts(area-mean CRPS of the trend-adjusted climatology ensemble), drift-corrected (leave-one-year-out, package `crps_dc.npy` and `CCtrend`), each system against its own ERA5 sampling and reference; 95 % CI = moving-block bootstrap over the season starts in date order (block 4, 1,000 draws, seed 20261113). Centred ACC = per-grid-point correlation across the season starts of (drift-corrected ensemble mean - trend clim.) with (ERA5 - trend clim.), cos-lat mean over the box (package `acc_from_sums`), same bootstrap. Bias = raw (not drift-corrected) ensemble-mean minus ERA5 window-mean rain in mm/day, box mean, mean over starts, CI = block bootstrap of the start mean. Weeks 1-6 = windows w1-w6, weeks 3-4 = w34, weeks 5-6 = w56.',
       '- Paired difference (CRPSS_fixed - CRPSS_other, same method, seed 20261111) graded with the package rule (robust = CI excludes 0 and same sign in both halves; suggestive = CI only; noise). Cap: a grade is lowered from robust to suggestive (marked †) where a half has < 20 starts or is missing (IFS: no 2025-26). Table "Paired" gives the rule grade and the capped grade.',
       '- Rainfall CRPSS in these boxes is a regional mean of per-point CRPS: values near 0 or negative in weeks 3-4 mean no skill over the trend-adjusted climatology.', '',
       '## Number of starts per region (`tables_M/monsoon_n_starts.csv`)', '',
       '| region | season | all403, rule all7 | rule maj | IFS-common w34 | v2b and FuXi common w34 |', '|---|---|---|---|---|---|']
for rn, v in L.REGIONS.items():
    n = res['n'][rn]
    out.append(f"| {rn} {v[0]}..{v[1]}N {v[2]}..{v[3]}E | {''.join('JFMAMJJASOND'[m - 1] for m in sorted(v[4], key=lambda m: (m + 6) % 12))} | {n['all7']} | {n['maj']} | {n['ifs_common_w34']} | {n['v2b_fuxi_w34']} |")
out += ['', '## Rainfall (tp24) CRPSS weeks 3-4 (w34), trend-adjusted climatology, IFS-common starts (`monsoon_crpss_ifscommon.csv`, field tp24)', '',
        '| region | n | ' + ' | '.join(SH[s] for s in SY) + ' |', '|---|---|' + '---|' * 4]
for rn in L.REGIONS:
    out.append(f"| {rn} | {res['sys'][(rn, 'tp24', 'w34', SY[0])]['n']} | " + ' | '.join(ci(res['sys'][(rn, 'tp24', 'w34', s)]) for s in SY) + ' |')
out += ['', 'Same for the three non-IFS systems on all common starts of the three (2019-26; `monsoon_crpss_allstarts_3sys.csv`):', '',
        '| region | n | ' + ' | '.join(SH[s] for s in SY[:3]) + ' |', '|---|---|' + '---|' * 3]
for rn in L.REGIONS:
    out.append(f"| {rn} | {res['sysall'][(rn, 'tp24', 'w34', SY[0])]['n']} | " + ' | '.join(ci(res['sysall'][(rn, 'tp24', 'w34', s)]) for s in SY[:3]) + ' |')
out += ['', '## Paired weeks-3-4 rainfall CRPSS differences (fixed - other), x100 (`monsoon_paired_rain_w34.csv`)', '',
        '| region | vs | n | halves n | Δ×100 [95 % CI] | half 1 | half 2 | rule grade | grade (capped) | note |', '|---|---|---|---|---|---|---|---|---|---|']
for rn in L.REGIONS:
    for o, lab in (('ifs_rf', 'IFS rf'), ('fuxi', 'FuXi'), ('ucs2s_plain', 'old')):
        d = res['pair'][(rn, o)]
        out.append(f"| {rn} | {lab} | {d['n']} | {d['n_h'][0]}/{d['n_h'][1]} | {d['diff'] * 100:+.2f} [{d['lo'] * 100:+.2f}, {d['hi'] * 100:+.2f}] | "
                   f"{d['h'][0] * 100:+.2f} | {d['h'][1] * 100:+.2f} | {d['grade_rule']} | **{d['grade']}**{' †' if d['capped'] and d['grade_rule'] != 'noise' else ''} | {d['reason'].replace('|', '/')} |")
out += ['', 'Halves: vs FuXi / old = 2019-24 | 2025-26; vs IFS = 2019-21 | 2022-24. "suggestive at most" applies to every † row (IFS: 2025-26 missing; small halves < 20).', '']
for field, ttl in (('tp24', 'Rainfall CRPSS by lead window'), ('t2m', 't2m CRPSS'), ('u850', 'u850 CRPSS')):
    out += [f'## {ttl} (IFS-common starts, trend ref.; value [95 % CI])', '']
    wins = WN if field == 'tp24' else ['w34', 'w56']
    for rn in L.REGIONS:
        out += [f'**{rn}** (n = {res["sys"][(rn, field, "w34", SY[0])]["n"]} at w34)', '', '| window | ' + ' | '.join(SH[s] for s in SY) + ' |', '|---|' + '---|' * 4]
        for w in wins:
            out.append(f'| {w} | ' + ' | '.join(ci(res['sys'][(rn, field, w, s)]) for s in SY) + ' |')
        out.append('')
out += ['## Rainfall centred ACC by lead window (IFS-common starts, trend ref.; `monsoon_acc_rain.csv`)', '']
for rn in L.REGIONS:
    out += [f'**{rn}**', '', '| window | ' + ' | '.join(SH[s] for s in SY) + ' |', '|---|' + '---|' * 4]
    for w in WN:
        out.append(f'| {w} | ' + ' | '.join(ci(res['acc'][(rn, w, s)], 3) for s in SY) + ' |')
    out.append('')
out += ['## Rainfall raw bias vs ERA5, box mean (mm/day; `monsoon_bias_rain_raw.csv`; ERA5 mean of the window in the last column)', '']
for rn in L.REGIONS:
    out += [f'**{rn}**', '', '| window | ' + ' | '.join(SH[s] for s in SY) + ' | ERA5 mean (fixed-system sampling) |', '|---|' + '---|' * 5]
    for w in WN:
        out.append(f'| {w} | ' + ' | '.join(ci(res['bias'][(rn, w, s)], 2) for s in SY) + f" | {res['bias'][(rn, w, 'ucs2s_v2b')]['obs']:.2f} |")
    out.append('')
open(V6 / 'numbers_v6_M.md', 'w').write('\n'.join(out) + '\n')

# ---------------------------------------------------------------- captions
cap = ['# captions_v6_M (family M, monsoon regions). One line per figure; numbers from numbers_v6_M.md / tables_M. Members: UC-S2S 30, FuXi 30, IFS reforecast 11. IFS product = reforecast (2019-24).', '']
cap.append('Caveat: "old vs fixed inputs" = whole baseline change (input fix + boundary-fix code 7ceed2a + independent per-start seeds), not the input fix alone.')
cap.append('')
for rn, i in FID.items():
    v = L.REGIONS[rn]
    n = res['sys'][(rn, 'tp24', 'w34', SY[0])]['n']
    box = f'{v[5]}; starts with all of week-3 valid dates (start+15..21 d) in season, common to all four systems, n = {n} (2019-24)'
    g = lambda d, k=3: ' / '.join(f"{SH[s]} {res[d[0]][d[1] + (s,)]['value']:+.{k}f}" for s in SY)  # noqa: E731
    cap.append(f"- **M1{i}_{rn}_rain_skill.png** Rainfall CRPSS (trend-adj. clim.), centred ACC and raw bias (mm/day) vs forecast week 1-6, {box}; 95 % block-bootstrap CIs. "
               f"Weeks 3-4 CRPSS: {g(('sys', (rn, 'tp24', 'w34')))}; week 1: {g(('sys', (rn, 'tp24', 'w1')))}; ACC weeks 3-4: {g(('acc', (rn, 'w34')))}; bias weeks 3-4 (mm/day): {g(('bias', (rn, 'w34')), 2)} "
               f"(ERA5 mean {res['bias'][(rn, 'w34', 'ucs2s_v2b')]['obs']:.2f}). Source `tables_M/monsoon_crpss_ifscommon.csv`, `monsoon_acc_rain.csv`, `monsoon_bias_rain_raw.csv`. Exploratory.")
    cap.append(f"- **M2{i}_{rn}_rain_bias_maps_w34.png** Weeks 3-4 raw rainfall bias (ensemble mean - ERA5, mm/day; blue = too wet, red = too dry) maps of the four systems with the {v[5].split(' (')[0]} box dashed, n = {n} starts (same set as M1{i}). "
               f"Box-mean bias (mm/day): {g(('bias', (rn, 'w34')), 2)}. Source `tables_M/monsoon_bias_rain_raw.csv`; maps = mean over the starts of `em_raw` - ERA5 (`v2b/score/<sys>/tp24_g15/em_raw.npy`, `verif/tp24_*/O.npy`). Exploratory.")
    cap.append(f"- **M3{i}_{rn}_t2m_u850_crpss.png** t2m and u850 CRPSS (trend-adj. clim.) weeks 3-4 and 5-6, same box and starts (n = {n}, t2m; u850 n = {res['sys'][(rn, 'u850', 'w34', SY[0])]['n']}), four systems, 95 % CI. "
               f"t2m weeks 3-4: {g(('sys', (rn, 't2m', 'w34')))}; t2m 5-6: {g(('sys', (rn, 't2m', 'w56')))}; u850 3-4: {g(('sys', (rn, 'u850', 'w34')))}; u850 5-6: {g(('sys', (rn, 'u850', 'w56')))}. Source `tables_M/monsoon_crpss_ifscommon.csv`. Exploratory.")
parts = []
for rn in L.REGIONS:
    s = []
    for o, lab in (('ifs_rf', 'IFS'), ('fuxi', 'FuXi'), ('ucs2s_plain', 'old')):
        d = res['pair'][(rn, o)]
        s.append(f"{lab} {d['diff'] * 100:+.1f} {d['grade']}{'†' if d['capped'] and d['grade_rule'] != 'noise' else ''}")
    parts.append(f"{rn}: " + ', '.join(s))
cap.append("- **M10_monsoon_summary.png** Weeks 3-4 rainfall CRPSS by monsoon region x system (bars, 95 % CI; IFS-common starts, n under each region name), and the paired difference UC-S2S (fixed) minus IFS / FuXi / old (x100 in CRPSS, grade R robust / S suggestive / N noise; † = a significant-looking difference (CI excludes 0) whose grade is capped at suggestive-at-most because IFS has no 2025-26 or a half has < 20 starts). Differences vs FuXi / old use all season starts both systems scored (n = " + ', '.join(f"{rn} {res['pair'][(rn, 'fuxi')]['n']}" for rn in L.REGIONS) + "), vs IFS the IFS-common n shown. "
           + '; '.join(parts) + ". Source `tables_M/monsoon_paired_rain_w34.csv`, `monsoon_crpss_ifscommon.csv`.")
open(V6 / 'captions_v6_M.md', 'w').write('\n'.join(cap) + '\n')
print('ok')
