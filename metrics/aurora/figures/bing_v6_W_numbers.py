"""numbers_v6_W.md: every number a W slide may quote, with source file. python figures/bing_v6_W_numbers.py"""
import sys as _sys, pathlib as _pl
_A = next(q for q in _pl.Path(__file__).resolve().parents if (q / 'aurora_eval').is_dir())
_sys.path[:0] = [str(_A)] + [str(_A / d) for d in ('scripts', 'figures', 'figures/earlier_sets', 'figures/archive')]
import csv, sys
from pathlib import Path
import numpy as np
import bing_v6_W_figs as F
from bing_slides_v2_A import fnum
V6, TB, MP = F.V6, F.TB, F.MP
SYS = F.SYS4
FL = F.FIELDS
WK = ['w1', 'w2', 'w3', 'w4', 'w5', 'w6']
L = ['# numbers_v6_W: family W (by-week CRPSS, maps, SSR, weeks 3–4 vs 5–6)\n',
     'Systems: fixed = UC-S2S (fixed inputs) `ucs2s_v2b`; old = UC-S2S (old inputs) `ucs2s_plain`; FuXi = `fuxi`; IFS = IFS reforecast `ifs_rf` (11 members). AI 30 members unless stated. '
     '"fixed vs old" is the whole baseline change (input fix + boundary-fix code 7ceed2a + independent per-start seeds). Regions: globe, tropics = 20°S–20°N, 20–90°N, land = ERA5 land-sea mask ≥ 0.5 (SST: ocean instead, no land).\n',
     f'## 1. CRPSS by lead week (drift-corrected, vs trend-adjusted climatology, IFS-reforecast common starts 2019–24: n = 307, OLR 185; pooled sums; 95 % moving-block bootstrap CI block 4, 1,000 draws, seed 20261113)\n'
     f'Source: `{TB}/crpss_by_week_4sys.csv` (reference = trend; fixed = 1991–2020 rows in the same file). Blocking test: all 1,632 crpss rows of the three v5 systems equal `slides_v5/tables_A/system_common.csv` bitwise (max |diff| 0.0); the old-inputs rows equal the v5 blocking-test table (0.0); `blocking_test_W/table_check.json`. '
     'Cells: value; w34/w56 with [CI].\n']


def cell(sy, f, w, rg, ref='trend', ci=False):
    r = F.crow(sy, f, w, rg, ref)
    if not r:
        return 'n/a'
    v = fnum(r['value'])
    if not np.isfinite(v):
        return 'n/a'
    s = f'{v:+.3f}'
    if ci:
        s += f" [{fnum(r['ci_lo']):+.3f}, {fnum(r['ci_hi']):+.3f}]"
    return s


for ref, title in (('trend', 'trend-adjusted climatology (main, W01)'), ('fixed', '1991–2020 climatology (appendix, W01a)')):
    L.append(f'### 1{"a" if ref == "fixed" else ""}. reference: {title}\n')
    for f in FL:
        L.append(f'**{F.FNAME[f]}** (n = {F.nst(f)})\n')
        L.append('| region | system | w1 | w2 | w3 | w4 | w5 | w6 | w3–4 [CI] | w5–6 [CI] |\n|---|---|---|---|---|---|---|---|---|---|')
        for rg in F.regions(f):
            for sy, lab, *_ in SYS:
                if f == 'sst' and sy == 'ifs_rf':
                    continue
                L.append(f'| {F.RLAB[rg]} | {lab} | ' + ' | '.join(cell(sy, f, w, rg, ref) for w in WK) + f' | {cell(sy, f, "w34", rg, ref, True)} | {cell(sy, f, "w56", rg, ref, True)} |')
        L.append('')
L.append('(SST: IFS has no SST; the SST land cell is infinite/undefined, ocean is shown instead.)\n')

# paired
pr = list(csv.DictReader(open(TB / 'paired_by_week.csv')))
L.append(f'## 2. Paired differences in CRPSS (fixed inputs minus X, trend ref., ×100; each system with its own reference CRPS; MBB block 4, 1,000 draws, seed 20261111). '
         f'PACKAGE grade rule (`stats.grade`): robust = pooled 95 % CI excludes 0 and the mean differences in 2019–24 and 2025–26 both have that sign; suggestive = CI excludes 0 only; noise = else. '
         f'Fixed vs old inputs and vs FuXi: all starts of the pair (403 / 403 used), split 2019–24 vs 2025–26 as v5; the rows equal the v5 package scorecard rows `slides_v5/work_A/scorecard/paired_ucs2s_v2b_vs_{{ucs2s_plain,fuxi}}_<field>.csv` '
         f'(184 rows each, max |diff| 3e-7, 0 grade mismatches) for global/tropics/20–90N/CONUS. IFS reforecast has no 2025–26 starts: common 307 starts, halves 2019–21 / 2022–24 (v5 `bing_ifs_compare` rule for ifs_rf). '
         f'Land and (SST) ocean rows are not in the package tables: same bootstrap, computed here. **Cell sets:** counts below use the 4 W regions (globe, tropics, 20–90N, land; SST: ocean instead of land) = 24 cells (IFS 20, no SST); '
         f'v5 counted globe, tropics, 20–90N and CONUS, so counts can differ from v5 only through land replacing CONUS; CONUS counts (6 fields, 5 for IFS) are given separately. Source `{TB}/paired_by_week.csv` (CONUS rows included).\n')
for b, bl in (('ucs2s_plain', 'old inputs'), ('fuxi', 'FuXi-S2S'), ('ifs_rf', 'IFS reforecast')):
    rr = [r for r in pr if r['b'] == b]
    for w in ('w34', 'w56'):
        for tag, regset in (('4 W regions', lambda r: r['region'] != 'conus'), ('CONUS only', lambda r: r['region'] == 'conus')):
            sub = [r for r in rr if r['window'] == w and regset(r)]
            c = {g: sum(1 for r in sub if r['grade'] == g and fnum(r['diff']) > 0) for g in ('robust', 'suggestive', 'noise')}
            cn = {g: sum(1 for r in sub if r['grade'] == g and fnum(r['diff']) < 0) for g in ('robust', 'suggestive', 'noise')}
            L.append(f'- fixed − {bl}, {w}, {tag}: {len(sub)} cells; better: robust {c["robust"]}, suggestive {c["suggestive"]}, noise(+) {c["noise"]}; worse: robust {cn["robust"]}, suggestive {cn["suggestive"]}, noise(−) {cn["noise"]}')
L.append('')
L.append('| X | field | region | w1 | w2 | w3 | w4 | w5 | w6 | w3–4 [CI] grade | w5–6 [CI] grade |\n|---|---|---|---|---|---|---|---|---|---|---|')
for b, bl in (('ucs2s_plain', 'old inputs'), ('fuxi', 'FuXi'), ('ifs_rf', 'IFS')):
    for f in FL:
        for rg in F.regions(f):
            rows = {r['window']: r for r in pr if r['b'] == b and r['field'] == f and r['region'] == rg}
            if not rows:
                continue
            g = lambda w: f"{100 * fnum(rows[w]['diff']):+.2f}"
            gg = lambda w: f"{100 * fnum(rows[w]['diff']):+.2f} [{100 * fnum(rows[w]['ci_lo']):+.2f}, {100 * fnum(rows[w]['ci_hi']):+.2f}] {rows[w]['grade']}"
            L.append(f'| {bl} | {F.FNAME[f]} | {F.RLAB[rg]} | ' + ' | '.join(g(w) for w in WK) + f' | {gg("w34")} | {gg("w56")} |')
L.append('')

# SSR
L.append(f'## 3. Spread/error ratio by lead week (drift-corrected, season all, pooled 2019–24, g15; SSR = sqrt((M+1)/M · mean ensemble variance)/RMSE of the ensemble mean, region-area means; each system on its own starts: AI n = 313, IFS n = 307; '
         f'11 members: AI = mean over 10 fixed random 11-member subsets of the 30 (package `core.draws11`, seed 11), IFS = its 11). Source `{TB}/ssr_by_week.csv` (rows of `eval/v2b/scores.csv`, `eval/ifs/scores.csv`). No CI.\n')
for M, tl in ((11, 'all systems at 11 members (W03)'), (30, 'AI at 30 members, IFS 11 (W03a)')):
    L.append(f'### {tl}\n')
    for f in FL:
        L.append(f'**{F.FNAME[f]}**\n')
        L.append('| region | system | w1 | w2 | w3 | w4 | w5 | w6 | w3–4 | w5–6 |\n|---|---|---|---|---|---|---|---|---|---|')
        for rg in F.regions(f):
            for sy, lab, *_ in SYS:
                if f == 'sst' and sy == 'ifs_rf':
                    continue
                m = 11 if sy == 'ifs_rf' else M
                vals = [F.ssr_row(sy, f, w, rg, m) for w in WK + ['w34', 'w56']]
                L.append(f'| {F.RLAB[rg]} | {lab} | ' + ' | '.join(f"{fnum(r['value']):.3f}" if r else 'n/a' for r in vals) + ' |')
        L.append('')

# maps
L.append(f'## 4. Single-week CRPSS maps (W02): common starts 2019–24 (n = 307), cos-lat area mean of the point CRPSS vs trend-adj. clim.; % of area significantly better/worse (point test CRPSS ≠ 0, MBB block 4, 1,000 draws, seed 20261114, '
         f'Wilks FDR α = 0.1); source `{MP}/crpss_maps_<field>_w<k>.npz`; map check: v2b w34 own-start CRPSS map reproduces `maps_dc.nc` (max |diff| 1.7e-6, `{MP}/check_vs_maps_dc.json`).\n')
L.append('| field | week | system | area mean CRPSS | % area sig. better | % area sig. worse |\n|---|---|---|---|---|---|')
lat = np.linspace(90, -90, 121)
for f in ('t2m', 'tp24'):
    for wk in (3, 4, 5, 6):
        d = np.load(MP / f'crpss_maps_{f}_w{wk}.npz')
        for sy, lab, *_ in SYS:
            i = list(d['systems']).index(sy)
            z, sg = d['crpss'][i], d['sig'][i]
            w = np.cos(np.deg2rad(lat))[:, None] * np.isfinite(z)
            L.append(f"| {F.FNAME[f]} | {wk} | {lab} | {(np.nan_to_num(z) * w).sum() / w.sum():+.3f} | {100 * (w * (sg & (z > 0))).sum() / w.sum():.0f} | {100 * (w * (sg & (z < 0))).sum() / w.sum():.0f} |")
L.append('')
# W06
L.append(f'## 5. W06: weeks 3–4 vs weeks 5–6 CRPSS (trend ref., common starts; same rows as section 1; Δ = w56 − w34)\n')
L.append('| field | region | system | w3–4 [CI] | w5–6 [CI] | Δ |\n|---|---|---|---|---|---|')
for f in FL:
    for rg in F.regions(f):
        for sy, lab, *_ in SYS:
            if f == 'sst' and sy == 'ifs_rf':
                continue
            a, b = F.crow(sy, f, 'w34', rg), F.crow(sy, f, 'w56', rg)
            L.append(f'| {F.FNAME[f]} | {F.RLAB[rg]} | {lab} | {cell(sy, f, "w34", rg, "trend", True)} | {cell(sy, f, "w56", rg, "trend", True)} | {fnum(b["value"]) - fnum(a["value"]):+.3f} |')
(V6 / 'numbers_v6_W.md').write_text('\n'.join(L) + '\n')
print('written', len(L))
