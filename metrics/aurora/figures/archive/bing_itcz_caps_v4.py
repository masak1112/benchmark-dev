"""captions_v4_I.md (ITCZ set, UC-S2S plain / FuXi-S2S / IFS): every number is read from runs/bing/eval/itcz/analysis/*.csv."""
import os
import csv, json
from collections import defaultdict
from pathlib import Path
D = Path(os.environ.get('AURORA_ROOT', '/lus/flare/projects/S2Storm/s2storm') + '/runs/bing/eval/itcz/analysis')
OUT = Path(os.environ.get('AURORA_ROOT', '/lus/flare/projects/S2Storm/s2storm') + '/runs/bing/eval/v1.5/slides_v4/captions_v4_I.md')
meta = json.loads((D / 'itcz_meta.json').read_text())
P = {}
for r in csv.DictReader(open(D / 'itcz_profiles.csv')):
    P[(r['system'], r['basin'], r['season'], r['window'], float(r['lat']))] = (float(r['forecast']), float(r['era5']))
I = {}
for r in csv.DictReader(open(D / 'itcz_indices_by_lead.csv')):
    I[(r['system'], r['season'], int(r['lead']))] = r
M = {(r['system'], r['y'], r['x']): r for r in csv.DictReader(open(D / 'itcz_mechanism_r.csv'))}
S3, S = ['ucs2s_plain', 'fuxi', 'ifs'], dict(ucs2s_plain='UC-S2S', fuxi='FuXi', ifs='IFS')
f = lambda v, nd=2: f'{v:.{nd}f}'
sg = lambda v, nd=2: f'{v:+.{nd}f}'
def prof(sy, basin, season, win, lat, i=0):
    return P[(sy, basin, season, win, lat)][i]
def ix(sy, k, lead, season='all'):
    return float(I[(sy, season, lead)][k])
n = {k: meta[k]['n_starts'] for k in S3}
hdr = (f"# ITCZ / tropical rainfall structure, v4 (UC-S2S plain vs FuXi-S2S vs IFS; UC-S2S SST-anomaly not shown) — exploratory, not pre-registered\n\n"
       f"Raw forecasts (no drift correction), ensemble means of members 0–9 (UC-S2S, FuXi) / 0–10 (IFS), 1.5°, vs ERA5 sampled like each system. UC-S2S = UC-S2S V2 plain "
       f"checkpoints (30 members, old code, n = {n['ucs2s_plain']} starts 2019-01-07 … 2026-09-21), FuXi-S2S n = {n['fuxi']}, IFS n = {n['ifs']} = 307 reforecast (2019–24, model version 2025, 11 m.) + 27 real time (2025, ECDS, first 11 of 101 m.); "
       f"IFS has no SST. Each system is evaluated on its own starts, so the numbers do not depend on the SST-anomaly system: the numbers below are read from "
       f"`runs/bing/eval/itcz/analysis/` (`itcz_profiles.csv`, `itcz_indices_by_lead.csv`, `itcz_mechanism_r.csv`, unchanged v3 analysis outputs; scripts `bing_itcz_analysis.py` / `bing_itcz_figs_v4.py`); "
       f"the ERA5 curve in the profile figures is the 00 UTC ERA5 sample (identical for plain and SST-anomaly).\n\n")
L = []
w34 = 'weeks 3–4'
L.append(f"- **I01** (`I01_rain_profiles_pacific.png`): zonal-mean rain 160°E–90°W vs latitude at day 1, week 2, weeks 3–4 and weeks 5–6, all starts. "
         f"Weeks 3–4 at the equator: " + ', '.join(f"{S[k]} {f(prof(k, 'pacific', 'all', w34, 0.0))}" for k in S3) +
         f" mm/day vs ERA5 {f(prof('ucs2s_plain', 'pacific', 'all', w34, 0.0, 1))} (IFS's own ERA5 sample {f(prof('ifs', 'pacific', 'all', w34, 0.0, 1))}). "
         f"Northern ITCZ peak at 7.5°N: " + ', '.join(f"{S[k]} {f(prof(k, 'pacific', 'all', w34, 7.5))}" for k in S3) +
         f" mm/day vs ERA5 {f(prof('ucs2s_plain', 'pacific', 'all', w34, 7.5, 1))}. "
         f"4.5–7.5°S weeks 3–4: UC-S2S " + '–'.join(f(x) for x in sorted((prof('ucs2s_plain', 'pacific', 'all', w34, la) for la in (-4.5, -6.0, -7.5)))[::2]) +
         f" vs ERA5 " + '–'.join(f(x) for x in sorted((prof('ucs2s_plain', 'pacific', 'all', w34, la, 1) for la in (-4.5, -6.0, -7.5)))[::2]) +
         f" mm/day. Day 1 at 10°S: UC-S2S {f(prof('ucs2s_plain', 'pacific', 'all', 'day 1', -10.5))} vs ERA5 {f(prof('ucs2s_plain', 'pacific', 'all', 'day 1', -10.5, 1))} mm/day "
         f"(FuXi {f(prof('fuxi', 'pacific', 'all', 'day 1', -10.5))}, IFS {f(prof('ifs', 'pacific', 'all', 'day 1', -10.5))}). Starts: UC-S2S {n['ucs2s_plain']}, FuXi {n['fuxi']}, IFS {n['ifs']} · exploratory · "
         f"`runs/bing/eval/itcz/analysis/itcz_profiles.csv` (basin pacific, season all)")
L.append(f"- **I01m** (`I01m_rain_profiles_pacific_MAM.png`): as I01 for MAM starts only (UC-S2S 105, FuXi 105, IFS 91 starts). Weeks 3–4 at the equator: " +
         ', '.join(f"{S[k]} {f(prof(k, 'pacific', 'MAM', w34, 0.0))}" for k in S3) + f" mm/day vs ERA5 {f(prof('ucs2s_plain', 'pacific', 'MAM', w34, 0.0, 1))} (IFS's own sample {f(prof('ifs', 'pacific', 'MAM', w34, 0.0, 1))}); "
         f"at 7.5°N " + ', '.join(f"{S[k]} {f(prof(k, 'pacific', 'MAM', w34, 7.5))}" for k in S3) + f" vs ERA5 {f(prof('ucs2s_plain', 'pacific', 'MAM', w34, 7.5, 1))} mm/day · exploratory · `itcz_profiles.csv` (basin pacific, season MAM)")
L.append(f"- **I01b** (`I01b_rain_profiles_atlantic.png`): as I01 for the Atlantic (50°W–10°E), all starts. Weeks 3–4 at the equator: " +
         ', '.join(f"{S[k]} {f(prof(k, 'atlantic', 'all', w34, 0.0))}" for k in S3) + f" mm/day vs ERA5 {f(prof('ucs2s_plain', 'atlantic', 'all', w34, 0.0, 1))}; at 10.5°S UC-S2S {f(prof('ucs2s_plain', 'atlantic', 'all', w34, -10.5))} vs ERA5 {f(prof('ucs2s_plain', 'atlantic', 'all', w34, -10.5, 1))} mm/day (FuXi {f(prof('fuxi', 'atlantic', 'all', w34, -10.5))}, IFS {f(prof('ifs', 'atlantic', 'all', w34, -10.5))}) · exploratory · `itcz_profiles.csv` (basin atlantic, season all)")
L.append(f"- **I02** (`I02_itcz_indices_by_lead.png`): indices vs lead day (bias = forecast − ERA5, all starts; UC-S2S {n['ucs2s_plain']}, FuXi {n['fuxi']}, IFS {n['ifs']}). "
         f"SE-Pacific rain (southern-ITCZ index of Bellucci et al. 2010 / Tian & Dong 2020, 30°S–0°, 150–100°W) at day 1 / 14 / 28 (mm/day): " +
         '; '.join(f"{S[k]} {sg(ix(k, 'SI_pac', 1))} / {sg(ix(k, 'SI_pac', 14))} / {sg(ix(k, 'SI_pac', 28))}" for k in S3) +
         f"; Atlantic analogue (20°S–0°, 35°W–0°) UC-S2S {sg(ix('ucs2s_plain', 'SI_atl', 1))} / {sg(ix('ucs2s_plain', 'SI_atl', 14))} / {sg(ix('ucs2s_plain', 'SI_atl', 28))}. "
         f"Equator − flanks rain (5°S–5°N minus the mean of 5–15°N and 15–5°S, 150–90°W; > 0 = equator too wet relative to its flanks) at day 14 / 21 / 28: " +
         '; '.join(f"{S[k]} {sg(ix(k, 'strip', 14))} / {sg(ix(k, 'strip', 21))} / {sg(ix(k, 'strip', 28))}" for k in S3) +
         f". Cold-tongue SST bias (5°S–5°N, 150–90°W) day 1 / 28 (K): UC-S2S {sg(ix('ucs2s_plain', 'SST_ct_bias', 1))} / {sg(ix('ucs2s_plain', 'SST_ct_bias', 28))}, FuXi {sg(ix('fuxi', 'SST_ct_bias', 1))} / {sg(ix('fuxi', 'SST_ct_bias', 28))}; no IFS SST. "
         f"Equatorial u850 bias (same box; > 0 = weaker easterly trades) at day 10 / 28 (m/s): " +
         '; '.join(f"{S[k]} {sg(ix(k, 'U850_ct_bias', 10), 1)} / {sg(ix(k, 'U850_ct_bias', 28), 1)}" for k in S3) +
         f". MAM starts (n = 105; IFS 91) at day 28: equatorial rain bias " + ', '.join(f"{S[k]} {sg(float(I[(k, 'MAM', 28)]['EQ_bias']))}" for k in S3) +
         f" mm/day; equator − flanks " + ', '.join(f"{S[k]} {sg(ix(k, 'strip', 28, 'MAM'))}" for k in S3) + f" mm/day · exploratory · `itcz_indices_by_lead.csv` (season all / MAM)")
def mr(k, y, x):
    r = M[(k, y, x)]
    return f"{float(r['r']):.2f} [{float(r['ci_lo']):.2f}, {float(r['ci_hi']):.2f}]" + ('' if r['grade'].startswith('CI excl') else ' (CI includes 0)')
L.append(f"- **I03** (`I03_strip_vs_sst_wind_bias.png`): across starts (UC-S2S {n['ucs2s_plain']}, FuXi {n['fuxi']}), weeks-3–4 equator − flanks rain bias vs day-1 tropical-ocean SST jump / weeks-3–4 cold-tongue SST bias / weeks-3–4 equatorial u850 bias; "
         f"Pearson r [95 % moving-block-bootstrap CI, block 4]: UC-S2S {mr('ucs2s_plain', 'strip_w34', 'SST_jump_day1')} / {mr('ucs2s_plain', 'strip_w34', 'SST_ct_bias_w34')} / {mr('ucs2s_plain', 'strip_w34', 'U850_ct_bias_w34')}; "
         f"FuXi {mr('fuxi', 'strip_w34', 'SST_jump_day1')} / {mr('fuxi', 'strip_w34', 'SST_ct_bias_w34')} / {mr('fuxi', 'strip_w34', 'U850_ct_bias_w34')}. "
         f"Equatorial rain bias itself vs cold-tongue SST bias: UC-S2S {mr('ucs2s_plain', 'EQ_bias_w34', 'SST_ct_bias_w34')}, FuXi {mr('fuxi', 'EQ_bias_w34', 'SST_ct_bias_w34')}; vs u850: UC-S2S {mr('ucs2s_plain', 'EQ_bias_w34', 'U850_ct_bias_w34')}. "
         f"Day-1–2 rain structure (equator − flanks) vs weeks-3–4 strip: UC-S2S {mr('ucs2s_plain', 'strip_w34', 'strip_day1-2')}. Grades are only 'CI excludes / includes 0'; the day-1 SST jump of UC-S2S is the same +1.5 K in every start, so its r rests on a "
         f"very narrow x range (see the left panel) [inferred from the plot] · exploratory · `itcz_mechanism_r.csv`, `itcz_perstart_{{ucs2s_plain,fuxi}}.npz`")
OUT.write_text(hdr + '\n'.join(L) + '\n')
print(OUT.read_text()[:6000])
