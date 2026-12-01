"""v6 helper B: numbers_v6_B.md (drift at day 28 / 42, all systems, global + tropics; ITCZ numbers) and the I-figure caption lines.
Reads helperB agg caches (UC-S2S v2b, old plain, FuXi), IFS per-start npz (bing_ifs_diag_B.py) and the merged ITCZ tables of v5. Nothing recomputed."""
import csv, glob, json, os
import numpy as np
from aurora_eval import bing_weak as B
R = os.environ.get('AURORA_ROOT', '/lus/flare/projects/S2Storm/s2storm') + '/runs/bing/eval'
OUT = R + '/v1.5/slides_v6'
G = 1 / 9.80665
AG = {'ucs2s_v2b': R + '/v2b/helperB/cache/agg_ucs2s_v2b.npz', 'ucs2s_plain': R + '/v1.5/helperB/cache/agg_ucs2s_plain.npz', 'fuxi': R + '/v1.5/helperB/cache/agg_fuxi.npz'}
NAMES = {'ucs2s_v2b': 'UC-S2S (fixed inputs)', 'ucs2s_plain': 'UC-S2S (old inputs)', 'fuxi': 'FuXi-S2S', 'ifs_rf': 'IFS reforecast'}
ifs = {k: [] for k in ('bias_t2m', 'bias_tp24', 'bias_z500')}
for p in sorted(glob.glob(R + '/v1.5/helperB/ifs/ifs_rf/*.npz')):
    z = np.load(p)
    for k in ifs:
        if k in z.files:
            ifs[k].append(z[k])
ifs = {k: np.stack(v) for k, v in ifs.items()}
rows = []          # (field, region, system, day28, day42, n_starts, source)
for sy, f in AG.items():
    z = np.load(f)
    sb, ub = z['sfc_bias'], z['ua_bias']
    n = sb.shape[0]
    for rn, ri in (('globe', 0), ('tropics', 1)):
        for fld, Y, unit in (('t2m', sb[:, :, B.SFC.index('t2m'), ri], 'K'), ('SST (ocean)', sb[:, :, B.SFC.index('sst'), ri], 'K'),
                             ('z500', ub[:, :, B.UA.index('z'), B.LEVELS.index(500), ri] * G, 'm'), ('rainfall', sb[:, :, B.SFC.index('tp24'), ri], 'mm/day')):
            m = np.nanmean(Y.astype(float), 0)
            rows.append((fld, rn, unit, sy, m[28], m[42], int(np.isfinite(Y[:, 28]).sum()), f'{f} {"sfc_bias" if fld != "z500" else "ua_bias"} region={rn}'))
for rn, ri in (('globe', 0), ('tropics', 1)):
    for fld, k, sc, unit in (('t2m', 'bias_t2m', 1, 'K'), ('z500', 'bias_z500', G, 'm'), ('rainfall', 'bias_tp24', 1, 'mm/day')):
        m = np.nanmean(ifs[k][:, :, ri].astype(float) * sc, 0)
        rows.append((fld, rn, unit, 'ifs_rf', m[28], m[42], ifs[k].shape[0], f'{R}/v1.5/helperB/ifs/ifs_rf/<date>.npz {k}[:, lead, {rn}]'))
md = ['# numbers_v6_B (helper B, 2026-11-25): raw drift = ensemble mean - ERA5, mean over starts, all starts of each system', '',
      'Sign: model - ERA5. Starts: UC-S2S fixed 403, old 402 (cache has no 2026-09-21), FuXi 404, IFS reforecast 307 (2019-24, 11 members, t2m = daily mean of the 24 h ending at the step). AI systems 30 members. '
      'IFS has no SST in the archive. "tropics" = REG4 index 1 (tropical band, 20S-20N [inferred from the B01 axis label "tropical ocean, 20S-20N"]; SST = tropical ocean). Day 28 / day 42 = lead index in the daily curves (B03 / B03t).', '',
      '## Drift at day 28 and day 42', '', '| field | region | unit | system | day 28 | day 42 | n starts | file |', '|---|---|---|---|---|---|---|---|']
fo = {'t2m': 0, 'SST (ocean)': 1, 'z500': 2, 'rainfall': 3}
for r in sorted(rows, key=lambda r: (fo[r[0]], r[1] != 'globe', list(NAMES).index(r[3]))):
    nd = 1 if r[2] == 'm' else 2
    md.append(f'| {r[0]} | {r[1]} | {r[2]} | {NAMES[r[3]]} | {r[4]:+.{nd}f} | {r[5]:+.{nd}f} | {r[6]} | `{r[7]}` |')
md += ['', 'IFS day 42 is the 11-member ensemble mean of the reforecast at lead 42 (reforecast lead range checked: array has 46 leads).', '']
# ITCZ numbers
M = R + '/v1.5/slides_v5/C_work/itcz_merged'
I = list(csv.DictReader(open(M + '/itcz_indices_by_lead.csv')))
meta = json.load(open(M + '/itcz_meta.json'))
md += ['## ITCZ indices (I02), season all, raw bias vs ERA5 by lead (own starts of each system)', '', '| quantity | unit | system | day 1 | day 28 | day 45 | n starts |', '|---|---|---|---|---|---|---|']
for k, nm, u in (('SI_pac', 'SE-Pacific rain bias', 'mm/day'), ('strip', 'equator - flanks rain bias', 'mm/day'), ('SST_ct_bias', 'cold-tongue SST bias', 'K'), ('U850_ct_bias', 'equatorial u850 bias', 'm/s')):
    for sy in ('ucs2s_v2b', 'ucs2s_plain', 'fuxi', 'ifs'):
        v = {int(r['lead']): r[k] for r in I if r['system'] == sy and r['season'] == 'all'}
        f = lambda d: f'{float(v[d]):+.2f}' if v.get(d, '') not in ('', 'nan') else 'n/a'
        md.append(f'| {nm} | {u} | {NAMES.get(sy, "IFS (reforecast + real time)")} | {f(1)} | {f(28)} | {f(45)} | {meta[sy]["n_starts"]} |')
md += ['', f'File: `{M}/itcz_indices_by_lead.csv` (v5 merged table of `eval/itcz/analysis` (old, FuXi, IFS) and `eval/itcz/analysis_v2b`). IFS: 307 reforecast + 27 real-time starts; no IFS SST (cold-tongue SST n/a).', '',
       '## ITCZ mechanism correlations (I03), weeks 3-4 strip bias vs x, across starts', '', '| system | x | r | 95 % CI | n | file |', '|---|---|---|---|---|---|']
for r in csv.DictReader(open(M + '/itcz_mechanism_r.csv')):
    if r['y'] == 'strip_w34':
        md.append(f'| {NAMES.get(r["system"], r["system"])} | {r["x"]} | {float(r["r"]):.2f} | [{float(r["ci_lo"]):.2f}, {float(r["ci_hi"]):.2f}] | {r["n_starts"]} | `{M}/itcz_mechanism_r.csv` |')
P = list(csv.DictReader(open(M + '/itcz_profiles.csv')))
md += ['', '## Pacific rain profile (I01), weeks 3-4, season all: peak value and equatorial (0) value (mm/day)', '', '| system | max rain (lat) | rain at 0 deg | ERA5 same sampling max | n |', '|---|---|---|---|---|']
for sy in ('ucs2s_v2b', 'ucs2s_plain', 'fuxi', 'ifs'):
    q = [r for r in P if r['system'] == sy and r['basin'] == 'pacific' and r['season'] == 'all' and r['window'] == 'weeks 3–4']
    j = max(q, key=lambda r: float(r['forecast']))
    z0 = [r for r in q if float(r['lat']) == 0.0][0]
    e = max(float(r['era5']) for r in q)
    md.append(f'| {NAMES.get(sy, "IFS")} | {float(j["forecast"]):.2f} ({j["lat"]} N) | {float(z0["forecast"]):.2f} | {e:.2f} | {q[0]["n_starts"]} |')
md += ['', f'File: `{M}/itcz_profiles.csv`.']
open(OUT + '/numbers_v6_B.md', 'w').write('\n'.join(md) + '\n')
print('\n'.join(md))
