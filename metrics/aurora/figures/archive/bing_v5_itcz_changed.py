#!/usr/bin/env python
"""v5: ITCZ 'what changed vs v4': old plain (itcz/analysis rows = v4) -> v2b (itcz/analysis_v2b) for indices by lead, mechanism r and profiles (weeks 3-4 / day 1).
    python figures/archive/bing_v5_itcz_changed.py --merged slides_v5/C_work/itcz_merged --out slides_v5/tables_I_changed_vs_v4.csv"""
import argparse
import csv
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument('--merged', required=True)
p.add_argument('--out', required=True)
a = p.parse_args()
D = Path(a.merged)
rows = []
I = {(r['system'], r['season'], int(r['lead'])): r for r in csv.DictReader(open(D / 'itcz_indices_by_lead.csv'))}
for season in ('all', 'MAM'):
    for k in ('SI_pac', 'SI_atl', 'EQ_bias', 'strip', 'SST_ct_bias', 'U850_ct_bias', 'SST_trop_bias'):
        for lead in (1, 7, 14, 21, 28, 35, 42, 45):
            o, n = I[('ucs2s_plain', season, lead)][k], I[('ucs2s_v2b', season, lead)][k]
            rows.append(dict(file='itcz_indices_by_lead.csv', key=f'{k} season={season} lead={lead}', v4_old_plain=o, v5_v2b=n,
                             delta=f'{float(n) - float(o):.4g}' if o not in ('', 'nan') and n not in ('', 'nan') else ''))
M = {(r['system'], r['y'], r['x']): r for r in csv.DictReader(open(D / 'itcz_mechanism_r.csv'))}
for (s, y, x), r in M.items():
    if s == 'ucs2s_v2b':
        o = M[('ucs2s_plain', y, x)]
        rows.append(dict(file='itcz_mechanism_r.csv', key=f'r({y}, {x}) [CI]', v4_old_plain=f"{float(o['r']):.3f} [{float(o['ci_lo']):.3f}, {float(o['ci_hi']):.3f}]",
                         v5_v2b=f"{float(r['r']):.3f} [{float(r['ci_lo']):.3f}, {float(r['ci_hi']):.3f}]", delta=f"{float(r['r']) - float(o['r']):.3f}"))
P = {(r['system'], r['basin'], r['season'], r['window'], float(r['lat'])): r for r in csv.DictReader(open(D / 'itcz_profiles.csv'))}
for basin in ('pacific', 'atlantic'):
    for season in ('all', 'MAM'):
        for win in ('day 1', 'week 2', 'weeks 3–4', 'weeks 5–6'):
            for lat in (-10.5, -7.5, -4.5, 0.0, 4.5, 7.5, 10.5):
                for c in ('forecast', 'era5'):
                    o, n = P[('ucs2s_plain', basin, season, win, lat)][c], P[('ucs2s_v2b', basin, season, win, lat)][c]
                    rows.append(dict(file='itcz_profiles.csv', key=f'{basin} {season} {win} lat={lat} {c}', v4_old_plain=o, v5_v2b=n, delta=f'{float(n) - float(o):.4g}'))
with open(a.out, 'w', newline='') as fh:
    w = csv.DictWriter(fh, fieldnames=['file', 'key', 'v4_old_plain', 'v5_v2b', 'delta'])
    w.writeheader()
    w.writerows(rows)
print(len(rows), 'rows ->', a.out)
