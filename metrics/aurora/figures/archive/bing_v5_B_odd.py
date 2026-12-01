#!/usr/bin/env python
"""Helper B v5: per-start checks of the new baseline (day-1 SST jump in every start, outlier starts in the day-28 / day-42 drift, SST cooling trend, rain day-1 spike).
Reads runs/bing/eval/v2b/helperB/sst_lead (member files) and cache/agg_ucs2s_v2b.npz. Prints; also writes tables_v5_B/odd_checks_B.json"""
import os
import json
from pathlib import Path

import numpy as np

R = Path(os.environ.get('AURORA_ROOT', '/lus/flare/projects/S2Storm/s2storm') + '/runs/bing/eval')
out = {}
st_new, jn = [], []
for sy in ('ucs2s_plain', 'ucs2s_v2b'):
    J = []
    names = []
    for p in sorted((R / 'v2b/helperB/sst_lead' / sy).glob('*.npz')):
        if p.name.endswith('.partial.npz'):
            continue
        z = np.load(p)
        if int(z['n_members']) == 0:
            continue
        mem = z['member'][0]                         # sst [2, 30, 46]
        J.append(mem[:, :, 1] - mem[:, :, 0])        # day-1 jump per member [2, 30]
        names.append(p.stem)
    J = np.stack(J)                                  # [S, 2, 30]
    out[sy] = dict(n_starts=len(names), jump_global_start_mean_min=float(J[:, 0].mean(1).min()), jump_global_start_mean_max=float(J[:, 0].mean(1).max()),
                   jump_global_member_min=float(J[:, 0].min()), jump_global_member_max=float(J[:, 0].max()),
                   jump_tropics_start_mean_min=float(J[:, 1].mean(1).min()), jump_tropics_start_mean_max=float(J[:, 1].mean(1).max()),
                   jump_tropics_member_min=float(J[:, 1].min()), jump_tropics_member_max=float(J[:, 1].max()),
                   n_members_total=int(J.shape[0] * J.shape[2]))
a = np.load(R / 'v2b/helperB/cache/agg_ucs2s_v2b.npz')
st = list(a['starts'])
sb = a['sfc_bias']                                    # [S, 46, 5, 4]
import sys
sys.path.insert(0, os.environ.get('AURORA_ROOT', '/lus/flare/projects/S2Storm/s2storm') + '/code/s41/figs_v5_B')
SFC = ['t2m', 'msl', 'sst', 'tp24', 'olr']
for fd, d in (('sst', 28), ('sst', 42), ('t2m', 28), ('t2m', 42), ('tp24', 28)):
    x = sb[:, d, SFC.index(fd), 0]
    mu, sd = np.nanmean(x), np.nanstd(x)
    z = (x - mu) / sd
    k = np.argsort(-np.abs(z))[:3]
    out[f'{fd}_day{d}_global_bias'] = dict(mean=float(mu), sd=float(sd), p10=float(np.nanpercentile(x, 10)), p90=float(np.nanpercentile(x, 90)),
                                          most_extreme_starts=[(st[i], float(x[i]), float(z[i])) for i in k])
for fd in ('sst', 't2m'):
    x = sb[:, :43, SFC.index(fd), 0]
    m = np.nanmean(x, 0)
    out[f'{fd}_global_trend_K_per_day_days_7_42'] = float(np.polyfit(np.arange(7, 43), m[7:43], 1)[0])
    out[f'{fd}_global_day_of_zero_crossing'] = [int(i) for i in range(1, 43) if m[i - 1] > 0 >= m[i] or m[i - 1] < 0 <= m[i]]
m = np.nanmean(sb[:, :43, SFC.index('tp24'), 0], 0)
out['tp24_global_bias_days_1_2_3_10_28'] = [float(m[i]) for i in (1, 2, 3, 10, 28)]
m = np.nanmean(sb[:, :43, SFC.index('olr'), 0], 0)
out['olr_global_bias_days_1_2_10_28'] = [float(m[i]) for i in (1, 2, 10, 28)]
(R / 'v1.5/slides_v5/tables_v5_B/odd_checks_B.json').write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
