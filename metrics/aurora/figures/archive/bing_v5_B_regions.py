#!/usr/bin/env python
"""Helper B v5: weeks 3-4 raw bias (maps_raw.nc, pooled|all, w34) of t2m / sst / z500 / tp24 by region and land/ocean for the old run, the new baseline and FuXi
(cos-lat area means over finite cells). Output runs/bing/eval/v1.5/slides_v5/tables_v5_B/regional_bias_w34.csv"""
import os
import csv
import sys
from pathlib import Path

import numpy as np
import xarray as xr

R = Path(os.environ.get('AURORA_ROOT', '/lus/flare/projects/S2Storm/s2storm'))
SC = {'ucs2s_plain (old)': R / 'runs/bing/eval/v1.5/score/ucs2s_plain', 'ucs2s_v2b (new)': R / 'runs/bing/eval/v2b/score/ucs2s_v2b', 'fuxi': R / 'runs/bing/eval/v1.5/score/fuxi'}
lat = np.linspace(-90, 90, 121)
w = np.cos(np.deg2rad(lat))[:, None] * np.ones((1, 240))
lsm = np.load(R / 'data/era5_bing_1p5/lsm.npy') > 0.5
reg = {'global': np.ones((121, 240), bool), 'tropics 20S-20N': np.abs(lat)[:, None] <= 20, 'NH extratropics 20-90N': lat[:, None] >= 20, 'SH extratropics 90S-20S': lat[:, None] <= -20,
       'Arctic 60-90N': lat[:, None] >= 60, 'Antarctic 90S-60S': lat[:, None] <= -60, 'land': lsm, 'ocean': ~lsm}
rows = []
for fd, sc in (('t2m', 1.0), ('sst', 1.0), ('z500', 1 / 9.80665), ('tp24', 1.0)):
    for sy, d in SC.items():
        with xr.open_dataset(d / f'{fd}_g15' / 'maps_raw.nc') as ds:
            m = ds['bias_raw'].sel(subset='pooled|all', window='w34').values * sc
        for rn, mk in reg.items():
            ok = np.isfinite(m) & mk & (w > 0)
            rows.append(dict(field=fd, system=sy, region=rn, bias_w34=float((m * w)[ok].sum() / w[ok].sum()) if ok.any() else float('nan')))
out = R / 'runs/bing/eval/v1.5/slides_v5/tables_v5_B/regional_bias_w34.csv'
with open(out, 'w', newline='') as fh:
    wr = csv.DictWriter(fh, fieldnames=['field', 'system', 'region', 'bias_w34'])
    wr.writeheader()
    wr.writerows(rows)
for fd in ('t2m', 'sst', 'z500', 'tp24'):
    print(fd)
    for rn in reg:
        print(f'  {rn:26s}', '  '.join(f'{r["bias_w34"]:+8.3f}' for sy in SC for r in rows if r['field'] == fd and r['system'] == sy and r['region'] == rn))
