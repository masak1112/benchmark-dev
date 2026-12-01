"""Blocking tests for S01/S02 (written to blocking_test_S/). Usage: bing_v6_S_tests.py <outdir> """
import sys as _sys, pathlib as _pl
_A = next(q for q in _pl.Path(__file__).resolve().parents if (q / 'aurora_eval').is_dir())
_sys.path[:0] = [str(_A)] + [str(_A / d) for d in ('scripts', 'figures', 'figures/earlier_sets', 'figures/archive')]
import os, sys, json
import numpy as np
import bing_v6_S_lib as L
import bing_v6_S_extract as E
out = sys.argv[1]
os.makedirs(out, exist_ok=True)
res = {}
rng = np.random.default_rng(0)
# (c) synthetic: sinusoid amplitude a at zonal wavenumber 5 -> P_5 = a^2/2
lon = np.arange(240) * 2 * np.pi / 240
x = 3.0 * np.cos(5 * lon + 0.7)[None, :] * np.ones((121, 1))
P = L.zonal_power(x)
res['sinusoid_P5_minus_a2_over_2'] = float(np.abs(P[60, 5] - 4.5)); res['sinusoid_other_max'] = float(np.max(np.delete(P[60], 5)))
# (b1) Parseval, spatial: random red field and real ERA5 fields, every band
ERA = E.D.Era5(E.R + '/data/era5_bing_1p5')
from datetime import date
rel = {}
fields = {'random': rng.normal(size=(121, 240)) + 10}
for v in E.ALL:
    for samp in ('00z', 'day'):
        e = ERA.day(v, samp if v not in ('tp24', 'olr') else 'day', date(2021, 7, 14))
        fields[f'era5_{v}'] = np.asarray(e, np.float64) * E.K.FIELDS[v].get('scale', 1.0)
for n, f in fields.items():
    sp = L.band_spectra(f).sum(-1); var = L.band_variance(f)
    rel[n] = float(np.max(np.abs(sp - var) / np.abs(var)))
res['parseval_spatial_max_rel_err_by_field'] = rel
res['parseval_spatial_max_rel_err'] = max(rel.values())
# (b2) Parseval, temporal: rectangular taper, mean and linear detrend, random and ERA5 tropical series
ser = {'random': rng.normal(size=(7, 45))}
st = [date(2021, 1, 4), date(2021, 7, 12)]
for v in ('olr', 'u850', 'tp24'):
    ser[f'era5_{v}'] = np.array([[L.tropical_mean(np.asarray(ERA.day(v, 'day', s.replace(day=s.day) + __import__('datetime').timedelta(days=k)), np.float64) * E.K.FIELDS[v].get('scale', 1.0)) for k in range(1, 46)] for s in st])
rel = {}
for n, y in ser.items():
    for det in ('mean', 'linear'):
        f, S = L.periodogram(y, detrend=det, taper='none')
        t = np.arange(45.0); yy = y - y.mean(-1, keepdims=True)
        if det == 'linear':
            tc = t - t.mean(); yy = yy - ((y * tc).sum(-1, keepdims=True) / (tc ** 2).sum()) * tc
        ref = (yy ** 2).mean(-1)
        rel[f'{n}_{det}'] = float(np.max(np.abs(S.sum(-1) - ref) / ref))
res['parseval_temporal_max_rel_err_by_series'] = rel
res['parseval_temporal_max_rel_err'] = max(rel.values())
# (a) ERA5 vs ERA5 through the same task(): system era5_test, ratio of member-mean and ensemble-mean spectrum to the ERA5 spectrum
rat = {}
E.init_worker()
for d in ('20190107', '20200106', '20230109'):
    r = E.task(('era5_test', d, 1, out + '/era5_vs_era5'))
    z = np.load(f'{out}/era5_vs_era5/era5_test/{d}.npz')
    for v in E.F01:
        for k in ('mm', 'em'):
            a, b = z[f'{k}_{v}'], z[f'er_{v}']
            rat[f'{d}_{v}_{k}'] = float(np.max(np.abs(a / b - 1)))
    for v in E.F02:
        rat[f'{d}_ts_{v}'] = float(np.max(np.abs(z[f'ts_m_{v}'][0] - z[f'ts_e_{v}'])))
res['era5_vs_era5_max_abs_ratio_minus_1'] = max(v for k, v in rat.items() if '_ts_' not in k)
res['era5_vs_era5_series_max_abs_diff'] = max(v for k, v in rat.items() if '_ts_' in k)
res['era5_vs_era5_detail'] = rat
res['pass'] = bool(res['parseval_spatial_max_rel_err'] < 1e-6 and res['parseval_temporal_max_rel_err'] < 1e-6 and res['era5_vs_era5_max_abs_ratio_minus_1'] < 1e-12 and res['sinusoid_P5_minus_a2_over_2'] < 1e-9)
json.dump(res, open(out + '/tests_S.json', 'w'), indent=1)
print(json.dumps({k: v for k, v in res.items() if 'detail' not in k and 'by_' not in k}, indent=1))
