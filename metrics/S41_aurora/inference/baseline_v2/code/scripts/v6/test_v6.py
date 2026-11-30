"""Blocking tests of aurora_bundle_v6/h5data (brief baseline-v2 §3). Usage: test_v6.py <task> <ntasks> -> prints JSON lines.
(1) every file: skt NaN count == 42828 and NaN positions == SST-finite positions;
(2) files that exist in v5 and a sample of 50 (every k-th) + all 404 day-0 files: every other key bitwise equal to v5;
(3) 2019_0008.h5: skt NaN pattern == Bing's (ext/bing_h5_20261123/2019_0008.h5)."""
import os, sys, csv, json, datetime as dt, h5py, numpy as np
R = '/lus/flare/projects/S2Storm/s2storm'
V5, V6 = R + '/aurora_bundle_v5/h5data', R + '/aurora_bundle_v6/h5data'
task, nt = int(sys.argv[1]), int(sys.argv[2])
names = sorted(f for f in os.listdir(V6) if f.endswith('.h5'))
day0 = set()
for r in csv.DictReader(open(R + '/runs/bing/starts/starts.csv')):
    t = dt.date.fromisoformat(r['start']); day0.add(f'{t.year}_{(t - dt.date(t.year, 1, 1)).days * 4:04d}.h5')
sample = set(names[::max(1, len(names) // 50)]) | day0
bad = []
for i, f in enumerate(names):
    if i % nt != task:
        continue
    with h5py.File(f'{V6}/{f}') as h:
        g = h['input']
        sst, skt = g['sea_surface_temperature'][:], g['skin_temperature'][:]
        ok = int(np.isnan(skt).sum()) == 42828 and bool((np.isnan(skt) == np.isfinite(sst)).all())
        res = dict(file=f, skt_ok=ok)
        if f in sample and os.path.exists(f'{V5}/{f}'):
            with h5py.File(f'{V5}/{f}') as h5:
                g5 = h5['input']
                keys6, keys5 = set(g.keys()), set(g5.keys())
                res['same_keys'] = keys5 == keys6
                diff = []
                for k in sorted(keys5 & keys6):
                    if k == 'skin_temperature':
                        # land values untouched: equal where v6 finite
                        a, b = g[k][:], g5[k][:]; m = np.isfinite(a)
                        if not np.array_equal(a[m], b[m]): diff.append(k)
                    elif k == 'time':
                        if g[k][()] != g5[k][()]: diff.append(k)
                    elif not np.array_equal(g[k][:], g5[k][:], equal_nan=True): diff.append(k)
                res['diff_keys'] = diff
        if not ok or res.get('diff_keys') or res.get('same_keys') is False:
            bad.append(f)
        print(json.dumps(res), flush=True)
if task == 0:
    with h5py.File(R + '/ext/bing_h5_20261123/2019_0008.h5') as hb, h5py.File(f'{V6}/2019_0008.h5') as ho:
        a, b = hb['input/skin_temperature'][:], ho['input/skin_temperature'][:]
        print(json.dumps(dict(bing_skt_nan_pattern_equal=bool((np.isnan(a) == np.isnan(b)).all()), n_bing=int(np.isnan(a).sum()))))
print('task', task, 'FAILED' if bad else 'PASSED', len(bad), flush=True)
