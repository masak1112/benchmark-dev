"""BLOCKING TEST of the v5 A chain: run with the old system (BING_V5_SYS=ucs2s_plain) every output must equal the v4 / v1.5 file (max |diff|, grade/text mismatches).
Compares: package-style files (scorecard paired plain-FuXi, bss, landocean, diffmaps), IFS-compare csv, tables_A (system/bss/landocean/paired_w12, v2pairs) with v4.
    python figures/archive/bing_v5_A_check.py   -> blocking_test/ucs2s_plain/check_report.json + .md"""
import os
import csv, json, math, sys
from pathlib import Path
import numpy as np
R = Path(os.environ.get('AURORA_ROOT', '/lus/flare/projects/S2Storm/s2storm') + '/runs/bing/eval')
T = R / 'v1.5/slides_v5/blocking_test/ucs2s_plain'
V15, V4 = R / 'v1.5', R / 'v1.5/slides_v4'
res = []


def cmp_csv(a, b, name):
    ra, rb = list(csv.DictReader(open(a))), list(csv.DictReader(open(b)))
    if len(ra) != len(rb):
        res.append(dict(item=name, rows=(len(ra), len(rb)), maxdiff=None, text_mismatch=None, ok=False))
        return
    md, tm = 0.0, 0
    # compare by position and by key when both sorted identically; fall back to key match
    kc = [c for c in ra[0] if c in ('system', 'field', 'window', 'region', 'metric', 'reference', 'a_sys', 'b_sys', 'a', 'b', 'surface', 'event')]
    def key(r):
        return tuple(r.get(c) for c in ('system', 'a_sys', 'b_sys', 'field', 'window', 'region', 'metric', 'reference', 'surface', 'event', 'sampling_a', 'sampling_b') if c in r)
    mb = {}
    for r in rb:
        mb.setdefault(key(r), []).append(r)
    used = {}
    for r in ra:
        k = key(r)
        i = used.get(k, 0); used[k] = i + 1
        o = mb[k][i]
        for c, v in r.items():
            if c not in o:
                continue
            try:
                x, y = float(v), float(o[c])
            except ValueError:
                tm += (v != o[c]) and c not in ('a_sys', 'b_sys', 'system')
                continue
            if math.isnan(x) and math.isnan(y):
                continue
            md = max(md, abs(x - y))
    res.append(dict(item=name, rows=(len(ra), len(rb)), maxdiff=md, text_mismatch=int(tm), ok=md < 1e-9 and tm == 0))


for f in ['t2m', 'tp24', 'z500', 'sst', 'olr', 'u850']:
    cmp_csv(T / f'work_A/scorecard/paired_ucs2s_plain_vs_fuxi_{f}.csv', V15 / f'helperA/scorecard/paired_ucs2s_plain_vs_fuxi_{f}.csv', f'scorecard paired plain-fuxi {f}')
cmp_csv(T / 'ev_ifs/compare/ifs_paired_acc11_ucs2s_plain_ifs_rf.csv', R / 'ifs/compare/ifs_paired_acc11_ucs2s_plain_ifs_rf.csv', 'ifs compare plain-ifs_rf')
for n in ['system_common', 'bss_common', 'landocean_common', 'paired_w12_ucs2s_plain_ifs_rf', 'check_w34_ucs2s_plain_ifs_rf']:
    if (T / f'tables_A/{n}.csv').exists():
        cmp_csv(T / f'tables_A/{n}.csv', V4 / f'tables_A/{n}.csv', f'tables_A/{n}')
for n in ['paired_v2_ucs2s_plain_vs_fuxi', 'mjo_v2_ucs2s_plain_vs_fuxi', 'check_w34']:
    if (T / f'tables_A/v2pairs/{n}.csv').exists():
        cmp_csv(T / f'tables_A/v2pairs/{n}.csv', V4 / f'tables_A/v2pairs/{n}.csv', f'tables_A/v2pairs/{n}')
for n in ['bss_ucs2s_plain_t2m', 'bss_ucs2s_plain_tp24']:
    a, b = np.load(T / f'work_A/bss/{n}.npz'), np.load(V15 / f'helperA/bss/{n}.npz')
    md = max(float(np.nanmax(np.abs(a[k].astype(float) - b[k].astype(float)))) for k in a.files if a[k].dtype.kind == 'f')
    res.append(dict(item=n, maxdiff=md, ok=md < 1e-9))
for f in ['t2m', 'tp24', 'z500', 'sst', 'olr', 'u850']:
    n = f'lo_ucs2s_plain_{f}'
    a, b = np.load(T / f'work_A/landocean/{n}.npz'), np.load(V15 / f'helperA/landocean/{n}.npz')
    md = max(float(np.nanmax(np.abs(a[k].astype(float) - b[k].astype(float)))) for k in a.files if a[k].dtype.kind == 'f')
    res.append(dict(item=n, maxdiff=md, ok=md < 1e-9))
import xarray as xr
for f in ['t2m', 'tp24']:
    a = xr.open_dataset(T / f'work_A/diffmaps/diff_ucs2s_plain_vs_fuxi_{f}.nc')
    b = xr.open_dataset(V15 / f'helperA/diffmaps/diff_ucs2s_plain_vs_fuxi_{f}.nc')
    md = max(float(np.nanmax(np.abs(a[k].values.astype(float) - b[k].values.astype(float)))) for k in a.data_vars if a[k].dtype.kind in 'fi')
    res.append(dict(item=f'diffmap plain-fuxi {f}', maxdiff=md, ok=md < 1e-9))
json.dump(res, open(T / 'check_report.json', 'w'), indent=1)
L = ['# blocking test v5 A (old system ucs2s_plain through the v5 chain vs v4 / v1.5 files)', '', '| item | rows | max abs diff | text mismatches | ok |', '|---|---|---|---|---|']
for r in res:
    L.append(f"| {r['item']} | {r.get('rows', '')} | {r['maxdiff'] if r['maxdiff'] is None else format(r['maxdiff'], '.3e')} | {r.get('text_mismatch', '')} | {r['ok']} |")
(T / 'check_report.md').write_text('\n'.join(L) + '\n')
print('\n'.join(L))
print('ALL OK' if all(r['ok'] for r in res) else 'FAILURES')
