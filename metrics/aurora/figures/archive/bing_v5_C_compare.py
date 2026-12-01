#!/usr/bin/env python
"""v5 blocking-test comparison: files of directory A (old, v4/v1.5/modes) vs B (re-run with the v5 code on ucs2s_plain).
    python figures/archive/bing_v5_C_compare.py --a DIR_A --b DIR_B [--rename a_prefix:b_prefix] [--glob '**/*.csv'] --json OUT.json
CSV: parsed cell by cell (numbers: max |diff|; text: equality) ; NPZ/NC/NPY: arrays (max |diff|, NaN positions equal); other: byte equality."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

p = argparse.ArgumentParser()
p.add_argument('--a', required=True)
p.add_argument('--b', required=True)
p.add_argument('--rename', default='')
p.add_argument('--glob', nargs='+', default=['**/*.csv', '**/*.npz', '**/*.nc', '**/*.json'])
p.add_argument('--json', default=None)
a = p.parse_args()
A, B = Path(a.a), Path(a.b)
ra, rb = (a.rename.split(':') + [''])[:2] if a.rename else ('', '')


def cmp_arr(x, y):
    x, y = np.asarray(x), np.asarray(y)
    if x.shape != y.shape:
        return dict(ok=False, why=f'shape {x.shape} vs {y.shape}')
    if x.dtype.kind in 'fc':
        nanm = bool((np.isnan(x) == np.isnan(y)).all())
        d = np.abs(np.where(np.isnan(x) | np.isnan(y), 0, x.astype(float) - y.astype(float)))
        return dict(ok=nanm and float(d.max(initial=0)) == 0.0, nan_equal=nanm, max_abs_diff=float(d.max(initial=0)))
    return dict(ok=bool((x == y).all()))


out = {}
files = sorted({f for g in a.glob for f in B.glob(g) if f.is_file()})
for fb in files:
    rel = fb.relative_to(B)
    name = rel.name.replace(rb, ra, 1) if rb else rel.name
    fa = A / rel.parent / name
    if not fa.exists():
        out[str(rel)] = dict(ok=None, why='no counterpart in A')
        continue
    if fb.suffix == '.csv':
        ca, cb = list(csv.reader(open(fa))), list(csv.reader(open(fb)))
        if len(ca) != len(cb) or ca[0] != cb[0]:
            out[str(rel)] = dict(ok=False, why=f'rows {len(ca)} vs {len(cb)} / header differs')
            continue
        mx, bad = 0.0, 0
        for r1, r2 in zip(ca[1:], cb[1:]):
            for c1, c2 in zip(r1, r2):
                if c1 == c2:
                    continue
                try:
                    f1, f2 = float(c1), float(c2)
                    if np.isnan(f1) and np.isnan(f2):
                        continue
                    mx = max(mx, abs(f1 - f2))
                except ValueError:
                    bad += 1
                    continue
                bad += 1
        out[str(rel)] = dict(ok=(bad == 0), rows=len(cb) - 1, cells_different=bad, max_abs_diff=mx)
    elif fb.suffix == '.npz':
        za, zb = np.load(fa, allow_pickle=True), np.load(fb, allow_pickle=True)
        if sorted(za.files) != sorted(zb.files):
            out[str(rel)] = dict(ok=False, why='keys differ')
            continue
        r = {k: cmp_arr(za[k], zb[k]) for k in za.files}
        out[str(rel)] = dict(ok=all(v['ok'] for v in r.values()), keys=len(r), max_abs_diff=max([v.get('max_abs_diff', 0.0) for v in r.values()]),
                             bad=[k for k, v in r.items() if not v['ok']][:10])
    elif fb.suffix == '.nc':
        import xarray as xr
        da, db = xr.open_dataset(fa), xr.open_dataset(fb)
        r = {k: cmp_arr(da[k].values, db[k].values) for k in da.data_vars if k in db.data_vars}
        miss = sorted(set(da.data_vars) ^ set(db.data_vars))
        out[str(rel)] = dict(ok=all(v['ok'] for v in r.values()) and not miss, vars=len(r), max_abs_diff=max([v.get('max_abs_diff', 0.0) for v in r.values()]),
                             bad=[k for k, v in r.items() if not v['ok']][:10], var_mismatch=miss)
    else:
        out[str(rel)] = dict(ok=fa.read_bytes() == fb.read_bytes())
n_ok = sum(1 for v in out.values() if v['ok'])
summ = dict(files=len(out), identical=n_ok, differing=[k for k, v in out.items() if v['ok'] is False], no_counterpart=[k for k, v in out.items() if v['ok'] is None],
            max_abs_diff=max([v.get('max_abs_diff', 0.0) for v in out.values()] or [0.0]))
print(json.dumps(summ, indent=1))
for k, v in out.items():
    if v['ok'] is False:
        print(k, v)
if a.json:
    Path(a.json).write_text(json.dumps(dict(summary=summ, files=out), indent=1))
