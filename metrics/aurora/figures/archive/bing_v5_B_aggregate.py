#!/usr/bin/env python
"""Helper B v5: aggregate the per-start outputs of the 'start' phase into cache/agg_<sys>.npz, same code and keys as ``agg`` in bing_weak_figs.py
(v1.5). Usage: BW_OUT=<helperB dir> python figures/archive/bing_v5_B_aggregate.py ucs2s_v2b   (light: reads <= 403 npz of 2 MB)
With --check <sys>: rebuild from helperB/start/<sys> of the OLD v1.5 tree and compare with the old cache (blocking test of this function)."""
from __future__ import annotations

import os
import sys
from collections import defaultdict
from datetime import date, timedelta
from pathlib import Path

import numpy as np

from aurora_eval import bing_weak as B
from aurora_eval.bing_eval import core as K

KEYS = ['ua_bias', 'ua_mse', 'ua_var', 'sfc_bias', 'sfc_mse', 'sfc_var', 'ua_zm_em', 'ua_zm_O', 'sfc_zm_em', 'sfc_zm_O', 'hist_model',
        'hist_era5']


def build(sy, HB, spec_dir):
    files = sorted((HB / 'start' / sy).glob('*.npz'))
    files = [p for p in files if not p.name.endswith('.partial.npz')]
    out = defaultdict(list)
    starts = []
    for p in files:
        z = np.load(p)
        starts.append(p.stem)
        for k in KEYS:
            out[k].append(z[k])
        for k in z.files:
            if k.startswith('spec_'):
                out[k].append(z[k])
        d0 = date(int(p.stem[:4]), int(p.stem[4:6]), int(p.stem[6:]))
        es = defaultdict(list)
        for k in range(K.NLEAD):
            g = spec_dir / f'{(d0 + timedelta(days=k)):%Y%m%d}.npz'
            e = np.load(g) if g.exists() else None
            for b in B.BANDS:
                for v in ('z500', 'ke250'):
                    kk = f'{v}_1deg_{b}'
                    es[f'era5spec_{v}_{b}'].append(e[kk] if (e is not None and kk in e.files) else np.full(181, np.nan))
        for k, v in es.items():
            out[k].append(np.stack(v))
    res = {k: np.stack(v).astype(np.float32) for k, v in out.items()}
    res['starts'] = np.array(starts)
    return res


if __name__ == '__main__':
    args = sys.argv[1:]
    HB = Path(os.environ['BW_OUT'])
    if args[0] == '--check':
        sy = args[1]
        old = HB / 'cache' / f'agg_{sy}.npz'
        new = build(sy, HB, HB / 'era5_spec')
        z = np.load(old)
        ok = sorted(z.files) == sorted(new)
        for k in z.files:
            same = k in new and (np.array_equal(z[k], new[k]) if z[k].dtype.kind == 'U' else np.array_equal(z[k], new[k], equal_nan=True))
            ok &= same
            if not same:
                print('DIFF', k)
        print(f'aggregate check {sy}: all {len(z.files)} arrays bitwise equal = {ok}')
    else:
        sy = args[0]
        res = build(sy, HB, HB / 'era5_spec')
        (HB / 'cache').mkdir(exist_ok=True)
        np.savez(HB / 'cache' / f'agg_{sy}.npz', **res)
        print(sy, {k: v.shape for k, v in res.items() if k in ('starts', 'sfc_bias', 'ua_bias', 'hist_model')})
