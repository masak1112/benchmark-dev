#!/usr/bin/env python
"""Blocking test (helper B v5): the modified bing_weak code (system registry + BW_SYSTEMS) run for the OLD system ucs2s_plain on a few starts
must reproduce the v1.5 helperB per-start outputs (start/<sys>/<date>.npz and win/<sys>/<date>.npy) bitwise.
    BW_OUT=<test dir> BW_SYSTEMS=ucs2s_plain python figures/archive/bing_v5_B_check_start.py 20190107 20230501 ..."""
import sys as _sys, pathlib as _pl
_A = next(q for q in _pl.Path(__file__).resolve().parents if (q / 'aurora_eval').is_dir())
_sys.path[:0] = [str(_A)] + [str(_A / d) for d in ('scripts', 'figures', 'figures/earlier_sets', 'figures/archive')]
import sys
from datetime import date
from pathlib import Path

import numpy as np

import bing_weak as W                                                 # noqa: E402

OLD = W.V15 / 'helperB'
worst = 0.0
ok = True
for a in sys.argv[1:]:
    d = date(int(a[:4]), int(a[4:6]), int(a[6:]))
    print(W.task_start(d), flush=True)
    new, old = np.load(W.OUT / 'start/ucs2s_plain' / f'{a}.npz'), np.load(OLD / 'start/ucs2s_plain' / f'{a}.npz')
    assert sorted(new.files) == sorted(old.files), (new.files, old.files)
    for k in old.files:
        x, y = new[k], old[k]
        same = np.array_equal(x, y, equal_nan=True)
        md = 0.0 if same else float(np.nanmax(np.abs(x.astype(float) - y.astype(float))))
        worst = max(worst, md)
        ok &= same
        if not same:
            print(f'DIFF {a} {k}: max|diff| {md:g}')
    wn, wo = np.load(W.OUT / 'win/ucs2s_plain' / f'{a}.npy'), np.load(OLD / 'win/ucs2s_plain' / f'{a}.npy')
    same = np.array_equal(wn, wo, equal_nan=True)
    ok &= same
    print(f'{a}: {len(old.files)} arrays + win, bitwise equal = {same}')
print(f'BLOCKING TEST start/win: all bitwise equal = {ok}, max|diff| = {worst:g}')
