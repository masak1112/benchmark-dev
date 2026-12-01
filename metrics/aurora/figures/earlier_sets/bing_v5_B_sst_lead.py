#!/usr/bin/env python
"""Helper B v5, FIX5 data: daily SST and t2m by lead, old (ucs2s_plain) vs new (ucs2s_v2b) vs ERA5, from the member files.

Reader, grid, ERA5 and area means exactly as runs/bing/brevtest/brev_compare.py (bing-eval ``read_h25_daily(..., regrid=True)`` -> 1.5 deg,
finite cells only, cos-lat weights, tropics = |lat| <= 20; ERA5 = package store 00 UTC). One task = (system, start): all 30 members, leads 0-45.
Output <OUT>/<system>/<YYYYMMDD>.npz: sst_glob, sst_trop, t2m_glob, t2m_trop [30, 46] (per member), era_<f>_<reg> [46].
    python figures/earlier_sets/bing_v5_B_sst_lead.py --nproc 44 [--limit k]
"""
from __future__ import annotations
import sys as _sys, pathlib as _pl
_A = next(q for q in _pl.Path(__file__).resolve().parents if (q / 'aurora_eval').is_dir())
_sys.path[:0] = [str(_A)] + [str(_A / d) for d in ('scripts', 'figures', 'figures/earlier_sets', 'figures/archive')]

import argparse
import datetime as dt
import json
import os
import sys
import traceback
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings('ignore')
from aurora_eval import bing_weak as B                          # noqa: E402
from aurora_eval.bing_eval import data as D                     # noqa: E402

R = B.R
OUT = Path(os.environ.get('V5_SST_OUT', R / 'runs/bing/eval/v2b/helperB/sst_lead'))
SYSTEMS = ['ucs2s_plain', 'ucs2s_v2b']
FIELDS = ['sst', 't2m']
lat = np.linspace(-90, 90, 121)
w = np.cos(np.deg2rad(lat))[:, None] * np.ones((1, 240))
trop = (np.abs(lat) <= 20)[:, None] * np.ones((1, 240), bool)
_E = {}


def amean(x, reg=None):               # = brev_compare.amean, vectorised over leading axes
    m = np.isfinite(x) & (w > 0)
    if reg is not None:
        m = m & reg
    return (np.where(m, x, 0) * w).sum((-2, -1)) / (w * m).sum((-2, -1))


def era():
    if 'e' not in _E:
        _E['e'] = D.Era5(R / 'data/era5_bing_1p5')
    return _E['e']


def eday(f, init, k):                 # = brev_compare.eday
    x = era().day(f, 'prev' if f in ('tp24', 'olr') else '00z', init + dt.timedelta(days=k))
    if x is None:
        return np.full((121, 240), np.nan, np.float32)
    return np.asarray(x, np.float32) * D.K.FIELDS[f].get('scale', 1.0)


def task(args):
    sy, init = args
    f = OUT / sy / f'{init:%Y%m%d}.npz'
    if f.exists():
        return 'cached'
    try:
        S = np.full((len(FIELDS), 2, 30, 46), np.nan, np.float32)
        nm = 0
        for m in range(30):
            p = B.SYSTEMS[sy]['member'].format(d=f'{init:%Y%m%d}', m=m)
            if not os.path.exists(p):
                continue
            d, ld, _ = D.read_h25_daily(p, init, FIELDS, regrid=True)
            assert list(ld[:46]) == list(range(46)), ld[:5]
            for i, fl in enumerate(FIELDS):
                S[i, 0, m] = amean(d[fl][:46])
                S[i, 1, m] = amean(d[fl][:46], trop)
            nm += 1
        if nm == 0:
            return f'{sy} {init}: no members'
        Eo = np.full((len(FIELDS), 2, 46), np.nan, np.float32)
        for i, fl in enumerate(FIELDS):
            obs = np.stack([eday(fl, init, k) for k in range(46)])
            Eo[i, 0], Eo[i, 1] = amean(obs), amean(obs, trop)
        f.parent.mkdir(parents=True, exist_ok=True)
        tmp = f.with_name(f.name + '.partial.npz')
        np.savez(tmp, member=S, era=Eo, n_members=nm, fields=np.array(FIELDS), regions=np.array(['global', 'tropics']))
        os.replace(tmp, f)
        return f'{sy} {init}: {nm} members'
    except Exception as e:                                           # noqa: BLE001
        return f'FAIL {sy} {init}: {type(e).__name__}: {e}\n{traceback.format_exc()[-800:]}'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--nproc', type=int, default=4)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--systems', default=','.join(SYSTEMS))
    a = ap.parse_args()
    starts = [dt.date.fromisoformat(s) for s in json.loads((B.R / 'runs/bing/eval/v1.5/work/starts.json').read_text())]
    T = [(sy, s) for s in starts for sy in a.systems.split(',')]
    if a.limit:
        T = T[:a.limit]
    print(f'{len(T)} tasks nproc {a.nproc} out {OUT}', flush=True)
    if a.nproc <= 1:
        for t in T:
            print(task(t), flush=True)
    else:
        import multiprocessing as mp
        with mp.get_context('fork').Pool(a.nproc, maxtasksperchild=20) as p:
            for i, r in enumerate(p.imap_unordered(task, T)):
                print(f'[{i + 1}/{len(T)}] {r}', flush=True)


if __name__ == '__main__':
    main()
