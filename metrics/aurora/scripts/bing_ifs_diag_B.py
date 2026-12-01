#!/usr/bin/env python
"""Daily-lead IFS diagnostics for the B figures (v3): global/regional raw drift by lead day (t2m, tp24, z500) and daily rainfall
histograms (members 0-9, as helper B did for UC-S2S/FuXi) per IFS start.

    python scripts/bing_ifs_diag_B.py [--nproc 8] [--limit N]

Products and starts: the start lists of the IFS score package (``runs/bing/eval/ifs/score/<prod>/<field>_g15/done_raw.json``),
data ``runs/bing/ifs_rf/data/<YYYYMMDD>/`` (reforecast) and ``runs/bing/ifs/data/<YYYYMMDD>/`` (real time).
Output ``runs/bing/eval/v1.5/helperB/ifs/<prod>/<YYYYMMDD>.npz`` (skipped when present):
  bias_<f> [46, 4 regions REG4] ensemble mean - ERA5 (output units: K, mm/day, m2 s-2), n_mem_<f>,
  hist_model [3 windows HWIN, 6 regions HREG, nbins] (mean over members 0-9), hist_era5 (same days), n_members_hist.
ERA5 sampling as the IFS package: t2m 'prev' (daily mean of the 24 h ending at the step), tp24 24 h ending 00 UTC, z500 00 UTC.
The GRIB reader is a copy of ``ifs_var_daily`` from bing_scores on branch bing-eval-ifs (worktree eval_ifs, a3a9d50), which also
finds the real-time ECDS part files (p1d/p1i/p1z/p1u); this worktree's bing_scores predates that fix.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import warnings
from datetime import date, timedelta
from pathlib import Path

import numpy as np

warnings.filterwarnings('ignore', category=RuntimeWarning)
from aurora_eval import bing_weak as B                      # noqa: E402
from aurora_eval import bing_scores as BS                   # noqa: E402
from aurora_eval.bing_eval import core as K                 # noqa: E402

R = B.R
IFS_SCORE = R / 'runs/bing/eval/ifs/score'
OUT = R / 'runs/bing/eval/v1.5/helperB/ifs'
DATA = {'ifs_rf': R / 'runs/bing/ifs_rf/data', 'ifs_rt': R / 'runs/bing/ifs/data'}
FIELDS = ('t2m', 'tp24', 'z500')
SAMP = {'t2m': 'prev', 'tp24': '00z', 'z500': '00z'}       # Era5.day: flux fields with '00z' are the 24 h ending 00 UTC (prev)
IFS_PARTS = {v: (p,) + {'t2m': ('p1d',), 'msl': ('p1i',), 'tp24': ('p1i',), 'olr': ('p1i',), 'z500': ('p1z',), 'u850': ('p1u',),
                       'u200': ('p1u',)}.get(v, ()) for v, p in BS.IFS_PART.items()}


def ifs_var_daily(day_dir: Path, v):
    """copy of bing_scores.ifs_var_daily (eval_ifs a3a9d50): -> (members, [M, 46, 121, 240] lat ascending, kind) or None."""
    f = next((day_dir / f'{p}.grib' for p in IFS_PARTS.get(v, ()) if (day_dir / f'{p}.grib').exists()), None)
    if f is None or not BS.readable(f):
        return None
    sn, lev = BS._ifs_key(v)
    raw, units = BS._grib_var(f, sn, lev)
    if not raw:
        return None
    mem = sorted(raw)
    NL = K.NLEAD
    arr = np.full((len(mem), NL, 121, 240), np.nan, np.float32)
    kinds = {k for d in raw.values() for (k, _) in d}
    kind = 'mean' if 'mean' in kinds and v in ('t2m', 'sst') else 'inst'
    for i, n in enumerate(mem):
        d = {e: x for (k, e), x in raw[n].items() if k == kind}
        for k in range(1, NL):
            e = 24 * k
            if v in ('tp24', 'olr'):
                if e in d:
                    dl = d[e] - d.get(e - 24, 0.0 if k == 1 else np.nan)
                    if v == 'tp24':
                        dl = np.clip(dl / 1000.0 if 'kg' in units else dl, 0, None)
                    else:
                        dl = -dl / 86400.0
                    arr[i, k] = dl
            elif e in d:
                arr[i, k] = d[e] * (9.80665 if 'gh' in sn else 1.0)
        if v not in ('tp24', 'olr') and kind == 'inst' and 0 in d:
            arr[i, 0] = d[0] * (9.80665 if 'gh' in sn else 1.0)
    return mem, arr, kind


def starts(prod):
    s = set()
    for f in FIELDS:
        p = IFS_SCORE / prod / f'{f}_g15' / 'done_raw.json'
        if p.exists():
            s |= set(json.loads(p.read_text())['starts'])
    return sorted(date.fromisoformat(x) for x in s)


_ST = {}


def store():
    if 'E' not in _ST:
        from aurora_eval.bing_eval import data as D
        _ST['E'] = D.Era5(B.STORE)
        K.set_lsm(np.load(B.STORE / 'lsm.npy'))
        _ST['mk'] = K.masks('g15')
    return _ST['E'], _ST['mk']


def era5(E, v, d):
    x = E.day(v, SAMP[v], d)
    return None if x is None else np.asarray(x, np.float32) * K.FIELDS[v].get('scale', 1.0)


def task(args):
    prod, init = args
    out = OUT / prod / f'{init:%Y%m%d}.npz'
    if out.exists():
        return f'{prod} {init} cached'
    t0 = time.time()
    E, mk = store()
    cw = K.cosw('g15')
    res = {}
    for v in FIELDS:
        r = ifs_var_daily(DATA[prod] / f'{init:%Y%m%d}', v)
        if r is None:
            continue
        mem, arr, kind = r
        arr *= K.FIELDS[v].get('scale', 1.0)
        O = np.full((K.NLEAD, 121, 240), np.nan, np.float32)
        for k in range(K.NLEAD):
            x = era5(E, v, init + timedelta(days=k))
            if x is not None:
                O[k] = x
        em = np.nanmean(arr, 0)
        d = em - O
        res[f'bias_{v}'] = np.stack([K.amean(d, mk[rn], 'g15') for rn in B.REG4], -1).astype(np.float32)
        res[f'n_mem_{v}'] = len(mem)
        if v == 'tp24':
            hm = np.zeros((len(B.HWIN), len(B.HREG), len(B.HEDGES) - 1))
            ho = np.zeros_like(hm)
            nm = min(B.NMEM_SPEC, len(mem))
            for iw, w in enumerate(B.HWIN):
                a, b = K.WINDOWS[w]
                for ir, rn in enumerate(B.HREG):
                    ww = cw * mk[rn]
                    for m in range(nm):
                        hm[iw, ir] += B.wavg_hist(arr[m, a:b + 1], ww)
                    ho[iw, ir] = B.wavg_hist(O[a:b + 1], ww)
            res.update(hist_model=hm / max(nm, 1), hist_era5=ho, n_members_hist=nm)
        del arr
    if not res:
        return f'{prod} {init} no data'
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + '.partial.npz')
    np.savez(tmp, **res)
    os.replace(tmp, out)
    return f'{prod} {init} ok {sorted(k for k in res if k.startswith("n_"))} {time.time() - t0:.0f}s'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--nproc', type=int, default=8)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--prod', nargs='*', default=['ifs_rf', 'ifs_rt'])
    a = ap.parse_args()
    todo = [(p, s) for p in a.prod for s in starts(p)]
    if a.limit:
        todo = todo[:a.limit]
    print(f'{len(todo)} tasks', flush=True)
    if a.nproc <= 1:
        for t in todo:
            print(task(t), flush=True)
        return
    import multiprocessing as mp
    with mp.get_context('spawn').Pool(a.nproc, maxtasksperchild=8) as pool:
        for msg in pool.imap_unordered(task, todo):
            print(msg, flush=True)


if __name__ == '__main__':
    main()
