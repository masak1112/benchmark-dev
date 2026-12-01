#!/usr/bin/env python
"""v3 (IFS): 15S-15N strip extraction of IFS reforecast OLR and u850 in the format of ``bing_waves.extract_eq_start``
(``v1.5/helperC/eq/ifs_rf/<YYYYMMDD>.npz``: olr_m / u850_m members 0-9 [10, 46, 21, 240], olr_em / u850_em mean of all 11 members).
Source: ``runs/bing/ifs_rf/data/<YYYYMMDD>/p1sfc.grib`` (ttr) and ``p1pl.grib`` (u850) via ``bing_scores.ifs_var_daily`` (1.5 deg; OLR positive
up = 24 h mean ending at 00 UTC of lead day k, the UC-S2S '00z' convention; u850 instantaneous 00 UTC). Lead 0 OLR is NaN (no accumulation).
Only starts whose modes extract has finite band_olr (the reforecasts with ttr). Login node, light: ~4 s per start.
    python figures/archive/helperc_v3_ifs_eq.py [--workers 8] [--limit N]"""
import sys as _sys, pathlib as _pl
_A = next(q for q in _pl.Path(__file__).resolve().parents if (q / 'aurora_eval').is_dir())
_sys.path[:0] = [str(_A)] + [str(_A / d) for d in ('scripts', 'figures', 'figures/earlier_sets', 'figures/archive')]
import argparse
import json
import os
import sys
import time
from datetime import date
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from aurora_eval import bing_modes as BM  # noqa: E402
from aurora_eval import bing_scores as BS  # noqa: E402
from aurora_eval import bing_waves as W  # noqa: E402

SYS = 'ifs_rf'


def has_olr(d):
    f = BM.extract_path(SYS, d)
    if not f.exists():
        return False
    z = np.load(f)
    return 'band_olr' in z.files and np.isfinite(z['band_olr'][:, 1:]).mean() > 0.9


def one(d):
    t0 = time.time()
    out_path = W.eq_path(SYS, d)
    if out_path.exists():
        return d, 'exists', 0.0
    dd = BM.start_dir(SYS, d)
    out = dict(init=np.str_(d.isoformat()), system=np.str_(SYS), lat=W.LATEQ, files=np.array(['p1sfc.grib', 'p1pl.grib']))
    for v in ('olr', 'u850'):
        r = BS.ifs_var_daily(dd, v)
        if r is None:
            return d, f'no {v}', 0.0
        mem, arr, kind = r
        x = arr[:, :, W.EQ, :]
        out[f'{v}_m'] = x[:W.NKEEP].astype(np.float32)
        out[f'{v}_em'] = np.nanmean(x, 0).astype(np.float32) if v == 'u850' else np.concatenate(
            [np.full((1,) + x.shape[2:], np.nan, np.float32), x[:, 1:].mean(0).astype(np.float32)], 0)
        out['members'] = np.int32(len(mem))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix('.partial.npz')
    np.savez(tmp, **out)
    os.replace(tmp, out_path)
    return d, f"ok {int(out['members'])} members", time.time() - t0


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--workers', type=int, default=8)
    p.add_argument('--limit', type=int, default=0)
    a = p.parse_args()
    t0 = time.time()
    starts = sorted(date.fromisoformat(f.stem[:4] + '-' + f.stem[4:6] + '-' + f.stem[6:8])
                    for f in (BM.OUT / 'extract' / SYS).glob('*.npz'))
    starts = [d for d in starts if has_olr(d)]
    if a.limit:
        starts = starts[:a.limit]
    print(f'{len(starts)} {SYS} starts with OLR', flush=True)
    log = []
    with Pool(a.workers) as pool:
        for d, st, sec in pool.imap_unordered(one, starts):
            log.append(dict(start=d.isoformat(), status=st, seconds=round(sec, 1)))
    log.sort(key=lambda r: r['start'])
    bad = [r for r in log if not (r['status'].startswith('ok') or r['status'] == 'exists')]
    meta = dict(system=SYS, starts=len(starts), bad=bad, seconds=round(time.time() - t0), members_counts=sorted({r['status'] for r in log}))
    (W.OUT / 'eq' / f'{SYS}_extract.json').write_text(json.dumps(dict(meta, log=log), indent=1))
    print(json.dumps(meta), flush=True)


if __name__ == '__main__':
    main()
