"""Aurora ITCZ brief (2026-11-13_aurora_bing-itcz, exploratory): daily ensemble-mean tropical fields per start, for the rainfall-structure
diagnostics. Raw output (no drift correction), conservative 1.5 deg grid, 30S-30N (lat rows LAT15[40:81]), all longitudes.

Per start -> <out>/<system>/<YYYYMMDD>.npz: tp24 (mm/day), sst (K, NaN over land), u850 (m s-1), each [46 lead days, 41, 240] ensemble mean
of members 0-9 (UC-S2S, FuXi; 10 members to keep the read small; the bias of the ensemble mean hardly depends on M) or members 0-10 (IFS
reforecast = all 11, IFS real time first 11); ``members`` = number used; leads as in the files (lead 0 = start day; IFS lead 0 of fluxes
NaN). Sampling: UC-S2S / IFS 00 UTC states, tp24 = 24 h ending at the label; FuXi daily means (see data.py).

    python scripts/bing_itcz_extract.py --system ucs2s_sstanom --starts 2019-01-07 ... --out runs/bing/eval/itcz/extract
"""
from __future__ import annotations
import sys as _sys, pathlib as _pl
_A = next(q for q in _pl.Path(__file__).resolve().parents if (q / 'aurora_eval').is_dir())
_sys.path[:0] = [str(_A)] + [str(_A / d) for d in ('scripts', 'figures', 'figures/earlier_sets', 'figures/archive')]

import argparse
import os
import sys
import time
from datetime import date
from pathlib import Path

import numpy as np

from aurora_eval.bing_eval import data as D  # noqa: E402

R = os.environ.get('AURORA_ROOT', '/lus/flare/projects/S2Storm/s2storm')
J0, J1 = 40, 81                      # LAT15 rows -30 .. +30
FIELDS = ['tp24', 'sst', 'u850']
UC = {'ucs2s_sstanom': R + '/runs/bing/hc/sstanom/S2S_SSTANOM/S41u_sstanom_{d}/predictions/pangu_plasim_S41u_sstanom_{d}_24h_45step_{d}00_ens_{m}_h25.nc',
      'ucs2s_plain': R + '/runs/bing/hc/plain/S2S/S41u_plain_{d}/predictions/pangu_plasim_S41u_plain_{d}_24h_45step_{d}00_ens_{m}_h25.nc',
      'ucs2s_v2b': R + '/runs/bing/hc_v2/plain/S2S/S41b_plain_{d}/predictions/pangu_plasim_S41b_plain_{d}_24h_45step_{d}00_ens_{m}_h25.nc',
      'fuxi': R + '/runs/bing/hc/fuxi/{d}/m{m:02d}_h25.nc'}
IFS = {'ifs_rf': R + '/runs/bing/ifs_rf/data/{d}', 'ifs_rt': R + '/runs/bing/ifs/data/{d}'}


def one(system, init: date, out: Path):
    d = f'{init:%Y%m%d}'
    f = out / system / f'{d}.npz'
    if f.exists():
        return 'exists'
    res, M = {}, 0
    if system in UC:
        acc = {v: None for v in FIELDS}
        for m in range(10):
            p = UC[system].format(d=d, m=m)
            if not os.path.exists(p):
                continue
            x, ld, _ = D.read_h25_daily(p, init, FIELDS)
            if len(ld) < 46 or ld[0] != 0:
                raise ValueError(f'{p}: lead days {ld[:3]}..')
            for v in FIELDS:
                if v in x:
                    y = np.asarray(x[v][:46, J0:J1], np.float64)
                    acc[v] = y if acc[v] is None else acc[v] + y
            M += 1
        res = {v: (a / M).astype(np.float32) for v, a in acc.items() if a is not None}
    else:
        from aurora_eval import bing_scores as B
        dd = Path(IFS[system].format(d=d))
        for v in ('tp24', 'sst', 'u850'):
            r = B.ifs_var_daily(dd, v)
            if r is None:
                continue
            mem, arr, _ = r
            sc = 1000.0 if v == 'tp24' else 1.0
            res[v] = (np.nanmean(arr[:11, :, J0:J1], 0) * sc).astype(np.float32)
            M = max(M, min(11, len(mem)))
    if not res:
        return 'no data'
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_suffix('.partial.npz')
    np.savez(tmp, members=np.int32(M), **res)
    os.replace(tmp, f)
    return f'{M} members {sorted(res)}'


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--system', required=True)
    p.add_argument('--starts', nargs='+', required=True)
    p.add_argument('--out', required=True)
    a = p.parse_args(argv)
    for s in a.starts:
        t0 = time.time()
        try:
            r = one(a.system, date.fromisoformat(s), Path(a.out))
        except Exception as e:  # noqa: BLE001
            r = f'ERROR {type(e).__name__}: {e}'
        print(a.system, s, r, f'{time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    main()
