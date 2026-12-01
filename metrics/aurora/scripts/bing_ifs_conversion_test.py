"""Aurora IFS conversion tests (blocking, IFS brief task 2):

1. synthetic: ERA5 written in IFS format (the messages of a real reforecast start, values replaced by ERA5 as IFS would store them:
   2t daily mean of (step-24, step], tp / ttr accumulated from step 0 in kg m-2 / J m-2 (ttr = -OLR), gh in gpm and u at 00 UTC of the
   step's valid time, lat 90 -> -90) -> package reader (``data.FORMATS['ifs_ecds_grib']``) -> window means vs the package's ERA5
   verification with the IFS sampling of the config -> fair CRPS must be ~0 (GRIB packing only): CRPS / CRPS(clim-like spread) < 1e-3 and
   max |forecast - ERA5| tiny, every field and window.
2. alignment: on one real start, ensemble-mean z500 eddy (zonal mean removed) pattern correlation with ERA5 at day 1 > 0.95, and the
   correlation at the matching valid date beats the +-1 day shifts for leads 1, 2, 5.

    python scripts/bing_ifs_conversion_test.py --template runs/bing/ifs_rf/data/20240101 --init 2024-01-01 --out runs/bing/ifs_rf/test
"""
from __future__ import annotations
import sys as _sys, pathlib as _pl
_A = next(q for q in _pl.Path(__file__).resolve().parents if (q / 'aurora_eval').is_dir())
_sys.path[:0] = [str(_A)] + [str(_A / d) for d in ('scripts', 'figures', 'figures/earlier_sets', 'figures/archive')]

import os
import argparse
import json
import sys
from datetime import date, timedelta
from pathlib import Path

import numpy as np

sys.path.insert(0, os.environ.get('AURORA_ROOT', '/lus/flare/projects/S2Storm/s2storm') + '/envs/bing_pylib')
from aurora_eval.bing_eval import core as K  # noqa: E402
from aurora_eval.bing_eval import data as D  # noqa: E402

R = Path(os.environ.get('AURORA_ROOT', '/lus/flare/projects/S2Storm/s2storm'))
SYS = dict(format='ifs_ecds_grib', time='00z', members=11, sampling_override={'t2m': 'prev', 'sst': 'prev'})
FIELDS = ['t2m', 'tp24', 'olr', 'z500', 'u850', 'u200']


def era5_day(E, var, d, mean=False):
    A = E._year(var, d.year)
    i = (d - date(d.year, 1, 1)).days
    x = np.asarray(A[i]).astype(np.float64)
    return (x.mean(0) if mean else x[0])[::-1]          # -> lat 90 .. -90


def write_synthetic(template: Path, init: date, out: Path, E):
    import eccodes
    out.mkdir(parents=True, exist_ok=True)
    n = 0
    for part in ('p1sfc', 'p1pl'):
        with open(template / f'{part}.grib', 'rb') as fi, open(out / f'{part}.grib', 'wb') as fo:
            while True:
                h = eccodes.codes_grib_new_from_file(fi)
                if h is None:
                    break
                sn = eccodes.codes_get(h, 'shortName')
                lev = int(eccodes.codes_get(h, 'level'))
                e = int(str(eccodes.codes_get(h, 'stepRange')).split('-')[-1])
                k = e // 24
                x = None
                if sn == '2t' and k >= 1:
                    x = era5_day(E, 't2m', init + timedelta(days=k - 1), mean=True)
                elif sn == 'tp':
                    x = sum((era5_day(E, 'tp24', init + timedelta(days=j)) for j in range(k)), np.zeros((121, 240))) * 1000.0
                elif sn == 'ttr':
                    x = -sum((era5_day(E, 'olr', init + timedelta(days=j)) for j in range(k)), np.zeros((121, 240))) * 86400.0
                elif sn == 'gh' and lev == 500:
                    x = era5_day(E, 'z500', init + timedelta(days=k)) / 9.80665
                elif sn == 'u' and lev in (200, 850):
                    x = era5_day(E, f'u{lev}', init + timedelta(days=k))
                if x is not None:
                    eccodes.codes_set_values(h, np.ascontiguousarray(x).ravel())
                    n += 1
                fo.write(eccodes.codes_get_message(h))
                eccodes.codes_release(h)
    return n


def fair_crps(X, y):
    M = X.shape[0]
    t1 = np.abs(X - y).mean(0)
    t2 = np.abs(X[:, None] - X[None]).sum((0, 1)) / (2 * M * (M - 1))
    return t1 - t2


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument('--template', required=True)
    p.add_argument('--init', required=True)
    p.add_argument('--out', required=True)
    a = p.parse_args(argv)
    init = date.fromisoformat(a.init)
    out = Path(a.out)
    E = D.Era5(R / 'data/era5_bing_1p5')
    res = {'init': str(init), 'template': a.template}
    syn = out / f'synth_{init:%Y%m%d}'
    res['messages_replaced'] = write_synthetic(Path(a.template), init, syn, E)
    recs, meta = D.FORMATS['ifs_ecds_grib'](str(syn), init, FIELDS, SYS)
    res['members'] = meta['members']
    ok = True
    for v in FIELDS:
        X = np.stack([r[v] for r in recs]).astype(np.float64)                 # [M, W, 121, 240]
        O, _ = E.windows(v, D.sampling(SYS, v), [init])
        O = O[0].astype(np.float64)
        c = fair_crps(X, O)
        sc = np.nanstd(O, axis=(-2, -1), keepdims=True)                       # spatial SD as the spread scale
        rel = float(np.nanmax(np.nanmean(c, (-2, -1)) / np.nanmean(sc, (-2, -1))))
        mx = float(np.nanmax(np.abs(X - O)))
        res[v] = dict(sampling=D.sampling(SYS, v), max_abs_diff=mx, max_rel_crps=rel, pass_=rel < 1e-3)
        ok &= rel < 1e-3
    # alignment on the real start
    from aurora_eval import bing_scores as B
    mem, arr, _ = B.ifs_var_daily(Path(a.template), 'z500')
    em = np.nanmean(arr, 0)
    al = {}
    wt = np.cos(np.deg2rad(K.LAT15 if hasattr(K, 'LAT15') else np.arange(-90, 90.1, 1.5)))[:, None]
    def pc(f, g):
        f = f - f.mean(-1, keepdims=True); g = g - g.mean(-1, keepdims=True)
        return float((f * g * wt).sum() / np.sqrt((f * f * wt).sum() * (g * g * wt).sum()))
    for k in (1, 2, 5):
        al[k] = {j: pc(em[k], np.asarray(E.day('z500', '00z', init + timedelta(days=k + j)))) for j in (-1, 0, 1)}
    res['alignment_z500_eddy_pc'] = al
    a_ok = al[1][0] > 0.95 and all(al[k][0] > max(al[k][-1], al[k][1]) for k in al)
    res['alignment_pass'] = bool(a_ok)
    res['synthetic_pass'] = bool(ok)
    res['PASS'] = bool(ok and a_ok)
    (out / f'conversion_test_{init:%Y%m%d}.json').write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps(res, indent=1, default=str))
    return 0 if res['PASS'] else 1


if __name__ == '__main__':
    sys.exit(main())
