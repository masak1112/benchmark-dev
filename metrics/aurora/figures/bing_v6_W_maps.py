"""v6 W02 maps: per grid point CRPSS vs trend-adjusted clim. for single weeks (w3..w6), four systems on the IFS-reforecast common starts,
with a per-point test of CRPSS = 0 (moving-block bootstrap over starts in date order, block 4, 1,000 draws, normal-approx p from the bootstrap SE as
diffmaps.pvals) and Wilks (2016) FDR control at alpha = 0.1 over the map points. Output npz per field x window with arrays [system, y, x]:
crpss, p, sig. Check mode ('check'): own 2019-24 starts of v2b reproduce maps_dc.nc crpss_trend_dc.
    python figures/bing_v6_W_maps.py [t2m tp24]
"""
from __future__ import annotations
import sys as _sys, pathlib as _pl
_A = next(q for q in _pl.Path(__file__).resolve().parents if (q / 'aurora_eval').is_dir())
_sys.path[:0] = [str(_A)] + [str(_A / d) for d in ('scripts', 'figures', 'figures/earlier_sets', 'figures/archive')]
import json, os, sys
from pathlib import Path
for _k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ.setdefault(_k, '4')
os.environ.setdefault('HDF5_USE_FILE_LOCKING', 'FALSE')
import numpy as np  # noqa: E402
import bing_ifs_compare as IC  # noqa: E402
from aurora_eval.bing_eval import core as K  # noqa: E402
from aurora_eval.bing_eval import diffmaps as DM  # noqa: E402
from aurora_eval.bing_eval import stats as ST  # noqa: E402

R = Path(os.environ.get('AURORA_ROOT', '/lus/flare/projects/S2Storm/s2storm'))
V6 = R / 'runs/bing/eval/v1.5/slides_v6'
EV = V6 / 'work_W/ev'
OUT = V6 / 'work_W/maps'
SYS4 = ['ucs2s_plain', 'ucs2s_v2b', 'fuxi', 'ifs_rf']
SEED = 20261114


def point_crps(sy, starts, w, ref='trend'):
    """per-start per-point CRPS of the system and of its reference climatology: [n, P] each."""
    sd = EV / 'score' / sy.name / f'{sy.field}_g15'
    c = np.load(sd / 'crps_dc.npy', mmap_mode='r')
    ix = np.array([sy.pos[s] for s in starts])
    iv = np.array([sy.vpos[s] for s in starts])
    cc = np.load(sy.vd / f'CC{ref}.npy', mmap_mode='r')
    return (np.asarray(c[ix, w], np.float64).reshape(len(starts), -1), np.asarray(cc[iv, w], np.float64).reshape(len(starts), -1))


def crpss_test(c, cr, block=4, n_draws=1000, seed=SEED, batch=200):
    S = c.shape[0]
    ok = np.isfinite(c).all(0) & np.isfinite(cr).all(0)
    X, Y = np.where(ok, c, 0.0), np.where(ok, cr, 0.0)
    a0 = 1 - X.sum(0) / Y.sum(0)
    idx = ST.mbb_indices(S, block, n_draws, seed)
    dr = []
    for i in range(0, n_draws, batch):
        m = ST.counts_from_idx(idx[i:i + batch], S)
        with np.errstate(invalid='ignore', divide='ignore'):
            dr.append(1 - (m @ X) / (m @ Y))
    p = DM.pvals(a0, np.concatenate(dr))
    nan = np.where(ok, 1.0, np.nan)
    return a0 * nan, p * nan


def main(fields):
    OUT.mkdir(parents=True, exist_ok=True)
    for f in fields:
        S = {n: IC.Sys(EV, n, f) for n in SYS4}
        common = sorted(set(S['ifs_rf'].starts).intersection(*[set(s.starts) for s in S.values()]))
        for wn in ('w3', 'w4', 'w5', 'w6'):
            w = K.WK.index(wn)
            st = [s for s in common if all(IC._used(sy, [s], w)[0] for sy in S.values())]
            cs, ps, sg, thr = [], [], [], []
            for n in SYS4:
                c, cr = point_crps(S[n], st, w)
                a, p = crpss_test(c, cr)
                sig, th = DM.fdr_wilks(p, 0.1)
                cs.append(a.reshape(121, 240)[::-1]); ps.append(p.reshape(121, 240)[::-1]); sg.append(sig.reshape(121, 240)[::-1])   # crps_dc.npy is lat ascending; stored 90..-90 like maps_dc.nc; thr.append(th)
                print(f, wn, n, 'n', len(st), 'mean crpss', np.nanmean(a), 'sig frac', sig.sum() / np.isfinite(p).sum(), 'p_thr', th, flush=True)
            np.savez(OUT / f'crpss_maps_{f}_{wn}.npz', crpss=np.array(cs, np.float32), p=np.array(ps, np.float32), sig=np.array(sg), systems=SYS4,
                     n_starts=len(st), starts=st, p_thr=thr, alpha=0.1)
    # blocking-style check: own 2019-24 starts of v2b reproduce maps_dc.nc (point CRPSS, trend)
    import xarray as xr
    sy = IC.Sys(EV, 'ucs2s_v2b', fields[0])
    w = K.WK.index('w34')
    st = [s for s in sy.starts if '2019' <= s[:4] <= '2024' and sy.used[sy.pos[s], w]]
    c, cr = point_crps(sy, st, w)
    a = (1 - np.nanmean(c, 0) / np.nanmean(cr, 0)).reshape(121, 240)[::-1]
    z = xr.open_dataset(EV / 'score/ucs2s_v2b' / f'{fields[0]}_g15/maps_dc.nc')['crpss_trend_dc'].sel(subset='2019-24|all', window='w34').values
    json.dump(dict(field=fields[0], n=len(st), max_abs_diff=float(np.nanmax(np.abs(a - z))), n_nan_mismatch=int((np.isnan(a) != np.isnan(z)).sum())),
              open(OUT / 'check_vs_maps_dc.json', 'w'))
    print('check vs maps_dc', open(OUT / 'check_vs_maps_dc.json').read())


if __name__ == '__main__':
    main(sys.argv[1:] or ['t2m', 'tp24'])
