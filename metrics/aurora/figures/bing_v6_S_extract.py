"""v6 family S extraction: per (system, start) compact spectra. Usage: bing_v6_S_extract.py <outdir> <nproc> [stride] [members]
Reads members 0..M-1 daily fields (package reader aurora_eval.bing_eval.data.read_h25_daily, regrid to g15; IFS reforecast via
bing_scores.ifs_var_daily), ERA5 daily fields on the same valid dates with each system's sampling convention.
Writes <outdir>/<system>/<start>.npz: S01 (member-mean spectrum, ens-mean spectrum, ERA5 spectrum) and S02 (tropical-mean series)."""
import sys as _sys, pathlib as _pl
_A = next(q for q in _pl.Path(__file__).resolve().parents if (q / 'aurora_eval').is_dir())
_sys.path[:0] = [str(_A)] + [str(_A / d) for d in ('scripts', 'figures', 'figures/earlier_sets', 'figures/archive')]
import os, sys, json, time
from datetime import date, timedelta
import numpy as np
from multiprocessing import Pool
R = os.environ.get('AURORA_ROOT', '/lus/flare/projects/S2Storm/s2storm')
import bing_v6_S_lib as L
from aurora_eval.bing_eval import core as K, data as D

LEADS = [1, 7, 14, 28, 42]
F01 = ['z500', 't2m', 'tp24', 'u850']
F02 = ['olr', 'u850', 'tp24']
ALL = ['z500', 't2m', 'tp24', 'u850', 'olr']
SYS = {
    'ucs2s_v2b': dict(path=R + '/runs/bing/hc_v2/plain/S2S/S41b_plain_{d}/predictions/pangu_plasim_S41b_plain_{d}_24h_45step_{d}00_ens_{m}_h25.nc', cfg=dict(time='00z')),
    'ucs2s_plain': dict(path=R + '/runs/bing/hc/plain/S2S/S41u_plain_{d}/predictions/pangu_plasim_S41u_plain_{d}_24h_45step_{d}00_ens_{m}_h25.nc', cfg=dict(time='00z')),
    'fuxi': dict(path=R + '/runs/bing/hc/fuxi/{d}/m{m:02d}_h25.nc', cfg=dict(time='day')),
    'era5_test': dict(path=None, cfg=dict(time='00z')),      # blocking test only: ERA5 as the 'model' through the same task()
    'ifs_rf': dict(path=R + '/runs/bing/ifs_rf/data/{d}', cfg=dict(time='00z', sampling_override={'t2m': 'prev'})),
}
ERA = None


def common_starts():
    sets = []
    for s, pat in [('ucs2s_v2b', R + '/runs/bing/hc_v2/plain/S2S/S41b_plain_*'), ('ucs2s_plain', R + '/runs/bing/hc/plain/S2S/S41u_plain_*'),
                   ('fuxi', R + '/runs/bing/hc/fuxi/*'), ('ifs_rf', R + '/runs/bing/ifs_rf/data/*')]:
        import glob
        sets.append({os.path.basename(p).split('_')[-1] for p in glob.glob(pat) if os.path.basename(p).split('_')[-1].isdigit()})
    return sorted(set.intersection(*sets))


def model_daily(system, d, nm):
    """-> {field: [M, 46, 121, 240]} (leads 0..45, NaN where absent), n members"""
    p = SYS[system]['path']
    if system == 'era5_test':
        init = date(int(d[:4]), int(d[4:6]), int(d[6:]))
        out = {v: np.full((nm, 46, 121, 240), np.nan, np.float64) for v in ALL}       # float64: the test must give ratio 1 exactly
        for v in ALL:
            for k in range(1, 46):
                e = era5_daily(system, v, init, k)
                if e is not None:
                    out[v][:, k] = e
        return out
    init = date(int(d[:4]), int(d[4:6]), int(d[6:]))
    if system == 'ifs_rf':
        from aurora_eval import bing_scores as B
        from pathlib import Path
        out = {}
        for v in ALL:
            r = B.ifs_var_daily(Path(p.format(d=d)), v)
            if r is None:                       # e.g. no usable ttr (OLR) for this reforecast start: NaN -> skipped downstream, counted in n
                out[v] = np.full((nm, 46, 121, 240), np.nan, np.float32)
                continue
            mem, arr, kind = r
            out[v] = (arr[:nm] * B.VARS[v].get('scale', 1.0)).astype(np.float32)
        return out
    out = {v: np.full((nm, 46, 121, 240), np.nan, np.float32) for v in ALL}
    for m in range(nm):
        x, ld, info = D.read_h25_daily(p.format(d=d, m=m), init, ALL)
        for v in ALL:
            out[v][m][ld] = x[v]
    return out


def era5_daily(system, v, init, k):
    cfg = SYS[system]['cfg']
    e = ERA.day(v, D.sampling(cfg, v), init + timedelta(days=k))
    return None if e is None else np.asarray(e, np.float64) * K.FIELDS[v].get('scale', 1.0)       # store units -> output units (tp m -> mm/day)


def task(a):
    try:
        return task_(a)
    except Exception as e:
        return a[0], a[1], 0.0, f'ERROR {type(e).__name__}: {e}'


def task_(a):
    system, d, nm, outdir = a
    f = f'{outdir}/{system}/{d}.npz'
    if os.path.exists(f):
        return system, d, 0.0, 'cached'
    t0 = time.time()
    init = date(int(d[:4]), int(d[4:6]), int(d[6:]))
    X = model_daily(system, d, nm)
    res = {}
    for v in F01:
        mm = np.full((len(LEADS), len(L.BANDS), 121), np.nan)
        em = np.full_like(mm, np.nan)
        er = np.full_like(mm, np.nan)
        for i, k in enumerate(LEADS):
            x = X[v][:, k]
            e = era5_daily(system, v, init, k)
            if e is None or not np.isfinite(e).all() or not np.isfinite(x).all():
                continue
            mm[i] = L.band_spectra(x).mean(0)
            em[i] = L.band_spectra(x.astype(np.float64).mean(0))
            er[i] = L.band_spectra(e)
        res[f'mm_{v}'], res[f'em_{v}'], res[f'er_{v}'] = mm, em, er
    for v in F02:
        ms = L.tropical_mean(X[v][:, 1:46])                      # [M, 45]
        es = np.full(45, np.nan)
        for k in range(1, 46):
            e = era5_daily(system, v, init, k)
            if e is not None and np.isfinite(e).all():
                es[k - 1] = L.tropical_mean(e)
        res[f'ts_m_{v}'], res[f'ts_e_{v}'] = ms, es
    os.makedirs(os.path.dirname(f), exist_ok=True)
    np.savez(f + '.tmp.npz', **res)
    os.replace(f + '.tmp.npz', f)
    return system, d, time.time() - t0, 'ok'


def init_worker():
    global ERA
    for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
        os.environ[k] = '1'
    ERA = D.Era5(R + '/data/era5_bing_1p5')


if __name__ == '__main__':
    outdir, nproc = sys.argv[1], int(sys.argv[2])
    stride = int(sys.argv[3]) if len(sys.argv) > 3 else 6
    nm = int(sys.argv[4]) if len(sys.argv) > 4 else 11
    systems = sys.argv[5].split(',') if len(sys.argv) > 5 else [x for x in SYS if x != 'era5_test']
    off = int(os.environ.get('S_OFFSET', '0'))
    cs = common_starts()
    sel = cs[off::stride]
    os.makedirs(outdir, exist_ok=True)
    json.dump(dict(common_starts=len(cs), stride=stride, offset=off, selected=sel, members=list(range(nm))), open(outdir + '/selection.json', 'w'))
    print(len(cs), 'common starts;', len(sel), 'selected', flush=True)
    tasks = [(s, d, nm, outdir) for d in sel for s in systems]
    with Pool(nproc, initializer=init_worker) as P:
        for r in P.imap_unordered(task, tasks):
            print(*r, flush=True)
