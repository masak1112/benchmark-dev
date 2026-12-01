"""v6 M extraction (PBS job): per (system, field) compact per-start regional arrays from the package score files.
Output work_M/extract/<system>_<field>.npz: starts, used [S,8], masks names, crps/ccT/ccF region means [S,8,nreg] (core.amean of
crps_dc.npy and the verification CC arrays, cos-lat, NaN-aware; same function as the package's region_means), for tp24 also the padded
map-domain arrays per monsoon region (em_dc, em_raw, O, Ctrend: [S,8,ny,nx]) and the blocking-test ACC inputs (global, tropics, w34).
"""
import sys as _sys, pathlib as _pl
_A = next(q for q in _pl.Path(__file__).resolve().parents if (q / 'aurora_eval').is_dir())
_sys.path[:0] = [str(_A)] + [str(_A / d) for d in ('scripts', 'figures', 'figures/earlier_sets', 'figures/archive')]
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

for k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[k] = '1'
os.environ['HDF5_USE_FILE_LOCKING'] = 'FALSE'
import numpy as np  # noqa: E402

import bing_v6_M_lib as L  # noqa: E402
from aurora_eval.bing_eval import core as K  # noqa: E402

OUT = L.R / 'runs/bing/eval/v1.5/slides_v6/work_M/extract'
FIELDS = ['tp24', 't2m', 'u850']


def task(a):
    system, field = a
    t0 = time.time()
    sd, dj = L.load_meta(system, field)
    starts = dj['starts']
    vd = Path(dj['verif'])
    vm = json.loads((vd / 'meta.json').read_text())
    vpos = {s: i for i, s in enumerate(vm['starts'])}
    iv = np.array([vpos[s] for s in starts])
    mk = L.masks()
    names = list(mk)
    import xarray as xr
    ps = xr.open_dataset(sd / 'perstart_dc.nc')
    used = ps['used_dc'].values.astype(bool)
    out = dict(starts=np.array(starts), used=used, names=np.array(names))
    crps = np.asarray(np.load(sd / 'crps_dc.npy', mmap_mode='r'))
    out['crps'] = np.stack([K.amean(crps, mk[n], 'g15') for n in names], -1)
    del crps
    for ref in ('trend', 'fixed'):
        cc = np.asarray(np.load(vd / f'CC{ref}.npy', mmap_mode='r'))[iv]
        out['cc' + ref[0].upper()] = np.stack([K.amean(cc, mk[n], 'g15') for n in names], -1)
        del cc
    # consistency with the package's own perstart file (global, tropics)
    pr = [list(ps['region'].values).index(n) for n in ('global', 'tropics')]
    out['chk_perstart_crps'] = ps['crps_dc'].values[:, :, pr]
    out['chk_perstart_ccT'] = ps['cc_trend_dc'].values[:, :, pr]
    if field == 'tp24':
        em = np.load(sd / 'em_dc.npy', mmap_mode='r')
        er = np.load(sd / 'em_raw.npy', mmap_mode='r')
        O = np.load(vd / 'O.npy', mmap_mode='r')
        C = np.load(vd / 'Ctrend.npy', mmap_mode='r')
        for rn, (s, n, w, e, _, _) in L.REGIONS.items():
            la, lo, lons = L.pad_index(s, n, w, e)
            for nm, arr, ix in (('em', em, None), ('er', er, None), ('O', O, iv), ('C', C, iv)):
                a_ = np.asarray(arr[:, :, la[0]:la[-1] + 1, :]) if ix is None else np.asarray(arr[ix][:, :, la[0]:la[-1] + 1, :])
                out[f'pad_{rn}_{nm}'] = np.take(a_, lo, axis=-1).astype(np.float32)
            out[f'pad_{rn}_lat'] = L.LAT[la]
            out[f'pad_{rn}_lon'] = lons
        # blocking-test inputs: full-grid w34 anomalies vs the trend climatology (ACC of the global / tropics masks computed in the analysis)
        w34 = L.W['w34']
        Cw = np.asarray(C[iv, w34])
        out['fa34'] = (np.asarray(em[:, w34]) - Cw).astype(np.float32)
        out['oa34'] = (np.asarray(O[iv, w34]) - Cw).astype(np.float32)
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(OUT / f'{system}_{field}.npz', **out)
    return system, field, round(time.time() - t0, 1)


if __name__ == '__main__':
    tasks = [(s, f) for f in FIELDS for s in L.SYSTEMS]
    with Pool(int(os.environ.get('NPROC', 12))) as p:
        for r in p.imap_unordered(task, tasks):
            print('done', *r, flush=True)
