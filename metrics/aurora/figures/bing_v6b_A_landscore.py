"""v6b: per-start land / all / ocean region means of CRPS, tercile RPS (both refs), Brier (both refs) for one system and field, windows w34 + w56,
masks of bing_v4_land_masks.py (land = lsm >= 0.5 minus Antarctica (< 60S) minus the Greenland ice sheet; land_tropics = land, |lat| <= 20; all; land_pkg / ocean_pkg for checks).
Same drift correction / clipping / q-edges as bing_helperA.cmd_bss and the pipeline's tercile code.
    python bing_v6b_A_landscore.py <system> <field> [crps|full]
-> slides_v6b/work_A/land/<kind>_<system>_<field>.npz   (kind crps: CRPS only; full: CRPS + RPS + Brier)"""
import sys as _sys, pathlib as _pl
_A = next(q for q in _pl.Path(__file__).resolve().parents if (q / 'aurora_eval').is_dir())
_sys.path[:0] = [str(_A)] + [str(_A / d) for d in ('scripts', 'figures', 'figures/earlier_sets', 'figures/archive')]
import json
import os
import sys
import time
from pathlib import Path

for _k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ.setdefault(_k, '1')
os.environ.setdefault('HDF5_USE_FILE_LOCKING', 'FALSE')
import numpy as np  # noqa: E402

import bing_v4_land_masks as LM  # noqa: E402
from aurora_eval.bing_eval import core as K  # noqa: E402
from aurora_eval.bing_eval import extremes as EX  # noqa: E402

R = Path(os.environ.get('AURORA_ROOT', '/lus/flare/projects/S2Storm/s2storm'))
V15 = R / 'runs/bing/eval/v1.5'
EV4 = V15 / 'slides_v6/work_A/ev4'
OUT = V15 / 'slides_v6b/work_A/land'
MASKS, _, _ = LM.build()
RN = ['all', 'land_pkg', 'ocean_pkg', 'land', 'land_tropics']
IW = [K.WK.index('w34'), K.WK.index('w56')]


def mm(x):
    """x [..., 121, 240] -> [..., len(RN)]"""
    return np.stack([K.amean(x, MASKS[r], 'g15') for r in RN], -1)


def main(sy, f, kind):
    K.set_lsm(np.load(R / 'data/era5_bing_1p5/lsm.npy'))
    OUT.mkdir(parents=True, exist_ok=True)
    sd = EV4 / 'score' / sy / f'{f}_g15'
    dj = json.loads((sd / 'done_dc.json').read_text())
    st = dj['starts']
    vd = Path(dj['verif'])
    vpos = {s: i for i, s in enumerate(json.loads((vd / 'meta.json').read_text())['starts'])}
    import xarray as xr
    used = xr.open_dataset(sd / 'perstart_dc.nc')['used_dc'].values.astype(bool)
    S = len(st)
    c = np.load(sd / 'crps_dc.npy', mmap_mode='r')
    cc = {r: np.load(vd / f'CC{r}.npy', mmap_mode='r') for r in ('fixed', 'trend')}
    res = {'crps': np.full((S, 2, len(RN)), np.nan), 'cc_fixed': np.full((S, 2, len(RN)), np.nan), 'cc_trend': np.full((S, 2, len(RN)), np.nan)}
    full = kind == 'full'
    if full:
        samp = vd.name.split('_', 1)[1]
        qd = V15 / 'helperA/work/qedges' / f'{f}_{samp}'
        qpos = {s: i for i, s in enumerate(json.loads((qd / 'meta.json').read_text())['starts'])}
        O = np.load(vd / 'O.npy', mmap_mode='r')
        T = {r: np.load(vd / f'T{r}.npy', mmap_mode='r') for r in ('fixed', 'trend')}
        Eg = {r: np.load(qd / f'E{r}.npy', mmap_mode='r') for r in ('fixed', 'trend')}
        Vg = {r: np.load(qd / f'V{r}.npy', mmap_mode='r') for r in ('fixed', 'trend')}
        b = np.load(sd / 'drift_bias.npy', mmap_mode='r')
        clip = K.FIELDS[f].get('clip', False)
        rd = EV4 / 'work/reduce' / sy / f
        for r in ('fixed', 'trend'):
            for k in ('rps', 'rpscl'):
                res[f'{k}_{r}'] = np.full((S, 2, len(RN)), np.nan)
            for k in ('bs_f', 'bs_c'):
                res[f'{k}_{r}'] = np.full((S, 2, len(RN), 2), np.nan)
    t0 = time.time()
    for s in range(S):
        if not used[s][IW].any():
            continue
        for k, a, i in (('crps', c, s), ('cc_fixed', cc['fixed'], vpos[st[s]]), ('cc_trend', cc['trend'], vpos[st[s]])):
            res[k][s] = mm(np.asarray(a[i], np.float64)[IW])
        if not full:
            continue
        X = np.load(rd / f'{st[s].replace("-", "")}.npy').astype(np.float64)
        X = X - np.nan_to_num(np.asarray(b[s]))[None]
        if clip:
            X = np.clip(X, 0, None)
        o = np.asarray(O[vpos[st[s]]])
        for r in ('fixed', 'trend'):
            Tr = np.asarray(T[r][vpos[st[s]]])
            plo, phi = K.tercile_probs(X, Tr)
            res[f'rps_{r}'][s] = mm(K.rps3(plo, phi, o, Tr)[IW])
            res[f'rpscl_{r}'][s] = mm(K.rps_clim3(o, Tr)[IW])
            ed = np.asarray(Eg[r][qpos[st[s]]])
            va = np.asarray(Vg[r][qpos[st[s]]]).astype(bool)
            bf, bc, ev = EX.brier_maps(X, o, ed, va)              # [2, W, y, x]
            for k, x in (('bs_f', bf), ('bs_c', bc)):
                res[f'{k}_{r}'][s] = np.moveaxis(mm(x[:, IW]), 0, -1)
        if s % 50 == 0:
            print(time.strftime('%H:%M:%S'), sy, f, s, S, f'{time.time() - t0:.0f}s', flush=True)
    np.savez(OUT / f'{kind}_{sy}_{f}.npz', starts=np.array(st), used=used[:, IW], masks=np.array(RN), windows=np.array(['w34', 'w56']), members=int(dj['members']), **res)
    print('done', sy, f, kind, f'{time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else 'full')
