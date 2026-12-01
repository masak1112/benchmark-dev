"""v4 land-only figures: per-start region means of the existing per-grid-point score fields with the land masks of bing_v4_land_masks.py
(no drift correction recomputed: crps_dc / drift_bias of the score dirs are used as they are).

    python figures/archive/bing_v4_land_compute.py crps            # CRPS + reference CRPS (fixed, trend), w34, 5 fields x 3 systems
    python figures/archive/bing_v4_land_compute.py spread          # spread/error pieces from maps_dc (pooled|all, w1..w6): mean var, mean mse per region
    python figures/archive/bing_v4_land_compute.py members t2m     # tercile RPS (fixed ref) + Brier (q10/q90, fixed ref) per start, w34, from member files
Outputs: runs/bing/eval/v1.5/slides_v4/land/work/<kind>_<system>_<field>.npz
"""
import sys as _sys, pathlib as _pl
_A = next(q for q in _pl.Path(__file__).resolve().parents if (q / 'aurora_eval').is_dir())
_sys.path[:0] = [str(_A)] + [str(_A / d) for d in ('scripts', 'figures', 'figures/earlier_sets', 'figures/archive')]
import json
import os
import sys
import time
from pathlib import Path

for _k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ.setdefault(_k, '4')
os.environ.setdefault('HDF5_USE_FILE_LOCKING', 'FALSE')
import numpy as np  # noqa: E402

import bing_v4_land_masks as LM  # noqa: E402
from aurora_eval.bing_eval import core as K  # noqa: E402
from aurora_eval.bing_eval import extremes as EX  # noqa: E402

R = Path(os.environ.get('AURORA_ROOT', '/lus/flare/projects/S2Storm/s2storm'))
EVAL = R / 'runs/bing/eval'
W = EVAL / 'v1.5/slides_v4/land/work'
SYSTEMS = ['ucs2s_plain', 'fuxi', 'ifs_rf']
FIELDS = ['t2m', 'tp24', 'z500', 'u850', 'olr']
IW34 = K.WK.index('w34')
MASKS, _, _ = LM.build()
RN = list(MASKS)
CW = K.cosw('g15')


def sdir(sy, f):
    return (EVAL / 'ifs' if sy == 'ifs_rf' else EVAL / 'ifs') / 'score' / sy / f'{f}_g15'      # AI dirs under ifs/score are symlinks to v1.5


def rmeans(x):
    """x [..., 121, 240] -> [..., n_masks] cos-lat NaN-aware area means (same as K.amean)."""
    return np.stack([K.amean(x, MASKS[r], 'g15') for r in RN], -1)


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


def crps_task():
    for sy in SYSTEMS:
        for f in FIELDS:
            sd = sdir(sy, f)
            if not (sd / 'done_dc.json').exists():
                continue
            dj = json.loads((sd / 'done_dc.json').read_text())
            vd = Path(dj['verif'])
            vpos = {s: i for i, s in enumerate(json.loads((vd / 'meta.json').read_text())['starts'])}
            st = dj['starts']
            iv = np.array([vpos[s] for s in st])
            c = np.load(sd / 'crps_dc.npy', mmap_mode='r')
            cf = np.load(vd / 'CCfixed.npy', mmap_mode='r')
            ct = np.load(vd / 'CCtrend.npy', mmap_mode='r')
            out = dict(starts=np.array(st), regions=np.array(RN), members=dj['members'])
            out['crps'] = np.stack([rmeans(np.asarray(c[i, IW34], np.float64)) for i in range(len(st))])
            out['cc_fixed'] = np.stack([rmeans(np.asarray(cf[i, IW34], np.float64)) for i in iv])
            out['cc_trend'] = np.stack([rmeans(np.asarray(ct[i, IW34], np.float64)) for i in iv])
            np.savez(W / f'crps_{sy}_{f}.npz', **out)
            log('crps', sy, f, len(st))


def spread_task():
    import xarray as xr
    for sy in SYSTEMS:
        for f in ('t2m', 'z500', 'tp24'):
            sd = sdir(sy, f)
            dj = json.loads((sd / 'done_dc.json').read_text())
            M = int(dj['members'])
            ds = xr.open_dataset(sd / 'maps_dc.nc')
            assert float(ds.lat[0]) > 0
            out = dict(members=M, regions=np.array(RN))
            vm, mm = [], []
            for w in ('w1', 'w2', 'w3', 'w4', 'w5', 'w6', 'w34'):
                ssr = ds['ssr_dc'].sel(subset='pooled|all', window=w).values.astype(np.float64)[::-1]      # lat ascending
                rm = ds['rmse_dc'].sel(subset='pooled|all', window=w).values.astype(np.float64)[::-1]
                mse = rm ** 2
                var = ssr ** 2 * mse * M / (M + 1)
                vm.append(rmeans(var))
                mm.append(rmeans(mse))
            out['mean_var'], out['mean_mse'] = np.array(vm), np.array(mm)           # [7 windows, n_masks]
            np.savez(W / f'spread_{sy}_{f}.npz', **out)
            log('spread', sy, f)


def members_task(field):
    clip = K.FIELDS[field].get('clip', False)
    for sy in SYSTEMS:
        sd = sdir(sy, field)
        dj = json.loads((sd / 'done_dc.json').read_text())
        vd = Path(dj['verif'])
        samp = vd.name.split('_', 1)[1]
        qd = EVAL / 'v1.5/helperA/work/qedges' / f'{field}_{samp}'
        qm = json.loads((qd / 'meta.json').read_text())
        st = dj['starts']
        vpos = {s: i for i, s in enumerate(json.loads((vd / 'meta.json').read_text())['starts'])}
        qpos = {s: i for i, s in enumerate(qm['starts'])}
        O = np.load(vd / 'O.npy', mmap_mode='r')
        Tf = np.load(vd / 'Tfixed.npy', mmap_mode='r')
        Eg = np.load(qd / 'Efixed.npy', mmap_mode='r')
        Vg = np.load(qd / 'Vfixed.npy', mmap_mode='r')
        b = np.load(sd / 'drift_bias.npy', mmap_mode='r')
        import xarray as xr
        used = xr.open_dataset(sd / 'perstart_dc.nc')['used_dc'].values.astype(bool)
        rd = (EVAL / 'ifs' if sy == 'ifs_rf' else EVAL / 'v1.5') / 'work/reduce' / sy / field
        S = len(st)
        nR = len(RN)
        res = {k: np.full((S, nR), np.nan) for k in ('rps', 'rpscl', 'bs_f_lo', 'bs_c_lo', 'bs_f_hi', 'bs_c_hi')}
        t0 = time.time()
        for s in range(S):
            if not used[s, IW34]:
                continue
            X = np.load(rd / f'{st[s].replace("-", "")}.npy', mmap_mode='r')[:, IW34].astype(np.float64)
            X = X - np.nan_to_num(np.asarray(b[s, IW34]))[None]
            if clip:
                X = np.clip(X, 0, None)
            o = np.asarray(O[vpos[st[s]], IW34])
            T = np.asarray(Tf[vpos[st[s]]][:, IW34])
            plo, phi = K.tercile_probs(X, T)
            res['rps'][s] = rmeans(K.rps3(plo, phi, o, T))
            res['rpscl'][s] = rmeans(K.rps_clim3(o, T))
            ed = np.asarray(Eg[qpos[st[s]]])[:, IW34]
            va = np.asarray(Vg[qpos[st[s]]]).astype(bool)[:, IW34]
            bf, bc, ev = EX.brier_maps(X[:, None], o[None], ed[:, None], va[:, None])
            bf, bc = bf[:, 0], bc[:, 0]
            for e, nm in enumerate(EX.EVENTS):
                res[f'bs_f_{nm}'][s] = rmeans(bf[e])
                res[f'bs_c_{nm}'][s] = rmeans(bc[e])
            if s % 50 == 0:
                log(' ', sy, field, s, S, f'{time.time() - t0:.0f}s')
        np.savez(W / f'members_{sy}_{field}.npz', starts=np.array(st), regions=np.array(RN), members=int(dj['members']), used=used[:, IW34], **res)
        log('members', sy, field, S, f'{time.time() - t0:.0f}s')


if __name__ == '__main__':
    W.mkdir(parents=True, exist_ok=True)
    K.set_lsm(np.load(R / 'data/era5_bing_1p5/lsm.npy'))
    cmd = sys.argv[1]
    if cmd == 'crps':
        crps_task()
    elif cmd == 'spread':
        spread_task()
    else:
        members_task(sys.argv[2])
