"""v6 family R: member-count histograms for reliability diagrams / Murphy decomposition (W04, W05).

For every system x field x start (all starts the system scored), windows w34 / w56, references fixed / trend, four events
(tlo = below lower tercile, thi = above upper tercile, q10 = below q10, q90 = above q90), regions global / tropics / land:
    counts[start, variant, window, ref, event, region, k, 2] = (sum of cos-lat weights, sum of weights * observed event)
over the points where exactly k members (of m) are beyond the edge.  variant 0 = members 0..10 (11 members, matched);
variant 1 = all members (30 for the AI systems; IFS has 11, so it has only variant 0).

Event definitions are those of the package BSS (extremes.py): members = raw reduce member window means minus the per-start
LOYO drift bias of the score dir (tp24 clipped at 0), strict inequalities, edges = q10/q90 of the 30-member ERA5 reference ensemble
(helperA qedges) with the package validity mask; terciles = package tercile edges (verif T<ref>.npy).  Tercile events use the
q10 validity for the lower and q90 validity for the upper tercile (edge strictly inside the reference range) so that degenerate dry
points (tp24) are excluded.  Each system uses its own ERA5 verification sampling (as the package).

usage: bing_v6_R_counts.py run [--workers 40] [--limit N] [--systems ...] [--fields ...] [--out DIR]
"""
from __future__ import annotations
import sys as _sys, pathlib as _pl
_A = next(q for q in _pl.Path(__file__).resolve().parents if (q / 'aurora_eval').is_dir())
_sys.path[:0] = [str(_A)] + [str(_A / d) for d in ('scripts', 'figures', 'figures/earlier_sets', 'figures/archive')]

import argparse
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

for _k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[_k] = '1'
os.environ.setdefault('HDF5_USE_FILE_LOCKING', 'FALSE')
import numpy as np  # noqa: E402

from aurora_eval.bing_eval import core as K  # noqa: E402

R = Path(os.environ.get('AURORA_ROOT', '/lus/flare/projects/S2Storm/s2storm'))
EVAL = R / 'runs/bing/eval'
SCORE = {'ucs2s_v2b': EVAL / 'v2b', 'ucs2s_plain': EVAL / 'v2b', 'fuxi': EVAL / 'v2b', 'ifs_rf': EVAL / 'ifs'}
QED = EVAL / 'v1.5/helperA/work/qedges'
WINS = ['w34', 'w56']
REFS = ['fixed', 'trend']
EVENTS = ['tlo', 'thi', 'q10', 'q90']
REGS = ['global', 'tropics', 'land']
KMAX = 31                      # k = 0..30
_C = {}


def init():
    K.set_lsm(np.load(R / 'data/era5_bing_1p5/lsm.npy'))
    mk = K.masks('g15')
    cw = K.cosw('g15')
    _C['W'] = {r: cw * mk[r] for r in REGS}
    _C['wi'] = [K.WK.index(w) for w in WINS]


def sysctx(system, field):
    key = (system, field)
    if key in _C:
        return _C[key]
    sd = SCORE[system] / 'score' / system / f'{field}_g15'
    dj = json.loads((sd / 'done_dc.json').read_text())
    vd = Path(dj['verif'])
    samp = vd.name.split('_', 1)[1]
    vm = json.loads((vd / 'meta.json').read_text())['starts']
    qd = QED / f'{field}_{samp}'
    qm = json.loads((qd / 'meta.json').read_text())['starts']
    import xarray as xr
    used = xr.open_dataset(sd / 'perstart_dc.nc')['used_dc'].values.astype(bool)
    c = dict(starts=dj['starts'], M=int(dj['members']), vpos={s: i for i, s in enumerate(vm)}, qpos={s: i for i, s in enumerate(qm)},
             O=np.load(vd / 'O.npy', mmap_mode='r'), T={r: np.load(vd / f'T{r}.npy', mmap_mode='r') for r in REFS},
             E={r: np.load(qd / f'E{r}.npy', mmap_mode='r') for r in REFS}, V={r: np.load(qd / f'V{r}.npy', mmap_mode='r') for r in REFS},
             bias=np.load(sd / 'drift_bias.npy', mmap_mode='r'), used=used,
             red=SCORE[system] / 'work' / 'reduce' / system / field, clip=K.FIELDS[field].get('clip', False), samp=samp)
    _C[key] = c
    return c


def one(args):
    system, field, s = args
    c = sysctx(system, field)
    st = c['starts'][s]
    nv = 2 if c['M'] > 11 else 1
    out = np.zeros((nv, len(WINS), len(REFS), len(EVENTS), len(REGS), KMAX, 2))
    wi = _C['wi']
    used = c['used'][s][wi]
    if not used.any():
        return system, field, s, out, used
    X = np.load(c['red'] / f'{st.replace("-", "")}.npy', mmap_mode='r')
    X = np.asarray(X[:, wi], np.float64) - np.nan_to_num(np.asarray(c['bias'][s][wi], np.float64))[None]
    if c['clip']:
        X = np.clip(X, 0, None)
    iv, iq = c['vpos'][st], c['qpos'][st]
    O = np.asarray(c['O'][iv][wi], np.float64)
    fo = np.isfinite(O)
    for ir, r in enumerate(REFS):
        T = np.asarray(c['T'][r][iv][:, wi], np.float64)         # [2, 2(windows), y, x]
        E = np.asarray(c['E'][r][iq][:, wi], np.float64)
        V = np.asarray(c['V'][r][iq][:, wi]).astype(bool)
        edges = [T[0], T[1], E[0], E[1]]
        valid = [V[0], V[1], V[0], V[1]]
        lower = [True, False, True, False]
        for iw in range(len(WINS)):
            if not used[iw]:
                continue
            for ie in range(4):
                ed = edges[ie][iw]
                ok = fo[iw] & np.isfinite(ed) & valid[ie][iw]
                o = (O[iw] < ed) if lower[ie] else (O[iw] > ed)
                for v in range(nv):
                    m = 11 if v == 0 else min(c['M'], 30)           # variant 1 = all members, at most the first 30 (k axis 0..30; IFS real time: first 30 of 101)
                    Xm = X[:m, iw]
                    k = ((Xm < ed[None]) if lower[ie] else (Xm > ed[None])).sum(0)
                    kk, oo = k[ok], o[ok].astype(np.float64)
                    for ig, rg in enumerate(REGS):
                        w = _C['W'][rg][ok]
                        out[v, iw, ir, ie, ig, :, 0] = np.bincount(kk, weights=w, minlength=KMAX)[:KMAX]
                        out[v, iw, ir, ie, ig, :, 1] = np.bincount(kk, weights=w * oo, minlength=KMAX)[:KMAX]
    return system, field, s, out, used


def main():
    p = argparse.ArgumentParser()
    p.add_argument('cmd', choices=['run'])
    p.add_argument('--workers', type=int, default=40)
    p.add_argument('--limit', type=int, default=0)
    p.add_argument('--systems', nargs='+', default=['ucs2s_v2b', 'ucs2s_plain', 'fuxi', 'ifs_rf'])
    p.add_argument('--fields', nargs='+', default=['t2m', 'tp24'])
    p.add_argument('--out', default=str(EVAL / 'v1.5/slides_v6/work_R/counts'))
    p.add_argument('--score-tag', default=None, help='read score / reduce / drift of every system from runs/bing/eval/<tag>/ (period evaluation, e.g. period_2025_26)')
    a = p.parse_args()
    if a.score_tag:
        for k in set(SCORE) | set(a.systems):
            SCORE[k] = EVAL / a.score_tag
    od = Path(a.out)
    od.mkdir(parents=True, exist_ok=True)
    init()
    jobs = []
    for f in a.fields:
        for sy in a.systems:
            c = sysctx(sy, f)
            n = len(c['starts'])
            jobs += [(sy, f, s) for s in range(n if not a.limit else min(a.limit, n))]
    print('tasks', len(jobs), flush=True)
    res = {}
    t0 = time.time()
    with Pool(a.workers, initializer=init) as pool:
        for i, (sy, f, s, out, used) in enumerate(pool.imap_unordered(one, jobs, chunksize=2)):
            res.setdefault((sy, f), {})[s] = (out, used)
            if i % 200 == 0:
                print(i, f'{time.time() - t0:.0f}s', flush=True)
    for (sy, f), d in res.items():
        c = sysctx(sy, f)
        n = len(c['starts'])
        nv = 2 if c['M'] > 11 else 1
        cnt = np.zeros((n, nv, len(WINS), len(REFS), len(EVENTS), len(REGS), KMAX, 2))
        us = np.zeros((n, len(WINS)), bool)
        done = np.zeros(n, bool)
        for s, (o, u) in d.items():
            cnt[s], us[s], done[s] = o, u, True
        np.savez(od / f'counts_{sy}_{f}.npz', counts=cnt, used=us, done=done, starts=np.array(c['starts']), members=c['M'], sampling=c['samp'],
                 windows=np.array(WINS), refs=np.array(REFS), events=np.array(EVENTS), regions=np.array(REGS))
        print('wrote', sy, f, n, 'starts', int(us.any(1).sum()), 'used', flush=True)
    print('done', f'{time.time() - t0:.0f}s')


if __name__ == '__main__':
    main()
