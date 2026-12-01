#!/usr/bin/env python
"""v5 copy of helperc_c06_enso.py (baseline v2b): parts (1) and (2) only (no soil-moisture TCC), systems / pairs / output dir are arguments.
    python figures/earlier_sets/bing_v5_C_enso.py --out DIR --systems ucs2s_sstanom ucs2s_plain fuxi --modes-csv-new <perstart_nino34.csv of the new system, if any>
Original docstring: C06 (exploratory): ENSO and land, from package v1.5 (land/sea-masked UC-S2S sst/swvl1).
(1) Nino-3.4 (5S-5N, 170-120W) window-mean SST anomaly vs the fixed 1991-2020 climatology of the package (em_dc - Cfixed, O - Cfixed):
    RMSE and ACC of the anomaly and of the tendency (window anomaly - ERA5 init-day anomaly; init anomaly from the modes ENSO part,
    harmonic 1991-2020 climatology) by window, block-bootstrap CIs, paired differences; consistency check vs the modes extract values.
(2) ENSO teleconnections: z500 and tp24 weeks 3-4 anomaly composites, El Nino minus La Nina starts (30-day-mean Nino-3.4 before the
    init >= +0.5 / <= -0.5 K, modes definition), NDJFM starts and all starts, forecast (30-member mean, drift-corrected) vs ERA5 same starts;
    pattern correlation and amplitude ratio over 20-90N (z500) and 30S-60N (tp24).
(3) Soil-moisture TCC (Bing's method: weekly ensemble-mean anomaly correlation per grid point, fixed climatology, no drift removal =
    maps acc_fixed_raw; and drift-corrected) land mean by window, vs persistence of the ERA5 init-day swvl1 anomaly.
Output: v1.5/helperC/enso/"""
import sys as _sys, pathlib as _pl
_A = next(q for q in _pl.Path(__file__).resolve().parents if (q / 'aurora_eval').is_dir())
_sys.path[:0] = [str(_A)] + [str(_A / d) for d in ('scripts', 'figures', 'figures/earlier_sets', 'figures/archive')]
import csv
import json
import sys
from pathlib import Path

import numpy as np

from aurora_eval import bing_helperc as HC  # noqa: E402
from aurora_eval import bing_modes as BM  # noqa: E402

OUT = HC.OUTC / 'enso'
V = HC.R / 'runs' / 'bing' / 'eval' / 'v2b'          # v2b tree = hard-linked v1.5 + ucs2s_v2b (score/<system>/<field>_g15 identical for the old systems)
HC.LABEL['ucs2s_v2b'] = 'UC-S2S v2b'
BM.SAMPLING.setdefault('ucs2s_v2b', '00z')
WIN = ['w1', 'w2', 'w3', 'w4', 'w5', 'w6', 'w34', 'w56']
LON = np.arange(240) * 1.5


def score_dir(s, f):
    return V / 'score' / s / f'{f}_g15'


def load_em(s, f, w=None):
    d = json.loads((score_dir(s, f) / 'done_dc.json').read_text())
    st = [HC.to_dates([x])[0] for x in d['starts']]
    vd = Path(d['verif'].replace('/eval/v1/', '/eval/v1.5/'))
    meta = json.loads((vd / 'meta.json').read_text())
    pos = {x: i for i, x in enumerate(meta['starts'])}
    ix = np.array([pos[str(x)] for x in st])
    em = np.load(score_dir(s, f) / 'em_dc.npy', mmap_mode='r')
    O = np.load(vd / 'O.npy', mmap_mode='r')
    C = np.load(vd / 'Cfixed.npy', mmap_mode='r')
    if w is None:
        return st, em, O, C, ix
    j = WIN.index(w)
    return st, np.asarray(em[:, j]), np.asarray(O[ix, j]), np.asarray(C[ix, j])


def lat_of_grid():
    # package arrays: check orientation from the verification metadata of bing_eval (g15 = lat ascending in core?)
    return None


def box_mean(x, lat, s=-5, n=5, w=190, e=240):
    mk = (lat[:, None] >= s) & (lat[:, None] <= n) & (LON[None] >= w) & (LON[None] <= e)
    wt = np.cos(np.deg2rad(lat))[:, None] * mk
    ok = np.isfinite(x)
    return (np.where(ok, x, 0) * wt).sum((-2, -1)) / (ok * wt).sum((-2, -1))


def pcor(a, b):
    ok = np.isfinite(a) & np.isfinite(b)
    return float(np.corrcoef(a[ok], b[ok])[0, 1]) if ok.sum() > 5 else np.nan


def main():
    import argparse
    global OUT
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--systems', nargs='+', required=True)
    ap.add_argument('--pairs', nargs='+', default=None, help='a:b pairs (default: v4 sets)')
    ap.add_argument('--a0base', default=None, help='system whose init-day anomaly is the tendency reference (UC-S2S rows); default first ucs2s*')
    ap.add_argument('--modes-csv-new', default=None, help='perstart_nino34.csv for ucs2s_v2b (scored into modes/v2b/enso)')
    ap.add_argument('--new', default='ucs2s_v2b')
    args = ap.parse_args()
    OUT = Path(args.out)
    SYS = args.systems
    base = args.a0base or [s for s in SYS if s.startswith('ucs2s')][0]
    OUT.mkdir(parents=True, exist_ok=True)
    mrows = []
    with open(HC.MODES / 'enso' / 'perstart_nino34.csv') as fh:
        mrows = [r for r in csv.DictReader(fh) if r['correction'] == 'dc']
    if args.modes_csv_new:
        with open(args.modes_csv_new) as fh:
            mrows += [r for r in csv.DictReader(fh) if r['correction'] == 'dc' and r['system_key'] == args.new]
    phase = {}
    a0 = {}
    mod = {}
    for r in mrows:
        phase[r['start']] = r['enso_phase']
        a0.setdefault(r['system_key'], {})[r['start']] = float(r['init_anom'])
        mod.setdefault(r['system_key'], {})[r['start']] = [float(r[f'em30_{w}']) for w in WIN]
    # grid orientation: the package g15 grid (bing_eval.core) -> read lat from a maps file
    import xarray as xr
    lat = np.linspace(-90.0, 90.0, 121)                  # package arrays (em, O, C): lat ascending (bing_eval.core.LAT['g15'])
    # ---------------------------------------------------------------- (1) Nino-3.4
    N = {}
    for s in SYS:
        st, em, O, C, ix = load_em(s, 'sst')
        F = np.stack([box_mean(np.asarray(em[i]) - np.asarray(C[ix[i]]), lat) for i in range(len(st))])      # [S, 8]
        Ob = np.stack([box_mean(np.asarray(O[ix[i]]) - np.asarray(C[ix[i]]), lat) for i in range(len(st))])
        N[s] = (st, F, Ob)
    starts = HC.common_starts([N[s][0] for s in SYS])
    PAIRS = [tuple(x.split(':')) for x in args.pairs] if args.pairs else [(base, 'ucs2s_plain'), (base, 'fuxi'), ('ucs2s_plain', 'fuxi')]
    starts = [d for d in starts if str(d) in a0[base]]
    A0 = np.array([a0[base][str(d)] for d in starts])
    A0f = np.array([a0['fuxi'][str(d)] for d in starts])
    rows, prs, chk = [], [], []
    hA, hB = HC.halves(starts)
    bidx = HC.mbb_indices(len(starts), 4, 1000, seed=9)
    stat = {}
    for s in SYS:
        st, F, Ob = N[s]
        p = {d: i for i, d in enumerate(st)}
        j = np.array([p[d] for d in starts])
        F, Ob = F[j], Ob[j]
        a = A0f if s == 'fuxi' else A0
        mm = np.array([mod[s][str(d)] for d in starts])
        for w, wn in enumerate(WIN):
            chk.append(dict(system=HC.LABEL[s], window=wn, r_v15_vs_modes=pcor(F[:, w], mm[:, w]),
                            mean_diff_v15_minus_modes=float(np.nanmean(F[:, w] - mm[:, w]))))

        def st_(b, F=F, Ob=Ob, a=a):
            out = []
            for w in range(len(WIN)):
                out += [float(np.sqrt(np.nanmean((F[b, w] - Ob[b, w]) ** 2))), pcor(F[b, w], Ob[b, w]), pcor(F[b, w] - a[b], Ob[b, w] - a[b])]
            return out
        full = np.array(st_(np.arange(len(starts))))
        dr = np.array([st_(b) for b in bidx])
        hav = np.array(st_(np.flatnonzero(hA)))
        hbv = np.array(st_(np.flatnonzero(hB)))
        stat[s] = (full, dr, hav, hbv)
        for w, wn in enumerate(WIN):
            for q, qn in enumerate(('rmse', 'acc', 'tendency_acc')):
                lo, hi = HC.ci_of(dr[:, 3 * w + q])
                rows.append(dict(system=HC.LABEL[s], window=wn, metric=qn, n=len(starts), value=float(full[3 * w + q]), ci_lo=lo, ci_hi=hi))
    for pa, pb in PAIRS:
        for w, wn in enumerate(WIN):
            for q, qn in enumerate(('rmse', 'acc', 'tendency_acc')):
                k = 3 * w + q
                ci = HC.ci_of(stat[pa][1][:, k] - stat[pb][1][:, k])
                ma, mb = stat[pa][2][k] - stat[pb][2][k], stat[pa][3][k] - stat[pb][3][k]
                prs.append(dict(pair=f'{HC.LABEL[pa]} - {HC.LABEL[pb]}', window=wn, metric=qn, n=len(starts),
                                diff=float(stat[pa][0][k] - stat[pb][0][k]), ci_lo=ci[0], ci_hi=ci[1], diff_2019_24=ma, diff_2025_26=mb,
                                grade=HC.grade(ci, ma, mb), label='exploratory'))
    HC.write_csv(rows, OUT / 'c06_nino34.csv')
    HC.write_csv(prs, OUT / 'c06_nino34_pairs.csv')
    HC.write_csv(chk, OUT / 'c06_nino34_check_vs_modes.csv')
    print('nino done', flush=True)
    # ---------------------------------------------------------------- (2) teleconnection composites, w34
    comp, crow = {}, []
    for f in ('z500', 'tp24'):
        for s in SYS:
            st, em, O, C = load_em(s, f, 'w34')
            ph = np.array([phase.get(str(d), '') for d in st])
            nd = np.array([d.month in (11, 12, 1, 2, 3) for d in st])
            Fa, Oa = em - C, O - C
            for g, gm in (('NDJFM', nd), ('all', np.ones(len(st), bool))):
                en, ln = gm & (ph == 'el_nino'), gm & (ph == 'la_nina')
                fd = np.nanmean(Fa[en], 0) - np.nanmean(Fa[ln], 0)
                od = np.nanmean(Oa[en], 0) - np.nanmean(Oa[ln], 0)
                comp[f'{f}_{g}_{s}'] = fd.astype(np.float32)
                comp[f'{f}_{g}_era5_{BM.SAMPLING[s]}'] = od.astype(np.float32)
                reg = (lat >= 20) if f == 'z500' else ((lat >= -30) & (lat <= 60))
                wt = np.cos(np.deg2rad(lat))[reg][:, None] * np.ones((1, 240))
                x, y = fd[reg], od[reg]
                ok = np.isfinite(x) & np.isfinite(y)
                xm, ym = (x[ok] * wt[ok]).sum() / wt[ok].sum(), (y[ok] * wt[ok]).sum() / wt[ok].sum()
                r = ((x[ok] - xm) * (y[ok] - ym) * wt[ok]).sum() / np.sqrt(((x[ok] - xm) ** 2 * wt[ok]).sum() * ((y[ok] - ym) ** 2 * wt[ok]).sum())
                amp = np.sqrt((x[ok] ** 2 * wt[ok]).sum() / (y[ok] ** 2 * wt[ok]).sum())
                crow.append(dict(field=f, group=g, system=HC.LABEL[s], n_el_nino=int(en.sum()), n_la_nina=int(ln.sum()),
                                 region='20-90N' if f == 'z500' else '30S-60N', pattern_corr=float(r), amp_ratio=float(amp)))
    np.savez(OUT / 'c06_enso_composites.npz', lat=lat, lon=LON, **comp)
    HC.write_csv(crow, OUT / 'c06_enso_composites.csv')
    print('composites done', flush=True)
    print('composites done', flush=True)


if __name__ == '__main__':
    main()
