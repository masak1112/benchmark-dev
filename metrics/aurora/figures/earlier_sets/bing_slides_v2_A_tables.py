"""Extra scorecard rows for the v2 slide figures A01/A02 (brief 2026-11-12_aurora_bing-figures-v2): light login-node computation
from the existing v1.5 score files (no new forecasts, no new CRPS).

* ``w12`` (weeks 1-2) rows, which the v1.5 package does not have (its windows are w1 ... w6, w34, w56):
  - CRPSS: pooled over the week-1 and week-2 weekly-mean CRPS (sum of per-start CRPS of w1 + w2 over the sum of the reference CRPS);
    this is a pooled score of two weekly means, NOT the CRPS of a 14-day mean (that needs member data and a PBS job).
  - centred ACC and Niño-3.4 ACC: exact for the 14-day mean, because the 14-day mean anomaly = (w1 + w2) / 2 for forecast, ERA5 and
    climatology alike; same method as ``scorecard.paired_rows`` (per-point ACC, area mean, block bootstrap).
  - MJO mean daily RMM COR over leads 1-14 (same method as ``bing_helperA_mjo.py``).
* ``acc_pattern`` rows (uncentred cos-lat pattern ACC of each start, mean over starts, = package metric ``acc_pattern``) for w12, w34,
  w56, paired A - B with the same block bootstrap and grade rule.
* a check that the w34 CRPSS / ACC rows recomputed here equal the package rows in ``helperA/scorecard/paired_*.csv``.

    python figures/earlier_sets/bing_slides_v2_A_tables.py [--pairs ucs2s_sstanom:ucs2s_plain,ucs2s_sstanom:fuxi]

Writes ``runs/bing/eval/v1.5/helperA/scorecard_v2/paired_v2_<a>_vs_<b>.csv`` (new rows only) and ``check_w34.csv``.
"""
from __future__ import annotations
import sys as _sys, pathlib as _pl
_A = next(q for q in _pl.Path(__file__).resolve().parents if (q / 'aurora_eval').is_dir())
_sys.path[:0] = [str(_A)] + [str(_A / d) for d in ('scripts', 'figures', 'figures/earlier_sets', 'figures/archive')]

import argparse
import csv
import os
import sys
from datetime import date
from pathlib import Path

for _k, _v in (('OMP_NUM_THREADS', '4'), ('MKL_NUM_THREADS', '4'), ('OPENBLAS_NUM_THREADS', '4'), ('HDF5_USE_FILE_LOCKING', 'FALSE')):
    os.environ.setdefault(_k, _v)

import numpy as np  # noqa: E402

from aurora_eval.bing_eval import core as K  # noqa: E402
from aurora_eval.bing_eval import scorecard as SC  # noqa: E402
from aurora_eval.bing_eval import stats as ST  # noqa: E402

R = Path(os.environ.get('AURORA_ROOT', '/lus/flare/projects/S2Storm/s2storm'))
OD = R / 'runs/bing/eval/v1.5'
OUT = OD / 'helperA' / 'scorecard_v2'
CHK = OD / 'helperA/scorecard'                              # package paired_*.csv used for the w34/w56 check (v5: reset by bing_v5_A_tables)
MODES = OD.parent / 'modes'
FIELDS = ['t2m', 'tp24', 'z500', 'sst', 'olr', 'u850']
REGIONS = ['global', 'tropics']
REFS = ['fixed', 'trend']
SEED = 20261111
WIN_IX = {'w12': [0, 1], 'w34': [K.WK.index('w34')], 'w56': [K.WK.index('w56')]}


def log(*a):
    print(*a, flush=True)


def common(sa, sb, wins):
    """common starts used (drift estimate available) by both systems in every window index of ``wins``, date order."""
    cs = sorted(set(sa['dj']['starts']) & set(sb['dj']['starts']))
    ia = np.array([sa['dj']['starts'].index(s) for s in cs])
    ib = np.array([sb['dj']['starts'].index(s) for s in cs])
    u = np.ones(len(cs), bool)
    for w in wins:
        u &= sa['ps']['used_dc'].values[ia, w].astype(bool) & sb['ps']['used_dc'].values[ib, w].astype(bool)
    k = np.flatnonzero(u)
    return [date.fromisoformat(cs[i]) for i in k], ia[k], ib[k]


def wmean(arr_path, rows_ix, wins):
    a = np.load(arr_path, mmap_mode='r')
    return np.mean([np.asarray(a[rows_ix, w], np.float64) for w in wins], 0)


def per_masks(st):
    return {p: np.array([K.in_period(s, p) for s in st]) for p in K.PERIODS}


def row(base, **kw):
    d = dict(base)
    d.update(kw)
    return d


def pair_rows(a, b):
    sa, sb = SC._sys(OD, a, FIELDS[0]), None
    out, chk = [], []
    lsm = np.load(R / 'data/era5_bing_1p5/lsm.npy')
    K.set_lsm(lsm)
    for fld in FIELDS:
        sa, sb = SC._sys(OD, a, fld), SC._sys(OD, b, fld)
        same = sa['dj']['verif'] == sb['dj']['verif']
        for wn, wins in WIN_IX.items():
            st, ia, ib = common(sa, sb, wins)
            n = len(st)
            per = per_masks(st)
            iva = np.array([sa['vpos'][str(s)] for s in st])
            ivb = np.array([sb['vpos'][str(s)] for s in st])
            Oa = wmean(sa['vd'] / 'O.npy', iva, wins)
            Ob = Oa if same else wmean(sb['vd'] / 'O.npy', ivb, wins)
            ema = wmean(sa['sd'] / 'em_dc.npy', ia, wins)
            emb = wmean(sb['sd'] / 'em_dc.npy', ib, wins)
            base = dict(field=fld, window=wn, a_sys=a, b_sys=b, n_starts=n, same_verif=same)
            for ref in REFS:
                Ca = wmean(sa['vd'] / f'C{ref}.npy', iva, wins)
                Cb = Ca if same else wmean(sb['vd'] / f'C{ref}.npy', ivb, wins)
                for rn in REGIONS:
                    j = K.RK.index(rn)
                    mk = K.masks('g15')[rn]
                    fa, fb, oa, ob = ema - Ca, emb - Cb, Oa - Ca, Ob - Cb
                    # --- CRPSS (pooled over the windows in `wins`)
                    ca = sum(sa['ps']['crps_dc'].values[ia, w, j].astype(np.float64) for w in wins)
                    cb = sum(sb['ps']['crps_dc'].values[ib, w, j].astype(np.float64) for w in wins)
                    cra = sum(sa['ps'][f'cc_{ref}_dc'].values[ia, w, j].astype(np.float64) for w in wins)
                    crb = cra if same else sum(sb['ps'][f'cc_{ref}_dc'].values[ib, w, j].astype(np.float64) for w in wins)

                    def stat(ix, ca=ca, cb=cb, cra=cra, crb=crb):
                        return (1 - np.nansum(ca[ix]) / np.nansum(cra[ix])) - (1 - np.nansum(cb[ix]) / np.nansum(crb[ix]))
                    means = {p: stat(np.flatnonzero(m)) for p, m in per.items()}
                    full, c, _ = ST.boot_scalar(stat, n, 4, 1000, SEED)
                    r_crpss = row(base, region=rn, metric='crpss', reference=ref, a=1 - np.nansum(ca) / np.nansum(cra),
                                  b=1 - np.nansum(cb) / np.nansum(crb), diff=full, ci_lo=c[0], ci_hi=c[1],
                                  **{f'diff_{p}': v for p, v in means.items()}, grade=ST.grade(c, means['2019-24'], means['2025-26']),
                                  status='exploratory')
                    # --- centred ACC
                    r = SC.paired_acc_diff2(fa, oa, fb, ob, mk, 'g15', 4, 1000, SEED)
                    means = {}
                    for p, m in per.items():
                        ix = np.flatnonzero(m)
                        means[p] = SC.paired_acc_diff2(fa[ix], oa[ix], fb[ix], ob[ix], mk, 'g15', n_draws=1)['diff']
                    r_acc = row(base, region=rn, metric='acc', reference=ref, a=r['a'], b=r['b'], diff=r['diff'], ci_lo=r['ci'][0],
                                ci_hi=r['ci'][1], **{f'diff_{p}': v for p, v in means.items()},
                                grade=ST.grade(r['ci'], means['2019-24'], means['2025-26']), status='exploratory')
                    # --- uncentred pattern ACC per start (package acc_pattern), mean over starts
                    pa = K.acc_pattern(fa, oa, mk, 'g15')
                    pb = K.acc_pattern(fb, ob, mk, 'g15')

                    def pst(ix, pa=pa, pb=pb):
                        return np.nanmean(pa[ix]) - np.nanmean(pb[ix])
                    means = {p: pst(np.flatnonzero(m)) for p, m in per.items()}
                    full, c, _ = ST.boot_scalar(pst, n, 4, 1000, SEED)
                    r_pat = row(base, region=rn, metric='acc_pattern', reference=ref, a=float(np.nanmean(pa)), b=float(np.nanmean(pb)),
                                diff=full, ci_lo=c[0], ci_hi=c[1], **{f'diff_{p}': v for p, v in means.items()},
                                grade=ST.grade(c, means['2019-24'], means['2025-26']), status='exploratory')
                    if wn == 'w12':
                        out += [r_crpss, r_acc]
                    else:
                        chk += [r_crpss, r_acc]
                    out.append(r_pat)
                if fld == 'sst' and wn == 'w12':                      # Niño-3.4 ACC of the 14-day mean
                    bm = ST.box_mask(ST.HEADLINE['nino34']['box'], 'g15')
                    xa, xb = K.amean(ema - Ca, bm, 'g15'), K.amean(emb - Cb, bm, 'g15')
                    xoa, xob = K.amean(Oa - Ca, bm, 'g15'), K.amean(Ob - Cb, bm, 'g15')

                    def nst(ix):
                        return np.corrcoef(xa[ix], xoa[ix])[0, 1] - np.corrcoef(xb[ix], xob[ix])[0, 1]
                    full, c, _ = ST.boot_scalar(nst, n, 4, 1000, SEED)
                    means = {p: nst(np.flatnonzero(m)) for p, m in per.items()}
                    out.append(row(base, field='nino34', region='nino34', metric='acc', reference=ref,
                                   a=float(np.corrcoef(xa, xoa)[0, 1]), b=float(np.corrcoef(xb, xob)[0, 1]), diff=full, ci_lo=c[0],
                                   ci_hi=c[1], **{f'diff_{p}': v for p, v in means.items()},
                                   grade=ST.grade(c, means['2019-24'], means['2025-26']), status='exploratory'))
            log(a, b, fld, wn, n, 'starts')
    return out, chk


def mjo_w12(a, b):
    import xarray as xr
    import bing_helperA_mjo as MJ
    A = xr.open_dataset(MODES / 'mjo' / f'perstart_mjo_full_{a}.nc')
    B = xr.open_dataset(MODES / 'mjo' / f'perstart_mjo_full_{b}.nc')
    cm = np.intersect1d(A.start.values, B.start.values)
    A, B = A.sel(start=cm), B.sel(start=cm)
    oa, ob, fa, fb = A.rmm_obs.values, B.rmm_obs.values, A.rmm_em30_dc.values, B.rmm_em30_dc.values
    yrs = cm.astype('datetime64[Y]').astype(int) + 1970
    n = len(cm)
    out = []
    for wn, (l0, l1) in (('w12', (1, 14)), ('w34', (15, 28))):
        def st(ix):
            return MJ.metric(fa[ix], oa[ix], l0, l1) - MJ.metric(fb[ix], ob[ix], l0, l1)
        rng = np.random.default_rng(SEED)
        bs = [st(MJ.block_idx(n, 4, rng)) for _ in range(1000)]
        lo, hi = np.percentile(bs, [2.5, 97.5])
        d = MJ.metric(fa, oa, l0, l1) - MJ.metric(fb, ob, l0, l1)
        s1, s2 = st(np.flatnonzero(yrs <= 2024)), st(np.flatnonzero(yrs >= 2025))
        excl = lo > 0 or hi < 0
        g = 'robust' if excl and np.sign(s1) == np.sign(s2) == np.sign(d) else ('suggestive' if excl else 'noise')
        out.append(dict(field='mjo_full', window=wn, metric='mean_daily_cor', a_sys=a, b_sys=b, a=MJ.metric(fa, oa, l0, l1),
                        b=MJ.metric(fb, ob, l0, l1), diff=d, ci_lo=lo, ci_hi=hi, n_starts=n, diff_2019_24=s1, diff_2025_26=s2, grade=g,
                        status='exploratory'))
    return out


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument('--pairs', default='ucs2s_sstanom:ucs2s_plain,ucs2s_sstanom:fuxi')
    a = p.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    checks = []
    for pr in a.pairs.split(','):
        sa, sb = pr.split(':')
        rows, chk = pair_rows(sa, sb)
        SC.write_csv(rows, OUT / f'paired_v2_{sa}_vs_{sb}.csv')
        try:
            SC.write_csv(mjo_w12(sa, sb), OUT / f'mjo_v2_{sa}_vs_{sb}.csv')
        except FileNotFoundError as e:                                  # v5: MJO per-start file of the system not built yet
            log('MJO rows skipped:', e)
        for r in chk:                                                   # compare with the package rows
            pk = [x for x in csv.DictReader(open(CHK / f'paired_{sa}_vs_{sb}_{r["field"]}.csv'))
                  if x['window'] == r['window'] and x['region'] == r['region'] and x['metric'] == r['metric']
                  and x['reference'] == r['reference']][0]
            checks.append(dict(a_sys=sa, b_sys=sb, field=r['field'], window=r['window'], region=r['region'], metric=r['metric'],
                               reference=r['reference'], diff_here=r['diff'], diff_package=float(pk['diff']), ci_lo_here=r['ci_lo'],
                               ci_lo_package=float(pk['ci_lo']), grade_here=r['grade'], grade_package=pk['grade'],
                               absdiff=abs(r['diff'] - float(pk['diff']))))
    SC.write_csv(checks, OUT / 'check_w34.csv')
    mx = max(c['absdiff'] for c in checks)
    ng = sum(c['grade_here'] != c['grade_package'] for c in checks)
    log(f'check vs package (w34/w56 crpss+acc): max |diff| {mx:.2e}, grade mismatches {ng}/{len(checks)}')


if __name__ == '__main__':
    main()
