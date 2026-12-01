"""v6 family W tables: CRPSS by lead week (w1..w6, w34, w56) for FOUR systems on the IFS-reforecast common starts.

Same method as bing_slides_v3_A_tables.system_rows (v5 A03 source): per system x field x window x region x reference, pooled CRPSS = 1 - sum(crps)/sum(crps_ref)
over the common starts (per-start region-mean CRPS of perstart_dc.nc), 95 % moving-block bootstrap CI (block 4, 1,000 draws, seed 20261113), halves 2019-21 / 2022-24.
Systems: ucs2s_plain (old inputs), ucs2s_v2b (fixed inputs), fuxi, ifs_rf. RPSS not computed (not needed for W).
    python figures/bing_v6_W_tables.py            # -> slides_v6/tables_W/crpss_by_week_4sys.csv
    python figures/bing_v6_W_tables.py ssr        # -> slides_v6/tables_W/ssr_by_week.csv (rows of scores.csv, no recomputation)
"""
from __future__ import annotations
import sys as _sys, pathlib as _pl
_A = next(q for q in _pl.Path(__file__).resolve().parents if (q / 'aurora_eval').is_dir())
_sys.path[:0] = [str(_A)] + [str(_A / d) for d in ('scripts', 'figures', 'figures/earlier_sets', 'figures/archive')]
import csv, os, sys
from pathlib import Path
for _k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ.setdefault(_k, '4')
os.environ.setdefault('HDF5_USE_FILE_LOCKING', 'FALSE')
import numpy as np  # noqa: E402
import bing_ifs_compare as IC  # noqa: E402
from aurora_eval.bing_eval import core as K  # noqa: E402
from aurora_eval.bing_eval import scorecard as SC  # noqa: E402
from aurora_eval.bing_eval import stats as ST  # noqa: E402

R = Path(os.environ.get('AURORA_ROOT', '/lus/flare/projects/S2Storm/s2storm'))
V6 = R / 'runs/bing/eval/v1.5/slides_v6'
EV = V6 / 'work_W/ev'                       # score/<sys> symlinks: ucs2s_plain, ucs2s_v2b, fuxi (v2b tree), ifs_rf (eval/ifs)
OUT = V6 / 'tables_W'
AI = ['ucs2s_plain', 'ucs2s_v2b', 'fuxi']
REF = 'ifs_rf'
FIELDS = ['t2m', 'tp24', 'z500', 'sst', 'olr', 'u850']
REGS = ['global', 'tropics', 'nh_extratropics', 'conus', 'land', 'ocean']
SEED = 20261113
HALF = ((2019, 2021), (2022, 2024))


def halves(st):
    y = np.array([int(s[:4]) for s in st])
    return [np.flatnonzero((y >= a) & (y <= b)) for a, b in HALF]


def crpss_rows(out_csv, systems=None, fields=FIELDS):
    systems = systems or AI
    out = []
    for f in fields:
        S = {n: IC.Sys(EV, n, f) for n in systems + [REF]}
        S = {n: s for n, s in S.items() if s.ok}
        base = set(S[REF].starts) if REF in S else set(IC.Sys(EV, REF, 't2m').starts)
        common = sorted(base.intersection(*[set(s.starts) for s in S.values()]))
        for wn in K.WK:
            w = K.WK.index(wn)
            st = [s for s in common if all(IC._used(sy, [s], w)[0] for sy in S.values())]
            hv = halves(st)
            for n, sy in S.items():
                for j, rn in enumerate(K.RK):
                    if rn not in REGS:
                        continue
                    c = IC._crps(sy, st, w, j)
                    for ref in ('fixed', 'trend'):
                        cr = IC._crps(sy, st, w, j, ref)

                        def stat(ix, c=c, cr=cr):
                            return 1 - np.nansum(c[ix]) / np.nansum(cr[ix])
                        full, ci, _ = ST.boot_scalar(stat, len(st), 4, 1000, SEED)
                        out.append(dict(system=n, field=f, window=wn, region=rn, metric='crpss', reference=ref, value=full, ci_lo=ci[0],
                                        ci_hi=ci[1], v_half1=stat(hv[0]), v_half2=stat(hv[1]), n_starts=len(st), members=sy.members,
                                        first=st[0], last=st[-1]))
        print('crpss rows', f, len(common), 'common starts', flush=True)
        SC.write_csv(out, out_csv)           # incremental
    return out


def ssr_rows():
    """spread/error ratio rows (metric ssr, drift-corrected, season all, g15) for the 4 systems, members 11 and 30, from scores.csv files."""
    import pandas as pd
    cols = ['system', 'variable', 'grid', 'period', 'season', 'region', 'window', 'correction', 'members', 'metric', 'value', 'n_starts', 'sampling']
    a = pd.read_csv(R / 'runs/bing/eval/v2b/scores.csv', usecols=cols)
    b = pd.read_csv(R / 'runs/bing/eval/ifs/scores.csv', usecols=cols)
    a = a[a.system.isin(AI)]
    b = b[b.system == 'ifs_rf']
    d = pd.concat([a, b])
    d = d[(d.metric.isin(['ssr', 'spread', 'rmse'])) & (d.grid == 'g15') & (d.season == 'all') & (d.correction == 'dc') & (d.period == '2019-24')]
    d = d[d.variable.isin(FIELDS)]
    d.to_csv(OUT / 'ssr_by_week.csv', index=False)
    return d

def paired_rows():
    """paired CRPSS difference (trend ref.) UC-S2S fixed inputs minus {old inputs, FuXi, IFS reforecast} per field x window x region on the common starts;
    each system with its own reference CRPS; MBB block 4, 1,000 draws, seed 20261113; grade: CI excludes 0 and both halves (2019-21, 2022-24) have the sign of the
    pooled difference = robust; CI excludes 0 only = suggestive; else noise."""
    out = []
    A = 'ucs2s_v2b'
    for f in FIELDS:
        S = {n: IC.Sys(EV, n, f) for n in AI + [REF]}
        S = {n: s for n, s in S.items() if s.ok}
        base = set(S[REF].starts) if REF in S else set(IC.Sys(EV, REF, 't2m').starts)
        common = sorted(base.intersection(*[set(s.starts) for s in S.values()]))
        for wn in K.WK:
            w = K.WK.index(wn)
            st = [s for s in common if all(IC._used(sy, [s], w)[0] for sy in S.values())]
            hv = halves(st)
            for b in ('ucs2s_plain', 'fuxi', REF):
                if f == 'sst' and b == REF:
                    continue
                for j, rn in enumerate(K.RK):
                    if rn not in ('global', 'tropics', 'nh_extratropics', 'land') + (('ocean',) if f == 'sst' else ()):
                        continue
                    if f == 'sst' and rn == 'land':
                        continue
                    ca, cra = IC._crps(S[A], st, w, j), IC._crps(S[A], st, w, j, 'trend')
                    cb, crb = IC._crps(S[b], st, w, j), IC._crps(S[b], st, w, j, 'trend')

                    def stat(ix):
                        return (1 - np.nansum(ca[ix]) / np.nansum(cra[ix])) - (1 - np.nansum(cb[ix]) / np.nansum(crb[ix]))
                    full, ci, _ = ST.boot_scalar(stat, len(st), 4, 1000, SEED)
                    h1, h2 = stat(hv[0]), stat(hv[1])
                    ex = ci[0] > 0 or ci[1] < 0
                    grade = 'robust' if ex and np.sign(h1) == np.sign(full) and np.sign(h2) == np.sign(full) else ('suggestive' if ex else 'noise')
                    out.append(dict(a=A, b=b, field=f, window=wn, region=rn, reference='trend', diff=full, ci_lo=ci[0], ci_hi=ci[1], half1=h1, half2=h2,
                                    grade=grade, n_starts=len(st)))
        print('paired', f, flush=True)
        SC.write_csv(out, OUT / 'paired_by_week.csv')
    return out


def paired_pkg_rows():
    """paired CRPSS difference (trend ref.), fixed inputs minus {old inputs, FuXi, IFS}, with the PACKAGE grade rule (stats.grade): robust = pooled 95 % CI excludes 0 and the
    mean differences in 2019-24 and 2025-26 both have that sign. Starts = all starts both systems of the pair scored (old inputs, FuXi: 403/404 starts through 2026;
    seed 20261111 as the v5 paired tables). IFS reforecast has only 2019-24 starts: halves 2019-21 / 2022-24 (v5 `bing_ifs_compare.HALVES['ifs_rf']`), seed 20261111,
    307 common starts. Regions incl. land (not in the package's headline tables)."""
    out = []
    A = 'ucs2s_v2b'
    for f in FIELDS:
        S = {n: IC.Sys(EV, n, f) for n in AI + [REF]}
        S = {n: s for n, s in S.items() if s.ok}
        for b in ('ucs2s_plain', 'fuxi', REF):
            if b not in S:
                continue
            common = sorted(set(S[A].starts) & set(S[b].starts))
            for wn in K.WK:
                w = K.WK.index(wn)
                st = [s for s in common if IC._used(S[A], [s], w)[0] and IC._used(S[b], [s], w)[0]]
                y = np.array([int(s[:4]) for s in st])
                hv = [np.flatnonzero(y <= 2024), np.flatnonzero(y >= 2025)] if b != REF else halves(st)
                for j, rn in enumerate(K.RK):
                    if rn not in ('global', 'tropics', 'nh_extratropics', 'land', 'conus') + (('ocean',) if f == 'sst' else ()):
                        continue
                    if f == 'sst' and rn in ('land', 'conus'):
                        continue
                    ca, cra = IC._crps(S[A], st, w, j), IC._crps(S[A], st, w, j, 'trend')
                    cb, crb = IC._crps(S[b], st, w, j), IC._crps(S[b], st, w, j, 'trend')

                    def stat(ix):
                        return (1 - np.nansum(ca[ix]) / np.nansum(cra[ix])) - (1 - np.nansum(cb[ix]) / np.nansum(crb[ix]))
                    full, ci, _ = ST.boot_scalar(stat, len(st), 4, 1000, 20261111)
                    h1, h2 = stat(hv[0]), stat(hv[1])
                    out.append(dict(a=A, b=b, field=f, window=wn, region=rn, reference='trend', diff=full, ci_lo=ci[0], ci_hi=ci[1], half1=h1, half2=h2,
                                    grade=ST.grade(ci, h1, h2), n_starts=len(st)))
        print('paired_pkg', f, flush=True)
        SC.write_csv(out, OUT / 'paired_by_week.csv')
    return out


if __name__ == '__main__':
    OUT.mkdir(parents=True, exist_ok=True)
    if len(sys.argv) > 1 and sys.argv[1] == 'paired_pkg':
        paired_pkg_rows()
    elif len(sys.argv) > 1 and sys.argv[1] == 'paired':
        paired_rows()
    elif len(sys.argv) > 1 and sys.argv[1] == 'ssr':
        d = ssr_rows(); print(len(d), 'rows')
    else:
        crpss_rows(OUT / 'crpss_by_week_4sys.csv')
