"""v6 M analysis (login node, light numpy on the compact extract of bing_v6_M_extract.py): blocking test, regional CRPSS / ACC / bias, paired grades.

    python figures/bing_v6_M_analysis.py test      # blocking test only (-> blocking_test_M/)
    python figures/bing_v6_M_analysis.py all       # full analysis (-> work_M/res.pkl, tables_M/*.csv)
"""
import sys as _sys, pathlib as _pl
_A = next(q for q in _pl.Path(__file__).resolve().parents if (q / 'aurora_eval').is_dir())
_sys.path[:0] = [str(_A)] + [str(_A / d) for d in ('scripts', 'figures', 'figures/earlier_sets', 'figures/archive')]
import csv
import json
import os
import pickle
import sys
from datetime import date
from pathlib import Path

for k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ.setdefault(k, '4')
import numpy as np  # noqa: E402

import bing_v6_M_lib as L  # noqa: E402
from aurora_eval.bing_eval import core as K  # noqa: E402
from aurora_eval.bing_eval import stats as ST  # noqa: E402

V6 = L.R / 'runs/bing/eval/v1.5/slides_v6'
EX = V6 / 'work_M/extract'
TAB = V6 / 'tables_M'
BT = V6 / 'blocking_test_M'
SEED_SYS, SEED_PAIR = 20261113, 20261111
HALF_IFS = ((2019, 2021), (2022, 2024))
MIN_HALF = 20                                         # a half with fewer starts, or missing, caps the grade at 'suggestive'
WN = ['w1', 'w2', 'w3', 'w4', 'w5', 'w6']
NREG = None


class Ex:
    def __init__(self, system, field):
        z = np.load(EX / f'{system}_{field}.npz')
        self.z = z
        self.system, self.field = system, field
        self.starts = [date.fromisoformat(str(s)) for s in z['starts']]
        self.pos = {s: i for i, s in enumerate(self.starts)}
        self.used = z['used']
        self.names = list(z['names'])
        self.crps, self.ccT, self.ccF = z['crps'], z['ccT'], z['ccF']

    def ix(self, starts):
        return np.array([self.pos[s] for s in starts])


_cache = {}


def ex(system, field):
    if (system, field) not in _cache:
        _cache[(system, field)] = Ex(system, field)
    return _cache[(system, field)]


def crpss(e, ix, w, nm, ref='T'):
    c = e.crps[ix, w, e.names.index(nm)].astype(np.float64)
    cr = getattr(e, 'cc' + ref)[ix, w, e.names.index(nm)].astype(np.float64)
    return c, cr


def boot_crpss(e, st, w, nm, seed=SEED_SYS):
    ix = e.ix(st)
    c, cr = crpss(e, ix, w, nm)

    def stat(q, c=c, cr=cr):
        return 1 - np.nansum(c[q]) / np.nansum(cr[q])
    full, ci, _ = ST.boot_scalar(stat, len(st), 4, 1000, seed)
    return full, ci


def common_starts(systems, field, w, extra=None):
    """starts scored and used (this window) by every system, optionally AND a bool function of the start date."""
    es = [ex(s, field) for s in systems]
    base = set(es[0].starts)
    for e in es[1:]:
        base &= set(e.starts)
    out = [s for s in sorted(base) if all(e.used[e.pos[s], w] for e in es) and (extra is None or extra(s))]
    return out


def halves_idx(st, halves):
    y = np.array([s.year for s in st])
    return [np.flatnonzero((y >= a) & (y <= b)) for a, b in halves]


# ------------------------------------------------------------------------------------------------ blocking test
def blocking_test():
    BT.mkdir(parents=True, exist_ok=True)
    rep = []
    ok_all = True

    def chk(name, mine, ref, tol=1e-6):
        nonlocal ok_all
        d = float(np.nanmax(np.abs(np.asarray(mine, float) - np.asarray(ref, float))))
        ok = d <= tol
        ok_all &= ok
        rep.append(dict(check=name, max_abs_diff=d, tol=tol, ok=bool(ok)))
        print(('PASS ' if ok else 'FAIL ') + name, d, flush=True)
    # 1. region means vs the package perstart file
    for s in L.SYSTEMS:
        e = ex(s, 'tp24')
        gi = [e.names.index('global'), e.names.index('tropics')]
        chk(f'perstart crps_dc global/tropics, {s}', e.crps[:, :, gi], e.z['chk_perstart_crps'], 1e-6)
        chk(f'perstart cc_trend_dc global/tropics, {s}', e.ccT[:, :, gi], e.z['chk_perstart_ccT'], 1e-6)
    # 2. v5 system_common.csv (n = 307 IFS-common starts), tp24 w34 trend, global / tropics: value, CI, halves
    rows = [r for r in csv.DictReader(open(L.R / 'runs/bing/eval/v1.5/slides_v5/tables_A/system_common.csv'))
            if r['field'] == 'tp24' and r['window'] == 'w34' and r['metric'] == 'crpss' and r['reference'] == 'trend'
            and r['region'] in ('global', 'tropics')]
    w = L.W['w34']
    st = common_starts(['ucs2s_v2b', 'fuxi', 'ifs_rf'], 'tp24', w)
    rep.append(dict(check='n common starts (3 v5 systems)', mine=len(st), ref=307, ok=len(st) == 307))
    ok_all &= len(st) == 307
    st4 = common_starts(L.SYSTEMS, 'tp24', w)
    rep.append(dict(check='n common starts incl. old inputs', mine=len(st4), ref=307, ok=len(st4) == 307))
    hv = halves_idx([s for s in st], ((2019, 2021), (2022, 2024)))
    mine, ref = [], []
    for r in rows:
        e = ex(r['system'], 'tp24')
        full, ci = boot_crpss(e, st, w, r['region'])
        ix = e.ix(st)
        c, cr = crpss(e, ix, w, r['region'])
        h = [1 - np.nansum(c[q]) / np.nansum(cr[q]) for q in hv]
        mine += [full, ci[0], ci[1], h[0], h[1]]
        ref += [float(r['value']), float(r['ci_lo']), float(r['ci_hi']), float(r['v_half1']), float(r['v_half2'])]
        print(r['system'], r['region'], round(full, 5), round(float(r['value']), 5))
    chk('system_common.csv tp24 w34 trend global/tropics (v2b, fuxi, ifs_rf): value, CI, halves', mine, ref, 1e-6)
    # 3. package scorecard (scorecard.paired_rows, own verification per system, seed 20261111): v2b vs FuXi and v2b vs old, tp24 w34 trend
    WA = L.R / 'runs/bing/eval/v1.5/slides_v5/work_A/scorecard'
    a = ex('ucs2s_v2b', 'tp24')
    idx_cache = {}
    for other in ('fuxi', 'ucs2s_plain'):
        sc = {(r['region'], r['metric']): r for r in csv.DictReader(open(WA / f'paired_ucs2s_v2b_vs_{other}_tp24.csv'))
              if r['window'] == 'w34' and r['reference'] == 'trend' and r['region'] in ('global', 'tropics') and r['metric'] in ('crpss', 'acc')}
        b = ex(other, 'tp24')
        stc = common_starts(['ucs2s_v2b', other], 'tp24', w)
        n_ref = int(float(sc[('global', 'crpss')]['n_starts']))
        rep.append(dict(check=f'n common starts v2b/{other}', mine=len(stc), ref=n_ref, ok=len(stc) == n_ref))
        ok_all &= len(stc) == n_ref
        ia, ib = a.ix(stc), b.ix(stc)
        idx = ST.mbb_indices(len(stc), 4, 1000, SEED_PAIR)
        mine, ref = [], []
        for rn in ('global', 'tropics'):
            j = a.names.index(rn)
            ca, cra = a.crps[ia, w, j].astype(np.float64), a.ccT[ia, w, j].astype(np.float64)
            cb, crb = b.crps[ib, w, j].astype(np.float64), b.ccT[ib, w, j].astype(np.float64)

            def stat(q, ca=ca, cb=cb, cra=cra, crb=crb):
                return (1 - np.nansum(ca[q]) / np.nansum(cra[q])) - (1 - np.nansum(cb[q]) / np.nansum(crb[q]))
            full, ci, _ = ST.boot_scalar(stat, len(stc), 4, 1000, SEED_PAIR)
            r = sc[(rn, 'crpss')]
            mine += [1 - ca.sum() / cra.sum(), 1 - cb.sum() / crb.sum(), full, ci[0], ci[1]]
            ref += [float(r[k]) for k in ('a', 'b', 'diff', 'ci_lo', 'ci_hi')]
            mk = L.masks()[rn] * K.cosw('g15')
            va, da = L.acc_sys(a.z['fa34'][ia], a.z['oa34'][ia], mk, idx=idx)
            vb, db = L.acc_sys(b.z['fa34'][ib], b.z['oa34'][ib], mk, idx=idx)
            ci = ST.ci_of(da - db)
            r = sc[(rn, 'acc')]
            chk(f'scorecard v2b-{other} tp24 w34 trend ACC a,b,diff,CI {rn}', [va, vb, va - vb, ci[0], ci[1]],
                [float(r[k]) for k in ('a', 'b', 'diff', 'ci_lo', 'ci_hi')], 2e-6)
        chk(f'scorecard v2b-{other} tp24 w34 trend CRPSS a,b,diff,CI global/tropics', mine, ref, 2e-6)
    json.dump(dict(passed=bool(ok_all), checks=rep), open(BT / 'check_report.json', 'w'), indent=1)
    with open(BT / 'check_report.md', 'w') as f:
        f.write('# Blocking test, family M (monsoon regions), v6\n\nOwn region-averaging code (bing_v6_M_lib.py / bing_v6_M_analysis.py, region means of the '
                'package per-point CRPS, pooled sums, block bootstrap) against the package outputs for tp24, weeks 3-4, trend reference, '
                'global and tropics, for the three v5 systems (UC-S2S fixed inputs = ucs2s_v2b, FuXi-S2S, IFS reforecast).\n\n'
                '| check | max abs diff | tol | pass |\n|---|---|---|---|\n')
        for r in rep:
            f.write(f"| {r['check']} | {r.get('max_abs_diff', '')} | {r.get('tol', '')} | {r['ok']} |\n" if 'max_abs_diff' in r else
                    f"| {r['check']}: mine {r['mine']} vs {r['ref']} | | | {r['ok']} |\n")
        f.write(f'\nOVERALL: {"PASS" if ok_all else "FAIL"}\n')
    return ok_all


# ------------------------------------------------------------------------------------------------ full analysis
def padbox(rn):
    s_, n_, w_, e_ = L.REGIONS[rn][:4]
    z = ex('ucs2s_v2b', 'tp24').z
    lat, lon = z[f'pad_{rn}_lat'], z[f'pad_{rn}_lon']
    inb = ((lat[:, None] >= s_) & (lat[:, None] <= n_) & (lon[None] >= w_) & (lon[None] <= e_)).astype(float)
    return lat, lon, inb, np.cos(np.deg2rad(lat))[:, None] * inb


def area_mean(x, wgt):
    ok = np.isfinite(x)
    return (np.where(ok, x, 0.0) * wgt).sum((-2, -1)) / (ok * wgt).sum((-2, -1))


def grade_cap(g, nh, capped_reason):
    if capped_reason and g == 'robust':
        return 'suggestive'
    return g


def full():
    TAB.mkdir(parents=True, exist_ok=True)
    res = dict(sys={}, sysall={}, acc={}, bias={}, biasmap={}, pair={}, n={}, regions=L.REGIONS)
    SY = L.SYSTEMS
    for rn, (s_, n_, w_, e_, months, lab) in L.REGIONS.items():
        seas = lambda d, months=months: all(x.month in months for x in L.week_valid_days(d))  # noqa: E731
        allst = ex('ucs2s_v2b', 'tp24').starts
        res['n'][rn] = dict(all7=sum(seas(d) for d in allst),
                            maj=int(L.season_starts(allst, months, 'maj').sum()),
                            ifs_common_w34=len(common_starts(SY, 'tp24', L.W['w34'], seas)),
                            v2b_fuxi_w34=len(common_starts(['ucs2s_v2b', 'fuxi'], 'tp24', L.W['w34'], seas)))
        lat, lon, inb, wgt = padbox(rn)
        for field in ('tp24', 't2m', 'u850'):
            for wn in WN + ['w34', 'w56']:
                w = L.W[wn]
                st = common_starts(SY, field, w, seas)
                for sname in SY:
                    e = ex(sname, field)
                    v, ci = boot_crpss(e, st, w, rn)
                    res['sys'][(rn, field, wn, sname)] = dict(value=v, lo=ci[0], hi=ci[1], n=len(st))
                # own-start (no IFS restriction) values for the three non-IFS systems
                for sname in SY[:3]:
                    st2 = common_starts(SY[:3], field, w, seas)
                    v, ci = boot_crpss(ex(sname, field), st2, w, rn)
                    res['sysall'][(rn, field, wn, sname)] = dict(value=v, lo=ci[0], hi=ci[1], n=len(st2))
        # ACC and bias (rainfall, padded arrays)
        for wn in WN + ['w34', 'w56']:
            w = L.W[wn]
            st = common_starts(SY, 'tp24', w, seas)
            idx = ST.mbb_indices(len(st), 4, 1000, SEED_SYS)
            for sname in SY:
                e = ex(sname, 'tp24')
                ix = e.ix(st)
                fa = e.z[f'pad_{rn}_em'][ix, w] - e.z[f'pad_{rn}_C'][ix, w]
                oa = e.z[f'pad_{rn}_O'][ix, w] - e.z[f'pad_{rn}_C'][ix, w]
                v, d = L.acc_sys(fa, oa, wgt, idx=idx)
                lo, hi = ST.ci_of(d)
                res['acc'][(rn, wn, sname)] = dict(value=v, lo=lo, hi=hi, n=len(st))
                b = area_mean(e.z[f'pad_{rn}_er'][ix, w] - e.z[f'pad_{rn}_O'][ix, w], wgt)         # [n] mm/day, raw (not drift-corrected)
                full_, ci, _ = ST.boot_scalar(lambda q, b=b: np.nanmean(b[q]), len(st), 4, 1000, SEED_SYS)
                res['bias'][(rn, wn, sname)] = dict(value=full_, lo=ci[0], hi=ci[1], n=len(st),
                                                    obs=float(np.nanmean(area_mean(e.z[f'pad_{rn}_O'][ix, w], wgt))))
                if wn == 'w34':
                    res['biasmap'][(rn, sname)] = dict(map=np.nanmean(e.z[f'pad_{rn}_er'][ix, w] - e.z[f'pad_{rn}_O'][ix, w], 0),
                                                       lat=lat, lon=lon, inb=inb)
        # paired CRPSS differences, tp24 weeks 3-4: v2b vs FuXi / old (package halves 2019-24 | 2025-26), vs IFS (halves 2019-21 | 2022-24)
        w = L.W['w34']
        a = ex('ucs2s_v2b', 'tp24')
        for other, halves in (('fuxi', ((2019, 2024), (2025, 2026))), ('ucs2s_plain', ((2019, 2024), (2025, 2026))),
                              ('ifs_rf', HALF_IFS)):
            b = ex(other, 'tp24')
            st = common_starts(['ucs2s_v2b', other], 'tp24', w, seas)
            ia, ib = a.ix(st), b.ix(st)
            j = a.names.index(rn)
            ca, cra = a.crps[ia, w, j].astype(np.float64), a.ccT[ia, w, j].astype(np.float64)
            cb, crb = b.crps[ib, w, j].astype(np.float64), b.ccT[ib, w, j].astype(np.float64)

            def stat(q, ca=ca, cb=cb, cra=cra, crb=crb):
                return (1 - np.nansum(ca[q]) / np.nansum(cra[q])) - (1 - np.nansum(cb[q]) / np.nansum(crb[q]))
            full_, ci, _ = ST.boot_scalar(stat, len(st), 4, 1000, SEED_PAIR)
            hv = halves_idx(st, halves)
            hm = [stat(q) if q.size else np.nan for q in hv]
            g = ST.grade(ci, hm[0], hm[1])
            reason = []
            if other == 'ifs_rf':
                reason.append('IFS reforecast has no 2025-26 (halves 2019-21 | 2022-24)')
            if min(len(q) for q in hv) < MIN_HALF:
                reason.append(f'a half has < {MIN_HALF} starts')
            res['pair'][(rn, other)] = dict(diff=full_, lo=ci[0], hi=ci[1], grade_rule=g, grade=grade_cap(g, 0, reason), capped=bool(reason),
                                            reason='; '.join(reason), n=len(st), n_h=[len(q) for q in hv], h=hm,
                                            a=1 - ca.sum() / cra.sum(), b=1 - cb.sum() / crb.sum())
    pickle.dump(res, open(V6 / 'work_M/res.pkl', 'wb'))
    write_tables(res)
    return res


def write_tables(res):
    def wr(name, rows):
        with open(TAB / name, 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    wr('monsoon_crpss_ifscommon.csv', [dict(region=k[0], field=k[1], window=k[2], system=k[3], **v) for k, v in res['sys'].items()])
    wr('monsoon_crpss_allstarts_3sys.csv', [dict(region=k[0], field=k[1], window=k[2], system=k[3], **v) for k, v in res['sysall'].items()])
    wr('monsoon_acc_rain.csv', [dict(region=k[0], window=k[1], system=k[2], **v) for k, v in res['acc'].items()])
    wr('monsoon_bias_rain_raw.csv', [dict(region=k[0], window=k[1], system=k[2], **v) for k, v in res['bias'].items()])
    wr('monsoon_paired_rain_w34.csv', [dict(region=k[0], vs=k[1], **{kk: (str(vv) if isinstance(vv, list) else vv) for kk, vv in v.items()})
                                       for k, v in res['pair'].items()])
    wr('monsoon_n_starts.csv', [dict(region=k, **v) for k, v in res['n'].items()])


if __name__ == '__main__':
    if sys.argv[1] == 'test':
        sys.exit(0 if blocking_test() else 1)
    if sys.argv[1] == 'all':
        full()
