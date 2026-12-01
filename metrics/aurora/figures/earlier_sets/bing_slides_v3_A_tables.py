"""Tables for the v3 (IFS) slide figures, A family (brief 2026-11-13_aurora_bing-ifs task 5). Light login-node computation from the
existing score files of ``runs/bing/eval/ifs`` (IFS score dirs; the AI score dirs there are symlinks to v1.5). No new forecasts.

Everything is computed on the **IFS-reforecast common starts** (system ``ifs_rf``, 2019-24, 11 members): per field, the starts that
ifs_rf and every AI system scored (and used, per window). SST has no IFS: its common starts are the ifs_rf t2m starts (2019-24) scored
by the AI systems.

Outputs in ``runs/bing/eval/v1.5/helperA/scorecard_v3/``:
* ``system_common.csv``  per system x field x window x region x reference: CRPSS (pooled sums, each vs its own reference) and debiased
  tercile RPSS, 95 % block-bootstrap CI (block 4, 1,000 draws, seed 20261113), values in 2019-21 and 2022-24.
* ``bss_common.csv``     BSS (Weigel-debiased, < q10 / > q90) on the common starts from helper A's per-start Brier scores; ifs_rf from
  ``bing_slides_v3_A_ifsbss.py`` (the same helper-A ``edges`` + ``bss`` code on the IFS tree, IFS verification sampling).
* ``landocean_common.csv`` weeks 3-4 CRPSS per region x land/ocean on the common starts (AI from helper A's per-start sums; ifs_rf
  computed here from its crps_dc.npy and its verification's CC<ref>.npy, same weights as ``bing_helperA.py landocean``).
* ``paired_w12_ucs2s_sstanom_ifs_rf.csv`` weeks-1-2 rows of UC-S2S SST-anomaly - IFS reforecast: CRPSS pooled over the week-1 and
  week-2 CRPS (each vs own reference), centred ACC of the 14-day mean with 11-member ensemble means (exact: (w1 + w2) / 2), same method
  as ``bing_ifs_compare.py``; plus the same code at w34 as a check against ``ifs_paired_acc11_ucs2s_sstanom_ifs_rf.csv``.

    python figures/earlier_sets/bing_slides_v3_A_tables.py
"""
from __future__ import annotations
import sys as _sys, pathlib as _pl
_A = next(q for q in _pl.Path(__file__).resolve().parents if (q / 'aurora_eval').is_dir())
_sys.path[:0] = [str(_A)] + [str(_A / d) for d in ('scripts', 'figures', 'figures/earlier_sets', 'figures/archive')]

import csv
import os
import sys
from pathlib import Path

for _k, _v in (('OMP_NUM_THREADS', '4'), ('MKL_NUM_THREADS', '4'), ('OPENBLAS_NUM_THREADS', '4'), ('HDF5_USE_FILE_LOCKING', 'FALSE')):
    os.environ.setdefault(_k, _v)
import numpy as np  # noqa: E402

import bing_ifs_compare as IC  # noqa: E402
from aurora_eval.bing_eval import core as K  # noqa: E402
from aurora_eval.bing_eval import scorecard as SC  # noqa: E402
from aurora_eval.bing_eval import stats as ST  # noqa: E402

R = Path(os.environ.get('AURORA_ROOT', '/lus/flare/projects/S2Storm/s2storm'))
EV = R / 'runs/bing/eval/ifs'
HA = R / 'runs/bing/eval/v1.5/helperA'
OUT = HA / 'scorecard_v3'
AI = ['ucs2s_sstanom', 'ucs2s_plain', 'fuxi']
REF = 'ifs_rf'
FIELDS = ['t2m', 'tp24', 'z500', 'sst', 'olr', 'u850']
REGS = ['global', 'tropics', 'nh_extratropics', 'conus']
SEED = 20261113
HALF = ((2019, 2021), (2022, 2024))


def log(*a):
    print(*a, flush=True)


def halves(st):
    y = np.array([int(s[:4]) for s in st])
    return [np.flatnonzero((y >= a) & (y <= b)) for a, b in HALF]


def load(field):
    S = {n: IC.Sys(EV, n, field) for n in AI + [REF]}
    S = {n: s for n, s in S.items() if s.ok}
    base = set(S[REF].starts) if REF in S else set(IC.Sys(EV, REF, 't2m').starts)
    common = sorted(base.intersection(*[set(s.starts) for s in S.values()]))
    return S, common


def used_common(S, common, w):
    return [s for s in common if all(IC._used(sy, [s], w)[0] for sy in S.values())]


def system_rows():
    out = []
    for f in FIELDS:
        S, common = load(f)
        for wn in K.WK:
            w = K.WK.index(wn)
            st = used_common(S, common, w)
            hv = halves(st)
            for n, sy in S.items():
                for j, rn in enumerate(K.RK):
                    if rn not in REGS + ['land', 'ocean']:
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
            # RPSS from the perstart files
            import xarray as xr
            for n in S:
                ps = xr.open_dataset(EV / 'score' / n / f'{f}_g15' / 'perstart_dc.nc')
                pos = {str(s)[:10]: i for i, s in enumerate(ps.start.values)}
                ix = np.array([pos[s] for s in st])
                D = K.rpss_debias_D(int(S[n].members))
                for j, rn in enumerate(K.RK):
                    if rn not in REGS:
                        continue
                    for ref in ('fixed', 'trend'):
                        if f'rps_{ref}_dc' not in ps:
                            continue
                        a_ = ps[f'rps_{ref}_dc'].values[ix, w, j].astype(np.float64)
                        cl = ps[f'rpscl_{ref}_dc'].values[ix, w, j].astype(np.float64)

                        def rst(q, a_=a_, cl=cl, D=D):
                            return 1 - np.nanmean(a_[q]) / (np.nanmean(cl[q]) + D)
                        full, ci, _ = ST.boot_scalar(rst, len(st), 4, 1000, SEED)
                        out.append(dict(system=n, field=f, window=wn, region=rn, metric='rpss', reference=ref, value=full, ci_lo=ci[0],
                                        ci_hi=ci[1], v_half1=rst(hv[0]), v_half2=rst(hv[1]), n_starts=len(st), members=S[n].members,
                                        first=st[0], last=st[-1]))
        log('system rows', f, len(common), 'common starts')
    SC.write_csv(out, OUT / 'system_common.csv')
    return out


def bss_rows():
    from aurora_eval.bing_eval import extremes as EX
    out = []
    for f in ('t2m', 'tp24'):
        S, common = load(f)
        for n in AI + [REF]:
            if not (HA / 'bss' / f'bss_{n}_{f}.npz').exists():
                continue
            d = np.load(HA / 'bss' / f'bss_{n}_{f}.npz')
            pos = {s: i for i, s in enumerate(d['starts'])}
            regs, wins, evs = list(d['regions']), list(d['windows']), list(d['events'])
            M = int(d['members'])
            for wn in ('w34', 'w56'):
                wi = wins.index(wn)
                st = [s for s in used_common(S, common, K.WK.index(wn)) if s in pos]
                ix = np.array([pos[s] for s in st])
                for ref in ('fixed', 'trend'):
                    for rn in ('global', 'tropics'):
                        ri = regs.index(rn)
                        for ei, ev in enumerate(evs):
                            bf, bc = d[f'bs_f_{ref}'][ix, wi, ri, ei], d[f'bs_c_{ref}'][ix, wi, ri, ei]
                            ok = np.flatnonzero(np.isfinite(bf) & np.isfinite(bc))

                            def stat(q, bf=bf, bc=bc, ok=ok):
                                return EX.bss_d(bf[ok][q], bc[ok][q], M)
                            full, ci, _ = ST.boot_scalar(stat, ok.size, 4, 1000, SEED)
                            out.append(dict(system=n, field=f, window=wn, reference=ref, region=rn, event=ev, bss_d=full, ci_lo=ci[0],
                                            ci_hi=ci[1], n_starts=ok.size, members=M))
    SC.write_csv(out, OUT / 'bss_common.csv')


def landocean_rows():
    import json
    K.set_lsm(np.load(R / 'data/era5_bing_1p5/lsm.npy'))
    mk = K.masks('g15')
    land = mk['land'] > 0
    names, wts = [], []
    for rn in ['global', 'tropics', 'nh_extratropics', 'sh_extratropics', 'conus']:
        for sfx, lm in (('land', land), ('ocean', ~land)):
            names.append(f'{rn}|{sfx}')
            wts.append((K.cosw('g15') * mk[rn] * lm).ravel())
    Wm = np.stack(wts, 1)
    out = []
    for f in ('t2m', 'tp24', 'z500'):
        S, common = load(f)
        w = K.WK.index('w34')
        st = used_common(S, common, w)
        hv = halves(st)
        per = {}
        for n in AI:
            d = np.load(HA / 'landocean' / f'lo_{n}_{f}.npz')
            pos = {s: i for i, s in enumerate(d['starts'])}
            ix = np.array([pos[s] for s in st])
            wi = list(d['windows']).index('w34')
            per[n] = {k: d[k][ix, wi] for k in ('crps', 'cc_fixed', 'cc_trend')}
        sd = EV / 'score' / REF / f'{f}_g15'
        dj = json.loads((sd / 'done_dc.json').read_text())
        vd = Path(dj['verif'])
        vpos = {s: i for i, s in enumerate(json.loads((vd / 'meta.json').read_text())['starts'])}
        spos = {s: i for i, s in enumerate(dj['starts'])}
        per[REF] = {}
        for k, fn, ixs in (('crps', sd / 'crps_dc.npy', [spos[s] for s in st]), ('cc_fixed', vd / 'CCfixed.npy', [vpos[s] for s in st]),
                           ('cc_trend', vd / 'CCtrend.npy', [vpos[s] for s in st])):
            A = np.load(fn, mmap_mode='r')
            X = np.stack([np.asarray(A[i, w], np.float64).ravel() for i in ixs])
            ok = np.isfinite(X)
            with np.errstate(invalid='ignore', divide='ignore'):
                per[REF][k] = np.where(ok, X, 0) @ Wm / (ok.astype(np.float64) @ Wm)
        for n, dd in per.items():
            for ri, rr in enumerate(names):
                rn, sf = rr.split('|')
                c = dd['crps'][:, ri]
                for ref in ('fixed', 'trend'):
                    cr = dd[f'cc_{ref}'][:, ri]

                    def stat(q, c=c, cr=cr):
                        return 1 - np.nansum(c[q]) / np.nansum(cr[q])
                    full, ci, _ = ST.boot_scalar(stat, len(st), 4, 1000, SEED)
                    out.append(dict(system=n, field=f, window='w34', region=rn, surface=sf, reference=ref, crpss=full, ci_lo=ci[0],
                                    ci_hi=ci[1], v_half1=stat(hv[0]), v_half2=stat(hv[1]), n_starts=len(st)))
        log('landocean', f, len(st))
    SC.write_csv(out, OUT / 'landocean_common.csv')


def paired_w12(a='ucs2s_sstanom', b=REF):
    K.set_lsm(np.load(R / 'data/era5_bing_1p5/lsm.npy'))
    out, chk = [], []
    ref_rows = list(csv.DictReader(open(EV / 'compare' / f'ifs_paired_acc11_{a}_{b}.csv')))
    for f in FIELDS:
        A, B = IC.Sys(EV, a, f), IC.Sys(EV, b, f)
        if not (A.ok and B.ok):
            continue
        common = sorted(set(A.starts) & set(B.starts))
        for wn, wins in (('w12', [0, 1]), ('w34', [K.WK.index('w34')])):
            st = [s for s in common if all(IC._used(A, [s], w)[0] and IC._used(B, [s], w)[0] for w in wins)]
            hv = halves(st)
            fa = np.mean([A.em_at(st, w)[0] for w in wins], 0)
            fb = np.mean([B.em_at(st, w)[0] for w in wins], 0)
            for ref in ('fixed', 'trend'):
                OA, CA = (np.mean(x, 0) for x in zip(*[A.verif(st, w, ref) for w in wins]))
                OB, CB = (np.mean(x, 0) for x in zip(*[B.verif(st, w, ref) for w in wins]))
                for j, rn in enumerate(K.RK):
                    if rn not in ('global', 'tropics'):
                        continue
                    ca = sum(IC._crps(A, st, w, j) for w in wins)
                    cra = sum(IC._crps(A, st, w, j, ref) for w in wins)
                    cb = sum(IC._crps(B, st, w, j) for w in wins)
                    crb = sum(IC._crps(B, st, w, j, ref) for w in wins)

                    def stat(ix):
                        return (1 - np.nansum(ca[ix]) / np.nansum(cra[ix])) - (1 - np.nansum(cb[ix]) / np.nansum(crb[ix]))
                    full, ci, _ = ST.boot_scalar(stat, len(st), 4, 1000, SEED)
                    hm = [stat(h) for h in hv]
                    base = dict(a=a, b=b, field=f, region=rn, window=wn, reference=ref, n_starts=len(st), first=st[0], last=st[-1])
                    r1 = dict(base, metric='crpss', members_a=A.members, members_b=B.members, value_a=1 - np.nansum(ca) / np.nansum(cra),
                              value_b=1 - np.nansum(cb) / np.nansum(crb), diff=full, ci_lo=ci[0], ci_hi=ci[1], diff_half1=hm[0],
                              diff_half2=hm[1], grade=ST.grade(ci, hm[0], hm[1]))
                    mk = K.masks('g15')[rn]
                    va, vb, dd, ci = IC.acc_pair(fa - CA, OA - CA, fb - CB, OB - CB, mk, seed=SEED)
                    hm = [IC.acc_pair((fa - CA)[h], (OA - CA)[h], (fb - CB)[h], (OB - CB)[h], mk, n_draws=1)[2] for h in hv]
                    r2 = dict(base, metric='acc', members_a=11, members_b=11, value_a=va, value_b=vb, diff=dd, ci_lo=ci[0], ci_hi=ci[1],
                              diff_half1=hm[0], diff_half2=hm[1], grade=ST.grade(ci, hm[0], hm[1]))
                    if wn == 'w12':
                        out += [r1, r2]
                    else:
                        for r in (r1, r2):
                            pk = [x for x in ref_rows if x['field'] == f and x['region'] == rn and x['window'] == 'w34'
                                  and x['reference'] == ref and x['metric'] == r['metric']][0]
                            chk.append(dict(field=f, region=rn, reference=ref, metric=r['metric'], diff_here=r['diff'],
                                            diff_file=float(pk['diff']), grade_here=r['grade'], grade_file=pk['grade'],
                                            absdiff=abs(r['diff'] - float(pk['diff']))))
            log('paired', f, wn, len(st))
    SC.write_csv(out, OUT / f'paired_w12_{a}_{b}.csv')
    SC.write_csv(chk, OUT / f'check_w34_{a}_{b}.csv')
    log(f'check vs {b} paired file (w34): max |diff| {max(c["absdiff"] for c in chk):.2e}, grade mismatches '
        f'{sum(c["grade_here"] != c["grade_file"] for c in chk)}/{len(chk)}')


if __name__ == '__main__':
    OUT.mkdir(parents=True, exist_ok=True)
    want = sys.argv[1:] or ['system', 'bss', 'landocean', 'paired']
    if 'system' in want:
        system_rows()
    if 'bss' in want:
        bss_rows()
    if 'landocean' in want:
        landocean_rows()
    if 'paired' in want:
        paired_w12()
