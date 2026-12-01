"""v6b land versions: tables (stage 'tables'), blocking checks (stage 'check') and figures (stage 'figs') for A09L_4s[_w56] and A04La/b_4s[_w56].
Mask: land = ERA5 lsm >= 0.5 minus Antarctica (< 60S) minus Greenland ice sheet (bing_v4_land_masks.py, cos-lat); tropical land = land with |lat| <= 20.
Scores of the per-start mask means from bing_v6b_A_landscore.py; same statistics, common starts (307 / OLR 185), block bootstrap (block 4, 1,000 draws,
seed 20261113) as the v5 tables (bing_slides_v3_A_tables). In the output tables region 'global' := land and 'tropics' := tropical land so that the v6 figure code is reused.
    python bing_v6b_A_land.py tables | check | figs"""
import sys as _sys, pathlib as _pl
_A = next(q for q in _pl.Path(__file__).resolve().parents if (q / 'aurora_eval').is_dir())
_sys.path[:0] = [str(_A)] + [str(_A / d) for d in ('scripts', 'figures', 'figures/earlier_sets', 'figures/archive')]
import os
import csv
import inspect
import json
import sys
from pathlib import Path

import numpy as np  # noqa: E402

import bing_slides_v3_A_tables as T3  # noqa: E402
from aurora_eval.bing_eval import core as K  # noqa: E402
from aurora_eval.bing_eval import extremes as EX  # noqa: E402
from aurora_eval.bing_eval import scorecard as SC  # noqa: E402
from aurora_eval.bing_eval import stats as ST  # noqa: E402

R = Path(os.environ.get('AURORA_ROOT', '/lus/flare/projects/S2Storm/s2storm'))
V15 = R / 'runs/bing/eval/v1.5'
V6, V6B = V15 / 'slides_v6', V15 / 'slides_v6b'
LW = V6B / 'work_A/land'
TB = V6B / 'work_A/tables'
T3.AI = ['ucs2s_v2b', 'ucs2s_plain', 'fuxi']
T3.EV = V6 / 'work_A/ev4'
SYS = ['ucs2s_v2b', 'ucs2s_plain', 'fuxi', 'ifs_rf']
CRPS_FIELDS = ['t2m', 'tp24', 'z500', 'u850', 'olr']
SEED = T3.SEED
MAPN = {'land': 'global', 'land_tropics': 'tropics'}          # table region names used by the figure code
MASKS_ALL = ['all', 'land_pkg', 'ocean_pkg', 'land', 'land_tropics']


def load_npz(sy, f):
    kind = 'full' if f in ('t2m', 'tp24') else 'crps'
    return np.load(LW / f'{kind}_{sy}_{f}.npz')


def common_starts(f):
    S, common = T3.load(f)
    return S, common


def sel(d, st, wn, key, mk):
    pos = {s: i for i, s in enumerate(d['starts'])}
    ix = np.array([pos[s] for s in st])
    wi = list(d['windows']).index(wn)
    mi = list(d['masks']).index(mk)
    a = d[key]
    return a[ix, wi, mi] if a.ndim == 3 else a[ix, wi, mi, :]


def tables():
    TB.mkdir(parents=True, exist_ok=True)
    sysrows, bssrows, paired = [], [], []
    for f in CRPS_FIELDS:
        S, common = common_starts(f)
        D = {sy: load_npz(sy, f) for sy in SYS if sy in S or sy == 'ifs_rf'}
        for wn in ('w34', 'w56'):
            st = T3.used_common(S, common, K.WK.index(wn))
            hv = T3.halves(st)
            for mk in MASKS_ALL:
                for sy, d in D.items():
                    c = sel(d, st, wn, 'crps', mk)
                    for ref in ('fixed', 'trend'):
                        cr = sel(d, st, wn, f'cc_{ref}', mk)

                        def stat(q, c=c, cr=cr):
                            return 1 - np.nansum(c[q]) / np.nansum(cr[q])
                        full, ci, _ = ST.boot_scalar(stat, len(st), 4, 1000, SEED)
                        sysrows.append(dict(system=sy, field=f, window=wn, region=mk, metric='crpss', reference=ref, value=full, ci_lo=ci[0], ci_hi=ci[1],
                                            v_half1=stat(hv[0]), v_half2=stat(hv[1]), n_starts=len(st), members=int(d['members']), first=st[0], last=st[-1]))
                        if f in ('t2m', 'tp24'):
                            a_ = sel(d, st, wn, f'rps_{ref}', mk)
                            cl = sel(d, st, wn, f'rpscl_{ref}', mk)
                            Dd = K.rpss_debias_D(int(d['members']))

                            def rst(q, a_=a_, cl=cl, Dd=Dd):
                                return 1 - np.nanmean(a_[q]) / (np.nanmean(cl[q]) + Dd)
                            full, ci, _ = ST.boot_scalar(rst, len(st), 4, 1000, SEED)
                            sysrows.append(dict(system=sy, field=f, window=wn, region=mk, metric='rpss', reference=ref, value=full, ci_lo=ci[0], ci_hi=ci[1],
                                                v_half1=rst(hv[0]), v_half2=rst(hv[1]), n_starts=len(st), members=int(d['members']), first=st[0], last=st[-1]))
                            M = int(d['members'])
                            bf_, bc_ = sel(d, st, wn, f'bs_f_{ref}', mk), sel(d, st, wn, f'bs_c_{ref}', mk)
                            for ei, ev in enumerate(EX.EVENTS):
                                bf, bc = bf_[:, ei], bc_[:, ei]
                                ok = np.flatnonzero(np.isfinite(bf) & np.isfinite(bc))

                                def bst(q, bf=bf, bc=bc, ok=ok, M=M):
                                    return EX.bss_d(bf[ok][q], bc[ok][q], M)
                                full, ci, _ = ST.boot_scalar(bst, ok.size, 4, 1000, SEED)
                                bssrows.append(dict(system=sy, field=f, window=wn, reference=ref, region=mk, event=ev, bss_d=full, ci_lo=ci[0], ci_hi=ci[1],
                                                    n_starts=ok.size, members=M))
            # paired fixed - other, CRPSS trend, land masks
            for mk in ('land', 'land_tropics'):
                A = sel(D['ucs2s_v2b'], st, wn, 'crps', mk), sel(D['ucs2s_v2b'], st, wn, 'cc_trend', mk)
                for b in ('ucs2s_plain', 'fuxi', 'ifs_rf'):
                    B = sel(D[b], st, wn, 'crps', mk), sel(D[b], st, wn, 'cc_trend', mk)

                    def dstat(q, A=A, B=B):
                        return (1 - np.nansum(A[0][q]) / np.nansum(A[1][q])) - (1 - np.nansum(B[0][q]) / np.nansum(B[1][q]))
                    full, ci, _ = ST.boot_scalar(dstat, len(st), 4, 1000, 20261111)
                    h1, h2 = dstat(hv[0]), dstat(hv[1])
                    ex = ci[0] > 0 or ci[1] < 0
                    g = 'robust' if ex and np.sign(h1) == np.sign(full) and np.sign(h2) == np.sign(full) else ('suggestive' if ex else 'noise')
                    paired.append(dict(a='ucs2s_v2b', b=b, field=f, window=wn, region=mk, diff=full, ci_lo=ci[0], ci_hi=ci[1], half1=h1, half2=h2, grade=g, n_starts=len(st)))
        print('tables', f, flush=True)
    SC.write_csv(sysrows, TB / 'system_land_all.csv')
    SC.write_csv(bssrows, TB / 'bss_land_all.csv')
    SC.write_csv(paired, TB / 'paired_land_crpss.csv')
    # figure-code view: region land -> 'global', land_tropics -> 'tropics'
    SC.write_csv([dict(r, region=MAPN[r['region']]) for r in sysrows if r['region'] in MAPN], TB / 'system_common_4s.csv')
    SC.write_csv([dict(r, region=MAPN[r['region']]) for r in bssrows if r['region'] in MAPN], TB / 'bss_common_4s.csv')


def paired403():
    """fixed - old and fixed - FuXi on the pair's own common starts (403), package grade rule: CI excludes 0 and same sign in 2019-24 and 2025-26.
    IFS rows of paired_land_crpss.csv (halves 2019-21 / 2022-24 on the 307/185 common starts) are kept."""
    rows = [r for r in csv.DictReader(open(TB / 'paired_land_crpss.csv')) if r['b'] == 'ifs_rf']
    for f in CRPS_FIELDS:
        DA = load_npz('ucs2s_v2b', f)
        for b in ('ucs2s_plain', 'fuxi'):
            DB = load_npz(b, f)
            for wn in ('w34', 'w56'):
                wi = list(DA['windows']).index(wn)
                pa = {s: i for i, s in enumerate(DA['starts'])}
                pb = {s: i for i, s in enumerate(DB['starts'])}
                st = sorted(s for s in set(pa) & set(pb) if DA['used'][pa[s], wi] and DB['used'][pb[s], wi])
                yr = np.array([int(s[:4]) for s in st])
                hv = [np.flatnonzero(yr <= 2024), np.flatnonzero(yr >= 2025)]
                for mk in ('land', 'land_tropics'):
                    A = sel(DA, st, wn, 'crps', mk), sel(DA, st, wn, 'cc_trend', mk)
                    B = sel(DB, st, wn, 'crps', mk), sel(DB, st, wn, 'cc_trend', mk)

                    def dstat(q, A=A, B=B):
                        return (1 - np.nansum(A[0][q]) / np.nansum(A[1][q])) - (1 - np.nansum(B[0][q]) / np.nansum(B[1][q]))
                    full, ci, _ = ST.boot_scalar(dstat, len(st), 4, 1000, 20261111)
                    h1, h2 = dstat(hv[0]), dstat(hv[1])
                    ex = ci[0] > 0 or ci[1] < 0
                    g = 'robust' if ex and np.sign(h1) == np.sign(full) and np.sign(h2) == np.sign(full) else ('suggestive' if ex else 'noise')
                    rows.append(dict(a='ucs2s_v2b', b=b, field=f, window=wn, region=mk, diff=full, ci_lo=ci[0], ci_hi=ci[1], half1=h1, half2=h2, grade=g, n_starts=len(st)))
    SC.write_csv(rows, TB / 'paired_land_crpss.csv')
    for r in rows:
        if r['b'] != 'ifs_rf' and r['window'] == 'w34' and r['field'] in ('t2m', 'z500'):
            print(r['b'], r['field'], r['region'], r['n_starts'], round(100 * float(r['diff']), 2), r['grade'])


def check():
    """blocking checks: (1) mask 'all' reproduces the v6 four-system tables; (2) land_pkg + ocean_pkg = all (area-weighted) per start."""
    rd = lambda p: list(csv.DictReader(open(p)))  # noqa: E731
    out = []
    a = rd(TB / 'system_land_all.csv')
    b = {(r['system'], r['field'], r['window'], r['region'], r['metric'], r['reference']): r for r in rd(V6 / 'work_A/tables_4s/system_common_4s.csv')}
    mx, n = 0, 0
    for r in a:
        if r['region'] != 'all' or r['field'] not in b_fields(b):
            continue
        k = (r['system'], r['field'], r['window'], 'global', r['metric'], r['reference'])
        if k in b:
            n += 1
            for c in ('value', 'ci_lo', 'ci_hi'):
                mx = max(mx, abs(float(r[c]) - float(b[k][c])))
    out.append(f'all-ones mask vs system_common_4s (global; crpss t2m/tp24/z500/u850/olr + rpss t2m/tp24; w34/w56; both refs): {n} rows, max |diff| {mx:.2e}')
    a2 = [r for r in rd(TB / 'bss_land_all.csv') if r['region'] == 'all']
    b2 = {(r['system'], r['field'], r['window'], r['reference'], r['region'], r['event']): r for r in rd(V6 / 'work_A/tables_4s/bss_common_4s.csv')}
    mx, n = 0, 0
    for r in a2:
        k = (r['system'], r['field'], r['window'], r['reference'], 'global', r['event'])
        if k in b2:
            n += 1
            for c in ('bss_d', 'ci_lo', 'ci_hi'):
                mx = max(mx, abs(float(r[c]) - float(b2[k][c])))
    out.append(f'all-ones mask vs bss_common_4s (global BSS): {n} rows, max |diff| {mx:.2e}')
    K.set_lsm(np.load(R / 'data/era5_bing_1p5/lsm.npy'))
    import bing_v4_land_masks as LM
    m, _, _ = LM.build()
    cw = K.cosw('g15')
    wl, wo = float((cw * m['land_pkg']).sum()), float((cw * m['ocean_pkg']).sum())
    wa = float((cw * m['all']).sum())
    out.append(f'weights: land_pkg {wl:.2f} + ocean_pkg {wo:.2f} = {wl + wo:.2f}; all {wa:.2f}')
    for sy in SYS:
        for f in CRPS_FIELDS:
            d = load_npz(sy, f)
            for key in [k for k in d.files if d[k].ndim in (3, 4) and k not in ('used',)]:
                x = d[key]
                mi = {k: i for i, k in enumerate(d['masks'])}
                comb = (wl * x[:, :, mi['land_pkg']] + wo * x[:, :, mi['ocean_pkg']]) / (wl + wo)
                ref = x[:, :, mi['all']]
                ok = np.isfinite(ref)
                dif = np.abs(comb - ref)[ok]
                out.append(f'land+ocean = global {sy} {f} {key}: max |diff| {dif.max() if dif.size else 0:.2e} (max |value| {np.abs(ref[ok]).max():.3g}, {ok.sum()} cells)')
    (V6B / 'blocking_test_A/check_report.md').write_text('\n'.join(out) + '\n')
    print('\n'.join(out[:6]))
    bad = [o for o in out if 'max |diff|' in o and float(o.split('max |diff| ')[1].split()[0]) > 1e-6]
    print('FAIL' if bad else 'ALL CHECKS PASS', len(bad))
    return 1 if bad else 0


def b_fields(b):
    return {k[1] for k in b}


def figs():
    import bing_slides_v6_A as V
    V2 = V.V2
    V.OUT = V6B
    V2.OUT = V6B
    tabs = {'system_common': list(csv.DictReader(open(TB / 'system_common_4s.csv'))), 'bss_common': list(csv.DictReader(open(TB / 'bss_common_4s.csv')))}
    V.T = lambda name: tabs[name]
    V2.RNAME['global'], V2.RNAME['tropics'] = 'global land', 'tropical land'
    # A09L: copy of fig_A09 without SST
    s = inspect.getsource(V.fig_A09)
    s = s.replace('def fig_A09', 'def fig_A09L')
    s = s.replace("flds = ['t2m', 'tp24', 'z500', 'sst', 'olr', 'u850']", "flds = ['t2m', 'tp24', 'z500', 'olr', 'u850']")
    s = s.replace("['t2m', 'rain', 'z500', 'SST', 'OLR', 'u850']", "['t2m', 'rain', 'z500', 'OLR', 'u850']")
    s = s.replace("fid, _ = fid_name('A09', win)", "fid = 'A09L_4s' + ('_w56' if win == 'w56' else '')")
    s = s.replace("'summary_crpss_w34_3systems' if BLOCK else 'summary_crpss'", "'land_summary_crpss'")
    s = s.replace("· globe: {tx('global')} · tropics: {tx('tropics')}", "· global land: {tx('global')} · tropical land (20°S–20°N): {tx('tropics')}")
    s = s.replace("SST: the same 307 starts, no IFS SST so the IFS slot is empty; ", "SST not shown (land); ")
    s = s.replace('left=0.115', 'left=0.16')
    exec(s, V.__dict__)
    s = inspect.getsource(V.fig_A04).replace('def fig_A04', 'def fig_A04L')
    s = s.replace("weeks {WL[win]}, globe, n = {n}", "weeks {WL[win]}, land, n = {n}")
    s = s.replace("f'rpss_bss_{win}_{FNAME[field]}' if BLOCK else f'rpss_bss_{FNAME[field]}'", "f'land_rpss_bss_{FNAME[field]}'")
    s = s.replace("global {FNAME[field]} tercile RPSS", "global-land {FNAME[field]} tercile RPSS")
    s = s.replace("weeks {WL[win]} globe, ref", "weeks {WL[win]} global land, ref")
    exec(s, V.__dict__)
    cap_mask = (' Land = ERA5 land fraction ≥ 0.5 on the 1.5° grid, without Antarctica (south of 60°S) and the Greenland ice sheet, cos-lat weights (mask: bing_v4_land_masks.py); '
                'per-start land means of the grid-point scores (same drift correction, edges and statistics as the v5 tables).')
    paired = list(csv.DictReader(open(TB / 'paired_land_crpss.csv')))
    for win in ('w34', 'w56'):
        V.fig_A09L(win)
        for fld, fid0 in (('t2m', 'A04La'), ('tp24', 'A04Lb')):
            V.fig_A04L(fld, fid0, win)
    # grades text for A09L from paired rows
    for win in ('w34', 'w56'):
        fid = 'A09L_4s' + ('_w56' if win == 'w56' else '')
        parts = []
        for mk, lab in (('land', 'global land'), ('land_tropics', 'tropical land')):
            for fld, nm in (('t2m', 't2m'), ('tp24', 'rainfall'), ('z500', 'z500'), ('olr', 'OLR'), ('u850', 'u850')):
                row = []
                for b, bl in (('ucs2s_plain', 'old'), ('fuxi', 'FuXi'), ('ifs_rf', 'IFS')):
                    r = [x for x in paired if x['field'] == fld and x['window'] == win and x['region'] == mk and x['b'] == b][0]
                    row.append(f"{bl} {100 * float(r['diff']):+.1f} {r['grade']}")
                parts.append(f'{lab} {nm} fixed − (' + ', '.join(row) + ')')
        V2.CAPTIONS[fid] += ' · paired fixed-inputs minus other (ΔCRPSS × 100, 307/185 common starts, grade = package rule: CI excludes 0 and same sign in both halves; fixed − old and fixed − FuXi on the own common starts of each pair (n = 403), halves 2019–24 / 2025–26; fixed − IFS on the 307/185 IFS-common starts, halves 2019–21 / 2022–24): ' + '; '.join(parts) + cap_mask + f' · `{TB}/system_common_4s.csv`, `{TB}/paired_land_crpss.csv`'
        V.NUMBERS.extend((fid, p_) for p_ in parts)
    for fid in list(V2.CAPTIONS):
        if fid.startswith('A04L'):
            V2.CAPTIONS[fid] += cap_mask + ' Grades are not computed for the RPSS/BSS differences (CIs on the bars only: exploratory).'
    lines = [f"- **{fid}** (`{Path(V2.CHECKS[fid]['file']).name}`): {t}" for fid, t in sorted(V2.CAPTIONS.items())]
    (V6B / 'captions_v6b_A.md').write_text('# v6b family A land versions: captions (land = lsm >= 0.5 without Antarctica and Greenland; four systems: fixed inputs, old inputs, FuXi-S2S, IFS reforecast 11 members)\n\n' + '\n'.join(lines) + '\n')
    nl = {}
    for sec, t in V.NUMBERS:
        nl.setdefault(sec, []).append(t)
    out = ['# numbers_v6b_A (land versions)\n']
    for sec in sorted(nl):
        out.append(f'\n## {sec}\n')
        out += [f'- {t}' for t in nl[sec]]
    (V6B / 'numbers_v6b_A.md').write_text('\n'.join(out) + '\n')
    bad = {k: v['errors'] for k, v in V2.CHECKS.items() if v['errors']}
    print(f'{len(V2.CHECKS) - len(bad)}/{len(V2.CHECKS)} figures pass', bad)


if __name__ == '__main__':
    {'tables': tables, 'check': check, 'figs': figs, 'paired403': paired403}[sys.argv[1]]()
