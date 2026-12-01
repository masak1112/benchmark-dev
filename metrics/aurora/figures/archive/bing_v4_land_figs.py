"""v4 land-only slide figures (A03_land, A03_land_spread_error, A04_land + CONUS variants), after the blocking checks.
    python figures/archive/bing_v4_land_figs.py [checks|tables|figs|all]
Inputs: slides_v4/land/work/*.npz (bing_v4_land_compute.py). Same scoring as v3/v4: common starts of ifs_rf, UC-S2S plain and FuXi
(307, OLR 185), moving-block bootstrap (block 4, 1,000 draws, seed 20261113), grades with halves 2019-21 / 2022-24."""
import sys as _sys, pathlib as _pl
_A = next(q for q in _pl.Path(__file__).resolve().parents if (q / 'aurora_eval').is_dir())
_sys.path[:0] = [str(_A)] + [str(_A / d) for d in ('scripts', 'figures', 'figures/earlier_sets', 'figures/archive')]
import csv
import json
import sys
from pathlib import Path

import numpy as np  # noqa: E402

import bing_slides_v3_A_tables as T  # noqa: E402   (used with the v4 system list)
import bing_slides_v4_A as A4  # noqa: E402
import bing_v4_land_masks as LM  # noqa: E402
from aurora_eval.bing_eval import core as K  # noqa: E402
from aurora_eval.bing_eval import extremes as EX  # noqa: E402
from aurora_eval.bing_eval import stats as ST  # noqa: E402

V2 = A4.V2
R = LM.R
LD = R / 'runs/bing/eval/v1.5/slides_v4/land'
WK = LD / 'work'
V2.OUT = LD
T.AI = ['ucs2s_plain', 'fuxi']
SYS = ['ucs2s_plain', 'fuxi', 'ifs_rf']
SEED = 20261113
IW = K.WK.index('w34')
MASKS, _, _ = LM.build()
RN = list(MASKS)
FIELDS = ['t2m', 'tp24', 'z500', 'u850', 'olr']
FN = {'t2m': 't2m', 'tp24': 'rain', 'z500': 'z500', 'u850': 'u850', 'olr': 'OLR'}
V4 = R / 'runs/bing/eval/v1.5/slides_v4/tables_A'
K.set_lsm(np.load(R / 'data/era5_bing_1p5/lsm.npy'))


def log(*a):
    print(*a, flush=True)


_C = {}


def crps_npz(sy, f):
    if (sy, f) not in _C:
        _C[(sy, f)] = dict(np.load(WK / f'crps_{sy}_{f}.npz'))
    return _C[(sy, f)]


def common_idx(f):
    """common starts used in w34 (same function as the v3/v4 tables) and the row index of each system's npz."""
    S, common = T.load(f)
    st = T.used_common(S, common, IW)
    idx = {}
    for sy in SYS:
        d = crps_npz(sy, f) if f in FIELDS else None
        pos = {str(s): i for i, s in enumerate(d['starts'])}
        idx[sy] = np.array([pos[s] for s in st])
    return st, idx, S


def crpss_stat(c, cr, r):
    def stat(ix):
        return 1 - np.nansum(c[ix, r]) / np.nansum(cr[ix, r])
    return stat


def boot(stat, n):
    full, ci, _ = ST.boot_scalar(stat, n, 4, 1000, SEED)
    return full, ci


# ===================================================================== blocking checks
def checks():
    rep = {}
    sc = {(r['system'], r['field'], r['window'], r['region'], r['metric'], r['reference']): r for r in csv.DictReader(open(V4 / 'system_common.csv'))}
    lo = {(r['system'], r['field'], r['window'], r['region'], r['surface'], r['reference']): r for r in csv.DictReader(open(V4 / 'landocean_common.csv'))}
    ia, ib = RN.index('all'), RN.index('land_pkg')
    md_all = md_pkg = 0.0
    for f in FIELDS:
        st, idx, S = common_idx(f)
        for sy in SYS:
            d = crps_npz(sy, f)
            for ref in ('fixed', 'trend'):
                c, cr = d['crps'][idx[sy]], d[f'cc_{ref}'][idx[sy]]
                v, ci = boot(crpss_stat(c, cr, ia), len(st))
                row = sc[(sy, f, 'w34', 'global', 'crpss', ref)]
                md_all = max(md_all, abs(v - float(row['value'])), abs(ci[0] - float(row['ci_lo'])), abs(ci[1] - float(row['ci_hi'])))
                if f in ('t2m', 'tp24', 'z500'):
                    v, ci = boot(crpss_stat(c, cr, ib), len(st))
                    row = lo[(sy, f, 'w34', 'global', 'land', ref)]
                    md_pkg = max(md_pkg, abs(v - float(row['crpss'])), abs(ci[0] - float(row['ci_lo'])), abs(ci[1] - float(row['ci_hi'])))
    rep['crpss_all_ones_vs_system_common_maxabs'] = md_all
    rep['crpss_land_pkg_vs_landocean_common_maxabs'] = md_pkg
    assert md_all < 1e-6 and md_pkg < 1e-6, rep
    # land + ocean = global, per start, from the gridpoint fields
    worst = 0.0
    w = K.cosw('g15')
    rng = np.random.default_rng(1)
    for sy in SYS:
        for f in FIELDS:
            sd = T.EV / 'score' / sy / f'{f}_g15'
            c = np.load(sd / 'crps_dc.npy', mmap_mode='r')
            for i in rng.choice(c.shape[0], 20, replace=False):
                x = np.asarray(c[i, IW], np.float64)
                if not np.isfinite(x).any():
                    continue
                ok = np.isfinite(x)
                g = (np.where(ok, x, 0) * w).sum() / (ok * w).sum()
                num = sum((np.where(ok, x, 0) * w * MASKS[k]).sum() for k in ('land_pkg', 'ocean_pkg'))
                den = sum((ok * w * MASKS[k]).sum() for k in ('land_pkg', 'ocean_pkg'))
                worst = max(worst, abs(num / den - g) / abs(g))
    rep['land_plus_ocean_vs_global_crps_max_rel'] = worst
    assert worst < 1e-6, rep
    # spread / error with the all-ones mask vs rows_dc.csv (global, pooled, all)
    worst = 0.0
    for sy in SYS:
        for f in ('t2m', 'z500', 'tp24'):
            sd = T.EV / 'score' / sy / f'{f}_g15'
            M = int(json.loads((sd / 'done_dc.json').read_text())['members'])
            rows = [r for r in csv.DictReader(open(sd / 'rows_dc.csv')) if r['metric'] == 'ssr' and r['region'] == 'global' and r['period'] == 'pooled'
                    and r['season'] == 'all' and int(r['members']) == M]
            d = np.load(WK / f'spread_{sy}_{f}.npz')
            for j, wn in enumerate(['w1', 'w2', 'w3', 'w4', 'w5', 'w6', 'w34']):
                ssr = np.sqrt((M + 1) / M * d['mean_var'][j, ia]) / np.sqrt(d['mean_mse'][j, ia])
                ref = [float(r['value']) for r in rows if r['window'] == wn][0]
                worst = max(worst, abs(ssr - ref) / ref)
    rep['spread_error_all_ones_vs_rows_dc_max_rel'] = worst
    assert worst < 2e-5, rep
    # members: RPS / Brier with the all-ones mask vs perstart_dc.nc / bss npz and the table values
    import xarray as xr
    bs = {(r['system'], r['field'], r['window'], r['reference'], r['region'], r['event']): r for r in csv.DictReader(open(V4 / 'bss_common.csv'))}
    wr = wb = wp = wq = 0.0
    for f in ('t2m', 'tp24'):
        st, idx, S = common_idx(f)
        for sy in SYS:
            m = np.load(WK / f'members_{sy}_{f}.npz')
            sd = T.EV / 'score' / sy / f'{f}_g15'
            ps = xr.open_dataset(sd / 'perstart_dc.nc')
            jg = list(ps.region.values).index('global')
            u = m['used']
            a = ps['rps_fixed_dc'].values[:, IW, jg].astype(np.float64)
            b_ = ps['rpscl_fixed_dc'].values[:, IW, jg].astype(np.float64)
            wr = max(wr, np.nanmax(np.abs(m['rps'][u, ia] - a[u]) / np.abs(a[u])), np.nanmax(np.abs(m['rpscl'][u, ia] - b_[u]) / np.abs(b_[u])))
            bz = np.load(V4.parent.parent / 'helperA/bss' / f'bss_{sy}_{f}.npz')
            jr = list(bz['regions']).index('global')
            for e, nm in enumerate(EX.EVENTS):
                for k in ('bs_f', 'bs_c'):
                    x = bz[f'{k}_fixed'][:, IW, jr, e]
                    y = m[f'{k}_{nm}'][:, ia]
                    okk = np.isfinite(x) & np.isfinite(y)
                    wb = max(wb, np.max(np.abs(x[okk] - y[okk]) / np.abs(x[okk])))
            # pooled numbers on the common starts vs the tables
            ix = np.array([{str(s): i for i, s in enumerate(m['starts'])}[s] for s in st])
            Mm = int(m['members'])
            D = K.rpss_debias_D(Mm)
            rp = 1 - np.nanmean(m['rps'][ix, ia]) / (np.nanmean(m['rpscl'][ix, ia]) + D)
            wp = max(wp, abs(rp - float(sc[(sy, f, 'w34', 'global', 'rpss', 'fixed')]['value'])))
            for e, nm in enumerate(EX.EVENTS):
                bf, bc = m[f'bs_f_{nm}'][ix, ia], m[f'bs_c_{nm}'][ix, ia]
                v = EX.bss_d(bf, bc, Mm)
                wq = max(wq, abs(v - float(bs[(sy, f, 'w34', 'fixed', 'global', nm)]['bss_d'])))
    rep['rps_all_ones_vs_perstart_max_rel'] = float(wr)
    rep['brier_all_ones_vs_bss_npz_max_rel'] = float(wb)
    rep['rpss_pooled_all_ones_vs_system_common_maxabs'] = float(wp)
    rep['bss_pooled_all_ones_vs_bss_common_maxabs'] = float(wq)
    assert wr < 1e-5 and wb < 1e-6 and wp < 1e-6 and wq < 1e-6, rep
    rep['passed'] = True
    (LD / 'checks.json').write_text(json.dumps(rep, indent=1))
    log(json.dumps(rep, indent=1))
    return rep


# ===================================================================== scores on land
def region_scores(reg):
    """list of dict rows for one region key: crpss (trend ref, + fixed), rpss/bss fixed, with CI; pair diffs with grades."""
    r = RN.index(reg)
    rows, pairs = [], []

    def add(kind, f, stat_by_sys, n, hv):
        vals = {}
        for sy in SYS:
            v, ci = boot(stat_by_sys[sy], n)
            vals[sy] = (v, ci)
            rows.append(dict(region=reg, kind=kind, field=f, system=sy, value=v, ci_lo=ci[0], ci_hi=ci[1], n_starts=n))
        for a, b in (('ucs2s_plain', 'ifs_rf'), ('ucs2s_plain', 'fuxi')):
            def sd(ix, a=a, b=b):
                return stat_by_sys[a](ix) - stat_by_sys[b](ix)
            full, ci = boot(sd, n)
            hm = [sd(h) for h in hv]
            pairs.append(dict(region=reg, kind=kind, field=f, a=a, b=b, diff=full, ci_lo=ci[0], ci_hi=ci[1], grade=ST.grade(ci, hm[0], hm[1]),
                              diff_half1=hm[0], diff_half2=hm[1], n_starts=n))
    for f in FIELDS:
        st, idx, S = common_idx(f)
        hv = T.halves(st)
        for ref in ('trend', 'fixed'):
            sb = {sy: crpss_stat(crps_npz(sy, f)['crps'][idx[sy]], crps_npz(sy, f)[f'cc_{ref}'][idx[sy]], r) for sy in SYS}
            add(f'crpss_{ref}', f, sb, len(st), hv)
    for f in ('t2m', 'tp24'):
        st, idx, S = common_idx(f)
        hv = T.halves(st)
        m = {sy: np.load(WK / f'members_{sy}_{f}.npz') for sy in SYS}
        ix = {sy: np.array([{str(s): i for i, s in enumerate(m[sy]['starts'])}[s] for s in st]) for sy in SYS}
        sb = {}
        for sy in SYS:
            D = K.rpss_debias_D(int(m[sy]['members']))
            rp, rc = m[sy]['rps'][ix[sy], r], m[sy]['rpscl'][ix[sy], r]
            sb[sy] = (lambda q, rp=rp, rc=rc, D=D: 1 - np.nanmean(rp[q]) / (np.nanmean(rc[q]) + D))
        add('rpss_fixed', f, sb, len(st), hv)
        for e, nm in enumerate(EX.EVENTS):
            sb = {}
            for sy in SYS:
                Mm = int(m[sy]['members'])
                bf, bc = m[sy][f'bs_f_{nm}'][ix[sy], r], m[sy][f'bs_c_{nm}'][ix[sy], r]
                ok = np.flatnonzero(np.isfinite(bf) & np.isfinite(bc))
                assert len(ok) == len(st), (sy, f, nm, len(ok), len(st))          # paired bootstrap needs identical start sets
                sb[sy] = (lambda q, bf=bf, bc=bc, ok=ok, Mm=Mm: EX.bss_d(bf[ok][q], bc[ok][q], Mm))
            # bootstrap over the finite starts only (same as bss_rows); n = number of finite starts
            n = len(st)
            add(f'bss_{nm}_fixed', f, {k: (lambda q, v=v, ix=None: v(q)) for k, v in sb.items()}, n, hv)
    return rows, pairs


def tables():
    allrows, allpairs = [], []
    for reg in ('land', 'land_tropics', 'land_conus', 'all', 'tropics_all'):
        if reg == 'tropics_all':
            continue
        rows, pairs = region_scores(reg)
        allrows += rows
        allpairs += pairs
        log('region', reg, len(rows), len(pairs))
    for nm, rr in (('land_scores.csv', allrows), ('land_pairs.csv', allpairs)):
        with open(LD / nm, 'w', newline='') as fh:
            w = csv.DictWriter(fh, fieldnames=list(rr[0]))
            w.writeheader()
            w.writerows(rr)
    return allrows, allpairs



# ===================================================================== figures
PLAIN, FUXI, IFS = A4.PLAIN, A4.FUXI, A4.IFS
SYSL = [PLAIN, FUXI, IFS]
FS_T, FS_L, FS_P = V2.FS_TICK, V2.FS_LABEL, V2.FS_PANEL
GREY = V2.GREY
CAPS = {}


def _save(f, fid, name):
    p = A4.save(f, fid, name)
    q = p.with_name(fid + '.png')
    p.replace(q)
    V2.CHECKS[fid]['file'] = str(q)
    return q


def load_tables():
    sc = list(csv.DictReader(open(LD / 'land_scores.csv')))
    pr = list(csv.DictReader(open(LD / 'land_pairs.csv')))
    return sc, pr


def get(sc, reg, kind, f, sy):
    r = [x for x in sc if x['region'] == reg and x['kind'] == kind and x['field'] == f and x['system'] == sy][0]
    return float(r['value']), float(r['ci_lo']), float(r['ci_hi']), int(r['n_starts'])


def getp(pr, reg, kind, f, a, b):
    r = [x for x in pr if x['region'] == reg and x['kind'] == kind and x['field'] == f and x['a'] == a and x['b'] == b][0]
    return float(r['diff']), float(r['ci_lo']), float(r['ci_hi']), r['grade']


def pairtxt(pr, reg, kind, f, nd=3):
    out = []
    for b, nm in (('ifs_rf', 'IFS'), ('fuxi', 'FuXi')):
        d, lo, hi, g = getp(pr, reg, kind, f, 'ucs2s_plain', b)
        out.append(f'UC-S2S − {nm} {d:+.{nd}f} ({lo:+.{nd}f}…{hi:+.{nd}f}) {g}')
    return ', '.join(out)


def bars(ax, xs, vals, color, w, lw=0.9):
    for x, (v, lo, hi) in zip(xs, vals):
        ax.bar(x, v, w * 0.92, color=color)
        ax.errorbar(x, v, [[v - lo], [hi - v]], color=GREY if color == '#000000' else 'k', lw=lw, capsize=1.5)


def fig_crpss(sc, pr, regs, fid, name, titles, xlab):
    p, f = A4.new_fig()
    n = len(regs)
    gs = f.add_gridspec(1, n, left=0.19, right=0.99, top=0.76, bottom=0.215, wspace=0.07)
    bw = 0.84 / len(SYSL)
    ax0 = None
    cap = []
    for j, reg in enumerate(regs):
        ax = f.add_subplot(gs[0, j], sharey=ax0)
        ax0 = ax0 or ax
        ax.axhline(0, color=GREY, lw=0.8)
        for k, s in enumerate(SYSL):
            xs = [i + (k - 1) * bw for i in range(len(FIELDS))]
            bars(ax, xs, [get(sc, reg, 'crpss_trend', fl, s.key)[:3] for fl in FIELDS], s.color, bw)
        ax.set_xticks(range(len(FIELDS)))
        ax.set_xticklabels([FN[x] for x in FIELDS])
        ax.set_title(titles[j], fontsize=FS_P)
        if n == 1:
            ax.set_xlabel(xlab, labelpad=1)
        if j == 0:
            ax.set_ylabel('CRPSS, weeks 3–4\n(0 = trend-adj. clim.)', linespacing=1.0)
        else:
            ax.tick_params(labelleft=False)
        ax.grid(axis='y', color='#e6e6e6', lw=0.6)
        cap.append(titles[j] + ': ' + '; '.join(
            f"{FN[fl]} " + ' / '.join(f"{get(sc, reg, 'crpss_trend', fl, s.key)[0]:.3f}" for s in SYSL) + f" ({pairtxt(pr, reg, 'crpss_trend', fl)})" for fl in FIELDS))
    if n == 2:
        f.supxlabel(xlab, fontsize=FS_L, x=0.55, y=0.005)
    A4._legend(f, SYSL, kind='patch')
    _save(f, fid, name)
    return cap


def fig_spread(regs_key, fid, name, title_suffix):
    import json as _j
    p, f = A4.new_fig()
    fields = [('t2m', 't2m'), ('z500', 'z500'), ('tp24', 'rainfall')]
    gs = f.add_gridspec(1, 3, left=0.145, right=0.985, top=0.74, bottom=0.215, wspace=0.1)
    ia = RN.index(regs_key)
    ax0 = None
    vals = {}
    for j, (fd, hdr) in enumerate(fields):
        ax = f.add_subplot(gs[0, j], sharey=ax0)
        ax0 = ax0 or ax
        for s in SYSL:
            d = np.load(WK / f'spread_{s.key}_{fd}.npz')
            M = int(d['members'])
            y = np.sqrt((M + 1) / M * d['mean_var'][:6, ia]) / np.sqrt(d['mean_mse'][:6, ia])
            ax.plot(range(1, 7), y, '-o', color=s.color, lw=1.8, ms=3.5)
            vals[(s.key, fd)] = (y, float(np.sqrt((M + 1) / M * d['mean_var'][6, ia]) / np.sqrt(d['mean_mse'][6, ia])))
        ax.axhline(1, color=GREY, lw=0.8, zorder=0)
        ax.set_title(hdr, fontsize=FS_P)
        ax.set_xticks(range(1, 7))
        ax.set_xlim(0.6, 6.4)
        ax.set_xlabel('lead (weeks)')
        if j > 0:
            ax.tick_params(labelleft=False)
    ax0.set_ylim(0, 1.12)
    ax0.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax0.set_ylabel('spread / error\n(1 = calibrated)', linespacing=1.0)
    A4._legend(f, SYSL, kind='line')
    _save(f, fid, name)
    return vals


def fig_a04(sc, pr, reg, fid, name, region_label):
    p, f = A4.new_fig()
    gs = f.add_gridspec(1, 2, left=0.165, right=0.985, top=0.76, bottom=0.265, wspace=0.09)
    bw = 0.84 / len(SYSL)
    cap = []
    ax0 = None
    for j, (fd, lo_w, hi_w, hdr) in enumerate((('t2m', 'cold', 'warm', 't2m'), ('tp24', 'dry', 'wet', 'rainfall'))):
        ax = f.add_subplot(gs[0, j], sharey=ax0)
        ax0 = ax0 or ax
        ax.axhline(0, color=GREY, lw=0.8)
        kinds = ['rpss_fixed', 'bss_lo_fixed', 'bss_hi_fixed']
        for k, s in enumerate(SYSL):
            xs = [1.2 * i + (k - 1) * bw for i in range(3)]
            bars(ax, xs, [get(sc, reg, kd, fd, s.key)[:3] for kd in kinds], s.color, bw, lw=1.0)
        ax.set_xticks([0, 1.2, 2.4])
        ax.set_xticklabels(['RPSS\nterciles', f'BSS\n{lo_w}\n10 %', f'BSS\n{hi_w}\n10 %'], linespacing=0.95)
        ax.set_title(f'{hdr}, vs 1991–2020 clim.', fontsize=FS_P)
        ax.set_xlabel(f'weeks 3–4, {region_label}, n = 307', labelpad=1, fontsize=FS_L)
        if j == 0:
            ax.set_ylabel('skill score\n(0 = climatology)', linespacing=1.0)
        else:
            ax.tick_params(labelleft=False)
        ax.grid(axis='y', color='#e6e6e6', lw=0.6)
        for kd, nm in zip(kinds, ('RPSS', f'BSS < 10th pct ({lo_w})', f'BSS > 90th pct ({hi_w})')):
            cap.append(f"{hdr} {nm}: " + ' / '.join(f"{get(sc, reg, kd, fd, s.key)[0]:.3f} ({get(sc, reg, kd, fd, s.key)[1]:.3f}…{get(sc, reg, kd, fd, s.key)[2]:.3f})"
                                                   for s in SYSL) + f" ({pairtxt(pr, reg, kd, fd)})")
    A4._legend(f, SYSL, kind='patch')
    _save(f, fid, name)
    return cap


def figs():
    sc, pr = load_tables()
    out = LD / 'captions_v4_land.md'
    L = []
    members = 'UC-S2S plain 30 members, FuXi-S2S 30 members, IFS reforecast 11 members (model version 2025)'
    note = ('land = ERA5 land-sea mask on the 1.5° grid, land fraction ≥ 0.5, Antarctica (south of 60°S) and the Greenland ice sheet excluded, scores '
            'masked per grid point then cos-lat area-averaged; same drift correction, common starts (n = 307, OLR 185), block bootstrap (block 4, '
            '1,000 draws) and grades as v4 (robust = CI excludes 0 and same sign in 2019–21 and 2022–24); exploratory')
    for suffix, regs, titles, fid_a, fid_s, fid_4, reglab in (
            ('', ('land', 'land_tropics'), ('land (global)', 'land (tropics 20°S–20°N)'), 'A03_land', 'A03_land_spread_error', 'A04_land', 'global land'),
            ('_conus', ('land_conus',), ('CONUS land',), 'A03_land_conus', 'A03_land_spread_error_conus', 'A04_land_conus', 'CONUS land')):
        xl = 'field; land only, n = 307 (OLR 185)' if not suffix else 'field; CONUS land only, n = 307 (OLR 185)'
        cap = fig_crpss(sc, pr, regs, fid_a, 'crpss_w34_land' + suffix, titles, xl)
        L.append(f"- **{fid_a}** (`{fid_a}.png`): weeks 3–4 CRPSS vs trend-adjusted climatology over land, UC-S2S / FuXi-S2S / IFS reforecast; bars = 95 % CI; "
                 f"{'; '.join(cap)} · {members}; {note} · `{LD}/land_scores.csv`, `{LD}/land_pairs.csv`")
        sv = fig_spread(regs[0], fid_s, 'spread_error_land' + suffix, '')
        g = lambda fd, i: ' / '.join(f'{sv[(s.key, fd)][0][i]:.2f}' for s in SYSL)
        g34 = lambda fd: ' / '.join(f'{sv[(s.key, fd)][1]:.2f}' for s in SYSL)
        L.append(f"- **{fid_s}** (`{fid_s}.png`): spread/error ratio by lead week over {'CONUS ' if suffix else ''}land (drift-corrected ensemble mean, "
                 f"sqrt((M+1)/M · mean variance) / RMSE, 1 = calibrated), UC-S2S / FuXi-S2S / IFS reforecast: week 1 t2m {g('t2m', 0)}, z500 {g('z500', 0)}, "
                 f"rainfall {g('tp24', 0)}; weeks 3–4 t2m {g34('t2m')}, z500 {g34('z500')}, rainfall {g34('tp24')} · each system pooled over its own scored starts "
                 f"(UC-S2S 403, FuXi 404, IFS 307; as B06a), variance rebuilt from the saved pooled spread/error maps (all-ones mask reproduces B06a rows); {members}; "
                 f"{note.split(';')[0]}; no grades (descriptive) · `{LD}/work/spread_*.npz`")
        cap4 = fig_a04(sc, pr, regs[0], fid_4, 'rpss_bss_w34_land' + suffix, 'CONUS' if suffix else 'land')
        L.append(f"- **{fid_4}** (`{fid_4}.png`): weeks 3–4 {'CONUS' if suffix else 'global'} land tercile RPSS and 10th/90th-percentile BSS vs 1991–2020 climatology "
                 f"(Weigel-debiased, drift-corrected, 95 % CI), UC-S2S / FuXi-S2S / IFS reforecast (CI): {'; '.join(cap4)} · {members}; {note}; event edges = q10/q90 of "
                 f"each system's ERA5 reference ensemble as in A04 · `{LD}/land_scores.csv`, `{LD}/land_pairs.csv`")
    out.write_text('# Land-only figures v4 (A03_land, A03_land_spread_error, A04_land; CONUS variants)\n\n' + '\n'.join(L) + '\n')
    log('captions ->', out)
    import json as _j
    (LD / 'checks_land_figs.json').write_text(_j.dumps(V2.CHECKS, indent=1))


if __name__ == '__main__':
    what = sys.argv[1] if len(sys.argv) > 1 else 'all'
    if what in ('checks', 'all'):
        checks()
    if what in ('tables', 'all'):
        tables()
    if what in ('figs', 'all'):
        figs()
