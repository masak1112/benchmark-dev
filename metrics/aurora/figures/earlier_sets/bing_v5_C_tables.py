#!/usr/bin/env python
"""v4 copy of helperc_v3_tables.py (UC-S2S SST-anomaly dropped; systems plain / FuXi / IFS reforecast; outputs in slides_v4/tables_C/, v4_* names).
Original docstring: v3 (IFS) tables for the C figures: the helper-C C01 / C01b / C02 / C04 statistics recomputed with the IFS reforecast, paired on the
starts common to all systems, at the matched ensemble size of 11 members for every system (plan section 2, IFS brief task 3).
    python figures/earlier_sets/helperc_v3_tables.py [mjo] [hov] [tele]
Systems: SYSTEMS below (append-only). IFS = 'ifs_rf' (IFS reforecasts 2019-24, model version 2025, 11 members; modes 55c0608).
  - AI systems: ensemble mean of 11 members = the modes package's ``rmm_em11_dc`` (10 random 11-member draws, rng 11); COR curves are
    averaged over the 10 draws before the skill day is read off (IFS: its single 11-member mean). Members (amplitude / phase / propagation):
    members 0-10 of every system.
  - Starts: common to all systems; MJO with the full RMM (OLR + u850 + u200) only where the IFS reforecast has OLR (ttr): 185 starts.
  - Grades: block bootstrap over starts in date order (blocks of 4, 1000 draws, the same draws for every system -> paired), robust = CI
    excludes 0 and same sign in both halves; all starts are 2019-24, so the halves are the **first / second half of the common starts in
    date order** (not 2019-24 / 2025-26).
  - ERA5 per system sampling as the modes package (UC-S2S and IFS: 00 UTC states / 24 h fluxes ending 00 UTC; FuXi: daily means).
Inputs: runs/bing/eval/modes/{mjo,tele}/perstart_*, modes/extract/<system>/ (band_olr), modes/era5/{mjo_full,tele_patterns}.pkl.
Output: v1.5/helperC/v3/{mjo,hov,tele}/ (new files; v1.5 helper-C outputs are not touched)."""
import sys as _sys, pathlib as _pl
_A = next(q for q in _pl.Path(__file__).resolve().parents if (q / 'aurora_eval').is_dir())
_sys.path[:0] = [str(_A)] + [str(_A / d) for d in ('scripts', 'figures', 'figures/earlier_sets', 'figures/archive')]
import json
import os
import pickle
import sys
from pathlib import Path

import numpy as np

from aurora_eval import bing_helperc as HC  # noqa: E402
from aurora_eval import bing_modes as BM  # noqa: E402

import bing_v5_C_cfg as CFG  # noqa: E402
OUT = CFG.TABLES
NEW = CFG.NEW                                  # drawn as "UC-S2S" (ucs2s_v2b; blocking test: ucs2s_plain)
OLDNEW = os.environ.get('AURORA_OLDNEW') == '1'   # extra run: v2b, old plain, FuXi, IFS on the same starts (old-vs-new tables)
SYSTEMS = ([NEW, 'ucs2s_plain'] if OLDNEW else [NEW]) + ['fuxi', 'ifs_rf']
LABEL = dict(HC.LABEL, ifs_rf='IFS reforecast', ucs2s_v2b='UC-S2S v2b')
FILE = {'ifs_rf': 'ifs_rf__ifs_rf'}
NMEM = 11
LEADS = np.arange(1, 46)
GROUPS = ['all', 'DJF', 'MAM', 'JJA', 'SON', 'active', 'inactive', 'P8-1', 'P2-3', 'P4-5', 'P6-7']
PAIRS = [(NEW, 'ifs_rf'), ('fuxi', 'ifs_rf'), (NEW, 'fuxi')] + ([(NEW, 'ucs2s_plain'), ('ucs2s_plain', 'ifs_rf'), ('ucs2s_plain', 'fuxi')] if OLDNEW else [])


def halves(starts):
    """first / second half of the common starts in date order (the IFS-OLR starts are 2019-01..05, 2020-01..02, 2022-24, so a calendar
    split 2019-21 / 2022-24 would leave some groups empty)."""
    o = np.argsort(np.array([d.toordinal() for d in starts]), kind='stable')
    a = np.zeros(len(starts), bool)
    a[o[:len(starts) // 2]] = True
    return a, ~a


def load_mjo(s, index='full'):
    import xarray as xr
    ds = xr.open_dataset(CFG.mjo_file(FILE.get(s, s), index))
    out = dict(starts=HC.to_dates(ds.start.values), obs=ds.rmm_obs.values, init=ds.rmm_init_obs.values,
               dc=np.moveaxis(ds.rmm_em11_dc.values, 0, 1), raw=np.moveaxis(ds.rmm_em11_raw.values, 0, 1),      # [S, D, L, 2]
               members=ds.rmm_members_raw.values[:, :NMEM])
    ds.close()
    return out


def subset(d, starts):
    ix = {s: i for i, s in enumerate(d['starts'])}
    j = np.array([ix[s] for s in starts])
    return {k: (v[j] if isinstance(v, np.ndarray) else v) for k, v in d.items() if k != 'starts'} | {'starts': starts}


def mjo_common(index='full'):
    D = {s: load_mjo(s, index) for s in SYSTEMS}
    st = HC.common_starts([D[s]['starts'] for s in SYSTEMS])
    D = {s: subset(v, st) for s, v in D.items()}
    ok = np.ones(len(st), bool)
    for s in SYSTEMS:
        ok &= np.isfinite(D[s]['dc'][:, :, 1:]).all((1, 2, 3)) & np.isfinite(D[s]['obs'][:, 1:]).all((1, 2))
    st = [d for d, o in zip(st, ok) if o]
    return {s: subset(v, st) for s, v in D.items()}, st


def cor_mean(f, o):
    """f [S, D, L, 2] (D draws of the 11-member mean), o [S, L, 2] -> COR per lead averaged over draws."""
    return np.nanmean([HC.cor_curve(f[:, k], o) for k in range(f.shape[1])], 0)


def sd_of(f, o):
    return HC.skill_day(cor_mean(f[:, :, 1:], o[:, 1:]), LEADS)


def groups_of(starts, init):
    amp = np.hypot(init[:, 0], init[:, 1])
    ph = HC.rmm_phase(init[:, 0], init[:, 1])
    g = {'all': np.ones(len(starts), bool), 'active': amp >= 1, 'inactive': amp < 1}
    for s in HC.SEASONS:
        g[s] = np.array([HC.season_of(d) == s for d in starts])
    for p, (a, b) in {'P8-1': (8, 1), 'P2-3': (2, 3), 'P4-5': (4, 5), 'P6-7': (6, 7)}.items():
        g[p] = (amp >= 1) & np.isin(ph, [a, b])
    return g, amp, ph


# ---------------------------------------------------------------------------------------------------------- C01 / C01b
def mjo():
    out = OUT / 'mjo'
    out.mkdir(parents=True, exist_ok=True)
    D, starts = mjo_common('full')
    init = D[NEW]['init']
    G, amp, ph = groups_of(starts, init)
    hA, hB = halves(starts)
    rows, prs = [], []
    for g in GROUPS:
        sel = np.flatnonzero(G[g])
        n = len(sel)
        bidx = HC.mbb_indices(n, 4, 1000, seed=1)
        sd, dr, ha, hb = {}, {}, {}, {}
        for s in SYSTEMS:
            f, o = D[s]['dc'][sel], D[s]['obs'][sel]
            sd[s] = sd_of(f, o)
            dr[s] = np.array([sd_of(f[b], o[b]) for b in bidx])
            a_, b_ = hA[sel], hB[sel]
            ha[s] = sd_of(f[a_], o[a_]) if a_.sum() >= 5 else np.nan
            hb[s] = sd_of(f[b_], o[b_]) if b_.sum() >= 5 else np.nan
            lo, hi = HC.ci_of(dr[s])
            rows.append(dict(index='full', group=g, system=LABEL[s], n=n, members=NMEM, skill_day=sd[s], ci_lo=lo, ci_hi=hi,
                             skill_day_half1=ha[s], skill_day_half2=hb[s]))
        for a, b in PAIRS:
            ci = HC.ci_of(dr[a] - dr[b])
            ma, mb = ha[a] - ha[b], hb[a] - hb[b]
            prs.append(dict(index='full', group=g, pair=f'{LABEL[a]} - {LABEL[b]}', n=n, diff=sd[a] - sd[b], ci_lo=ci[0], ci_hi=ci[1],
                            diff_half1=ma, diff_half2=mb, grade=HC.grade(ci, ma, mb), label='exploratory'))
        print('mjo', g, n, {s: round(sd[s], 1) for s in SYSTEMS}, flush=True)
    HC.write_csv(rows, out / 'v5_skill_day_by_group.csv')
    HC.write_csv(prs, out / 'v5_skill_day_pairs.csv')
    # amplitude / phase error by lead (members 0-10 raw), active and all
    ae = []
    for g in ('all', 'active'):
        sel = np.flatnonzero(G[g])
        bidx = HC.mbb_indices(len(sel), 4, 1000, seed=3)
        for s in SYSTEMS:
            o, mem = D[s]['obs'][sel], D[s]['members'][sel]
            ampo = np.hypot(o[..., 0], o[..., 1])
            ampm = np.hypot(mem[..., 0], mem[..., 1]).mean(1)
            crossm = o[:, None, :, 0] * mem[..., 1] - o[:, None, :, 1] * mem[..., 0]
            pem = np.rad2deg(np.arctan2(crossm, (o[:, None] * mem).sum(-1))).mean(1)
            for k in range(1, 46):
                def st(b, k=k):
                    return [np.nanmean(ampm[b, k]) / np.nanmean(ampo[b, k]), np.nanmean(pem[b, k])]
                full = st(np.arange(len(sel)))
                d_ = np.array([st(b) for b in bidx])
                c0, c1 = HC.ci_of(d_[:, 0]), HC.ci_of(d_[:, 1])
                ae.append(dict(group=g, system=LABEL[s], lead=k, n=len(sel), members=NMEM, amp_ratio_members_raw=full[0], amp_ratio_lo=c0[0],
                               amp_ratio_hi=c0[1], phase_err_members_raw=full[1], phase_err_mem_lo=c1[0], phase_err_mem_hi=c1[1]))
    HC.write_csv(ae, out / 'v5_amp_phase_by_lead.csv')
    meta = dict(starts=len(starts), first=str(starts[0]), last=str(starts[-1]), n_groups={g: int(G[g].sum()) for g in GROUPS},
                members=NMEM, systems=SYSTEMS, halves='first / second half of the common starts (date order)', note=__doc__)
    (out / 'v5_mjo_meta.json').write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta['n_groups']))


# ---------------------------------------------------------------------------------------------------------- C02
def hov():
    import helperc_c02_hov as H2
    out = OUT / 'hov'
    out.mkdir(parents=True, exist_ok=True)
    ix = pickle.load(open(HC.MODES / 'era5' / 'mjo_full.pkl', 'rb'))
    D, starts = mjo_common('full')
    init = D[NEW]['init']
    G, amp, ph = groups_of(starts, init)
    S = len(starts)
    F, O = {}, {}
    for s in SYSTEMS:
        samp = BM.state_samp(BM.SAMPLING[s])
        F[s] = {v: np.full((S, BM.NLEAD, 240), np.nan) for v in ('olr', 'u850')}
        O[s] = {v: np.full((S, BM.NLEAD, 240), np.nan) for v in ('olr', 'u850')}
        for i, d in enumerate(starts):
            z = np.load(BM.extract_path(s, d))
            em = {v: z[f'band_{v}'][:NMEM].astype(np.float64).mean(0) for v in ('olr', 'u850')}
            a = H2.anom_em(ix, samp, d, em)
            o = H2.obs_anom(ix, samp, d)
            for v in a:
                F[s][v][i], O[s][v][i] = a[v], o[v]
        for v in ('olr', 'u850'):
            F[s][v] = F[s][v] - BM.loyo_bias(F[s][v] - O[s][v], starts)
        print(s, 'hov loaded', flush=True)
    lon = BM.LON15
    reg = (lon >= 40) & (lon <= 220)
    comp, rows = {}, []
    for g in ('P2-3', 'P4-5', 'P6-7', 'P8-1'):
        m = G[g]
        for v in ('olr', 'u850'):
            for s in SYSTEMS:
                fc = np.nanmean(F[s][v][m, :H2.NL], 0)
                oc = np.nanmean(O[s][v][m, :H2.NL], 0)
                comp[f'{g}_{v}_{s}'] = fc
                comp[f'{g}_{v}_era5_{BM.state_samp(BM.SAMPLING[s])}'] = oc
                for wk, (k0, k1) in {'w1': (1, 7), 'w2': (8, 14), 'w3': (15, 21), 'w4': (22, 28), 'w1-4': (1, 28)}.items():
                    x, y = fc[k0:k1 + 1][:, reg].ravel(), oc[k0:k1 + 1][:, reg].ravel()
                    rows.append(dict(group=g, field=v, system=LABEL[s], window=wk, n=int(m.sum()), members=NMEM,
                                     pattern_corr=float(np.corrcoef(x, y)[0, 1]), amp_ratio=float(np.sqrt((x ** 2).mean() / (y ** 2).mean()))))
    np.savez(out / 'v5_hov_composites.npz', lon=lon, leads=np.arange(H2.NL), **comp)
    HC.write_csv(rows, out / 'v5_hov_scores.csv')
    # phase speed (members 0-10, drift-corrected by the ensemble-mean LOYO bias) and MC crossing
    hA, hB = halves(starts)
    prow = []
    for s in SYSTEMS:
        d = D[s]
        bias = np.nanmean(d['raw'] - d['dc'], 1)
        mem = d['members'] - bias[:, None]
        o = d['obs']
        ang_o = np.unwrap(np.arctan2(o[:, :21, 1], o[:, :21, 0]), axis=1)
        ang_m = np.unwrap(np.arctan2(mem[:, :, :21, 1], mem[:, :, :21, 0]), axis=2)
        sp_o = np.rad2deg(ang_o[:, 20] - ang_o[:, 1]) / 19.0
        sp_m = np.rad2deg(ang_m[:, :, 20] - ang_m[:, :, 1]) / 19.0
        for g in ('active', 'P2-3', 'P4-5', 'P6-7', 'P8-1'):
            sel = np.flatnonzero(G[g])
            bidx = HC.mbb_indices(len(sel), 4, 1000, seed=5)
            st = lambda ii: np.nanmean(sp_m[ii]) - np.nanmean(sp_o[ii])  # noqa: E731
            dr = np.array([st(sel[b]) for b in bidx])
            ci = HC.ci_of(dr)
            prow.append(dict(system=LABEL[s], group=g, n=len(sel), members=NMEM, speed_obs_deg_per_day=float(np.nanmean(sp_o[sel])),
                             speed_members_deg_per_day=float(np.nanmean(sp_m[sel])), diff=float(st(sel)), ci_lo=ci[0], ci_hi=ci[1],
                             grade=HC.grade(ci, float(st(sel[hA[sel]])), float(st(sel[hB[sel]])))))
        m34 = G['active'] & np.isin(ph, [3, 4])
        sel = np.flatnonzero(m34)
        pho = HC.rmm_phase(o[sel, 1:21, 0], o[sel, 1:21, 1])
        cross_o = (np.isin(pho, [6, 7]) & (np.hypot(o[sel, 1:21, 0], o[sel, 1:21, 1]) >= 0.5)).any(1)
        phm = HC.rmm_phase(mem[sel, :, 1:21, 0], mem[sel, :, 1:21, 1])
        cross_m = (np.isin(phm, [6, 7]) & (np.hypot(mem[sel, :, 1:21, 0], mem[sel, :, 1:21, 1]) >= 0.5)).any(2).mean(1)
        bidx = HC.mbb_indices(len(sel), 4, 1000, seed=6)
        dr = np.array([cross_m[b].mean() - cross_o[b].mean() for b in bidx])
        a_, b_ = hA[sel], hB[sel]
        gr = HC.grade(HC.ci_of(dr), float(cross_m[a_].mean() - cross_o[a_].mean()), float(cross_m[b_].mean() - cross_o[b_].mean()))
        prow.append(dict(system=LABEL[s], group='MC crossing P3-4 -> P6-7 by day 20 (amp >= 0.5)', n=len(sel), members=NMEM,
                         speed_obs_deg_per_day=float(cross_o.mean()), speed_members_deg_per_day=float(cross_m.mean()),
                         diff=float(cross_m.mean() - cross_o.mean()), ci_lo=HC.ci_of(dr)[0], ci_hi=HC.ci_of(dr)[1], grade=gr))
    HC.write_csv(prow, out / 'v5_propagation.csv')
    (out / 'v5_hov_meta.json').write_text(json.dumps(dict(starts=S, groups={g: int(G[g].sum()) for g in ('P2-3', 'P4-5', 'P6-7', 'P8-1')},
                                                         members=NMEM, note='as helperc_c02_hov.py, 11-member means, common starts with '
                                                         'IFS reforecast OLR; MC-crossing row: speed columns hold fractions'), indent=1))
    print(json.dumps([r for r in prow if r['group'] == 'active'], default=str))


# ---------------------------------------------------------------------------------------------------------- C04
def tele():
    import xarray as xr
    import helperc_c04_tele as H4
    out = OUT / 'tele'
    out.mkdir(parents=True, exist_ok=True)
    TP = pickle.load(open(HC.MODES / 'era5' / 'tele_patterns.pkl', 'rb'))['TP']
    D = {}
    for s in SYSTEMS:
        ds = xr.open_dataset(CFG.tele_file(FILE.get(s, s)))
        win = [str(w) for w in ds.window.values]
        j = [win.index(w) for w in H4.WKS + ['w34']]
        # members 0-10 raw -> 11-member mean, drift-corrected here (LOYO +-30 d mean error of that mean over the system's own starts):
        # the modes package's members_dc / crps_dc are all NaN for ifs_rf (its 30-slot member axis holds 11 members), so the same
        # correction is applied to every system for consistency.
        st_ = HC.to_dates(ds.start.values)
        obs = np.moveaxis(ds.obs.values[:, :, j], 1, 0)                                     # [S, index, window]
        em = np.moveaxis(ds.members_raw.values[:, :, :NMEM][..., j].mean(2), 1, 0)
        em = em - BM.loyo_bias(em - obs, st_)
        D[s] = dict(starts=st_, obs=obs, em=em)
        ds.close()
    starts = HC.common_starts([D[s]['starts'] for s in SYSTEMS])
    D = {s: subset(v, starts) for s, v in D.items()}
    ok = np.ones(len(starts), bool)
    for s in SYSTEMS:
        ok &= np.isfinite(D[s]['em'][:, :, :6]).all((1, 2))
    starts = [d for d, o in zip(starts, ok) if o]
    D = {s: subset(v, starts) for s, v in D.items()}
    per = {'00z': H4.persistence(TP, starts, '00z')}
    groups = {'DJF': np.array([d.month in (12, 1, 2) for d in starts]), 'NDJFM': np.array([d.month in (11, 12, 1, 2, 3) for d in starts])}
    hA, hB = halves(starts)
    rows, prs = [], []
    nw = len(H4.WKS) + 1
    for g, gm in groups.items():
        sel = np.flatnonzero(gm)
        bidx = HC.mbb_indices(len(sel), 4, 1000, seed=7)
        for j, k in enumerate(H4.IDX):
            curves = {}
            for s in SYSTEMS + ['persistence_00z']:
                if s == 'persistence_00z':
                    f = np.repeat(per['00z'][j][:, None], nw, 1)
                    o = D[NEW]['obs'][:, j]
                else:
                    f, o = D[s]['em'][:, j], D[s]['obs'][:, j]

                def st(ii, f=f, o=o):
                    c = [H4.pcor(f[ii, w], o[ii, w]) for w in range(nw)]
                    return c + [H4.skill_day(c[:6])]
                full = np.array(st(sel))
                dr = np.array([st(sel[b]) for b in bidx])
                ha, hb = np.array(st(sel[hA[sel]])), np.array(st(sel[hB[sel]]))
                curves[s] = (full, dr, ha, hb)
                for w, wn in enumerate(H4.WKS + ['w34', 'skill_day']):
                    lo, hi = HC.ci_of(dr[:, w])
                    rows.append(dict(group=g, index=k, system=LABEL.get(s, s), window=wn, n=len(sel), members=NMEM, value=float(full[w]),
                                     ci_lo=lo, ci_hi=hi))
            for a, b in PAIRS + [(NEW, 'persistence_00z'), ('ifs_rf', 'persistence_00z')]:
                fa, da, haa, hba = curves[a]
                fb, db, hab, hbb = curves[b]
                for w, wn in enumerate(H4.WKS + ['w34']):
                    ci = HC.ci_of(da[:, w] - db[:, w])
                    ma, mb = haa[w] - hab[w], hba[w] - hbb[w]
                    prs.append(dict(group=g, index=k, pair=f'{LABEL.get(a, a)} - {LABEL.get(b, b)}', window=wn, n=len(sel), diff=float(fa[w] - fb[w]),
                                    ci_lo=ci[0], ci_hi=ci[1], diff_half1=ma, diff_half2=mb, grade=HC.grade(ci, ma, mb),
                                    label='exploratory' + ('; reference test failed' if k != 'sam' else '')))
    HC.write_csv(rows, out / 'v5_tele_cor.csv')
    HC.write_csv(prs, out / 'v5_tele_pairs.csv')
    (out / 'v5_tele_meta.json').write_text(json.dumps(dict(starts=len(starts), n_DJF=int(groups['DJF'].sum()), members=NMEM,
                                                          correction='11-member mean of members_raw minus its LOYO +-30 d mean error',
                                                          halves='first / second half of the common starts (date order)'), indent=1))
    print('tele done', len(starts), int(groups['DJF'].sum()))


# ---------------------------------------------------------------------------------------------------------- C03 / C03b
def waves():
    """band power ratios (days 1-45) and WK-filtered variance ratios by lead window, paired on the starts common to all systems
    (members 0-9 of every system; helperC/waves/<system>.npz from helperc_c03_waves.py); sub-band ratios from the mean spectra
    (all starts of each system, no CI)."""
    from aurora_eval import bing_waves as Wv
    out = OUT / 'waves'
    out.mkdir(parents=True, exist_ok=True)
    Z = {s: np.load(CFG.waves_file(s)) for s in SYSTEMS}
    st = {s: [str(x) for x in Z[s]['starts']] for s in SYSTEMS}
    common = sorted(set.intersection(*[set(v) for v in st.values()]))
    from datetime import date
    cd = [date.fromisoformat(x) for x in common]
    hA, hB = halves(cd)
    bidx = HC.mbb_indices(len(common), 4, 1000, seed=13)
    LW = {'days 1-15': (0, 15), 'days 16-30': (15, 30), 'days 31-45': (30, 45)}
    srows, frows, sub = [], [], []
    for s in SYSTEMS:
        j = np.array([st[s].index(x) for x in common])
        bands = [str(b) for b in Z[s]['bands']]
        for v in ('olr', 'u850'):
            for b in bands:
                pf, po = Z[s][f'bandpow_{v}_f_{b}'][j], Z[s][f'bandpow_{v}_o_{b}'][j]
                ok = np.isfinite(pf) & np.isfinite(po)
                f2 = lambda ii: np.nansum(pf[ii][ok[ii]]) / np.nansum(po[ii][ok[ii]])  # noqa: E731
                dr = np.array([f2(bb) for bb in bidx])
                lo, hi = HC.ci_of(dr)
                srows.append(dict(system=LABEL[s], field=v, band=b, spectral_power_ratio_d1_45=float(f2(np.arange(len(common)))), ci_lo=lo,
                                  ci_hi=hi, grade_vs_1=HC.grade((lo - 1, hi - 1), f2(np.flatnonzero(hA)) - 1, f2(np.flatnonzero(hB)) - 1),
                                  n=int(ok.sum()), members=10))
                F = Z[s][f'filt_{v}'][j, bands.index(b)]
                okf = Z[s][f'ok_{v}'][j]
                for wn, (a, c) in LW.items():
                    X = np.where(okf[:, None], F[:, :, a:c].sum(-1), np.nan)
                    f3 = lambda ii: np.nansum(X[ii, 0]) / np.nansum(X[ii, 1])  # noqa: E731
                    dr = np.array([f3(bb) for bb in bidx])
                    lo, hi = HC.ci_of(dr)
                    frows.append(dict(system=LABEL[s], field=v, band=b, window=wn, metric='var_ratio', value=float(f3(np.arange(len(common)))),
                                      ci_lo=lo, ci_hi=hi, grade_vs_1=HC.grade((lo - 1, hi - 1), f3(np.flatnonzero(hA)) - 1, f3(np.flatnonzero(hB)) - 1),
                                      n=int(okf.sum()), members=10))
        freq, ks = Z[s]['freq'], Z[s]['ks']
        Fq, K = np.meshgrid(freq, ks, indexing='ij')
        per = np.where(Fq > 0, 1 / np.where(Fq > 0, Fq, 1), np.inf)
        kc = Wv.disp_freq(np.where(K > 0, K, np.nan), 8.0, 'kelvin'), Wv.disp_freq(np.where(K > 0, K, np.nan), 90.0, 'kelvin')
        subs = {'periods < 3 d, |k| <= 15 (sym)': ('sym', (per < 3) & (np.abs(K) <= 15)),
                'Kelvin core: k 2-8, periods 4-10 d, h 8-90 m (sym)': ('sym', (K >= 2) & (K <= 8) & (per >= 4) & (per <= 10) & (Fq >= kc[0]) & (Fq <= kc[1]))}
        for v in ('olr', 'u850'):
            for nm, (comp, m) in subs.items():
                sub.append(dict(system=LABEL[s], field=v, subband=nm, power_ratio=float(Z[s][f'spec_{v}_f_{comp}'][m].sum() / Z[s][f'spec_{v}_o_{comp}'][m].sum()),
                                n_starts_mean_spectrum=int(Z[s][f'nspec_{v}'])))
    HC.write_csv(srows, out / 'v5_spectral_band_ratio.csv')
    HC.write_csv(frows, out / 'v5_filtered_by_lead.csv')
    HC.write_csv(sub, out / 'v5_spectral_subbands.csv')
    (out / 'v5_waves_meta.json').write_text(json.dumps(dict(common_starts=len(common), first=common[0], last=common[-1], members=10,
                                                           nspec={s: int(Z[s]['nspec_olr']) for s in SYSTEMS}), indent=1))
    print('waves', len(common))


if __name__ == '__main__':
    for a in (sys.argv[1:] or ['mjo', 'hov', 'tele']):
        globals()[a]()
