"""Modes of variability for the 2025-26 period: MJO / RMM (COR and RMSE by lead, skill days) and NAO / PNA / AO / SAM (weekly indices), from the per-start
files of the 2019-26 modes runs (runs/bing/eval/modes[/v2b]/{mjo,tele}/perstart_*.nc; no forecast field is read again).

    python scripts/bing_period_modes.py --out DIR [--first 2025-01-01 --last 2026-09-21 --draws 1000]

What differs from the 2019-26 scores: only the starts of the period enter, so the lead-dependent drift correction (leave-one-year-out, starts within +-30 days of
calendar date, ``bing_modes.loyo_bias``) trains on 2025 <-> 2026. Systems and members: ucs2s_v2b, ucs2s_plain, fuxi (30 members: RMM ensemble means of 30 members and of
10 random 11-member draws, rng 11), ifs_rt (IFS real time: first 11 members for the RMM ensemble mean; indices from the first 30 of 101 members, as in the earlier pass).
RMM: EOFs / normalisation 1979-2018 (``aurora_eval.bing_modes``), identical for all systems. MJO skill day = first lead with COR < 0.5 (linear interpolation);
confidence intervals = moving-block bootstrap over starts (block 4, ``--draws`` draws, seed 1, 95 % percentile). Writes mjo_by_lead_2025_26.csv,
mjo_skill_days_2025_26.csv, tele_scores_2025_26.csv.
"""
from __future__ import annotations
import sys as _sys, pathlib as _pl
_A = next(q for q in _pl.Path(__file__).resolve().parents if (q / 'aurora_eval').is_dir())
_sys.path[:0] = [str(_A)] + [str(_A / d) for d in ('scripts', 'figures', 'figures/earlier_sets', 'figures/archive')]

import argparse
import csv
import os
from datetime import date
from pathlib import Path

import numpy as np

from aurora_eval import bing_modes as BM
from aurora_eval.bing_eval import stats as ST

ROOT = Path(os.environ.get('AURORA_ROOT', '/lus/flare/projects/S2Storm/s2storm'))
MODES = ROOT / 'runs' / 'bing' / 'eval' / 'modes'
SYSTEMS = {  # key: (label, mjo file, tele file)
    'ucs2s_v2b': ('UC-S2S fixed inputs', MODES / 'v2b/mjo/perstart_mjo_full_ucs2s_v2b.nc', MODES / 'v2b/tele/perstart_tele_ucs2s_v2b.nc'),
    'ucs2s_plain': ('UC-S2S old inputs', MODES / 'mjo/perstart_mjo_full_ucs2s_plain.nc', MODES / 'tele/perstart_tele_ucs2s_plain.nc'),
    'fuxi': ('FuXi-S2S', MODES / 'mjo/perstart_mjo_full_fuxi.nc', MODES / 'tele/perstart_tele_fuxi.nc'),
    'ifs_rt': ('IFS real-time ENS (101 members; RMM from 11), raw only (no 2026 start: LOYO impossible)', MODES / 'mjo/perstart_mjo_full_ifs_rt__ifs_rt.nc', MODES / 'tele/perstart_tele_ifs_rt__ifs_rt.nc'),
    'ifs_rt_rf': ('IFS real-time ENS, drift of the 2019-24 reforecasts', MODES / 'mjo/perstart_mjo_full_ifs_rt__ifs_rt.nc', MODES / 'tele/perstart_tele_ifs_rt__ifs_rt.nc'),
}
RF = {'mjo': MODES / 'mjo/perstart_mjo_full_ifs_rf__ifs_rf.nc', 'tele': MODES / 'tele/perstart_tele_ifs_rf__ifs_rf.nc'}


def ext_bias(err_rf, starts_rf, starts, window=30):
    """mean error of the reforecast ensemble mean (err_rf [S_rf, ...]) over its starts within +-window days of calendar date of each target start -> [S, ...]."""
    from aurora_eval.biascorr import _doy_dist
    out = np.full((len(starts),) + err_rf.shape[1:], np.nan)
    for i, s in enumerate(starts):
        ix = [j for j, t in enumerate(starts_rf) if t.year != s.year and _doy_dist(s, t) <= window]
        if ix:
            out[i] = np.nanmean(err_rf[ix], 0)
    return out
INDICES = ['nao', 'pna', 'ao', 'sam']


def read_starts(ds):
    import netCDF4 as nc
    t = nc.num2date(ds['start'][:], ds['start'].units)
    return [date(x.year, x.month, x.day) for x in t]


def write_csv(rows, path):
    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(path, 'w', newline='') as fo:
        w = csv.DictWriter(fo, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: (f'{v:.6g}' if isinstance(v, float) else v) for k, v in r.items()})


def mjo_rows(first, last, draws, systems=None, subset=None, nmem=None, block=4, period='2025-26'):
    """systems: dict like SYSTEMS (default SYSTEMS); subset: set of start dates kept; nmem: first nmem members; block: bootstrap block; period: label kept
    ('all' = every selected start)."""
    import netCDF4 as nc
    out_lead, out_sd = [], []
    for key, (label, fmjo, _) in (systems or SYSTEMS).items():
        ds = nc.Dataset(fmjo)
        ds.set_auto_mask(False)
        st = read_starts(ds)
        sel = np.array([first <= d <= last and (subset is None or d in subset) for d in st])
        stp = [d for d, s in zip(st, sel) if s]
        F = np.asarray(ds['rmm_members_raw'][:], np.float64)[sel]
        if nmem:
            F = F[:, :nmem]
        O = np.asarray(ds['rmm_obs'][:], np.float64)[sel]
        init = np.asarray(ds['rmm_init_obs'][:], np.float64)[sel]
        ext = key == 'ifs_rt_rf'
        if ext:                                                    # drift of the 2019-24 reforecasts (operational practice); scores of the corrected members are the 'raw' rows
            dr = nc.Dataset(RF['mjo'])
            dr.set_auto_mask(False)
            str_ = read_starts(dr)
            err = np.asarray(dr['rmm_members_raw'][:], np.float64).mean(1) - np.asarray(dr['rmm_obs'][:], np.float64)
            F = F - ext_bias(err, str_, stp)[:, None]
        rows, per = BM.mjo_scores(F, O, stp, init, label)
        if ext:
            rows = [dict(r, correction='dc') for r in rows if r['correction'] == 'raw']
            per['em11_dc'] = per['em11_raw']
        elif key == 'ifs_rt':
            rows = [r for r in rows if r['correction'] == 'raw']
        for r in rows:
            if r['period'] != period:
                continue
            r.update(system_key=key, index='full')
            (out_sd if r['lead'] == 'w34' else out_lead).append(r)
        if key == 'ifs_rt':
            continue
        # skill day with bootstrap CI (all starts and active starts), dc, 11-member draws averaged
        em = per['em11_dc']                                            # [D, S, 46, 2]
        amp0 = np.hypot(init[:, 0], init[:, 1])
        okS = np.isfinite(em[0]).all((1, 2)) & np.isfinite(O[:, 1:]).all((1, 2))         # starts with finite forecast and ERA5 at every lead
        for g, gm in (('all', okS), ('active', okS & (amp0 >= 1))):
            ix0 = np.flatnonzero(gm)
            if ix0.size < 8:
                continue
            idx = ST.mbb_indices(ix0.size, block, draws, seed=1)
            sds = []
            for b in idx:
                sel_b = ix0[b]
                cors = [[BM.bivar(e[sel_b, k], O[sel_b, k])[0] for k in range(1, BM.NLEAD)] for e in em[:3]]      # first 3 draws: bootstrap cost
                sds.append(BM.skill_day(np.nanmean(np.array(cors), 0), list(range(1, BM.NLEAD))))
            full = [[BM.bivar(e[ix0, k], O[ix0, k])[0] for k in range(1, BM.NLEAD)] for e in em]
            lo, hi = np.nanquantile(sds, [0.025, 0.975])
            out_sd.append(dict(system=label, system_key=key, group=g, correction='dc', members=11, period=period, n=int(ix0.size), lead_basis='skill day from the 11-member ensemble-mean COR averaged over 10 draws',
                               skill_day=BM.skill_day(np.nanmean(np.array(full), 0), list(range(1, BM.NLEAD))), ci_lo=float(lo), ci_hi=float(hi),
                               note=f'moving-block bootstrap over starts (block {block}, {draws} draws, seed 1), first 3 of 10 draws of the 11-member means per resample'))
        print('mjo', key, len(stp), 'starts', flush=True)
    return out_lead, out_sd


def tele_rows(first, last, draws, systems=None, subset=None, nmem=None, block=4, period='2025-26'):
    import netCDF4 as nc
    rows = []
    W = BM.WK
    for key, (label, _, ftele) in (systems or SYSTEMS).items():
        ds = nc.Dataset(ftele)
        ds.set_auto_mask(False)
        st = read_starts(ds)
        sel = np.array([first <= d <= last and (subset is None or d in subset) for d in st])
        stp = [d for d, s in zip(st, sel) if s]
        obs = np.asarray(ds['obs'][:], np.float64)[:, sel]                        # [index, S, W]
        mem = np.asarray(ds['members_raw'][:], np.float64)[:, sel]               # [index, S, M, W]
        if nmem:
            mem = mem[:, :, :nmem]
        crc = np.asarray(ds['crps_clim'][:], np.float64)[:, sel]
        M = mem.shape[2]
        names = [str(x) for x in ds['index'][:]] if ds['index'].dtype != 'O' else list(ds['index'][:])
        ext = key == 'ifs_rt_rf'
        if ext:
            dr = nc.Dataset(RF['tele'])
            dr.set_auto_mask(False)
            str_ = read_starts(dr)
            err_rf = np.asarray(dr['members_raw'][:], np.float64).mean(2) - np.asarray(dr['obs'][:], np.float64)       # [index, S_rf, W]
        for ik, k in enumerate(names):
            for corr in (('raw',) if key == 'ifs_rt' else ('dc',) if ext else ('raw', 'dc')):
                Fk = mem[ik]
                if ext:
                    Fk = Fk - ext_bias(err_rf[ik], str_, stp)[:, None]
                elif corr == 'dc':
                    Fk = Fk - BM.loyo_bias(Fk.mean(1) - obs[ik], stp)[:, None]
                em30 = Fk.mean(1)
                em11 = [Fk[:, ix].mean(1) for ix in BM.draws11(M)] if M > 11 else [em30]
                crps_f = np.stack([BM.fair_crps_1d(Fk[:, :, j], obs[ik][:, j]) for j in range(len(W))], 1)
                groups = {'all': np.ones(len(stp), bool), 'DJF': np.array([BM.season_of(d) == 'DJF' for d in stp])}
                for g, gm in groups.items():
                    for j, w in enumerate(W):
                        ok = gm & np.isfinite(obs[ik][:, j]) & np.isfinite(em30[:, j])
                        if ok.sum() < 5:
                            continue
                        ii = np.flatnonzero(ok)
                        bs = [BM.pearson(em30[ii[b], j], obs[ik][ii[b], j]) for b in ST.mbb_indices(ii.size, block, draws, seed=1)] if ii.size >= 8 else [np.nan]
                        lo, hi = np.nanquantile(bs, [0.025, 0.975]) if np.isfinite(bs).any() else (np.nan, np.nan)
                        rows.append(dict(system=label, system_key=key, index=k, correction=corr, period=period, group=g, window=w, n=int(ok.sum()),
                                         members=M, cor30=BM.pearson(em30[ok, j], obs[ik][ok, j]), cor30_ci_lo=float(lo), cor30_ci_hi=float(hi),
                                         cor11=float(np.nanmean([BM.pearson(e[ok, j], obs[ik][ok, j]) for e in em11])),
                                         rmse30=float(np.sqrt(np.nanmean((em30[ok, j] - obs[ik][ok, j]) ** 2))),
                                         spread30=float(np.sqrt(np.nanmean(Fk[ok, :, j].var(1, ddof=1)))),
                                         crps=float(np.nanmean(crps_f[ok, j])), crps_clim=float(np.nanmean(crc[ik][ok, j])),
                                         crpss=float(1 - np.nanmean(crps_f[ok, j]) / np.nanmean(crc[ik][ok, j]))))
        print('tele', key, len(stp), 'starts', flush=True)
    return rows


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--out', required=True)
    p.add_argument('--first', default='2025-01-01')
    p.add_argument('--last', default='2026-09-21')
    p.add_argument('--draws', type=int, default=1000)
    a = p.parse_args(argv)
    first, last = date.fromisoformat(a.first), date.fromisoformat(a.last)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    lead, sd = mjo_rows(first, last, a.draws)
    write_csv([r for r in lead if not (r['correction'] == 'dc' and r['n'] == 0)], out / 'mjo_by_lead_2025_26.csv')
    write_csv([r for r in sd if r.get('lead') == 'w34'], out / 'mjo_w34_summary_2025_26.csv')
    write_csv([r for r in sd if r.get('lead') != 'w34'], out / 'mjo_skill_days_2025_26.csv')
    write_csv(tele_rows(first, last, a.draws), out / 'tele_scores_2025_26.csv')


if __name__ == '__main__':
    main()
