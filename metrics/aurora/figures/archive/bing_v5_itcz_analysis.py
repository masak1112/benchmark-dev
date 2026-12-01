"""v5 copy of bing_itcz_analysis.py (baseline v2b): adds the system ucs2s_v2b and --systems (subset to analyse; default all old ones, as before).
Original docstring: Aurora ITCZ brief (exploratory, not pre-registered): tropical rainfall structure of the raw forecasts vs ERA5.

Input: ``bing_itcz_extract.py`` per-start ensemble means (30S-30N, 1.5 deg, lead days 0-45) + the ERA5 1.5-deg store sampled like each
system (UC-S2S / IFS: tp24 = 24 h ending 00 UTC of the label date, states 00 UTC; FuXi: daily means of the label date).
Definitions (boxes; lon in degrees east):
  * SI  southern-ITCZ (double-ITCZ) index = precipitation bias (forecast - ERA5) over the southeastern Pacific 30S-0, 150W-100W (210-260E)
        (Bellucci et al. 2010; Tian & Dong 2020 GRL "SIIP"); Atlantic analogue 20S-0, 35W-0 (325-360E) (Hirota et al. 2011 / Si et al.).
  * EQ  equatorial precipitation 5S-5N, 150W-90W (210-270E) and its bias; off-equatorial maxima: from the zonal-mean profile over the
        central-eastern Pacific (160E-90W = 160-270E), the latitude and amplitude of the maximum in 0-20N and in 20S-0.
  * SSTb cold-tongue SST bias 5S-5N, 150W-90W; U850b equatorial u850 bias, same box (negative = stronger easterly trades).
  * strip = EQ precipitation bias minus the mean bias of the two flanking bands 5-15N and 15-5S (same longitudes 210-270E): < 0 = an
        equatorial dry strip between wetter off-equatorial bands.
Lead windows for profiles: day 1, week 2 (days 8-14), weeks 3-4 (15-28), weeks 5-6 (29-42). Seasons by start month.
Mechanism clues: across starts, Pearson r of the weeks-3-4 strip / EQ bias with the day-1 tropical-ocean SST jump (lead 1 minus lead 0 SST bias,
20S-20N ocean), the weeks-3-4 cold-tongue SST bias and the weeks-3-4 u850 bias; 95 % CI from a moving-block bootstrap over starts.

    python scripts/bing_itcz_analysis.py --extract runs/bing/eval/itcz/extract --out runs/bing/eval/itcz --figs runs/bing/eval/v1.5/slides_itcz
"""
from __future__ import annotations
import sys as _sys, pathlib as _pl
_A = next(q for q in _pl.Path(__file__).resolve().parents if (q / 'aurora_eval').is_dir())
_sys.path[:0] = [str(_A)] + [str(_A / d) for d in ('scripts', 'figures', 'figures/earlier_sets', 'figures/archive')]

import os
import argparse
import csv
import json
import sys
from datetime import date, timedelta
from pathlib import Path

import numpy as np

from aurora_eval.bing_eval import data as D  # noqa: E402
from aurora_eval.bing_eval import stats as S  # noqa: E402
from aurora_eval.sci import palette as PAL  # noqa: E402

R = Path(os.environ.get('AURORA_ROOT', '/lus/flare/projects/S2Storm/s2storm'))
LAT = np.arange(-90.0, 90.1, 1.5)[40:81]
LON = np.arange(0.0, 360.0, 1.5)
NL = 46
SYSTEMS = [('ucs2s_sstanom', 'UC-S2S SST-anomaly', PAL.SSTANOM, 'day0'), ('ucs2s_plain', 'UC-S2S plain', PAL.OLD, 'day0'),
           ('fuxi', 'FuXi-S2S', PAL.FUXI, 'day'), ('ifs', 'IFS', PAL.IFS, 'day0'), ('ucs2s_v2b', 'UC-S2S v2b', PAL.CURRENT, 'day0')]
DEFAULT = ['ucs2s_sstanom', 'ucs2s_plain', 'fuxi', 'ifs']
SAMP = {'day0': {'tp24': 'prev', 'sst': '00z', 'u850': '00z'}, 'day': {'tp24': 'day', 'sst': 'day', 'u850': 'day'}}
WIN = {'day 1': (1, 1), 'week 2': (8, 14), 'weeks 3–4': (15, 28), 'weeks 5–6': (29, 42)}
SEAS = {'DJF': (12, 1, 2), 'MAM': (3, 4, 5), 'JJA': (6, 7, 8), 'SON': (9, 10, 11)}


def box(la0, la1, lo0, lo1):
    la = (LAT >= la0 - 1e-6) & (LAT <= la1 + 1e-6)
    lo = (LON >= lo0 - 1e-6) & (LON <= lo1 + 1e-6)
    return la[:, None] & lo[None, :]


BOX = {'SI_pac': box(-30, 0, 210, 260), 'SI_atl': box(-20, 0, 325, 359.9), 'EQ': box(-5, 5, 210, 270),
       'N_flank': box(5, 15, 210, 270), 'S_flank': box(-15, -5, 210, 270), 'trop_ocean': box(-20, 20, 0, 359.9)}
PAC_LON = (LON >= 160) & (LON <= 270)
ATL_LON = (LON >= 310) | (LON <= 10)
CW = np.cos(np.deg2rad(LAT))[:, None] * np.ones((1, LON.size))


def amean(x, m, sea=None):
    """area mean of [..., 41, 240] over mask m (cos-lat), NaN-aware; sea = boolean ocean mask to AND."""
    mm = m if sea is None else (m & sea)
    w = CW * mm
    ok = np.isfinite(x) & (w > 0)
    return np.where(ok, x, 0).__mul__(w).sum((-2, -1)) / np.where(ok, w, 0).sum((-2, -1))


class Era5Trop:
    def __init__(self):
        self.E = D.Era5(R / 'data/era5_bing_1p5')
        self.cache = {}

    def day(self, v, samp, d):
        k = (v, samp, d)
        if k not in self.cache:
            x = self.E.day(v, samp, d)
            sc = 1000.0 if v == 'tp24' else 1.0
            self.cache[k] = None if x is None else (np.asarray(x[40:81], np.float32) * sc)
        return self.cache[k]

    def series(self, v, samp, init):
        out = np.full((NL, 41, 240), np.nan, np.float32)
        for k in range(NL):
            x = self.day(v, samp, init + timedelta(days=k))
            if x is not None:
                out[k] = x
        return out


def load(ext: Path, name):
    """-> starts, {field: [S, 46, 41, 240]} (IFS = reforecast where it exists, else real time)."""
    files = {}
    subs = ['ifs_rf', 'ifs_rt'] if name == 'ifs' else [name]
    for sub in subs:
        for f in sorted((ext / sub).glob('*.npz')):
            files.setdefault(f.stem, (sub, f))
    st = sorted(files)
    out = {v: np.full((len(st), NL, 41, 240), np.nan, np.float32) for v in ('tp24', 'sst', 'u850')}
    prod = []
    for i, s in enumerate(st):
        sub, f = files[s]
        z = np.load(f)
        prod.append(sub)
        for v in out:
            if v in z.files:
                out[v][i] = z[v][:NL]
    return [date(int(s[:4]), int(s[4:6]), int(s[6:])) for s in st], out, prod


def lagged_r(x, y, n_draws=1000, block=4, seed=0):
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if x.size < 10:
        return np.nan, (np.nan, np.nan), int(x.size)
    r0 = float(np.corrcoef(x, y)[0, 1])
    idx = S.mbb_indices(x.size, block, n_draws, seed)
    d = np.array([np.corrcoef(x[i], y[i])[0, 1] for i in idx])
    return r0, S.ci_of(d, 0.95), int(x.size)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--extract', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--systems', nargs='+', default=DEFAULT)
    a = p.parse_args(argv)
    ext, out = Path(a.extract), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    lsm = np.load(R / 'data/era5_bing_1p5/lsm.npy')[40:81]
    sea = lsm < 0.5
    E5 = Era5Trop()
    prof_rows, idx_rows, mech_rows, meta = [], [], [], {}
    profiles = {}
    era_done = {}
    for key, lab, col, smp in [x for x in SYSTEMS if x[0] in a.systems]:
        st, F, prod = load(ext, key)
        if not st:
            continue
        S_ = len(st)
        O = {v: np.stack([E5.series(v, SAMP[smp][v], s) for s in st]) for v in F}
        F['sst'] = np.where(sea, F['sst'], np.nan)
        O['sst'] = np.where(sea, O['sst'], np.nan)
        B = {v: F[v] - O[v] for v in F}
        meta[key] = dict(label=lab, n_starts=S_, products={x: prod.count(x) for x in set(prod)}, first=str(st[0]), last=str(st[-1]),
                         has_sst=bool(np.isfinite(F['sst']).any()))
        seas = {sn: np.array([s.month in m for s in st]) for sn, m in SEAS.items()}
        seas['all'] = np.ones(S_, bool)
        # profiles (Pacific / Atlantic zonal means)
        for basin, lm in (('pacific', PAC_LON), ('atlantic', ATL_LON)):
            fz = np.nanmean(F['tp24'][..., lm], -1)          # [S, 46, 41]
            oz = np.nanmean(O['tp24'][..., lm], -1)
            for wn, (l0, l1) in WIN.items():
                fw, ow = np.nanmean(fz[:, l0:l1 + 1], 1), np.nanmean(oz[:, l0:l1 + 1], 1)
                for sn, m in seas.items():
                    if m.sum() == 0:
                        continue
                    profiles[(key, basin, wn, sn)] = (np.nanmean(fw[m], 0), np.nanmean(ow[m], 0), int(m.sum()))
                    for j, la in enumerate(LAT):
                        prof_rows.append(dict(system=key, basin=basin, window=wn, season=sn, lat=la, forecast=float(np.nanmean(fw[m], 0)[j]),
                                              era5=float(np.nanmean(ow[m], 0)[j]), n_starts=int(m.sum())))
        # indices vs lead day (all starts and MAM)
        I = {'SI_pac': amean(B['tp24'], BOX['SI_pac']), 'SI_atl': amean(B['tp24'], BOX['SI_atl']),
             'EQ_bias': amean(B['tp24'], BOX['EQ']), 'EQ_fc': amean(F['tp24'], BOX['EQ']), 'EQ_era5': amean(O['tp24'], BOX['EQ']),
             'strip': amean(B['tp24'], BOX['EQ']) - 0.5 * (amean(B['tp24'], BOX['N_flank']) + amean(B['tp24'], BOX['S_flank'])),
             'SST_ct_bias': amean(B['sst'], BOX['EQ'], sea), 'U850_ct_bias': amean(B['u850'], BOX['EQ']),
             'SST_trop_bias': amean(B['sst'], BOX['trop_ocean'], sea)}                       # each [S, 46]
        pz = np.nanmean(F['tp24'][..., PAC_LON], -1)
        oz = np.nanmean(O['tp24'][..., PAC_LON], -1)
        nh, sh = (LAT >= 0) & (LAT <= 20), (LAT >= -20) & (LAT <= 0)
        for nm, z in (('fc', pz), ('era5', oz)):
            zm = np.nanmean(z, 0)                                                            # [46, 41] all starts
            for hn, hm in (('N', nh), ('S', sh)):
                jj = np.where(hm)[0]
                k = np.nanargmax(np.where(np.isfinite(zm[:, jj]), zm[:, jj], -np.inf), 1)
                I[f'peak{hn}_lat_{nm}'] = LAT[jj][k]
                I[f'peak{hn}_amp_{nm}'] = zm[np.arange(NL), jj[k]]
        for sn in ('all', 'MAM'):
            m = seas[sn]
            for k in range(1, NL):
                row = dict(system=key, season=sn, lead=k, n_starts=int(m.sum()))
                for nm, v in I.items():
                    row[nm] = float(np.nanmean(v[m, k])) if v.ndim == 2 else (float(v[k]) if sn == 'all' else np.nan)
                idx_rows.append(row)
        # mechanism clues across starts
        w34 = slice(15, 29)
        strip34 = np.nanmean(I['strip'][:, w34], 1)
        eq34 = np.nanmean(I['EQ_bias'][:, w34], 1)
        jump = I['SST_trop_bias'][:, 1] - I['SST_trop_bias'][:, 0]
        sst34 = np.nanmean(I['SST_ct_bias'][:, w34], 1)
        u34 = np.nanmean(I['U850_ct_bias'][:, w34], 1)
        strip12 = np.nanmean(I['strip'][:, 1:3], 1)
        for yn, y in (('strip_w34', strip34), ('EQ_bias_w34', eq34)):
            for xn, x in (('SST_jump_day1', jump), ('SST_ct_bias_w34', sst34), ('U850_ct_bias_w34', u34), ('strip_day1-2', strip12)):
                r, ci, n = lagged_r(x, y)
                mech_rows.append(dict(system=key, y=yn, x=xn, r=r, ci_lo=ci[0], ci_hi=ci[1], n_starts=n,
                                      grade='CI excludes 0' if np.isfinite(ci[0]) and (ci[0] > 0 or ci[1] < 0) else 'CI includes 0'))
        np.savez(out / f'itcz_perstart_{key}.npz', starts=np.array([str(s) for s in st]), products=np.array(prod),
                 **{k: v for k, v in I.items() if v.ndim == 2})
        print(key, S_, meta[key], flush=True)
    for nm, rows in (('itcz_profiles.csv', prof_rows), ('itcz_indices_by_lead.csv', idx_rows), ('itcz_mechanism_r.csv', mech_rows)):
        with open(out / nm, 'w', newline='') as fo:
            w = csv.DictWriter(fo, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    (out / 'itcz_meta.json').write_text(json.dumps(meta, indent=1))
    print('wrote', out)


if __name__ == '__main__':
    main()
