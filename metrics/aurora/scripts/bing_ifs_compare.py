"""Aurora IFS comparisons (brief 2026-11-13_aurora_bing-ifs, task 4; pre-registered secondary spec of report §2: "A and B each vs FuXi and
IFS, same quantities"): paired A - IFS on the starts both systems scored, drift-corrected, per field x region x window x reference.

Differences from ``stats.run_headline`` (needed because IFS is verified with its own ERA5 sampling, e.g. t2m daily mean vs UC-S2S 00 UTC):
  * CRPSS_A - CRPSS_B with **each system's own** reference CRPS (cc_<ref>_dc of its perstart file), i.e. (1 - sum cA / sum cRefA) -
    (1 - sum cB / sum cRefB); identical to the headline statistic when the two verifications are the same.
  * centred ACC with each system's own ERA5 (O) and reference climatology (C<ref>) of its verification directory.
  * ensemble-mean (ACC) at **11 members for every system** (AI members 0-10, IFS real time members 0-10, IFS reforecast all 11):
    em11_dc = em_dc + (mean of members 0-10 - mean of all members), raw member window means from the reduce files (the drift correction
    removes the same per-start bias from every member). ``--acc_members all`` uses em_dc (all members) instead (second row).
  * fair CRPS from all members of each system (perstart crps_dc).
B systems: ifs_rf (reforecasts 2019-24), ifs_rt (real time 2025-26) and ifs_comb (per start: reforecast before 2025, real time after;
pooled with the product-change caveat; the 6 ECDS gap Mondays 2019-24 = system ifs_rtgap). Grades: CI of the pooled difference excludes 0 and the two halves agree in sign; halves = 2019-21 /
2022-24 for ifs_rf, 2025 / 2026 for ifs_rt, 2019-24 / 2025-26 for ifs_comb. Moving-block bootstrap over starts in date order (block 4,
1,000 draws, 95 %).

    python scripts/bing_ifs_compare.py --eval runs/bing/eval/ifs --out runs/bing/eval/ifs/compare [--a ucs2s_sstanom ucs2s_plain fuxi]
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
from datetime import date
from pathlib import Path

import numpy as np

from aurora_eval.bing_eval import core as K  # noqa: E402
from aurora_eval.bing_eval import stats as S  # noqa: E402

FIELDS = ['t2m', 'tp24', 'z500', 'sst', 'olr', 'u850', 'u200']
WINDOWS = ['w1', 'w2', 'w34', 'w56'] + (['w12'] if 'w12' in K.WK else [])
HALVES = {'ifs_rf': ((2019, 2021), (2022, 2024)), 'ifs_rt': ((2025, 2025), (2026, 2026)), 'ifs_rt30': ((2025, 2025), (2026, 2026)), 'ifs_comb': ((2019, 2024), (2025, 2026))}


class Sys:
    """one system's drift-corrected per-start data for one field (g15)."""

    def __init__(self, ev: Path, name: str, field: str, acc_members='11'):
        import xarray as xr
        sd = ev / 'score' / name / f'{field}_g15'
        self.ok = (sd / 'done_dc.json').exists() and (sd / 'perstart_dc.nc').exists()
        if not self.ok:
            return
        dj = json.loads((sd / 'done_dc.json').read_text())
        self.ok = bool(dj.get('starts'))
        if not self.ok:
            return
        self.name, self.field, self.members = name, field, dj['members']
        self.starts = list(dj['starts'])
        self.pos = {s: i for i, s in enumerate(self.starts)}
        ps = xr.open_dataset(sd / 'perstart_dc.nc')
        self.crps = ps['crps_dc'].values
        self.cc = {r: ps[f'cc_{r}_dc'].values for r in ('fixed', 'trend')}
        self.used = ps['used_dc'].values.astype(bool)
        self.vd = Path(dj['verif'])
        vm = json.loads((self.vd / 'meta.json').read_text())
        self.vpos = {s: i for i, s in enumerate(vm['starts'])}
        self.em = np.load(sd / 'em_dc.npy', mmap_mode='r')
        self.emraw = np.load(sd / 'em_raw.npy', mmap_mode='r')
        self.red = ev / 'work' / 'reduce' / name / field
        self.acc_members = acc_members
        self.sampling = dj.get('sampling')

    def em_at(self, starts, w):
        """[n, 121, 240] drift-corrected ensemble mean at window index w (11 members unless acc_members == 'all')."""
        ix = np.array([self.pos[s] for s in starts])
        em = np.asarray(self.em[ix, w], np.float64)
        if self.acc_members == 'all' or self.members <= 11:
            return em, min(self.members, 11) if self.acc_members != 'all' else self.members
        out = np.empty_like(em)
        for k, s in enumerate(starts):
            x = np.load(self.red / f'{s.replace("-", "")}.npy', mmap_mode='r')
            out[k] = em[k] + (np.asarray(x[:11, w], np.float64).mean(0) - np.asarray(x[:, w], np.float64).mean(0))
        return out, 11

    def verif(self, starts, w, ref):
        iv = np.array([self.vpos[s] for s in starts])
        O = np.load(self.vd / 'O.npy', mmap_mode='r')[iv, w]
        C = np.load(self.vd / f'C{ref}.npy', mmap_mode='r')[iv, w]
        return np.asarray(O, np.float64), np.asarray(C, np.float64)


class Comb:
    """ifs_comb: per start the first product that scored it, in the order reforecast (2019-24), ECDS gap Mondays (2019-24), real time
    (2025-26); each start keeps its own product's verification, drift correction and members."""

    def __init__(self, parts):
        self.parts = [p for p in parts if p.ok]
        self.ok = bool(self.parts)
        if not self.ok:
            return
        self.name, self.members = 'ifs_comb', '/'.join(str(p.members) for p in self.parts)
        self.own = {}
        for p in self.parts:
            for s in p.starts:
                self.own.setdefault(s, p)
        self.starts = sorted(self.own)
        self.sampling = '/'.join(sorted({str(p.sampling) for p in self.parts}))

    def get(self, attr, starts, w, j=None, ref=None):
        return np.array([getattr(self.own[s], attr)[ref][self.own[s].pos[s], w, j] if ref else
                         getattr(self.own[s], attr)[self.own[s].pos[s], w, j] for s in starts])

    def used_at(self, starts, w):
        return np.array([self.own[s].used[self.own[s].pos[s], w] for s in starts])

    def em_at(self, starts, w):
        return np.stack([self.own[s].em_at([s], w)[0][0] for s in starts]), 11

    def verif(self, starts, w, ref):
        o, c = zip(*[(lambda r: (r[0][0], r[1][0]))(self.own[s].verif([s], w, ref)) for s in starts])
        return np.stack(o), np.stack(c)


def _crps(sy, starts, w, j, ref=None):
    if isinstance(sy, Comb):
        return sy.get('cc' if ref else 'crps', starts, w, j, ref)
    ix = np.array([sy.pos[s] for s in starts])
    return (sy.cc[ref] if ref else sy.crps)[ix, w, j]


def _used(sy, starts, w):
    if isinstance(sy, Comb):
        return sy.used_at(starts, w)
    return sy.used[np.array([sy.pos[s] for s in starts]), w]


def acc_pair(fa, oa, fb, ob, mask, block=4, n_draws=1000, seed=0):
    """centred per-point ACC (across starts) of A vs its ERA5 and of B vs its ERA5, area mean, A - B, block bootstrap."""
    n = fa.shape[0]
    w = (K.cosw('g15') * mask).ravel()
    ok = w > 0
    for x in (fa, oa, fb, ob):
        ok &= np.isfinite(x).reshape(n, -1).all(0)
    A, OA, B, OB = (x.reshape(n, -1)[:, ok] for x in (fa, oa, fb, ob))
    ww = w[ok] / w[ok].sum()
    pa = dict(f=A, o=OA, ff=A * A, oo=OA * OA, fo=A * OA)
    pb = dict(f=B, o=OB, ff=B * B, oo=OB * OB, fo=B * OB)

    def st(c):
        ra = S.acc_from_sums(c, pa['f'], pa['o'], pa['ff'], pa['oo'], pa['fo']) @ ww
        rb = S.acc_from_sums(c, pb['f'], pb['o'], pb['ff'], pb['oo'], pb['fo']) @ ww
        return ra, rb
    a0, b0 = st(np.ones((1, n)))
    idx = S.mbb_indices(n, block, n_draws, seed)
    cnt = np.zeros((n_draws, n))
    for i in range(n_draws):
        np.add.at(cnt[i], idx[i], 1.0)
    d = []
    for i in range(0, n_draws, 100):
        ra, rb = st(cnt[i:i + 100])
        d.append(ra - rb)
    d = np.concatenate(d)
    return float(a0[0]), float(b0[0]), float(a0[0] - b0[0]), S.ci_of(d, 0.95)


def compare(ev: Path, a: str, b: str, field: str, acc_members='11', seed=20261113, log=print):
    A = Sys(ev, a, field, acc_members)
    if b == 'ifs_comb':
        B = Comb([Sys(ev, n, field, acc_members) for n in ('ifs_rf', 'ifs_rtgap', 'ifs_rt')])
    else:
        B = Sys(ev, b, field, acc_members)
    if not (A.ok and B.ok):
        log(f'{a} vs {b} {field}: no data ({A.ok}, {B.ok})')
        return []
    common = sorted(set(A.starts) & set(B.starts))
    rows = []
    h1, h2 = HALVES[b]
    for wn in WINDOWS:
        w = K.WK.index(wn)
        st = [s for s, u, v in zip(common, _used(A, common, w), _used(B, common, w)) if u and v]
        if len(st) < 8:
            continue
        yrs = np.array([int(s[:4]) for s in st])
        halves = [np.flatnonzero((yrs >= h[0]) & (yrs <= h[1])) for h in (h1, h2)]
        fa, ma = A.em_at(st, w)
        fb, mb = B.em_at(st, w)
        for ref in ('fixed', 'trend'):
            OA, CA = A.verif(st, w, ref)
            OB, CB = B.verif(st, w, ref)
            for j, rn in enumerate(K.RK):
                ca, cra = _crps(A, st, w, j), _crps(A, st, w, j, ref)
                cb, crb = _crps(B, st, w, j), _crps(B, st, w, j, ref)

                def stat(ix):
                    return (1 - np.nansum(ca[ix]) / np.nansum(cra[ix])) - (1 - np.nansum(cb[ix]) / np.nansum(crb[ix]))
                full, ci, _ = S.boot_scalar(stat, len(st), 4, 1000, seed)
                hm = [stat(h) if h.size else np.nan for h in halves]
                base = dict(a=a, b=b, field=field, region=rn, window=wn, reference=ref, n_starts=len(st), first=st[0], last=st[-1],
                            sampling_a=A.sampling, sampling_b=B.sampling)
                rows.append(dict(base, metric='crpss', members_a=A.members, members_b=B.members,
                                 value_a=1 - np.nansum(ca) / np.nansum(cra), value_b=1 - np.nansum(cb) / np.nansum(crb), diff=full,
                                 ci_lo=ci[0], ci_hi=ci[1], diff_half1=hm[0], diff_half2=hm[1], grade=S.grade(ci, hm[0], hm[1])))
                mk = K.masks('g15')[rn]
                va, vb, dd, ci = acc_pair(fa - CA, OA - CA, fb - CB, OB - CB, mk, seed=seed)
                hm = []
                for h in halves:
                    if h.size >= 3:
                        x = acc_pair((fa - CA)[h], (OA - CA)[h], (fb - CB)[h], (OB - CB)[h], mk, n_draws=1)
                        hm.append(x[2])
                    else:
                        hm.append(np.nan)
                rows.append(dict(base, metric='acc', members_a=ma, members_b=mb, value_a=va, value_b=vb, diff=dd, ci_lo=ci[0],
                                 ci_hi=ci[1], diff_half1=hm[0], diff_half2=hm[1], grade=S.grade(ci, hm[0], hm[1])))
        log(f'{a} - {b} {field} {wn}: {len(st)} starts')
    return rows


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--eval', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--a', nargs='+', default=['ucs2s_sstanom', 'ucs2s_plain', 'fuxi'])
    p.add_argument('--b', nargs='+', default=['ifs_rf', 'ifs_rt', 'ifs_comb'])
    p.add_argument('--fields', nargs='+', default=FIELDS)
    p.add_argument('--acc_members', default='11', choices=['11', 'all'])
    p.add_argument('--name', default='', help='output suffix (one farm task per pair)')
    a = p.parse_args(argv)
    ev, out = Path(a.eval), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    K.set_lsm(np.load(os.environ.get('AURORA_ROOT', '/lus/flare/projects/S2Storm/s2storm') + '/data/era5_bing_1p5/lsm.npy'))
    rows = []
    for sa in a.a:
        for sb in a.b:
            for f in a.fields:
                rows += compare(ev, sa, sb, f, a.acc_members)
    fn = out / f'ifs_paired_acc{a.acc_members}{a.name}.csv'
    if not rows:
        print('no rows')
        return
    with open(fn, 'w', newline='') as fo:
        w = csv.DictWriter(fo, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print('wrote', fn, len(rows), 'rows')


if __name__ == '__main__':
    main()
