"""v6 family M (monsoon regions): shared helpers. Light numpy on the package score files (no model runs).

Method = the package's (aurora_eval.bing_eval core/stats/scorecard): per-start cos-lat area mean (``core.amean``, NaN-aware) of the
per-point fair CRPS (``crps_dc.npy``) and of the reference CRPS (``CC<ref>`` of the system's own verification), pooled sums over starts,
CRPSS = 1 - sum(crps) / sum(cc_trend); centred per-point ACC across starts of (em_dc - C) vs (O - C), area mean (``stats.acc_from_sums``);
moving-block bootstrap over starts in date order (block 4, 1,000 draws, ``stats.mbb_indices``), grades ``stats.grade``.
"""
from __future__ import annotations

import os
import json
from datetime import date, timedelta
from pathlib import Path

import numpy as np

from aurora_eval.bing_eval import core as K
from aurora_eval.bing_eval import stats as ST
from aurora_eval.sci import palette as PAL  # noqa: E402

R = Path(os.environ.get('AURORA_ROOT', '/lus/flare/projects/S2Storm/s2storm'))
EVAL = R / 'runs/bing/eval'
SCORE = {'ucs2s_v2b': EVAL / 'v2b/score', 'ucs2s_plain': EVAL / 'v2b/score', 'fuxi': EVAL / 'v2b/score', 'ifs_rf': EVAL / 'ifs/score'}
SYSTEMS = ['ucs2s_v2b', 'ucs2s_plain', 'fuxi', 'ifs_rf']
LABEL = {'ucs2s_v2b': 'UC-S2S (fixed inputs)', 'ucs2s_plain': 'UC-S2S (old inputs)', 'fuxi': 'FuXi-S2S', 'ifs_rf': 'IFS reforecast'}
COLOR = {'ucs2s_v2b': PAL.CURRENT, 'ucs2s_plain': PAL.OLD, 'fuxi': PAL.FUXI, 'ifs_rf': PAL.IFS}
W = {n: i for i, n in enumerate(K.WK)}            # w1..w6 -> 0..5, w34 -> 6, w56 -> 7
# name -> (lat_s, lat_n, lon_w, lon_e [deg E, may be negative], season months, label)
REGIONS = {
    'sasia': (5, 30, 65, 100, (6, 7, 8, 9), 'South Asian (5-30N, 65-100E), JJAS'),
    'easia': (20, 40, 100, 140, (6, 7, 8), 'East Asian (20-40N, 100-140E), JJA'),
    'wafr': (0, 20, -20, 30, (6, 7, 8, 9), 'West African (0-20N, 20W-30E), JJAS'),
    'namer': (10, 30, -115, -90, (7, 8, 9), 'North American (10-30N, 115-90W), JAS'),
    'ausmar': (-20, 0, 110, 150, (12, 1, 2), 'Australian-Maritime (20S-0, 110-150E), DJF'),
    'samer': (-25, -5, -70, -40, (12, 1, 2), 'South American (25-5S, 70-40W), DJF'),
}
PAD = 10.0
LAT = K.LAT['g15']
LON = K.LON['g15']


def box_mask(s, n, w, e):
    lon = LON[None]
    w_, e_ = w % 360, e % 360
    inlon = (lon >= w_) & (lon <= e_) if w_ <= e_ else (lon >= w_) | (lon <= e_)
    return ((LAT[:, None] >= s) & (LAT[:, None] <= n) & inlon).astype(float)


def masks():
    m = {k: v for k, v in K.masks('g15').items() if k in ('global', 'tropics')}
    for k, (s, n, w, e, _, _) in REGIONS.items():
        m[k] = box_mask(s, n, w, e)
    return m


def pad_index(s, n, w, e):
    """lat indices, lon indices (wrapped), unwrapped lon coordinates of the padded map domain."""
    la = np.flatnonzero((LAT >= max(s - PAD, -90)) & (LAT <= min(n + PAD, 90)))
    lons = np.arange(np.ceil((w - PAD) / 1.5), np.floor((e + PAD) / 1.5) + 1) * 1.5
    return la, (np.round(lons / 1.5).astype(int) % 240), lons


def week_valid_days(start: date, a=15, b=21):
    return [start + timedelta(days=k) for k in range(a, b + 1)]


def season_starts(starts, months, rule='all'):
    """bool [S]: week-3 valid dates (start + 15 .. 21 d, 7 days) in the season: rule 'all' = all 7 days, 'maj' = >= 4 of 7."""
    out = []
    for s in starts:
        k = sum(d.month in months for d in week_valid_days(s))
        out.append(k == 7 if rule == 'all' else k >= 4)
    return np.array(out)


def load_meta(system, field):
    sd = SCORE[system] / system / f'{field}_g15'
    dj = json.loads((sd / 'done_dc.json').read_text())
    return sd, dj


def acc_sys(fa, oa, mask, idx=None, n_draws=1000, seed=0, batch=100):
    """centred area-mean ACC of one system: fa, oa [S, ny, nx] anomalies; points NaN in any start dropped (as ``paired_acc_diff``);
    returns (value, draws[n_draws] or None)."""
    S = fa.shape[0]
    w = (mask).ravel()
    ok = (w > 0) & np.isfinite(fa).reshape(S, -1).all(0) & np.isfinite(oa).reshape(S, -1).all(0)
    A, O = (x.reshape(S, -1)[:, ok].astype(np.float64) for x in (fa, oa))
    ww = w[ok] / w[ok].sum()

    def st(c):
        return ST.acc_from_sums(c, A, O, A * A, O * O, A * O) @ ww
    v = float(st(np.ones((1, S)))[0])
    if n_draws <= 1:
        return v, None
    idx = ST.mbb_indices(S, 4, n_draws, seed) if idx is None else idx
    d = np.concatenate([st(ST.counts_from_idx(idx[i:i + batch], S)) for i in range(0, len(idx), batch)])
    return v, d
