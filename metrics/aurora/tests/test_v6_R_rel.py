"""CPU tests of figures/bing_v6_R_rel.py (Murphy decomposition, reliability curve and bootstrap bars on synthetic member counts)."""
from __future__ import annotations
import sys as _sys, pathlib as _pl
_A = next(q for q in _pl.Path(__file__).resolve().parents if (q / 'aurora_eval').is_dir())
_sys.path[:0] = [str(_A)] + [str(_A / d) for d in ('scripts', 'figures', 'figures/earlier_sets', 'figures/archive')]

import sys
from pathlib import Path

import numpy as np

import bing_v6_R_rel as RR  # noqa: E402


def _counts(m, n=40, npt=2000, seed=3, shrink=1.0):
    rng = np.random.default_rng(seed)
    c = np.zeros((n, 31, 2))
    for s in range(n):
        k = rng.binomial(m, rng.beta(0.6, 1.5, npt))
        p = k / m
        o = rng.random(npt) < (p if shrink == 1.0 else 0.5 + shrink * (p - 0.5))
        c[s, :m + 1, 0] = np.bincount(k, minlength=m + 1)
        c[s, :m + 1, 1] = np.bincount(k, weights=o, minlength=m + 1)
    return c


def test_murphy_identity_brier_equals_rel_minus_res_plus_unc():
    m = 11
    pooled = _counts(m).sum(0)
    d = RR.murphy(pooled, m)
    assert np.isclose(d['BS'], d['REL'] - d['RES'] + d['UNC'])
    assert d['REL'] >= 0 and d['RES'] >= 0 and 0 < d['obar'] < 1


def test_reliable_forecast_curve_on_the_diagonal_within_bars():
    m = 11
    c = _counts(m)
    pooled, draws = RR.boot_pooled(c, seed=RR.SEED, nb=200)
    pm, of, share = RR.curve(pooled, m)
    lo, hi = RR.curve_boot(draws, m)
    use = share > 5e-3
    assert use.sum() >= 5
    assert np.all(np.abs(of - pm)[use] < 0.05)
    assert np.mean(((lo <= pm) & (pm <= hi))[use]) >= 0.8


def test_overconfident_forecast_has_larger_reliability_term():
    m = 11
    rel_ok = RR.murphy(_counts(m).sum(0), m)['REL']
    rel_bad = RR.murphy(_counts(m, shrink=0.5).sum(0), m)['REL']
    assert rel_bad > 5 * rel_ok


def test_groups_for_30_members_use_11_bins():
    assert RR.groups(11).tolist() == list(range(12))
    g = RR.groups(30)
    assert g.min() == 0 and g.max() == 10 and len(g) == 31
