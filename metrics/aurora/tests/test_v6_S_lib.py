"""CPU tests of figures/bing_v6_S_lib.py (zonal and temporal spectra; Parseval identities and a pure-wave check)."""
from __future__ import annotations
import sys as _sys, pathlib as _pl
_A = next(q for q in _pl.Path(__file__).resolve().parents if (q / 'aurora_eval').is_dir())
_sys.path[:0] = [str(_A)] + [str(_A / d) for d in ('scripts', 'figures', 'figures/earlier_sets', 'figures/archive')]

import sys
from pathlib import Path

import numpy as np

import bing_v6_S_lib as L  # noqa: E402


def test_zonal_power_parseval():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(3, 121, 240))
    P = L.zonal_power(x)
    assert P.shape == (3, 121, 121)
    assert np.allclose(P.sum(-1), (x ** 2).mean(-1))


def test_zonal_power_single_wave():
    lon = np.arange(240) / 240 * 2 * np.pi
    x = np.ones((121, 1)) * (2.0 * np.cos(5 * lon))[None]
    P = L.zonal_power(x)
    assert np.allclose(P[..., 5], 2.0 ** 2 / 2)                             # amplitude 2 -> power 2
    assert np.allclose(np.delete(P, 5, axis=-1), 0, atol=1e-20)


def test_band_variance_matches_band_spectra():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(121, 240))
    assert np.allclose(L.band_spectra(x).sum(-1), L.band_variance(x))
    assert np.allclose(L.W_BAND.sum(1), 1.0)


def test_periodogram_parseval_rectangular_and_peak():
    n = 84
    t = np.arange(n)
    x = 3.0 * np.sin(2 * np.pi * 12 * t / n) + 0.5
    f, S = L.periodogram(x, detrend='mean', taper='none')
    assert np.isclose(S.sum(), np.mean((x - x.mean()) ** 2))
    assert np.argmax(S) == 12 and np.isclose(f[12], 12 / n)


def test_tropical_mean_of_constant():
    assert np.allclose(L.tropical_mean(np.full((2, 121, 240), 4.0)), 4.0)
