"""CPU test of figures/earlier_sets/bing_v4_land_masks.py on a synthetic land-sea mask (real lsm not needed)."""
from __future__ import annotations
import sys as _sys, pathlib as _pl
_A = next(q for q in _pl.Path(__file__).resolve().parents if (q / 'aurora_eval').is_dir())
_sys.path[:0] = [str(_A)] + [str(_A / d) for d in ('scripts', 'figures', 'figures/earlier_sets', 'figures/archive')]

import sys
from pathlib import Path

import numpy as np

import bing_v4_land_masks as LM  # noqa: E402


def _synthetic(tmp_path, monkeypatch):
    lsm = np.zeros((121, 240))
    lat, lon = LM.LAT, LM.LON
    lsm[lat <= -65, :] = 1.0                                                                   # Antarctica
    lsm[np.ix_((lat >= 62) & (lat <= 82), (lon >= 300) & (lon <= 340))] = 1.0                  # Greenland-like block incl. 72N 320E
    lsm[np.ix_((lat >= 30) & (lat <= 45), (lon >= 240) & (lon <= 280))] = 1.0                  # CONUS-like block
    lsm[np.ix_((lat >= -10) & (lat <= 10), (lon >= 10) & (lon <= 40))] = 1.0                   # tropical Africa-like block
    d = tmp_path / 'data' / 'era5_bing_1p5'
    d.mkdir(parents=True)
    np.save(d / 'lsm.npy', lsm)
    monkeypatch.setattr(LM, 'R', tmp_path)
    return lsm


def test_land_masks(tmp_path, monkeypatch):
    lsm = _synthetic(tmp_path, monkeypatch)
    m, info, green = LM.build()
    la, lo = LM.LAT[:, None] * np.ones((1, 240)), LM.LON[None] * np.ones((121, 1))
    assert info['n_land_pkg'] == int((lsm >= 0.5).sum()) and info['green_cells'] > 0 and info['anta_cells'] > 0
    assert m['land_pkg'].sum() > m['land'].sum()
    assert m['land'][la <= -60].sum() == 0                                  # Antarctica removed
    assert m['land'][green].sum() == 0 and m['land_pkg'][green].all()       # Greenland removed from `land` only
    assert m['land_conus'].sum() > 0 and (m['land_conus'] <= m['land']).all()
    assert (la[m['land_conus'] > 0] >= 25).all() and (la[m['land_conus'] > 0] <= 50).all()
    assert (abs(la[m['land_tropics'] > 0]) <= 20).all() and m['land_tropics'].sum() > 0
    assert np.array_equal(m['land'] + m['ocean_pkg'] + (m['land_pkg'] - m['land']), np.ones_like(lsm))   # partition
    out, info2, _ = LM.stats()
    assert out['all'][0] == 121 * 240
