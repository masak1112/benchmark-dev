"""Synthetic tests of the conditioning-comparison hooks: config keys ``bootstrap_block`` / ``starts_subset``, per-start file lookup of
``bing_conditioning_modes`` and the parametrised ``bing_period_modes`` helpers. Run: ``PYTHONPATH=envs/bing_pylib:<worktree>/metrics/aurora python -m pytest -q tests/test_conditioning_v2c.py``."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

from aurora_eval.bing_eval import pipeline as P
from aurora_eval.bing_eval import stats as ST

A = Path(__file__).resolve().parents[1]


def _load(name):
    spec = importlib.util.spec_from_file_location(name, A / 'scripts' / f'{name}.py')
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    sys.path.insert(0, str(A / 'scripts'))
    spec.loader.exec_module(m)
    return m


def test_config_block_and_subset():
    old = ST.HEADLINE['block']
    try:
        cfg = P.load_config(str(A / 'configs/bing_eval/conditioning_v2c.yaml'))
        assert ST.HEADLINE['block'] == 2
        assert cfg['starts_subset'].endswith('starts_subset.csv')
        assert {'ucs2s_v2b', 'ucs2s_sstanom_v2c', 'ucs2s_multicond_v2c'} <= set(cfg['run_systems'])
    finally:
        ST.HEADLINE['block'] = old


def test_modes_file_lookup_with_suffix(tmp_path, monkeypatch):
    M = _load('bing_conditioning_modes')
    monkeypatch.setattr(M, 'MODES', tmp_path)
    (tmp_path / 'mjo').mkdir()
    (tmp_path / 'mjo' / 'perstart_mjo_full_a__a_b.nc').write_text('x')
    assert M._find('mjo', 'perstart_mjo_full_a').name == 'perstart_mjo_full_a__a_b.nc'
    (tmp_path / 'mjo' / 'perstart_mjo_full_a.nc').write_text('x')
    assert M._find('mjo', 'perstart_mjo_full_a').name == 'perstart_mjo_full_a.nc'
    assert not M._find('mjo', 'perstart_mjo_full_zzz').exists()


def test_period_modes_signature_defaults_unchanged():
    import inspect
    PM = _load('bing_period_modes')
    for fn in (PM.mjo_rows, PM.tele_rows):
        p = inspect.signature(fn).parameters
        assert p['block'].default == 4 and p['period'].default == '2025-26' and p['subset'].default is None and p['nmem'].default is None
