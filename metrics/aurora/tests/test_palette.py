"""CPU tests of aurora_eval.sci.palette (colours of every Aurora figure, DECISIONS 2026-11-24)."""
from __future__ import annotations

import colorsys
import os
import subprocess
import sys
from pathlib import Path

import pytest

from aurora_eval.sci import palette as P

PKG = Path(__file__).resolve().parents[1]


def _hue(c):
    r, g, b = (int(c[i:i + 2], 16) / 255 for i in (1, 3, 5))
    return colorsys.rgb_to_hsv(r, g, b)


def test_current_palette_values():
    cur = P.PALETTES['current']
    assert cur['current'] == ('#000000', '-')
    assert cur['old'] == ('#000000', '--')
    assert cur['fuxi'][0] == '#0072B2' and cur['ifs'][0] == '#CC79A7' and cur['era5'][0] == '#6B6B6B'


@pytest.mark.parametrize('name', sorted(P.PALETTES))
def test_no_green_in_any_palette(name):
    for role, (c, ls) in P.PALETTES[name].items():
        h, s, v = _hue(c)
        assert not (s > 0.2 and 0.2 < h < 0.5), f'{name}/{role} {c} is green'


def test_legacy_v6_values():
    L = P.LEGACY_V6
    assert L['current'][0] == '#0072B2' and L['old'] == ('#56B4E9', '--') and L['fuxi'][0] == '#000000' and L['ifs'][0] == '#CC79A7'


def test_roles_of_keys_and_labels():
    for key, role in (('ucs2s_v2b', 'current'), ('ucs2s_plain', 'old'), ('fuxi', 'fuxi'), ('ifs_rf', 'ifs'), ('ifs', 'ifs'), ('era5', 'era5')):
        assert P.role(key) == role
    assert P.role('UC-S2S (old inputs)') == 'old'
    with pytest.raises(KeyError):
        P.role('nonexistent_system')


def test_style_and_use_switch():
    try:
        P.use('current')
        assert P.style('ucs2s_plain') == {'color': '#000000', 'ls': '--'}
        assert P.style('fuxi', lw=2)['lw'] == 2
        P.use('legacy_v6')
        assert P.CURRENT == '#0072B2' and P.FUXI == '#000000' and P.colour('ucs2s_plain') == '#56B4E9'
        with pytest.raises(ValueError):
            P.use('nope')
    finally:
        P.use('current')


def test_env_selects_palette():
    env = dict(os.environ, AURORA_PALETTE='legacy_v6', PYTHONPATH=str(PKG))
    out = subprocess.run([sys.executable, '-c', 'from aurora_eval.sci import palette as P; print(P.NAME, P.CURRENT, P.OLD)'],
                         env=env, stdout=subprocess.PIPE, universal_newlines=True, check=True).stdout.split()
    assert out == ['legacy_v6', '#0072B2', '#56B4E9']
