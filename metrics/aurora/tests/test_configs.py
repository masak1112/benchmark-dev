"""CPU test of the site configs (configs/bing_eval/*.yaml): they parse, every system names a registered reader, v2b adds ucs2s_v2b, the IFS config
has the ECDS GRIB systems. No data needed."""
from __future__ import annotations

from pathlib import Path

import pytest

from aurora_eval.bing_eval import data as D
from aurora_eval.bing_eval import pipeline as P

CFG = Path(__file__).resolve().parents[1] / 'configs' / 'bing_eval'
FILES = sorted(CFG.glob('*.yaml'))


def _load(name):
    return P.load_config(CFG / name)


@pytest.mark.parametrize('f', FILES, ids=lambda p: p.name)
def test_config_parses_and_formats_registered(f):
    c = P.load_config(f)
    assert 'systems' in c and c['systems']
    for name, s in c['systems'].items():
        assert s['format'] in D.FORMATS, f'{f.name}: {name} has unknown format {s["format"]}'
        assert 'path' in s


def test_v2b_config_has_fixed_input_system():
    c = _load('aurora_v2b.yaml')
    s = c['systems']['ucs2s_v2b']
    assert c['run_systems'] == ['ucs2s_v2b']
    assert 'hc_v2' in s['path'] and 'S41b_plain' in s['path'] and s['members'] == 30


def test_ifs_config_has_reforecast_and_realtime():
    c = _load('aurora_ifs.yaml')
    assert {'ifs_rf', 'ifs_rt'} <= set(c['systems'])
    assert c['systems']['ifs_rt']['format'] == 'ifs_ecds_grib'
