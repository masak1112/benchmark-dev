"""Synthetic tests of the export and the 2025-26 period evaluation: grading halves and their cap, period config hooks, external (reforecast) drift,
brace patterns, NetCDF round trip and converters of ``scripts/make_export.py`` on tiny synthetic inputs, reliability driver, coverage table.
Run: ``PYTHONPATH=envs/bing_pylib:<worktree>/metrics/aurora python -m pytest -q tests/test_period_export.py``."""
from __future__ import annotations

import csv
import importlib.util
import sys
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pytest

from aurora_eval.bing_eval import core as K
from aurora_eval.bing_eval import pipeline as P
from aurora_eval.bing_eval import stats as ST

A = Path(__file__).resolve().parents[1]


def _load(name):
    spec = importlib.util.spec_from_file_location(name, A / 'scripts' / f'{name}.py')
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


@pytest.fixture
def restore():
    per, hv, mn = dict(K.PERIODS), ST.HALVES, ST.MIN_HALF_N
    yield
    K.PERIODS.clear()
    K.PERIODS.update(per)
    ST.HALVES, ST.MIN_HALF_N = hv, mn


def test_grade_by_halves_and_cap(restore):
    ST.HALVES, ST.MIN_HALF_N = ('2025', '2026'), 20
    per = {'2025': np.arange(30) < 25, '2026': np.arange(30) >= 25}                 # 25 and 5 starts
    means = {'2025': 0.02, '2026': 0.03}
    assert ST.grade_by_halves((0.01, 0.04), means, per) == 'suggestive'               # robust capped: 2026 half has 5 < 20 starts
    per_ok = {'2025': np.ones(30, bool), '2026': np.ones(30, bool)}
    assert ST.grade_by_halves((0.01, 0.04), means, per_ok) == 'robust'
    assert ST.grade_by_halves((0.01, 0.04), {'2025': 0.02, '2026': -0.01}, per_ok) == 'suggestive'
    assert ST.grade_by_halves((-0.01, 0.04), means, per_ok) == 'noise'
    ST.MIN_HALF_N = 0
    ST.HALVES = ('2019-24', '2025-26')
    assert ST.grade_by_halves((0.01, 0.04), {'2019-24': 0.1, '2025-26': 0.1}) == 'robust'


def test_period_config_hooks(restore, tmp_path):
    cfg = tmp_path / 'c.yaml'
    cfg.write_text("root: /x\nout_root: /x/o\nperiods_extra: {'2025': [2025, 2025], '2026': [2026, 2026]}\ngrade_halves: ['2025', '2026']\ngrade_min_half_starts: 20\n")
    P.load_config(cfg)
    assert K.PERIODS['2025'] == (2025, 2025, ()) and ST.HALVES == ('2025', '2026') and ST.MIN_HALF_N == 20
    assert K.in_period(date(2025, 3, 3), '2025') and not K.in_period(date(2026, 3, 2), '2025')
    real = A / 'configs' / 'bing_eval' / 'period_2025_26.yaml'
    c = P.load_config(real)
    st = P.system_starts(c, 'ucs2s_v2b')
    assert st[0] == date(2025, 1, 6) and st[-1] == date(2026, 9, 21) and len(st) == 90 and all(s.weekday() == 0 for s in st)
    assert c['systems']['ifs_rt_rf']['drift_from'] == 'ifs_rf' and c['systems']['ifs_rt_rf']['reduce_from'] == 'ifs_rt'


def test_loyo_two_years_trains_on_the_other_year():
    from aurora_eval import bing_modes as BM
    st = [date(2025, 1, 6), date(2025, 1, 13), date(2026, 1, 5), date(2026, 1, 12)]
    err = np.array([1.0, 1.0, 3.0, 3.0])
    b = BM.loyo_bias(err, st)
    assert np.allclose(b, [3.0, 3.0, 1.0, 1.0])                                        # each year corrected with the other year
    only25 = BM.loyo_bias(err[:2], st[:2])
    assert np.isnan(only25).all()                                                       # a single year: no training start (why IFS real time uses the reforecast drift)


def test_ext_bias_reforecast_drift():
    m = _load('bing_period_modes')
    rf = [date(2019, 1, 7), date(2020, 1, 6), date(2021, 7, 5)]
    err = np.array([1.0, 3.0, 100.0])
    b = m.ext_bias(err, rf, [date(2025, 1, 6), date(2025, 7, 7)])
    assert np.allclose(b[0], 2.0)                                                       # the two January starts within +-30 days; July start too far
    assert np.allclose(b[1], 100.0)


def test_brace_and_resolve(tmp_path, monkeypatch):
    X = _load('make_export')
    assert sorted(X.brace('a/{b,c}_{1,2}.nc')) == ['a/b_1.nc', 'a/b_2.nc', 'a/c_1.nc', 'a/c_2.nc']
    (tmp_path / 'sub').mkdir()
    (tmp_path / 'sub' / 'x_1.csv').write_text('a\n1\n')
    monkeypatch.setattr(X, 'EVAL', tmp_path)
    assert [p.name for p in X.resolve('sub/x_{1,2}.csv')] == ['x_1.csv']
    with pytest.raises(FileNotFoundError):
        X.need('sub/none.csv')


def test_converters_on_synthetic_sources(tmp_path, monkeypatch):
    import netCDF4 as nc
    X = _load('make_export')
    src, out = tmp_path / 'src', tmp_path / 'out'
    (src / 'v1.5/slides_v6/work_R/counts').mkdir(parents=True)
    (src / 'itcz').mkdir(parents=True)
    monkeypatch.setattr(X, 'EVAL', src)
    # copy with pairs
    (src / 'tab.csv').write_text('system,v\nucs2s_sstanom,1\nfuxi,2\n')
    fam = out / 'f'
    e = dict(params=dict(pairs=[['tab.csv', 'sub/']]))
    assert X.c_copy(e, fam) == ['sub/tab.csv']
    assert X.c_filter_csv(dict(params=dict(filters=[['tab.csv', 'sstanom', 'system', 'ucs2s_sstanom']])), fam) == ['sstanom/tab.csv']
    assert (fam / 'sstanom' / 'tab.csv').read_text().strip().splitlines() == ['system,v', 'ucs2s_sstanom,1']
    # reliability counts npz -> nc, lossless
    c = np.random.default_rng(0).random((3, 2, 2, 2, 4, 3, 31, 2))
    np.savez(src / 'v1.5/slides_v6/work_R/counts/counts_fuxi_t2m.npz', counts=c, used=np.ones((3, 2), bool), done=np.ones(3, bool),
             starts=np.array(['2019-01-07', '2019-01-14', '2019-01-21']), members=30, sampling='day', windows=np.array(['w34', 'w56']),
             refs=np.array(['fixed', 'trend']), events=np.array(['tlo', 'thi', 'q10', 'q90']), regions=np.array(['global', 'tropics', 'land']))
    files = X.c_rel_counts(dict(dst='reliability', params=dict(systems=['fuxi'], fields=['t2m'])), fam)
    assert files == ['reliability/counts_fuxi_t2m.nc']
    with nc.Dataset(fam / files[0]) as ds:
        assert np.array_equal(np.asarray(ds['counts'][:]), c) and ds['start'].units.startswith('days since 1970')
        assert ds.dimensions['k'].size == 31 and ds.members == 30
    # itcz per-start npz -> group per system, products kept
    np.savez(src / 'itcz/p.npz', starts=np.array(['2019-01-07', '2019-01-14']), products=np.array(['ifs_rf', 'ifs_rt']), SI_pac=np.random.default_rng(1).random((2, 46)))
    X.c_itcz_perstart(dict(dst='itcz.nc', what='x', params=dict(systems={'ifs': 'itcz/p.npz'})), fam)
    with nc.Dataset(fam / 'itcz.nc') as ds:
        assert list(ds['ifs']['products'][:]) == ['ifs_rf', 'ifs_rt'] and ds['ifs']['SI_pac'].shape == (2, 46)
    # README row introspection
    assert 'dims' in X.introspect(fam / 'itcz.nc') or 'groups' in X.introspect(fam / 'itcz.nc')
    assert X.introspect(fam / 'sstanom' / 'tab.csv').startswith('1 rows')


def test_ncw_roundtrip_strings_bool(tmp_path):
    import netCDF4 as nc
    X = _load('make_export')
    p = X.ncw(tmp_path / 'a.nc', dict(n=3), [('s', np.array(['a', 'bb', 'c']), ('n',), {}), ('b', np.array([True, False, True]), ('n',), {}),
                                           ('x', np.array([1.0, np.nan, 2.0], 'f4'), ('n',), {'units': 'K'})], dict(k='v'))
    with nc.Dataset(p) as ds:
        assert list(ds['s'][:]) == ['a', 'bb', 'c'] and list(ds['b'][:]) == [1, 0, 1] and ds.k == 'v'
        assert np.isnan(np.ma.filled(ds['x'][:], np.nan)[1])


def test_reliability_driver_synthetic(tmp_path, monkeypatch):
    RD = _load('bing_period_reliability')
    RR = RD.RR
    monkeypatch.setattr(RR, 'NB', 20)
    rng = np.random.default_rng(3)
    n = 12
    starts = np.array([(date(2025, 1, 6) + timedelta(days=7 * i)).isoformat() for i in range(n)])
    for k in ('ucs2s_v2b', 'ucs2s_plain', 'fuxi', 'ifs_rt_rf'):
        M = 101 if k == 'ifs_rt_rf' else 30
        c = np.zeros((n, 2, 2, 2, 4, 3, 31, 2))
        w = rng.random((n, 2, 2, 2, 4, 3, 31)) + 0.1
        c[..., 0] = w
        c[..., 1] = w * rng.random(w.shape) * 0.5
        np.savez(tmp_path / f'counts_{k}_t2m.npz', counts=c, used=np.ones((n, 2), bool), done=np.ones(n, bool), starts=starts, members=M, sampling='00z',
                 windows=np.array(['w34', 'w56']), refs=np.array(['fixed', 'trend']), events=np.array(['tlo', 'thi', 'q10', 'q90']), regions=np.array(['global', 'tropics', 'land']))
    rows = RD.stats(tmp_path, ['t2m'], ['ucs2s_v2b', 'ucs2s_plain', 'fuxi', 'ifs_rt_rf'], 'with_ifs_rt')
    assert rows and {r['system'] for r in rows} == {'ucs2s_v2b', 'ucs2s_plain', 'fuxi', 'ifs_rt_rf'}
    r = rows[0]
    assert abs(r['resolution_check']) < 1e-9 and r['n_starts'] == n and r['start_set'] == 'with_ifs_rt'          # BS = REL - RES + UNC
    assert max(x['members'] for x in rows) == 30                                                                   # IFS real time capped at 30 in the 'all' variant


def test_coverage_table_synthetic(tmp_path):
    import json
    S = _load('bing_period_scores')
    cfg = P.load_config(A / 'configs' / 'bing_eval' / 'period_2025_26.yaml', dict(out_root=str(tmp_path), root=str(tmp_path)))
    od = tmp_path / 'tag'
    (od / 'work/reduce/ifs_rt/meta').mkdir(parents=True)
    (od / 'work/reduce/ifs_rt/meta/20250106.json').write_text(json.dumps(dict(fields_written=['t2m', 'tp24'], missing=[], members=101)))
    S.cmd_coverage(cfg, 'tag', tmp_path / 'cov')
    rows = list(csv.DictReader(open(tmp_path / 'cov/ifs_rt_coverage_by_start.csv')))
    assert len(rows) == 90 and rows[0]['start'] == '2025-01-06' and rows[0]['t2m_reduced'] == '1' and rows[0]['z500_reduced'] == '0' and rows[1]['t2m_reduced'] == '0'
