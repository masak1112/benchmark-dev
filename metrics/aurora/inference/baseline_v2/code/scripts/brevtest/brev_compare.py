"""Brev script test (brief 2026-11-23_aurora_bing-brev-script-test.md): Bing's nvidia_brev_infer_full.sh flags on her tip 831586d
vs production (hc/plain), same starts, same member ids (seed = member id in both: one start per process, batch_idx 0).
Reader / grid / ERA5 / area means exactly as the fix test (hcfix/fix_reduce.py): bing-eval read_h25_daily, 1.5 deg, cos-lat.
Usage: brev_compare.py [--only START_MEMBER ...]   -> brevtest/summary.json, summary.md, red.npz
"""
import sys, os, json, datetime as dt, numpy as np
sys.path.insert(0, '/lus/flare/projects/S2Storm/s2storm/code/s41/eval')
from s2storm.metrics.bing_eval import data as D
import netCDF4, h5py

R = '/lus/flare/projects/S2Storm/s2storm'
B = R + '/runs/bing/brevtest'
FIELDS = ['sst', 't2m', 'olr', 'z500', 'tp24']
lat = np.linspace(-90, 90, 121); w = np.cos(np.deg2rad(lat))[:, None] * np.ones((1, 240))
trop = (np.abs(lat) <= 20)[:, None] * np.ones((1, 240), bool)
era = D.Era5(R + '/data/era5_bing_1p5')
PAIRS = [('2026-01-05', 0), ('2026-01-05', 1), ('2025-07-07', 0), ('2025-07-07', 1)]
EXTRA = [('2019-01-03', 0), ('2019-01-03', 1)]     # her own date; production nearest start 2019-01-07 (different date)


def amean(x, reg=None):
    m = np.isfinite(x) & (w > 0)
    if reg is not None:
        m &= reg
    return float((np.where(m, x, 0) * w).sum() / (w * m).sum())


def n8(s):
    return s.replace('-', '')


def p_new(s, m, tag='brev_full_pp_si', h25=True):
    n = n8(s)
    return f'{B}/out/S2S/{tag}_{n}/predictions/pangu_plasim_{tag}_{n}_24h_45step_{n}00_ens_{m}' + ('_h25.nc' if h25 else '.nc')


def p_old(s, m, h25=True):
    n = n8(s)
    return f'{R}/runs/bing/hc/plain/S2S/S41u_plain_{n}/predictions/pangu_plasim_S41u_plain_{n}_24h_45step_{n}00_ens_{m}' + ('_h25.nc' if h25 else '.nc')


def read(path, s):
    d, ld, _ = D.read_h25_daily(path, dt.date.fromisoformat(s), FIELDS, regrid=True)
    assert list(ld) == list(range(46)), ld[:5]
    return d


def eday(f, init, k):
    x = era.day(f, 'prev' if f in ('tp24', 'olr') else '00z', init + dt.timedelta(days=k))
    if x is None:
        return np.full((121, 240), np.nan, np.float32)
    return np.asarray(x, np.float32) * D.K.FIELDS[f].get('scale', 1.0)


def blocking(s, m, tag='brev_full_pp_si'):
    """no NaN beyond production's mask, same variable set as production, lead 0 SST == input h5 SST, paired ids."""
    out = {}
    pn, po = p_new(s, m, tag), p_old(s, m)
    with netCDF4.Dataset(pn) as a:
        a.set_auto_mask(False)
        vn = sorted(a.variables)
        assert a.getncattr('member') == str(m) if 'member' in a.ncattrs() else True
        nan_new = {v: int(np.isnan(a[v][1:]).sum()) for v in a.variables if a[v].ndim >= 3}
    out['n_vars'] = len(vn)
    if os.path.exists(po):
        with netCDF4.Dataset(po) as b:
            b.set_auto_mask(False)
            vo = sorted(b.variables)
            nan_old = {v: int(np.isnan(b[v][1:]).sum()) for v in b.variables if b[v].ndim >= 3}
        out['same_vars_as_prod'] = vn == vo
        out['nan_excess'] = {v: nan_new[v] - nan_old.get(v, 0) for v in nan_new if nan_new[v] != nan_old.get(v, 0)}
    else:
        out['nan_total'] = sum(nan_new.values())
    # lead 0 SST of the full upstream file vs the input h5 (native 1 deg)
    t = dt.datetime.fromisoformat(s)
    h5 = f'{R}/aurora_bundle_v5/h5data/{t.year}_{(t - dt.datetime(t.year, 1, 1)).days * 4:04d}.h5'
    with h5py.File(h5, 'r') as f:
        x_in = f['input/sea_surface_temperature'][:].astype(np.float64)
    with netCDF4.Dataset(p_new(s, m, tag, h25=False)) as a:
        a.set_auto_mask(False)
        x0 = np.asarray(a['sea_surface_temperature'][0], np.float64)
        la = np.asarray(a['latitude'][:])
    if la[0] > la[-1]:
        x0 = x0[::-1]
    ok = np.isfinite(x_in) & np.isfinite(x0)
    out['lead0_sst_vs_input_maxabs'] = float(np.abs(x0[ok] - x_in[ok]).max())
    out['lead0_sst_npts'] = int(ok.sum())
    return out


def main():
    res, red = {}, {}
    todo = PAIRS + EXTRA + [('2026-01-05', 'base0')]
    for s, m in todo:
        tag, mm = ('brev_base_only', 0) if m == 'base0' else ('brev_full_pp_si', m)
        key = f'{s}_m{m}'
        if not os.path.exists(p_new(s, mm, tag)):
            res[key] = 'missing'
            continue
        r = dict(block=blocking(s, mm, tag))
        new = read(p_new(s, mm, tag), s)
        init = dt.date.fromisoformat(s)
        obs = {f: np.stack([eday(f, init, k) for k in range(15)]) for f in ('sst', 't2m')}
        for f in ('sst', 't2m'):
            for rn, reg in (('glob', None), ('trop', trop)):
                r[f'jump_{f}_{rn}_new'] = amean(new[f][1], reg) - amean(new[f][0], reg)
                r[f'jump_{f}_{rn}_era'] = amean(obs[f][1], reg) - amean(obs[f][0], reg)
        for rn, reg in (('glob', None), ('trop', trop)):
            r[f'sst_{rn}_leads_0_1_2_7_14_new'] = [amean(new['sst'][k], reg) for k in (0, 1, 2, 7, 14)]
            r[f'sst_{rn}_leads_0_1_2_7_14_era'] = [amean(obs['sst'][k], reg) for k in (0, 1, 2, 7, 14)]
        red[f'map_new_{key}'] = new['sst'][1] - new['sst'][0]
        red[f'map_era_{s}'] = obs['sst'][1] - obs['sst'][0]
        if os.path.exists(p_old(s, mm)):
            old = read(p_old(s, mm), s)
            for f in ('sst', 't2m'):
                for rn, reg in (('glob', None), ('trop', trop)):
                    r[f'jump_{f}_{rn}_prod'] = amean(old[f][1], reg) - amean(old[f][0], reg)
            for rn, reg in (('glob', None), ('trop', trop)):
                r[f'sst_{rn}_leads_0_1_2_7_14_prod'] = [amean(old['sst'][k], reg) for k in (0, 1, 2, 7, 14)]
            r['bitwise_day0'] = {f: bool(np.array_equal(old[f][0], new[f][0], equal_nan=True)) for f in FIELDS}
            r['bitwise_day1'] = {f: bool(np.array_equal(old[f][1], new[f][1], equal_nan=True)) for f in FIELDS}
            r['day1_newminusprod'] = {}
            for f in FIELDS:
                d = new[f][1] - old[f][1]
                r['day1_newminusprod'][f] = dict(mean=amean(d), rms=float(np.sqrt(amean(d ** 2))), maxabs=float(np.nanmax(np.abs(d))),
                                                 trop_mean=amean(d, trop))
            red[f'map_prod_{key}'] = old['sst'][1] - old['sst'][0]
        res[key] = r
        print(key, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items() if k.startswith('jump_sst')}, flush=True)
    json.dump(res, open(f'{B}/summary.json', 'w'), indent=1)
    np.savez_compressed(f'{B}/red.npz', **red)


if __name__ == '__main__':
    main()
