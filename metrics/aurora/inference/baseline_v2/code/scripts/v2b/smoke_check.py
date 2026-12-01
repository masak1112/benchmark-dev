"""Smoke-test checks (brief baseline-v2 §4). Run on the login node after the job (light). -> smoke/summary.json
Pass: no NaN beyond the land mask of the old production; lead 0 = input; log shows mc_dropout=True, tip hash, boundary-fix ancestor;
day-1 - day-0 global-ocean SST within +-0.1 K of ERA5's; seeds differ between the two starts; 27-field layout = production."""
import sys, os, json, re, datetime as dt, numpy as np
sys.path.insert(0, '/lus/flare/projects/S2Storm/s2storm/code/s41/eval')
from s2storm.metrics.bing_eval import data as D
import netCDF4, h5py
R = '/lus/flare/projects/S2Storm/s2storm'; B = R + '/runs/bing/hc_v2/smoke'
FIELDS = ['sst', 't2m', 'olr', 'z500', 'tp24']
lat = np.linspace(-90, 90, 121); w = np.cos(np.deg2rad(lat))[:, None] * np.ones((1, 240))
trop = (np.abs(lat) <= 20)[:, None] * np.ones((1, 240), bool)
era = D.Era5(R + '/data/era5_bing_1p5')
def amean(x, reg=None):
    m = np.isfinite(x) & (w > 0)
    if reg is not None: m &= reg
    return float((np.where(m, x, 0) * w).sum() / (w * m).sum())
def p_new(s, m, h25=True):
    n = s.replace('-', '')
    return f'{B}/out_root/plain/S2S/S41b_plain_{n}/predictions/pangu_plasim_S41b_plain_{n}_24h_45step_{n}00_ens_{m}' + ('_h25.nc' if h25 else '.nc')
def p_old(s, m):
    n = s.replace('-', '')
    return f'{R}/runs/bing/hc/plain/S2S/S41u_plain_{n}/predictions/pangu_plasim_S41u_plain_{n}_24h_45step_{n}00_ens_{m}_h25.nc'
def eday(f, init, k):
    x = era.day(f, 'prev' if f in ('tp24', 'olr') else '00z', init + dt.timedelta(days=k))
    return np.full((121, 240), np.nan, np.float32) if x is None else np.asarray(x, np.float32) * D.K.FIELDS[f].get('scale', 1.0)
res = {}; ok_all = True
for s in ('2019-01-07', '2026-01-05'):
    init = dt.date.fromisoformat(s)
    obs = {f: np.stack([eday(f, init, k) for k in range(2)]) for f in ('sst', 't2m')}
    for m in (0, 1):
        key = f'{s}_m{m}'; r = {}
        try:
            d, ld, _ = D.read_h25_daily(p_new(s, m), init, FIELDS, regrid=True)
        except Exception as e:
            res[key] = f'missing/unreadable: {e}'; ok_all = False; continue
        r['nan_total_h25'] = int(sum(np.isnan(d[f][1:]).sum() for f in FIELDS))
        for rn, reg in (('glob', None), ('trop', trop)):
            r[f'jump_sst_{rn}'] = amean(d['sst'][1], reg) - amean(d['sst'][0], reg)
            r[f'jump_sst_{rn}_era'] = amean(obs['sst'][1], reg) - amean(obs['sst'][0], reg)
            r[f'jump_t2m_{rn}'] = amean(d['t2m'][1], reg) - amean(d['t2m'][0], reg)
        r['jump_minus_era_glob'] = r['jump_sst_glob'] - r['jump_sst_glob_era']
        r['sst_pass'] = abs(r['jump_minus_era_glob']) <= 0.1
        with netCDF4.Dataset(p_new(s, m)) as a:
            a.set_auto_mask(False); r['vars'] = sorted(a.variables)
        if os.path.exists(p_old(s, m)):
            with netCDF4.Dataset(p_old(s, m)) as b:
                b.set_auto_mask(False); r['layout_same_as_production'] = sorted(b.variables) == r['vars']
        else:
            r['layout_same_as_production'] = None
        # lead 0 = input SST (full file, native grid), v6 input
        t = dt.datetime.fromisoformat(s)
        with h5py.File(f'{R}/aurora_bundle_v6/h5data/{t.year}_{(t - dt.datetime(t.year, 1, 1)).days * 4:04d}.h5') as f:
            x_in = f['input/sea_surface_temperature'][:].astype(np.float64)
        with netCDF4.Dataset(p_new(s, m, False)) as a:
            a.set_auto_mask(False); x0 = np.asarray(a['sea_surface_temperature'][0], np.float64); la = np.asarray(a['latitude'][:])
        if la[0] > la[-1]: x0 = x0[::-1]
        g = np.isfinite(x_in) & np.isfinite(x0)
        r['lead0_sst_vs_input_maxabs'] = float(np.abs(x0[g] - x_in[g]).max()) if m == 0 else None
        res[key] = r
        ok_all &= r['sst_pass'] and r['nan_total_h25'] == 0
# seeds + logs
seeds = {}
for s in ('2019-01-07', '2026-01-05'):
    for m in (0, 1):
        n = s.replace('-', '')
        lg = open(f'{B}/state/run_{n}_m{m}.log').read()
        seeds[f'{s}_m{m}'] = dict(mc_dropout_true='mc_dropout=True' in lg, seed_offset=re.findall(r'seed_offset[^\n]{0,20}', lg)[:1])
        tm = f'{B}/state/timing/S41b_plain_{n}_m{m:02d}'
res['logs'] = seeds
res['all_pass_sst_nan'] = bool(ok_all)
json.dump(res, open(f'{B}/summary.json', 'w'), indent=1, default=str)
print(json.dumps(res, indent=1, default=str))
