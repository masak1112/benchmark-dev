"""Export of the pre-plot evaluation metrics (tables and derived arrays; no member-level forecast fields) into one folder, with README and checksums.

    python scripts/make_export.py --manifest configs/export_metrics.yaml --out <root>/runs/bing/export_metrics [--family skill ...] [--id ID ...] [--no-readme]

The manifest (``configs/export_metrics.yaml``) lists every exported file group: ``id``, ``family`` (= sub-folder), ``srcs`` (source globs, relative to
runs/bing/eval, runs/bing or the project root, brace patterns ``{a,b}`` allowed), ``conv`` (how the file is made: ``copy`` or one of the converters below),
``dst`` (relative to <out>/<family>/), ``params`` and the description fields that end up in README.md (what, dims_units, systems, starts, members, reference,
drift, grading_rule, producer, figures, notes). Sources are only read: files are copied or converted into the export folder, originals are never touched.
Converters write NetCDF4 (arrays) or CSV (tables); every converted variable is compared with its source before the entry is accepted (``check`` in the log).
Output: <out>/<family>/..., <out>/README.md (generated: one row per file with size, dims or columns, sha256 prefix), <out>/SHA256SUMS, <out>/export_log.json
(commit of this repository, source paths, sizes). The README header text comes from ``readme_header`` of the manifest.
Period export (2025-26): the same script with ``configs/export_metrics_period_2025_26.yaml``.
"""
from __future__ import annotations
import sys as _sys, pathlib as _pl
_A = next(q for q in _pl.Path(__file__).resolve().parents if (q / 'aurora_eval').is_dir())
_sys.path[:0] = [str(_A)] + [str(_A / d) for d in ('scripts', 'figures', 'figures/earlier_sets', 'figures/archive')]

import argparse
import csv
import datetime as dt
import glob
import hashlib
import itertools
import json
import os
import pickle
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np

ROOT = Path(os.environ.get('AURORA_ROOT', '/lus/flare/projects/S2Storm/s2storm'))
RUNS = ROOT / 'runs' / 'bing'
EVAL = RUNS / 'eval'
CHECKS = []


# ---------------------------------------------------------------- helpers
def brace(p):
    m = re.search(r'\{([^{}]*)\}', p)
    if not m:
        return [p]
    return [x for alt in m.group(1).split(',') for x in brace(p[:m.start()] + alt + p[m.end():])]


def resolve(src):
    """-> sorted list of existing paths (first base directory that matches)."""
    for base in (EVAL, RUNS, ROOT):
        hits = sorted({h for q in brace(src) for h in glob.glob(str(base / q))})
        if hits:
            return [Path(h) for h in hits]
    return []


def need(src):
    h = resolve(src)
    if not h:
        raise FileNotFoundError(src)
    return h


def days_since_1970(starts):
    return np.array([(dt.date.fromisoformat(str(s)[:10]) - dt.date(1970, 1, 1)).days for s in starts], 'i4')


def ncw(path, dims, variables, attrs=None):
    """dims {name: size}; variables [(name, array, dims tuple, attrs dict)]; strings are written as variable-length strings."""
    import netCDF4 as nc
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.partial.nc')
    with nc.Dataset(tmp, 'w', format='NETCDF4') as ds:
        for k, n in dims.items():
            ds.createDimension(k, n)
        for name, arr, dm, at in variables:
            arr = np.asarray(arr)
            if arr.dtype.kind in 'US':
                v = ds.createVariable(name, str, dm)
                flat = arr.reshape(-1)
                for i, x in enumerate(flat):
                    v[np.unravel_index(i, arr.shape) if arr.ndim > 1 else i] = str(x)
            elif arr.dtype.kind == 'b':
                v = ds.createVariable(name, 'i1', dm, zlib=True, complevel=4)
                v[:] = arr.astype('i1')
                v.setncattr('note', 'boolean stored as 0/1')
            else:
                fv = np.nan if arr.dtype.kind == 'f' else None
                v = ds.createVariable(name, arr.dtype, dm, zlib=arr.size > 1000, complevel=4, shuffle=True, fill_value=fv) if arr.ndim else ds.createVariable(name, arr.dtype, ())
                v[...] = arr
            for k, a in (at or {}).items():
                v.setncattr(k, a)
        for k, a in (attrs or {}).items():
            ds.setncattr(k, a)
    os.replace(tmp, path)
    return path


def check_equal(tag, a, b):
    a, b = np.asarray(a), np.asarray(b)
    ok = a.shape == b.shape and (np.array_equal(a, b, equal_nan=True) if a.dtype.kind in 'fc' else np.array_equal(a, b))
    CHECKS.append((tag, bool(ok)))
    if not ok:
        raise AssertionError(f'check failed: {tag}')


def write_csv(rows, path):
    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', newline='') as fo:
        w = csv.DictWriter(fo, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


# ---------------------------------------------------------------- converters: each returns the list of files written (relative to the family folder)
def c_copy(e, fam):
    out = []
    for src, dst in e['params']['pairs']:
        for h in need(src):
            d = fam / dst
            tgt = d / h.name if dst.endswith('/') else d
            tgt.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(h, tgt)
            check_equal(f'copy {h.name}', np.array([h.stat().st_size]), np.array([tgt.stat().st_size]))
            out.append(str(tgt.relative_to(fam)))
    return out


def c_perstart_copy(e, fam):
    p = e['params']
    out = []
    for sysk, root in p['systems'].items():
        for f in p['fields']:
            for corr in ('raw', 'dc'):
                srcs = resolve(f'{root}/{sysk}/{f}_g15/perstart_{corr}.nc')
                if not srcs:
                    continue
                tgt = fam / p['dst_dir'] / sysk / f'{f}_g15_{corr}.nc'
                tgt.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(srcs[0], tgt)
                out.append(str(tgt.relative_to(fam)))
    return out


def c_scores_long(e, fam):
    import pandas as pd
    p = e['params']
    parts = []
    for src, systems in p['sources']:
        for h in need(src):
            for ch in pd.read_csv(h, chunksize=500000):
                ch = ch[(ch['grid'] == 'g15') & ch['system'].isin(systems)]
                if p.get('fields'):
                    ch = ch[ch['variable'].isin(p['fields'])]
                parts.append(ch)
    d = pd.concat(parts, ignore_index=True)
    if p.get('labels') and p.get('add_label'):
        d['system_label'] = d['system'].map(p['labels'])
    tgt = fam / e['dst']
    tgt.parent.mkdir(parents=True, exist_ok=True)
    d.to_csv(tgt, index=False)
    CHECKS.append((f'scores_long rows {len(d)}', len(d) > 0))
    return [e['dst']]


def c_maps_crpss(e, fam):
    import netCDF4 as nc
    p = e['params']
    out = []
    for f in p['fields']:
        sysl, data = [], {v: [] for v in p['vars']}
        for sysk, root in p['systems'].items():
            hit = resolve(f'{root}/{sysk}/{f}_g15/maps_dc.nc')
            if not hit:
                continue
            with nc.Dataset(hit[0]) as ds:
                ds.set_auto_mask(False)
                subs = [str(s) for s in ds['subset'][:]] if ds['subset'].dtype == object else [s for s in ds['subset'][:]]
                ix = [subs.index(s) for s in p['subsets']]
                for v in p['vars']:
                    a = np.asarray(ds[v][:], np.float32)[ix]
                    data[v].append(a)
                    check_equal(f'maps {sysk} {f} {v}', a, np.asarray(ds[v][:], np.float32)[ix])
                lat, lon = np.asarray(ds['lat'][:]), np.asarray(ds['lon'][:])
                wins = [str(w) for w in ds['window'][:]]
            sysl.append(sysk)
        if not sysl:
            continue
        dims = dict(system=len(sysl), subset=len(p['subsets']), window=len(wins), lat=len(lat), lon=len(lon))
        vs = [('system', np.array(sysl), ('system',), {}), ('subset', np.array(p['subsets']), ('subset',), {}), ('window', np.array(wins), ('window',), {}),
              ('lat', lat, ('lat',), {'units': 'degrees_north', 'note': 'stored 90..-90'}), ('lon', lon, ('lon',), {'units': 'degrees_east'})]
        vs += [(v, np.stack(data[v]).astype(np.float32), ('system', 'subset', 'window', 'lat', 'lon'), {'units': '1', 'long_name': v}) for v in p['vars']]
        tgt = ncw(fam / p['dst_dir'] / f'crpss_maps_dc_{f}_g15.nc', dims, vs, dict(field=f, grid='g15', correction='dc', description=e['what']))
        out.append(str(tgt.relative_to(fam)))
    return out


def c_bias_maps(e, fam):
    import netCDF4 as nc
    p = e['params']
    out = []
    for sysk, root in p['systems'].items():
        vs, dims, ok = [], {}, False
        for f in p['fields']:
            hit = resolve(f'{root}/{sysk}/{f}_g15/maps_raw.nc')
            if not hit:
                continue
            with nc.Dataset(hit[0]) as ds:
                ds.set_auto_mask(False)
                a = np.asarray(ds['bias_raw'][:], np.float32)
                if not ok:
                    dims = dict(subset=a.shape[0], window=a.shape[1], lat=a.shape[2], lon=a.shape[3])
                    vs += [('subset', np.array([str(s) for s in ds['subset'][:]]), ('subset',), {}), ('window', np.array([str(s) for s in ds['window'][:]]), ('window',), {}),
                           ('lat', np.asarray(ds['lat'][:]), ('lat',), {'units': 'degrees_north', 'note': 'stored 90..-90'}), ('lon', np.asarray(ds['lon'][:]), ('lon',), {'units': 'degrees_east'})]
                    ok = True
                vs.append((f'bias_{f}', a, ('subset', 'window', 'lat', 'lon'), {'units': p['units'][f], 'long_name': f'mean bias (ensemble mean - ERA5), raw, {f}'}))
        if ok:
            out.append(str(ncw(fam / p['dst_dir'] / f'bias_maps_{sysk}.nc', dims, vs, dict(system=sysk, description=e['what'])).relative_to(fam)))
    return out


def _agg(sysk, root):
    return np.load(need(f'{root}')[0], allow_pickle=True)


def c_agg(e, fam):
    """per-system helperB agg npz -> kind: drift (sfc_bias, ua_bias) | qbo (3 drift series) | hist (rainfall histograms)."""
    p = e['params']
    out = []
    for sysk, src in p['systems'].items():
        z = np.load(need(src)[0], allow_pickle=True)
        starts = [str(s) for s in z['starts']]
        base = dict(start=len(starts))
        sv = [('start', days_since_1970(starts), ('start',), {'units': 'days since 1970-01-01', 'calendar': 'proleptic_gregorian'})]
        if p['kind'] == 'drift':
            dims = dict(start=len(starts), lead=46, sfcvar=5, region=4, uavar=5, level=18)
            vs = sv + [('lead', np.arange(46, dtype='i4'), ('lead',), {'units': 'days'}),
                       ('sfcvar', np.array(p['sfcvar']), ('sfcvar',), {}), ('uavar', np.array(p['uavar']), ('uavar',), {}),
                       ('level', np.array(p['levels'], 'i4'), ('level',), {'units': 'hPa'}), ('region', np.array(p['regions']), ('region',), {}),
                       ('sfc_bias', z['sfc_bias'].astype('f4'), ('start', 'lead', 'sfcvar', 'region'), {'long_name': 'ensemble-mean minus ERA5, area mean (raw, no drift correction)', 'units': 'sfcvar units, see attribute sfcvar_units'}),
                       ('ua_bias', z['ua_bias'].astype('f4'), ('start', 'lead', 'uavar', 'level', 'region'), {'long_name': 'ensemble-mean minus ERA5, area mean, upper air (raw)', 'units': 'uavar units'})]
            ncw(fam / e['dst'].replace('<system>', sysk), dims, vs, dict(system=sysk, sfcvar_units=p['sfcvar_units'], uavar_units=p['uavar_units'], description=e['what']))
            check_equal(f'{sysk} sfc_bias', z['sfc_bias'].astype('f4'), _nc_read(fam / e['dst'].replace('<system>', sysk), 'sfc_bias'))
        elif p['kind'] == 'qbo':
            lat = np.linspace(-90, 90, 121)
            eq = np.abs(lat) <= 5
            i60 = int(np.argmin(np.abs(lat - 60)))
            u_em, u_o = z['ua_zm_em'][:, :, 2], z['ua_zm_O'][:, :, 2]          # [S, 46, level, lat]
            li = {int(v): i for i, v in enumerate(p['levels'])}
            with np.errstate(all='ignore'):
                ser = {'drift_eq50': (u_em - u_o)[:, :, li[50]][:, :, eq], 'drift_eq10': (u_em - u_o)[:, :, li[10]][:, :, eq]}
                ser = {k: np.nanmean(v, -1) for k, v in ser.items()}
                ser['drift_60n10'] = (u_em - u_o)[:, :, li[10], i60]
                for nm, (lv, sel) in {'eq50': (50, eq), 'eq10': (10, eq)}.items():
                    ser[f'fcst_{nm}'] = np.nanmean(u_em[:, :, li[lv]][:, :, sel], -1)
                    ser[f'era5_{nm}'] = np.nanmean(u_o[:, :, li[lv]][:, :, sel], -1)
                ser['fcst_60n10'], ser['era5_60n10'] = u_em[:, :, li[10], i60], u_o[:, :, li[10], i60]
            vs = sv + [('lead', np.arange(46, dtype='i4'), ('lead',), {'units': 'days'})] + [(k, v.astype('f4'), ('start', 'lead'), {'units': 'm s-1'}) for k, v in ser.items()]
            ncw(fam / e['dst'].replace('<system>', sysk), dict(start=len(starts), lead=46), vs, dict(system=sysk, description=e['what']))
        elif p['kind'] == 'hist':
            edges = np.concatenate([[0], np.logspace(-2, 3, 101)])
            vs = sv + [('window', np.array(['w1', 'w34', 'w56']), ('window',), {}), ('region', np.array(p['regions']), ('region',), {}),
                       ('edges', edges.astype('f4'), ('edge',), {'units': 'mm day-1'}),
                       ('hist_model', z['hist_model'].astype('f4'), ('start', 'window', 'region', 'bin'), {'long_name': 'weights (cos-lat weights x member-averaged cell-day counts) of model daily rainfall per bin, not probabilities'}),
                       ('hist_era5', z['hist_era5'].astype('f4'), ('start', 'window', 'region', 'bin'), {'long_name': 'same for ERA5'})]
            ncw(fam / e['dst'].replace('<system>', sysk), dict(start=len(starts), window=3, region=6, bin=101, edge=102), vs, dict(system=sysk, description=e['what']))
        out.append(e['dst'].replace('<system>', sysk))
    return out


def _nc_read(path, var):
    import netCDF4 as nc
    with nc.Dataset(path) as ds:
        ds.set_auto_mask(False)
        return np.asarray(ds[var][:])


def c_ifs_stack(e, fam):
    p = e['params']
    files = need(p['glob'])
    starts = [f.stem for f in files]
    Z = [np.load(f) for f in files]
    sv = [('start', days_since_1970([f'{s[:4]}-{s[4:6]}-{s[6:]}' for s in starts]), ('start',), {'units': 'days since 1970-01-01', 'calendar': 'proleptic_gregorian'})]
    if p['kind'] == 'drift':
        vs = sv + [('lead', np.arange(46, dtype='i4'), ('lead',), {'units': 'days'}), ('region', np.array(p['regions']), ('region',), {})]
        for f, u in p['fields'].items():
            vs.append((f'bias_{f}', np.stack([z[f'bias_{f}'] for z in Z]).astype('f4'), ('start', 'lead', 'region'), {'units': u, 'long_name': f'ensemble-mean minus ERA5, area mean, raw, {f}'}))
            vs.append((f'n_mem_{f}', np.array([int(z[f'n_mem_{f}']) for z in Z], 'i4'), ('start',), {'long_name': 'members used'}))
        dims = dict(start=len(files), lead=46, region=4)
    else:
        edges = np.concatenate([[0], np.logspace(-2, 3, 101)])
        vs = sv + [('window', np.array(['w1', 'w34', 'w56']), ('window',), {}), ('region', np.array(p['regions']), ('region',), {}), ('edges', edges.astype('f4'), ('edge',), {'units': 'mm day-1'}),
                   ('hist_model', np.stack([z['hist_model'] for z in Z]).astype('f4'), ('start', 'window', 'region', 'bin'), {}),
                   ('hist_era5', np.stack([z['hist_era5'] for z in Z]).astype('f4'), ('start', 'window', 'region', 'bin'), {}),
                   ('n_members_hist', np.array([int(z['n_members_hist']) for z in Z], 'i4'), ('start',), {})]
        dims = dict(start=len(files), window=3, region=6, bin=101, edge=102)
    ncw(fam / e['dst'], dims, vs, dict(system='ifs_rf', description=e['what']))
    return [e['dst']]


def c_tele_em(e, fam):
    import netCDF4 as nc
    p = e['params']
    out = []
    for sysk, src in p['systems'].items():
        hit = resolve(src)
        if not hit:
            continue
        with nc.Dataset(hit[0]) as ds:
            ds.set_auto_mask(False)
            mem = {k: np.asarray(ds[f'members_{k}'][:], np.float64) for k in ('raw', 'dc') if f'members_{k}' in ds.variables}
            obs = np.asarray(ds['obs'][:], np.float64)
            st = [str(x)[:10] for x in nc.num2date(ds['start'][:], ds['start'].units)]
            idx = [str(x) for x in ds['index'][:]]
            win = [str(x) for x in ds['window'][:]]
        n_mem = 11 if sysk.startswith('ifs_rf') else mem['raw'].shape[2]
        vs = [('index', np.array(idx), ('index',), {}), ('window', np.array(win), ('window',), {}),
              ('start', days_since_1970(st), ('start',), {'units': 'days since 1970-01-01', 'calendar': 'proleptic_gregorian'}),
              ('obs', obs.astype('f4'), ('index', 'start', 'window'), {'long_name': 'ERA5 weekly index, standardised'})]
        with np.errstate(all='ignore'):
            for k, m in mem.items():
                vs.append((f'em_all_{k}', np.nanmean(m[:, :, :n_mem], 2).astype('f4'), ('index', 'start', 'window'), {'long_name': f'ensemble mean of the first {n_mem} members, {k}'}))
                if m.shape[2] > n_mem:
                    vs.append((f'em11_{k}', np.nanmean(m[:, :, :11], 2).astype('f4'), ('index', 'start', 'window'), {'long_name': f'mean of members 0-10, {k}'}))
        out.append(str(ncw(fam / p['dst_dir'] / f'perstart_tele_index_{sysk}.nc', dict(index=len(idx), start=len(st), window=len(win)), vs,
                           dict(system=sysk, members=int(n_mem), description=e['what'])).relative_to(fam)))
    return out


def c_npz_vars(e, fam):
    """generic: one npz -> one nc; params.dims maps variable -> dim names; coordinates from ``coords``; strings kept."""
    p = e['params']
    z = np.load(need(e['srcs'][0])[0], allow_pickle=True)
    dims, vs = {}, []
    for k in z.files:
        if k in p.get('skip', []):
            continue
        a = z[k]
        dm = tuple(p['dims'].get(k, [f'{k}_d{i}' for i in range(a.ndim)]))
        for d, n in zip(dm, a.shape):
            dims[d] = n
        vs.append((k, a, dm, (p.get('units') or {}).get(k, {})))
    return [str(ncw(fam / e['dst'], dims, vs, dict(description=e['what'])).relative_to(fam))]


def c_enso_comp(e, fam):
    z = np.load(need(e['srcs'][0])[0])
    fields, groups = ['z500', 'tp24'], ['NDJFM', 'all']
    names = sorted({k.split('_', 2)[2] for k in z.files if k not in ('lat', 'lon')})
    A = np.full((len(fields), len(groups), len(names), 121, 240), np.nan, np.float32)
    for i, f in enumerate(fields):
        for j, g in enumerate(groups):
            for k, n in enumerate(names):
                key = f'{f}_{g}_{n}'
                if key in z.files:
                    A[i, j, k] = z[key]
                    check_equal(f'enso {key}', A[i, j, k], z[key])
    vs = [('field', np.array(fields), ('field',), {}), ('group', np.array(groups), ('group',), {}), ('source', np.array(names), ('source',), {}),
          ('lat', z['lat'], ('lat',), {'units': 'degrees_north'}), ('lon', z['lon'], ('lon',), {'units': 'degrees_east'}),
          ('composite', A, ('field', 'group', 'source', 'lat', 'lon'), {'units': 'z500 m2 s-2 [UNVERIFIED]; tp24 mm day-1'})]
    return [str(ncw(fam / e['dst'], dict(field=2, group=2, source=len(names), lat=121, lon=240), vs, dict(description=e['what'])).relative_to(fam))]


def c_waves(e, fam):
    out = []
    for sysk, src in e['params']['systems'].items():
        hit = resolve(src)
        if not hit:
            continue
        z = np.load(hit[0], allow_pickle=True)
        dims, vs = {}, []
        for k in z.files:
            a = z[k]
            if k == 'starts':
                dm = ('start',)
            elif k == 'freq':
                dm = ('freq',)
            elif k == 'ks':
                dm = ('k',)
            elif k == 'bands':
                dm = ('band',)
            elif k == 'filt_rows':
                dm = ('filt_row',)
            elif k.startswith('spec_'):
                dm = ('freq', 'k')
            elif k.startswith('bandpow_') or k.startswith('ok_'):
                dm = ('start',)
            elif k.startswith('filt_'):
                dm = ('start', 'band', 'filt_row', 'lead')
            else:
                dm = ()
            for d, n in zip(dm, a.shape):
                dims[d] = n
            vs.append((k, a, dm, {}))
        out.append(str(ncw(fam / e['dst'].replace('<system>', sysk), dims, vs, dict(system=sysk, description=e['what'])).relative_to(fam)))
    return out


def c_spectra_s(e, fam):
    out = []
    for sysk, src in e['params']['systems'].items():
        files = need(src)
        files = [f for f in files if not f.name.endswith('.tmp.npz') and re.fullmatch(r'\d{8}\.npz', f.name)]
        Z = [np.load(f) for f in files]
        st = [f.stem for f in files]
        vs = [('start', days_since_1970([f'{s[:4]}-{s[4:6]}-{s[6:]}' for s in st]), ('start',), {'units': 'days since 1970-01-01', 'calendar': 'proleptic_gregorian'}),
              ('lead', np.array([1, 7, 14, 28, 42], 'i4'), ('lead',), {'units': 'days'}), ('band', np.array(['global', 'NH30-60', 'SH30-60', 'TR15']), ('band',), {}),
              ('k', np.arange(121, dtype='i4'), ('k',), {'long_name': 'zonal wavenumber'}), ('member', np.arange(11, dtype='i4'), ('member',), {}), ('day', np.arange(1, 46, dtype='i4'), ('day',), {'units': 'days (lead)'})]
        for k in Z[0].files:
            a = np.stack([z[k] for z in Z])
            dm = ('start', 'lead', 'band', 'k') if a.ndim == 4 else ('start', 'member', 'day') if a.ndim == 3 else ('start', 'day')
            vs.append((k, a.astype('f8'), dm, {}))
            check_equal(f'spectra {sysk} {k}', a[0], Z[0][k])
        out.append(str(ncw(fam / e['dst'].replace('<system>', sysk), dict(start=len(st), lead=5, band=4, k=121, member=11, day=45), vs, dict(system=sysk, description=e['what'])).relative_to(fam)))
    return out


def c_itcz_perstart(e, fam):
    import netCDF4 as nc
    tgt = fam / e['dst']
    tgt.parent.mkdir(parents=True, exist_ok=True)
    with nc.Dataset(tgt, 'w', format='NETCDF4') as ds:
        ds.description = e['what']
        for sysk, src in e['params']['systems'].items():
            hit = resolve(src)
            if not hit:
                continue
            z = np.load(hit[0], allow_pickle=True)
            g = ds.createGroup(sysk)
            n = len(z['starts'])
            g.createDimension('start', n)
            g.createDimension('lead', 46)
            v = g.createVariable('start', 'i4', ('start',))
            v[:] = days_since_1970(z['starts'])
            v.units, v.calendar = 'days since 1970-01-01', 'proleptic_gregorian'
            pv = g.createVariable('products', str, ('start',))
            for i, s in enumerate(z['products']):
                pv[i] = str(s)
            for k in z.files:
                if k in ('starts', 'products'):
                    continue
                w = g.createVariable(k, 'f8', ('start', 'lead'), zlib=True, complevel=4, fill_value=np.nan)
                w[:] = z[k]
                check_equal(f'itcz {sysk} {k}', np.ma.filled(w[:], np.nan), z[k])
    return [e['dst']]


def c_filter_csv(e, fam):
    out = []
    for src, dst, col, val in e['params']['filters']:
        for h in need(src):
            rows = [r for r in csv.DictReader(open(h)) if r[col] == val]
            write_csv(rows, fam / dst / h.name)
            out.append(f'{dst}/{h.name}')
    return out


def c_mon_bias(e, fam):
    import netCDF4 as nc
    r = pickle.load(open(need(e['srcs'][0])[0], 'rb'))
    systems = ['ucs2s_v2b', 'ucs2s_plain', 'fuxi', 'ifs_rf']
    tgt = fam / e['dst']
    tgt.parent.mkdir(parents=True, exist_ok=True)
    with nc.Dataset(tgt, 'w', format='NETCDF4') as ds:
        ds.description = e['what']
        for reg, spec in r['regions'].items():
            g = ds.createGroup(reg)
            g.box_lat0_lat1_lon0_lon1 = ','.join(str(x) for x in spec[:4])
            g.months = ','.join(str(x) for x in spec[4])
            g.setncattr('region_name', spec[5])
            m0 = r['biasmap'][(reg, systems[0])]
            g.createDimension('lat', len(m0['lat']))
            g.createDimension('lon', len(m0['lon']))
            g.createDimension('system', len(systems))
            sv = g.createVariable('system', str, ('system',))
            for i, s in enumerate(systems):
                sv[i] = s
            for nm, a in (('lat', m0['lat']), ('lon', m0['lon'])):
                v = g.createVariable(nm, 'f8', (nm,))
                v[:] = a
            b = g.createVariable('bias', 'f4', ('system', 'lat', 'lon'), fill_value=np.nan)
            arr = np.stack([r['biasmap'][(reg, s)]['map'] for s in systems]).astype('f4')
            b[:] = arr
            b.units = 'mm day-1'
            check_equal(f'mon_bias {reg}', np.ma.filled(b[:], np.nan), arr)
            ib = g.createVariable('in_box', 'i1', ('lat', 'lon'))
            ib[:] = m0['inb'].astype('i1')
    return [e['dst']]


def c_mon_perstart(e, fam):
    systems = ['ucs2s_v2b', 'ucs2s_plain', 'fuxi', 'ifs_rf']
    fields = ['tp24', 't2m', 'u850']
    arrs = {k: [] for k in ('crps', 'ccT', 'ccF', 'used')}
    names = starts = None
    for f in fields:
        cols = {k: [] for k in arrs}
        for s in systems:
            hit = resolve(f'v1.5/slides_v6/work_M/extract/{s}_{f}.npz')
            if not hit:
                continue
            z = np.load(hit[0], allow_pickle=True)
            names = [str(x) for x in z['names']]
            st = [str(x) for x in z['starts']]
            starts = st if starts is None or len(st) > len(starts) else starts
            for k in arrs:
                cols[k].append((s, st, z[k]))
        for k in arrs:
            arrs[k].append(cols[k])
    S = len(starts)
    sidx = {s: i for i, s in enumerate(starts)}
    out = {k: np.full((len(systems), len(fields), S) + ((8, 8) if k != 'used' else (8,)), np.nan if k != 'used' else 0, 'f8' if k != 'used' else 'i1') for k in arrs}
    for fi in range(len(fields)):
        for k in arrs:
            for s, st, a in arrs[k][fi]:
                for j, x in enumerate(st):
                    out[k][systems.index(s), fi, sidx[x]] = a[j]
    vs = [('system', np.array(systems), ('system',), {}), ('field', np.array(fields), ('field',), {}), ('region', np.array(names), ('region',), {}),
          ('window', np.array(['w1', 'w2', 'w3', 'w4', 'w5', 'w6', 'w34', 'w56']), ('window',), {}),
          ('start', days_since_1970(starts), ('start',), {'units': 'days since 1970-01-01', 'calendar': 'proleptic_gregorian'}),
          ('crps', out['crps'], ('system', 'field', 'start', 'window', 'region'), {'long_name': 'fair CRPS of the region-mean per start (raw drift-corrected as in the v6 M family)', 'units': 'field units'}),
          ('ccT', out['ccT'], ('system', 'field', 'start', 'window', 'region'), {'long_name': 'CRPS of the trend-adjusted climatological ensemble'}),
          ('ccF', out['ccF'], ('system', 'field', 'start', 'window', 'region'), {'long_name': 'CRPS of the fixed 1991-2020 climatological ensemble'}),
          ('used', out['used'], ('system', 'field', 'start', 'window'), {'long_name': 'start scored in this window (1) or not (0)'})]
    return [str(ncw(fam / e['dst'], dict(system=len(systems), field=3, start=S, window=8, region=8), vs, dict(description=e['what'])).relative_to(fam))]


def c_land_perstart(e, fam):
    out = []
    p = e['params']
    for sysk in p['systems']:
        vs, dims = [], {}
        for f in p['fields']:
            hit = resolve(f"v1.5/slides_v6b/work_A/land/{'full' if f in ('t2m', 'tp24') else 'crps'}_{sysk}_{f}.npz")
            if not hit:
                continue
            z = np.load(hit[0], allow_pickle=True)
            sd = f'start_{f}'                                              # the start list differs by field (OLR: 185 common starts)
            dims.update({sd: len(z['starts']), 'window': len(z['windows']), 'mask': len(z['masks']), 'event': 2})
            vs.append((sd, days_since_1970(z['starts']), (sd,), {'units': 'days since 1970-01-01', 'calendar': 'proleptic_gregorian'}))
            if not any(v[0] == 'window' for v in vs):
                vs += [('window', z['windows'], ('window',), {}), ('mask', z['masks'], ('mask',), {})]
            for k in z.files:
                if k in ('starts', 'windows', 'masks', 'members'):
                    continue
                a = z[k]
                dm = (sd, 'window', 'mask', 'event')[:a.ndim] if k.startswith('bs_') else (sd, 'window', 'mask')[:a.ndim]
                if k == 'used':
                    dm = (sd, 'window')
                vs.append((f'{f}_{k}', a, dm, {}))
        out.append(str(ncw(fam / e['dst'].replace('<system>', sysk), dims, vs, dict(system=sysk, description=e['what'])).relative_to(fam)))
    return out


def c_rel_counts(e, fam):
    out = []
    for sysk in e['params']['systems']:
        for f in e['params']['fields']:
            hit = resolve(f"{e['params'].get('src_dir', 'v1.5/slides_v6/work_R/counts')}/counts_{sysk}_{f}.npz")
            if not hit:
                continue
            z = np.load(hit[0], allow_pickle=True)
            c = z['counts']
            vs = [('start', days_since_1970(z['starts']), ('start',), {'units': 'days since 1970-01-01', 'calendar': 'proleptic_gregorian'}),
                  ('variant', np.array(['members 0-10 (11)', 'all members'][:c.shape[1]]), ('variant',), {}), ('window', z['windows'], ('window',), {}),
                  ('ref', z['refs'], ('ref',), {}), ('event', z['events'], ('event',), {}), ('region', z['regions'], ('region',), {}),
                  ('k', np.arange(c.shape[6], dtype='i4'), ('k',), {'long_name': 'number of members beyond the event edge'}),
                  ('stat', np.array(['sum_w', 'sum_w_obs']), ('stat',), {}),
                  ('counts', c, ('start', 'variant', 'window', 'ref', 'event', 'region', 'k', 'stat'), {'long_name': 'cos-lat weights and weights x observed event, per number of members beyond the edge'}),
                  ('used', z['used'], ('start', 'window'), {}), ('done', z['done'], ('start',), {})]
            ncw(fam / e['dst'] / f'counts_{sysk}_{f}.nc', dict(start=c.shape[0], variant=c.shape[1], window=c.shape[2], ref=c.shape[3], event=c.shape[4], region=c.shape[5], k=c.shape[6], stat=2),
                vs, dict(system=sysk, field=f, members=int(z['members']), sampling=str(z['sampling'])))
            check_equal(f'counts {sysk} {f}', c, _nc_read(fam / e['dst'] / f'counts_{sysk}_{f}.nc', 'counts'))
            out.append(f"{e['dst']}/counts_{sysk}_{f}.nc")
    return out


def c_pointer(e, fam):
    return []


def c_maps_w3to6(e, fam):
    systems, fields, wins = None, ['t2m', 'tp24'], [3, 4, 5, 6]
    cr = np.full((2, 4, 4, 121, 240), np.nan, 'f4')
    pv, sg = cr.copy(), np.zeros(cr.shape, 'i1')
    for i, f in enumerate(fields):
        for j, w in enumerate(wins):
            z = np.load(need(f'v1.5/slides_v6/work_W/maps/crpss_maps_{f}_w{w}.npz')[0], allow_pickle=True)
            systems = [str(s) for s in z['systems']]
            cr[i, j], pv[i, j], sg[i, j] = z['crpss'], z['p'], z['sig']
            starts, alpha = z['starts'], float(z['alpha'])
    lat = np.linspace(90, -90, 121)
    lon = np.arange(240) * 1.5
    vs = [('field', np.array(fields), ('field',), {}), ('window', np.array([f'w{w}' for w in wins]), ('window',), {}), ('system', np.array(systems), ('system',), {}),
          ('lat', lat, ('lat',), {'units': 'degrees_north', 'note': 'stored 90..-90 (coordinates reconstructed: not stored in the npz)'}), ('lon', lon, ('lon',), {'units': 'degrees_east'}),
          ('crpss', cr, ('field', 'window', 'system', 'lat', 'lon'), {'long_name': 'CRPSS vs trend-adjusted climatology, drift-corrected'}),
          ('p', pv, ('field', 'window', 'system', 'lat', 'lon'), {'long_name': 'two-sided p of CRPSS = 0 (normal approximation from the block-bootstrap SE)'}),
          ('sig', sg, ('field', 'window', 'system', 'lat', 'lon'), {'long_name': 'significant after FDR control (Wilks 2016)'})]
    return [str(ncw(fam / e['dst'], dict(field=2, window=4, system=4, lat=121, lon=240), vs, dict(alpha_fdr=alpha, n_starts=len(starts), starts=','.join(str(s) for s in starts), description=e['what'])).relative_to(fam))]


CONV = {k[2:]: v for k, v in globals().items() if k.startswith('c_')}


# ---------------------------------------------------------------- README, checksums, main
def introspect(path):
    p = Path(path)
    try:
        if p.suffix == '.csv':
            with open(p) as f:
                hdr = f.readline().strip()
                n = sum(1 for _ in f)
            return f'{n} rows; columns: {hdr[:400]}'
        if p.suffix == '.nc':
            import netCDF4 as nc
            with nc.Dataset(p) as ds:
                def desc(g):
                    d = ', '.join(f'{k}={len(v)}' for k, v in g.dimensions.items())
                    v = ', '.join(g.variables)
                    return f'dims {d}; variables {v}'
                s = desc(ds)
                if ds.groups:
                    s += '; groups ' + ', '.join(ds.groups)
                return s[:600]
    except Exception as ex:  # noqa: BLE001
        return f'(unreadable: {ex})'
    return ''


def sha(path, n=12):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for ch in iter(lambda: f.read(1 << 22), b''):
            h.update(ch)
    return h.hexdigest()


def commit():
    try:
        r = subprocess.run(['git', '-C', str(_A), 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip()
        d = subprocess.run(['git', '-C', str(_A), 'status', '--porcelain', '--', str(_A)], capture_output=True, text=True).stdout.strip()
        b = subprocess.run(['git', '-C', str(_A), 'rev-parse', '--abbrev-ref', 'HEAD'], capture_output=True, text=True).stdout.strip()
        return r, b, bool(d)
    except Exception:  # noqa: BLE001
        return 'unknown', 'unknown', True


def main(argv=None):
    import yaml
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--manifest', default=str(_A / 'configs/export_metrics.yaml'))
    ap.add_argument('--out', required=True)
    ap.add_argument('--family', nargs='*')
    ap.add_argument('--id', nargs='*')
    ap.add_argument('--no-readme', action='store_true')
    a = ap.parse_args(argv)
    man = yaml.safe_load(open(a.manifest))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    log = {}
    rc, branch, dirty = commit()
    for e in man['entries']:
        if (a.family and e['family'] not in a.family) or (a.id and e['id'] not in a.id):
            continue
        fam = out / e['family']
        fam.mkdir(parents=True, exist_ok=True)
        try:
            files = CONV[e['conv']](e, fam)
            log[e['id']] = dict(files=files, status='ok')
            print('ok', e['id'], len(files), 'files', flush=True)
        except FileNotFoundError as ex:
            if e.get('optional'):
                log[e['id']] = dict(files=[], status=f'optional, source missing: {ex}')
                print('skip (optional)', e['id'], ex, flush=True)
            else:
                raise
    (out / 'export_log.json').write_text(json.dumps(dict(commit=rc, branch=branch, dirty=dirty, made=dt.datetime.now(dt.timezone.utc).isoformat(timespec='seconds'),
                                                         checks=CHECKS, entries=log), indent=1))
    if not a.no_readme:
        write_readme(man, out, log, rc, branch)
    files = sorted(p for p in out.rglob('*') if p.is_file() and p.name not in ('SHA256SUMS',))
    with open(out / 'SHA256SUMS', 'w') as fo:
        for p in files:
            fo.write(f'{sha(p, 64)}  {p.relative_to(out)}\n')
    tot = sum(p.stat().st_size for p in files)
    print(f'{len(files)} files, {tot / 1e6:.1f} MB; commit {rc} ({branch}){" DIRTY" if dirty else ""}')


def write_readme(man, out, log, rc, branch):
    L = [man['readme_header'].replace('{commit}', rc).replace('{branch}', branch).replace('{made}', dt.date.today().isoformat()), '', '## Files', '']
    by = {}
    for e in man['entries']:
        by.setdefault(e['family'], []).append(e)
    for fam, es in by.items():
        L += [f'### {fam}/', '']
        for e in es:
            files = log.get(e['id'], {}).get('files', [])
            if not files:
                continue
            tot = sum((out / fam / f).stat().st_size for f in files if (out / fam / f).exists())
            L.append(f"#### `{fam}/{e['dst'] or ''}` — {e['id']} ({len(files)} file(s), {tot / 1e6:.1f} MB)")
            for k in ('what', 'dims_units', 'systems', 'starts', 'members', 'reference', 'drift', 'grading_rule', 'producer', 'figures', 'notes'):
                if e.get(k):
                    L.append(f'- **{k.replace("_", " ")}:** {str(e[k]).strip()}')
            L.append(f"- **recompute:** `{e.get('recompute', e.get('producer', ''))}`" if e.get('recompute') else '')
            L.append('- **files:**')
            for f in files[:60]:
                pth = out / fam / f
                if pth.exists():
                    L.append(f'  - `{fam}/{f}` — {pth.stat().st_size / 1e6:.2f} MB; {introspect(pth)}')
            if len(files) > 60:
                L.append(f'  - … {len(files) - 60} more files of the same kind')
            L.append('')
    if man.get('readme_footer'):
        L += [man['readme_footer']]
    (out / 'README.md').write_text('\n'.join(L))


if __name__ == '__main__':
    main()
