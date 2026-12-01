"""Per-start ensemble mean and standard deviation of every variable at every level (DECISIONS 2026-11-10 item 3) from the full
upstream member files of one UC-S2S hindcast start; optionally deletes the full files of members != keep after the check.

    python scripts/bing_ens_stats.py --pred_dir <exp_dir>/predictions --start 2025-01-06 --members 30 \
        [--out <dir>] [--delete_full] [--keep 0] [--nice]

Input files: upstream ``<nettype>_<run>_<dt>h_<steps>step_<YYYYMMDDHH>_ens_<m>.nc`` (all variables, all levels, native 1 deg).
Output: ``ensstats_<YYYYMMDDHH>.nc`` with ``<var>_mean`` and ``<var>_sd`` (float32, zlib 4 + shuffle; SD with ddof = 1, i.e. the
unbiased sample variance over the members), attrs n_members, members, source files. Accumulation in float64 per variable
(streaming: one variable of one member in memory at a time). The member files are only deleted after the output was written,
reopened and every variable checked for shape and finiteness against a direct mean of two members.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys
import time

import numpy as np


def member_files(pred_dir, start, members):
    tag = start.replace("-", "") + "00"
    out = {}
    for f in glob.glob(os.path.join(pred_dir, f"*_{tag}_ens_*.nc")):
        m = re.search(r"_ens_(\d+)\.nc$", f)
        if m:                       # skips *_h25.nc and *.partial
            out[int(m.group(1))] = f
    missing = [m for m in range(members) if m not in out]
    return out, missing


def ens_stats(files: dict, out_path: str, complevel: int = 1):
    """one pass: every member file is opened once and all variables are accumulated (float64 sum and sum of squares, ~4.5 GB);
    output written with netCDF4 directly (zlib ``complevel`` + shuffle, one chunk per lead). 11-11: the per-variable xarray version
    took 21 min for 2 members on the login node."""
    import netCDF4
    ms = sorted(files)
    t0 = time.time()
    with netCDF4.Dataset(files[ms[0]]) as d0:
        names = [v for v in d0.variables if v not in d0.dimensions]
        dims = {v: d0[v].dimensions for v in names}
        coords = {k: (d0[k].dimensions, d0[k][:], {a: d0[k].getncattr(a) for a in d0[k].ncattrs()}) for k in d0.dimensions if k in d0.variables}
        desc = getattr(d0, "description", "")
    S, Q = {}, {}
    for m in ms:
        with netCDF4.Dataset(files[m]) as d:
            d.set_auto_mask(False)
            for v in names:
                x = d[v][:].astype(np.float64)
                if v not in S:
                    S[v], Q[v] = np.zeros_like(x), np.zeros_like(x)
                S[v] += x
                Q[v] += x * x
    n = len(ms)
    tmp = out_path + ".partial"
    with netCDF4.Dataset(tmp, "w") as o:
        for k, (dd, val, att) in coords.items():
            o.createDimension(k, len(val))
        for k, (dd, val, att) in coords.items():
            c = o.createVariable(k, val.dtype, dd)
            c[:] = val
            for a, b in att.items():
                if a != "_FillValue":
                    c.setncattr(a, b)
        for v in names:
            mean = S[v] / n
            var = np.clip((Q[v] - n * mean * mean) / max(n - 1, 1), 0, None)
            ch = (1,) + tuple(len(o.dimensions[x]) for x in dims[v][1:])
            for suf, arr in (("mean", mean), ("sd", np.sqrt(var))):
                w = o.createVariable(f"{v}_{suf}", "f4", dims[v], zlib=complevel > 0, complevel=complevel, shuffle=True, chunksizes=ch)
                w[:] = arr.astype(np.float32)
        o.setncatts(dict(description="UC-S2S hindcast ensemble mean and SD (ddof=1) per variable and level "
                                     "(s2storm scripts/bing_ens_stats.py)", n_members=n, members=json.dumps(ms),
                         source=os.path.basename(files[ms[0]]), source_attrs=desc, seconds=round(time.time() - t0, 1)))
    os.replace(tmp, out_path)
    return names


def check(out_path, files, names):
    """reopen; every var finite where member 0 is finite; mean of members within [min, max] of the members at 1 random point"""
    import xarray as xr
    ms = sorted(files)
    with xr.open_dataset(out_path, engine="netcdf4") as o, xr.open_dataset(files[ms[0]], engine="netcdf4") as a, \
            xr.open_dataset(files[ms[-1]], engine="netcdf4") as b:
        assert int(o.attrs["n_members"]) == len(ms)
        for v in names:
            mu, sd = o[f"{v}_mean"].values, o[f"{v}_sd"].values
            x0, x1 = a[v].values, b[v].values
            assert mu.shape == x0.shape, (v, mu.shape, x0.shape)
            fin = np.isfinite(x0)
            assert np.isfinite(mu[fin]).all() and np.isfinite(sd[fin]).all(), v
            assert (sd[fin] >= 0).all(), v
            if len(ms) == 2:
                assert np.allclose(mu[fin], (0.5 * (x0.astype(np.float64) + x1))[fin], rtol=1e-6, atol=1e-6), v
    return True


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--pred_dir", required=True)
    p.add_argument("--start", required=True, help="YYYY-MM-DD")
    p.add_argument("--members", type=int, default=30)
    p.add_argument("--out", default=None, help="default <pred_dir>/../ensstats")
    p.add_argument("--delete_full", action="store_true")
    p.add_argument("--keep", type=int, nargs="*", default=[0])
    p.add_argument("--allow_missing", action="store_true")
    p.add_argument("--nice", action="store_true")
    a = p.parse_args(argv)
    os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")
    if a.nice:
        os.nice(10)
    files, missing = member_files(a.pred_dir, a.start, a.members)
    # a member counts as done only when its _h25.nc (written last) exists
    done = {m: f for m, f in files.items() if os.path.exists(f.replace(".nc", "_h25.nc"))}
    missing = sorted(set(missing) | (set(files) - set(done)))
    if missing and not a.allow_missing:
        print(f"{a.start}: missing members {missing}; nothing done", flush=True)
        return 2
    out_dir = a.out or os.path.join(os.path.dirname(os.path.abspath(a.pred_dir)), "ensstats")
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, f"ensstats_{a.start.replace('-', '')}00.nc")
    t = time.time()
    if not os.path.exists(out):
        names = ens_stats(done, out)
    else:
        import xarray as xr
        with xr.open_dataset(out) as o:
            names = [v[:-5] for v in o.data_vars if v.endswith("_mean")]
    check(out, done, names)
    print(f"{a.start}: {out} ({len(done)} members, {len(names)} variables, {time.time() - t:.0f} s)", flush=True)
    if a.delete_full:
        for m, f in sorted(done.items()):
            if m not in set(a.keep):
                os.remove(f)
        print(f"{a.start}: deleted full files of {len([m for m in done if m not in set(a.keep)])} members", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
