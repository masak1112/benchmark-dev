#!/usr/bin/env python
"""
Regrid ECMWF IFS reforecast (S2S database, 1.5 deg, control + 10 perturbed = 11 members) precipitation to the
2-deg India grid, in the layout of `postprocess_ucs2s.py` (tp(init_time, member, day, lat, lon), mm/day, day 0 = 0).

Input  (Aurora): <IFS_RF_ROOT>/<YYYYMMDD>/p1sfc.grib, GRIB `tp` accumulated from step 0 (kg m-2 = mm),
       steps 0, 24, ..., 1104 h, 240 x 121 grid.  Daily total of step k = tp(24k) - tp(24(k-1)), i.e. the 24 h
       ending at init + k days 00 UTC (the UC-S2S convention, day_offset 0).
Regridding: first-order conservative with the same overlap-weight code as the UC-S2S postprocess
       (common.india_regridder).  Needs eccodes: PYTHONPATH=<s2storm>/envs/bing_pylib.

Usage: python ifs_rf_to_tp.py --years 2019 ... --months 5 6 7 --workers 40
Env:   MONSOON_IFS_RF_ROOT (default Aurora runs/bing/ifs_rf/data), MONSOON_REGRID.
"""
import argparse
import os
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

import config as C
import common as U

ROOT = Path(os.environ.get("MONSOON_IFS_RF_ROOT", "/lus/flare/projects/S2Storm/s2storm/runs/bing/ifs_rf/data"))
NLEAD = 46


def read_tp(path):
    """-> {member number: {end step h: [lat asc, lon] accumulated tp (mm)}}"""
    import eccodes
    out = {}
    with open(path, "rb") as f:
        while True:
            h = eccodes.codes_grib_new_from_file(f)
            if h is None:
                break
            try:
                if eccodes.codes_get(h, "shortName") != "tp":
                    continue
                num = int(eccodes.codes_get(h, "number"))
                end = int(str(eccodes.codes_get(h, "stepRange")).split("-")[-1])
                nj, ni = eccodes.codes_get(h, "Nj"), eccodes.codes_get(h, "Ni")
                x = eccodes.codes_get_values(h).reshape(nj, ni).astype("float64")
                if eccodes.codes_get(h, "latitudeOfFirstGridPointInDegrees") > 0:
                    x = x[::-1]
                out.setdefault(num, {})[end] = x
            finally:
                eccodes.codes_release(h)
    return out


def one_start(date):
    raw = read_tp(ROOT / date / "p1sfc.grib")
    lat, lon = np.linspace(-90, 90, 121), np.arange(240) * 1.5
    rg = U.india_regridder(lat, lon)
    mem = sorted(raw)
    tp = np.zeros((len(mem), NLEAD, len(C.INDIA_LATS), len(C.INDIA_LONS)), "float32")
    for i, n in enumerate(mem):
        d = raw[n]
        for k in range(1, NLEAD):
            if 24 * k in d and 24 * (k - 1) in d:
                tp[i, k] = rg(np.clip(d[24 * k] - d[24 * (k - 1)], 0, None))
            else:
                tp[i, k] = np.nan
    return date, mem, tp


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--years", nargs="+", type=int, default=C.EVAL_YEARS)
    ap.add_argument("--months", nargs="+", type=int, default=list(C.ONSET_INIT_MONTHS))
    ap.add_argument("--workers", type=int, default=32)
    a = ap.parse_args()
    dates = sorted(d for d in os.listdir(ROOT) if re.fullmatch(r"\d{8}", d))
    out_dir = U.ensure_dir(C.MODELS["ifs_rf"]["tp_dir"])
    with ProcessPoolExecutor(a.workers) as ex:
        for y in a.years:
            ds_y = [d for d in dates if int(d[:4]) == y and int(d[4:6]) in a.months]
            res = list(ex.map(one_start, ds_y))
            n_mem = max(len(r[1]) for r in res)
            tp = np.full((len(res), n_mem, NLEAD, len(C.INDIA_LATS), len(C.INDIA_LONS)), np.nan, "float32")
            for i, (_, mem, t) in enumerate(res):
                tp[i, :len(mem)] = t
            inits = pd.DatetimeIndex([pd.Timestamp(r[0]) for r in res])
            ds = xr.Dataset({"tp": (("init_time", "member", "day", "lat", "lon"), tp)},
                            coords=dict(init_time=inits.values, member=np.arange(n_mem), day=np.arange(NLEAD),
                                        lat=np.array(C.INDIA_LATS), lon=np.array(C.INDIA_LONS)))
            ds["tp"].attrs = dict(units="mm/day", long_name="Total precipitation (24 h)",
                                  convention="day k = 24 h accumulation ending at init + k days 00 UTC; day 0 = 0")
            ds.attrs = dict(model="IFS reforecast", source=str(ROOT), script=os.path.abspath(__file__),
                            regrid="first-order conservative, 1.5 deg -> 2 deg India grid")
            fn = out_dir / f"{y}.nc"
            ds.to_netcdf(fn, encoding={"tp": dict(zlib=True, complevel=1)})
            print(f"{y}: {len(res)} inits x {n_mem} members -> {fn}", flush=True)


if __name__ == "__main__":
    main()
