"""Land masks on the common 1.5 deg grid (v4 land-only figures).
land_pkg  = package land (ERA5 lsm >= 0.5, includes Antarctica and Greenland)  -> used only for the blocking checks
land      = land_pkg minus Antarctica (all cells south of 60S) minus the Greenland ice sheet (the land cells of the connected land component
            inside 59.5-84N, 286-350E that contains the seed cell 72N 320E; Iceland and the Canadian Arctic islands are separate components or
            are listed in the printout)
land_tropics = land and |lat| <= 20; land_conus = land inside 25-50N, 235-295E.
Weights: cos(lat). All masks are 0/1 float [121, 240], lat ascending (0 ... 360E)."""
import os
from pathlib import Path
import numpy as np
from scipy import ndimage

R = Path(os.environ.get('AURORA_ROOT', '/lus/flare/projects/S2Storm/s2storm'))
LAT = np.linspace(-90, 90, 121)
LON = np.arange(240) * 1.5


def build():
    lsm = np.load(R / 'data/era5_bing_1p5/lsm.npy')
    land_pkg = lsm >= 0.5
    box = (LAT[:, None] >= 59.5) & (LAT[:, None] <= 84) & (LON[None] >= 286) & (LON[None] <= 350)
    lab, n = ndimage.label(land_pkg & box)                      # 4-connectivity
    seed = lab[np.argmin(abs(LAT - 72)), np.argmin(abs(LON - 320))]
    assert seed > 0
    green = lab == seed
    anta = LAT[:, None] <= -60 + 0 * LON[None]
    land = land_pkg & ~green & ~anta
    m = dict(all=np.ones_like(lsm, float), land_pkg=land_pkg.astype(float), ocean_pkg=(~land_pkg).astype(float), land=land.astype(float),
             land_tropics=(land & (abs(LAT[:, None]) <= 20)).astype(float),
             land_conus=(land & (LAT[:, None] >= 25) & (LAT[:, None] <= 50) & (LON[None] >= 235) & (LON[None] <= 295)).astype(float))
    info = dict(green_cells=int(green.sum()), anta_cells=int((land_pkg & anta).sum()), n_land_pkg=int(land_pkg.sum()))
    return m, info, green


def stats():
    m, info, green = build()
    w = np.cos(np.deg2rad(LAT))[:, None] * np.ones((1, 240))
    out = {k: (int(v.sum()), float((w * v).sum())) for k, v in m.items()}
    return out, info, green


if __name__ == '__main__':
    o, i, g = stats()
    for k, (n, ws) in o.items():
        print(f'{k:13s} cells {n:6d}  sum cos-lat weights {ws:10.2f}')
    print(i)
    yy, xx = np.nonzero(g)
    print('Greenland component lat range', LAT[yy].min(), LAT[yy].max(), 'lon range', LON[xx].min(), LON[xx].max())
