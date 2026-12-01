"""v6 A family: land/ocean CRPSS table for four systems (ucs2s_v2b, ucs2s_plain, fuxi, ifs_rf) and windows w34 + w56 on the IFS-reforecast common
starts. Same code as bing_slides_v3_A_tables.landocean_rows (v3/v4/v5), with the window looped and the system list extended.
    python bing_v6_A_landocean.py            # -> work_A/tables_4s/landocean_common_4s.csv
"""
import sys as _sys, pathlib as _pl
_A = next(q for q in _pl.Path(__file__).resolve().parents if (q / 'aurora_eval').is_dir())
_sys.path[:0] = [str(_A)] + [str(_A / d) for d in ('scripts', 'figures', 'figures/earlier_sets', 'figures/archive')]
import os
import sys
from pathlib import Path

import numpy as np  # noqa: E402

import bing_slides_v3_A_tables as T  # noqa: E402
from aurora_eval.bing_eval import core as K  # noqa: E402
from aurora_eval.bing_eval import scorecard as SC  # noqa: E402
from aurora_eval.bing_eval import stats as ST  # noqa: E402

V6 = Path(os.environ.get('AURORA_ROOT', '/lus/flare/projects/S2Storm/s2storm') + '/runs/bing/eval/v1.5/slides_v6/work_A')
T.AI = ['ucs2s_v2b', 'ucs2s_plain', 'fuxi']
T.EV = V6 / 'ev4'
T.HA = V6 / 'ha4'
R = T.R


def main():
    import json
    K.set_lsm(np.load(R / 'data/era5_bing_1p5/lsm.npy'))
    mk = K.masks('g15')
    land = mk['land'] > 0
    names, wts = [], []
    for rn in ['global', 'tropics', 'nh_extratropics', 'sh_extratropics', 'conus']:
        for sfx, lm in (('land', land), ('ocean', ~land)):
            names.append(f'{rn}|{sfx}')
            wts.append((K.cosw('g15') * mk[rn] * lm).ravel())
    Wm = np.stack(wts, 1)
    REF, AI, EV, HA = T.REF, T.AI, T.EV, T.HA
    out = []
    for f in ('t2m', 'tp24', 'z500'):
        S, common = T.load(f)
        for wn in ('w34', 'w56'):
            w = K.WK.index(wn)
            st = T.used_common(S, common, w)
            hv = T.halves(st)
            per = {}
            for n in AI:
                d = np.load(HA / 'landocean' / f'lo_{n}_{f}.npz')
                pos = {s: i for i, s in enumerate(d['starts'])}
                ix = np.array([pos[s] for s in st])
                wi = list(d['windows']).index(wn)
                per[n] = {k: d[k][ix, wi] for k in ('crps', 'cc_fixed', 'cc_trend')}
            sd = EV / 'score' / REF / f'{f}_g15'
            dj = json.loads((sd / 'done_dc.json').read_text())
            vd = Path(dj['verif'])
            vpos = {s: i for i, s in enumerate(json.loads((vd / 'meta.json').read_text())['starts'])}
            spos = {s: i for i, s in enumerate(dj['starts'])}
            per[REF] = {}
            for k, fn, ixs in (('crps', sd / 'crps_dc.npy', [spos[s] for s in st]), ('cc_fixed', vd / 'CCfixed.npy', [vpos[s] for s in st]),
                               ('cc_trend', vd / 'CCtrend.npy', [vpos[s] for s in st])):
                A = np.load(fn, mmap_mode='r')
                X = np.stack([np.asarray(A[i, w], np.float64).ravel() for i in ixs])
                ok = np.isfinite(X)
                with np.errstate(invalid='ignore', divide='ignore'):
                    per[REF][k] = np.where(ok, X, 0) @ Wm / (ok.astype(np.float64) @ Wm)
            for n, dd in per.items():
                for ri, rr in enumerate(names):
                    rn, sf = rr.split('|')
                    c = dd['crps'][:, ri]
                    for ref in ('fixed', 'trend'):
                        cr = dd[f'cc_{ref}'][:, ri]

                        def stat(q, c=c, cr=cr):
                            return 1 - np.nansum(c[q]) / np.nansum(cr[q])
                        full, ci, _ = ST.boot_scalar(stat, len(st), 4, 1000, T.SEED)
                        out.append(dict(system=n, field=f, window=wn, region=rn, surface=sf, reference=ref, crpss=full, ci_lo=ci[0],
                                        ci_hi=ci[1], v_half1=stat(hv[0]), v_half2=stat(hv[1]), n_starts=len(st)))
            T.log('landocean', f, wn, len(st))
    (V6 / 'tables_4s').mkdir(parents=True, exist_ok=True)
    SC.write_csv(out, V6 / 'tables_4s' / 'landocean_common_4s.csv')


if __name__ == '__main__':
    main()
