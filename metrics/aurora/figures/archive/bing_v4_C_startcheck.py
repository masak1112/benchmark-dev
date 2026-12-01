"""v4: do the C-family common-start sets / group definitions change when UC-S2S SST-anomaly is dropped?"""
import sys as _sys, pathlib as _pl
_A = next(q for q in _pl.Path(__file__).resolve().parents if (q / 'aurora_eval').is_dir())
_sys.path[:0] = [str(_A)] + [str(_A / d) for d in ('scripts', 'figures', 'figures/earlier_sets', 'figures/archive')]
import os
import sys, json
from pathlib import Path
import numpy as np
import helperc_v3_tables as T
from aurora_eval import bing_helperc as HC
out = {}
ALL = ['ucs2s_sstanom', 'ucs2s_plain', 'fuxi', 'ifs_rf']; NO = ['ucs2s_plain', 'fuxi', 'ifs_rf']
# MJO
D = {s: T.load_mjo(s, 'full') for s in ALL}
def mjo_common(syss):
    st = HC.common_starts([D[s]['starts'] for s in syss])
    Dd = {s: T.subset(D[s], st) for s in syss}
    ok = np.ones(len(st), bool)
    for s in syss:
        ok &= np.isfinite(Dd[s]['dc'][:, :, 1:]).all((1, 2, 3)) & np.isfinite(Dd[s]['obs'][:, 1:]).all((1, 2))
    return [d for d, o in zip(st, ok) if o]
a, b = mjo_common(ALL), mjo_common(NO)
out['mjo_full'] = dict(n_with=len(a), n_without=len(b), identical=a == b)
# init / obs equality sstanom vs plain on the common starts
Da = {s: T.subset(D[s], a) for s in ('ucs2s_sstanom', 'ucs2s_plain')}
out['init_equal'] = bool(np.array_equal(Da['ucs2s_sstanom']['init'], Da['ucs2s_plain']['init'], equal_nan=True))
out['obs_equal'] = bool(np.array_equal(Da['ucs2s_sstanom']['obs'], Da['ucs2s_plain']['obs'], equal_nan=True))
G1 = T.groups_of(a, Da['ucs2s_sstanom']['init'])[0]; G2 = T.groups_of(a, Da['ucs2s_plain']['init'])[0]
out['groups_equal'] = all(np.array_equal(G1[k], G2[k]) for k in G1)
out['group_n'] = {k: int(v.sum()) for k, v in G2.items()}
# tele
import xarray as xr, helperc_c04_tele as H4
def tele_starts(syss):
    L = {}; E = {}
    for s in ALL:
        ds = xr.open_dataset(HC.MODES / 'tele' / f'perstart_tele_{T.FILE.get(s, s)}.nc')
        win = [str(w) for w in ds.window.values]; j = [win.index(w) for w in H4.WKS + ['w34']]
        L[s] = HC.to_dates(ds.start.values)
        em = np.moveaxis(ds.members_raw.values[:, :, :T.NMEM][..., j].mean(2), 1, 0)
        E[s] = dict(zip(L[s], np.isfinite(em[:, :, :6]).all((1, 2)))); ds.close()
    st = HC.common_starts([L[s] for s in syss])
    return [d for d in st if all(E[s][d] for s in syss)], L
a, L = tele_starts(ALL); b, _ = tele_starts(NO)
out['tele'] = dict(n_with=len(a), n_without=len(b), identical=a == b, n_DJF_with=sum(d.month in (12, 1, 2) for d in a), n_DJF_without=sum(d.month in (12, 1, 2) for d in b))
out['tele_starts_per_system'] = {s: len(L[s]) for s in ALL}
# waves
Z = {s: [str(x) for x in np.load(HC.OUTC / 'waves' / f'{s}.npz')['starts']] for s in ALL}
ca = sorted(set.intersection(*[set(Z[s]) for s in ALL])); cb = sorted(set.intersection(*[set(Z[s]) for s in NO]))
out['waves_common'] = dict(n_with=len(ca), n_without=len(cb), identical=ca == cb, n_per_system={s: len(v) for s, v in Z.items()})
# hov (same common set as mjo)
json.dump(out, open(os.environ.get('AURORA_ROOT', '/lus/flare/projects/S2Storm/s2storm') + '/runs/bing/eval/v1.5/slides_v4/logs/C_commonstart_check.json', 'w'), indent=1)
print(json.dumps(out, indent=1))
