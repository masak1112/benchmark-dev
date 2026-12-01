"""v5: are the A-family common-start sets unchanged when the old plain run is replaced by ucs2s_v2b? Same definitions as
bing_slides_v3_A_tables.load()/used_common(); compares the v4 set (plain, FuXi, ifs_rf) with the v5 set (v2b, FuXi, ifs_rf) per field and window.
Writes slides_v5/logs_A/commonstart_check_v5.json."""
import sys as _sys, pathlib as _pl
_A = next(q for q in _pl.Path(__file__).resolve().parents if (q / 'aurora_eval').is_dir())
_sys.path[:0] = [str(_A)] + [str(_A / d) for d in ('scripts', 'figures', 'figures/earlier_sets', 'figures/archive')]
import json, os, sys
from pathlib import Path
for k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ.setdefault(k, '4')
os.environ.setdefault('HDF5_USE_FILE_LOCKING', 'FALSE')
import bing_v5_cfg as CFG
import bing_ifs_compare as IC
from aurora_eval.bing_eval import core as K
EV = CFG.EV5
FIELDS = ['t2m', 'tp24', 'z500', 'sst', 'olr', 'u850']
out = {}
for f in FIELDS:
    S = {n: IC.Sys(EV, n, f) for n in ['ucs2s_plain', 'ucs2s_v2b', 'fuxi', 'ifs_rf']} if (EV / 'score/ucs2s_plain').exists() else None
    if S is None:
        raise SystemExit('need ev_ifs/score/ucs2s_plain (test tree) - use BING_V5_SYS=ucs2s_v2b after linking')
    S = {n: s for n, s in S.items() if s.ok}
    base = set(S['ifs_rf'].starts) if 'ifs_rf' in S else set(IC.Sys(EV, 'ifs_rf', 't2m').starts)
    for wn in K.WK:
        w = K.WK.index(wn)
        res = {}
        for tag, names in (('v4_plain', [n for n in S if n != 'ucs2s_v2b']), ('v5_v2b', [n for n in S if n != 'ucs2s_plain'])):
            c = sorted(base.intersection(*[set(S[n].starts) for n in names]))
            res[tag] = [s for s in c if all(IC._used(S[n], [s], w)[0] for n in names)]
        out[f'{f}|{wn}'] = dict(n_v4=len(res['v4_plain']), n_v5=len(res['v5_v2b']), identical=res['v4_plain'] == res['v5_v2b'],
                                n_plain_all=len(S['ucs2s_plain'].starts), n_v2b_all=len(S['ucs2s_v2b'].starts), n_fuxi_all=len(S['fuxi'].starts))
    print(f, {k: (v['n_v4'], v['n_v5'], v['identical']) for k, v in out.items() if k.startswith(f + '|') and k.endswith(('w12', 'w34', 'w56'))}, flush=True)
d = CFG.V5 / 'logs_A'
d.mkdir(exist_ok=True)
json.dump(out, open(d / 'commonstart_check_v5.json', 'w'), indent=1)
print('ALL identical:', all(v['identical'] for v in out.values()))
