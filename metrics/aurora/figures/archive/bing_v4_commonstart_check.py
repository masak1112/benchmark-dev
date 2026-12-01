"""v4: does the common-start set of the A-family tables change when UC-S2S SST-anomaly is dropped?
Same definitions as bing_slides_v3_A_tables.load()/used_common(): per field, starts that ifs_rf and every listed system scored,
then (per window) the starts every listed system actually used."""
import sys as _sys, pathlib as _pl
_A = next(q for q in _pl.Path(__file__).resolve().parents if (q / 'aurora_eval').is_dir())
_sys.path[:0] = [str(_A)] + [str(_A / d) for d in ('scripts', 'figures', 'figures/earlier_sets', 'figures/archive')]
import os, sys, json
from pathlib import Path
for k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ.setdefault(k, '4')
os.environ.setdefault('HDF5_USE_FILE_LOCKING', 'FALSE')
import bing_ifs_compare as IC
from aurora_eval.bing_eval import core as K

R = Path(os.environ.get('AURORA_ROOT', '/lus/flare/projects/S2Storm/s2storm'))
EV = R / 'runs/bing/eval/ifs'
FIELDS = ['t2m', 'tp24', 'z500', 'sst', 'olr', 'u850']
out = {}
for f in FIELDS:
    S = {n: IC.Sys(EV, n, f) for n in ['ucs2s_sstanom', 'ucs2s_plain', 'fuxi', 'ifs_rf']}
    S = {n: s for n, s in S.items() if s.ok}
    base = set(S['ifs_rf'].starts) if 'ifs_rf' in S else set(IC.Sys(EV, 'ifs_rf', 't2m').starts)
    def common(names):
        return sorted(base.intersection(*[set(S[n].starts) for n in names]))
    for wn in K.WK:
        w = K.WK.index(wn)
        res = {}
        for tag, names in (('with_sstanom', list(S)), ('without_sstanom', [n for n in S if n != 'ucs2s_sstanom'])):
            c = common(names)
            st = [s for s in c if all(IC._used(S[n], [s], w)[0] for n in names)]
            res[tag] = st
        a, b = res['with_sstanom'], res['without_sstanom']
        out[f'{f}|{wn}'] = dict(n_with=len(a), n_without=len(b), identical=a == b, extra=sorted(set(b) - set(a)),
                                sstanom_n_all=len(S['ucs2s_sstanom'].starts), plain_n_all=len(S['ucs2s_plain'].starts), fuxi_n_all=len(S['fuxi'].starts))
    print(f, {k: (v['n_with'], v['n_without'], v['identical']) for k, v in out.items() if k.startswith(f + '|') and k.endswith(('w34', 'w12', 'w1'))}, flush=True)
json.dump(out, open(R / 'runs/bing/eval/v1.5/slides_v4/logs/commonstart_check.json', 'w'), indent=1)
print('ALL identical:', all(v['identical'] for v in out.values()))
