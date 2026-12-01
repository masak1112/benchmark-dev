"""W blocking test, part 1: crpss rows of the W pipeline (3 v5 systems) vs v5 tables_A/system_common.csv (max |diff| of value, ci_lo, ci_hi, halves); plain rows vs the v5
blocking-test table of the old system (independent v5 run)."""
import os
import csv, json, sys
import numpy as np
V6 = os.environ.get('AURORA_ROOT', '/lus/flare/projects/S2Storm/s2storm') + '/runs/bing/eval/v1.5/'
def rd(p): return list(csv.DictReader(open(p)))
new = {(r['system'], r['field'], r['window'], r['region'], r['metric'], r['reference']): r for r in rd(V6 + 'slides_v6/tables_W/crpss_by_week_4sys.csv')}
res = {}
for tag, p in (('v5 main (v2b, fuxi, ifs_rf)', V6 + 'slides_v5/tables_A/system_common.csv'), ('v5 blocking_test table (plain, fuxi, ifs_rf)', V6 + 'slides_v5/blocking_test/ucs2s_plain/tables_A/system_common.csv')):
    n = 0; mx = 0.0; miss = 0; nn = 0
    for r in rd(p):
        if r['metric'] != 'crpss': continue
        k = (r['system'], r['field'], r['window'], r['region'], r['metric'], r['reference'])
        if k not in new: miss += 1; continue
        for c in ('value', 'ci_lo', 'ci_hi', 'v_half1', 'v_half2'):
            a, b = float(r[c]), float(new[k][c])
            if np.isfinite(a) or np.isfinite(b):
                if np.isfinite(a) != np.isfinite(b) and not (np.isinf(a) and np.isinf(b)): nn += 1; continue
                if np.isinf(a) or np.isinf(b): continue
                mx = max(mx, abs(a - b))
        if r['n_starts'] != new[k]['n_starts']: nn += 1
        n += 1
    res[tag] = dict(rows_compared=n, rows_missing_in_W=miss, max_abs_diff=mx, nan_or_nstart_mismatches=nn)
print(json.dumps(res, indent=1)); json.dump(res, open(V6 + 'slides_v6/blocking_test_W/table_check.json', 'w'), indent=1)
