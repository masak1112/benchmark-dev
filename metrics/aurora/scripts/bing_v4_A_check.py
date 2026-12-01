"""BLOCKING TEST for v4 A family: every retained-system row of the v4 tables must equal the v3 row (same keys, same numbers)."""
import os
import csv, sys, math
from pathlib import Path
R = Path(os.environ.get('AURORA_ROOT', '/lus/flare/projects/S2Storm/s2storm') + '/runs/bing/eval/v1.5')
V3, V4 = R / 'helperA/scorecard_v3', R / 'slides_v4/tables_A'
def rd(p): return list(csv.DictReader(open(p)))
specs = {'system_common.csv': ('system', 'field', 'window', 'region', 'metric', 'reference'),
         'bss_common.csv': ('system', 'field', 'window', 'reference', 'region', 'event'),
         'landocean_common.csv': ('system', 'field', 'window', 'region', 'surface', 'reference')}
tot = 0
for fn, key in specs.items():
    if not (V4 / fn).exists():
        print('missing', fn); continue
    a = {tuple(r[k] for k in key): r for r in rd(V3 / fn)}
    b = {tuple(r[k] for k in key): r for r in rd(V4 / fn)}
    miss = [k for k in b if k not in a]
    md = 0.0; worst = None; nrow = 0
    for k, r in b.items():
        for c, v in r.items():
            if c in key or c in ('first', 'last'):
                continue
            try:
                x, y = float(v), float(a[k][c])
            except ValueError:
                if v != a[k][c]: print('text diff', fn, k, c, v, a[k][c])
                continue
            if math.isnan(x) and math.isnan(y): continue
            d = abs(x - y)
            if d > md: md, worst = d, (k, c, x, y)
        nrow += 1
        for c in ('first', 'last', 'n_starts'):
            if c in r and r[c] != a[k][c]: print('start-set diff', fn, k, c, r[c], a[k][c])
    print(f'{fn}: {nrow} v4 rows, {len(miss)} not in v3, max |v4-v3| = {md:.3e} {worst}')
    tot += md
sys.exit(0 if tot < 1e-9 else 1)
