#!/usr/bin/env python
"""v5: 'what changed vs v4' for the C tables: every numeric cell of the UC-S2S rows, v4 (old plain) -> v5 (v2b), with its file and key.
    python figures/archive/bing_v5_C_changed.py --v4 slides_v4/tables_C --v5 slides_v5/tables_C --out slides_v5/tables_C/what_changed_vs_v4_C.csv
Rows of FuXi / IFS are compared too (they must be unchanged: reported in the summary line)."""
import argparse
import csv
from pathlib import Path

import numpy as np

p = argparse.ArgumentParser()
p.add_argument('--v4', required=True)
p.add_argument('--v5', required=True)
p.add_argument('--out', required=True)
a = p.parse_args()
V4, V5 = Path(a.v4), Path(a.v5)
KEYC = ('index', 'group', 'system', 'pair', 'field', 'band', 'window', 'metric', 'subband', 'lead', 'dataset', 'region', 'component', 'freq_band')
rows, other_max, other_n = [], 0.0, 0


def norm(x):
    return x.replace('UC-S2S plain', 'UC-S2S v2b')


for f5 in sorted(V5.glob('*/v5_*.csv')):
    f4 = V4 / f5.parent.name / f5.name.replace('v5_', 'v4_', 1)
    if not f4.exists():
        continue
    A = list(csv.DictReader(open(f4)))
    B = list(csv.DictReader(open(f5)))
    keys = [c for c in B[0] if c in KEYC]
    ka = {tuple(norm(r[c]) for c in keys): r for r in A}
    for r in B:
        k = tuple(r[c] for c in keys)
        if k not in ka:
            continue
        is_uc = any('UC-S2S' in v for v in k)
        for c in r:
            if c in KEYC:
                continue
            try:
                x, y = float(ka[k][c]), float(r[c])
            except ValueError:
                if ka[k][c] != r[c] and c.startswith('grade'):
                    rows.append(dict(file=f'{f5.parent.name}/{f5.name}', key=' | '.join(k), column=c, v4=ka[k][c], v5=r[c], delta=''))
                continue
            if is_uc:
                rows.append(dict(file=f'{f5.parent.name}/{f5.name}', key=' | '.join(k), column=c, v4=ka[k][c], v5=r[c], delta=f'{y - x:.6g}'))
            elif not (np.isnan(x) and np.isnan(y)):
                other_max = max(other_max, abs(x - y))
                other_n += 1
with open(a.out, 'w', newline='') as fh:
    w = csv.DictWriter(fh, fieldnames=['file', 'key', 'column', 'v4', 'v5', 'delta'])
    w.writeheader()
    w.writerows(rows)
print(f'{len(rows)} changed-or-compared UC-S2S cells -> {a.out}; non-UC-S2S numeric cells compared {other_n}, max |v4-v5| = {other_max:g}')
