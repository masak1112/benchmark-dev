"""Compare every retained-system row of the v4 C tables (slides_v4/tables_C) with the v3 tables (helperC/v3)."""
import os
import csv, json, sys
from pathlib import Path
import numpy as np
V3 = Path(os.environ.get('AURORA_ROOT', '/lus/flare/projects/S2Storm/s2storm') + '/runs/bing/eval/v1.5/helperC/v3'); V4 = Path(os.environ.get('AURORA_ROOT', '/lus/flare/projects/S2Storm/s2storm') + '/runs/bing/eval/v1.5/slides_v4/tables_C')
pairs = [('mjo/v3_skill_day_by_group.csv', 'mjo/v4_skill_day_by_group.csv'), ('mjo/v3_skill_day_pairs.csv', 'mjo/v4_skill_day_pairs.csv'),
         ('mjo/v3_amp_phase_by_lead.csv', 'mjo/v4_amp_phase_by_lead.csv'), ('hov/v3_hov_scores.csv', 'hov/v4_hov_scores.csv'),
         ('hov/v3_propagation.csv', 'hov/v4_propagation.csv'), ('tele/v3_tele_cor.csv', 'tele/v4_tele_cor.csv'), ('tele/v3_tele_pairs.csv', 'tele/v4_tele_pairs.csv'),
         ('waves/v3_spectral_band_ratio.csv', 'waves/v4_spectral_band_ratio.csv'), ('waves/v3_filtered_by_lead.csv', 'waves/v4_filtered_by_lead.csv'),
         ('waves/v3_spectral_subbands.csv', 'waves/v4_spectral_subbands.csv')]
out = {}
for a, b in pairs:
    A = list(csv.DictReader(open(V3 / a))); B = list(csv.DictReader(open(V4 / b)))
    cols = list(B[0].keys())
    num = [c for c in cols if c not in ('system', 'group', 'index', 'pair', 'field', 'band', 'window', 'metric', 'subband', 'grade', 'grade_vs_1', 'label', 'lead')]
    key = [c for c in cols if c in ('index', 'group', 'system', 'pair', 'field', 'band', 'window', 'metric', 'subband', 'lead')]
    ka = {tuple(r[c] for c in key): r for r in A}
    miss = 0; mx = 0.0; gm = 0; worst = None
    for r in B:
        k = tuple(r[c] for c in key)
        if k not in ka:
            miss += 1; continue
        for c in num:
            try:
                x, y = float(r[c]), float(ka[k][c])
            except ValueError:
                continue
            if np.isnan(x) and np.isnan(y):
                continue
            d = abs(x - y) if not (np.isnan(x) or np.isnan(y)) else np.inf
            if d > mx: mx, worst = d, (k, c, x, y)
        for c in ('grade', 'grade_vs_1'):
            if c in r and r[c] != ka[k][c]:
                gm += 1
    out[b] = dict(rows_v4=len(B), rows_missing_in_v3=miss, max_abs_diff=mx, grade_mismatches=gm, worst=worst)
    print(b, out[b])
json.dump(out, open(os.environ.get('AURORA_ROOT', '/lus/flare/projects/S2Storm/s2storm') + '/runs/bing/eval/v1.5/slides_v4/logs/C_v3_v4_compare.json', 'w'), indent=1, default=str)
