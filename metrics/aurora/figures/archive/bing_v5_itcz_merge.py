#!/usr/bin/env python
"""v5: merge ITCZ analysis outputs of different runs into one directory for the figure scripts (no analysis is recomputed).
    python figures/archive/bing_v5_itcz_merge.py --out DIR --src SYSTEM=ANALYSIS_DIR [SYSTEM=ANALYSIS_DIR ...]
System order = order of --src. Copies the rows of SYSTEM from ANALYSIS_DIR/{itcz_profiles,itcz_indices_by_lead,itcz_mechanism_r}.csv, its itcz_meta.json entry and
symlinks itcz_perstart_SYSTEM.npz. Row text is copied verbatim (no re-formatting)."""
import argparse
import csv
import json
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument('--out', required=True)
p.add_argument('--src', nargs='+', required=True)
a = p.parse_args()
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
rows = {k: [] for k in ('itcz_profiles', 'itcz_indices_by_lead', 'itcz_mechanism_r')}
fields = {}
meta = {}
for sp in a.src:
    s, d = sp.split('=')
    d = Path(d)
    for k in rows:
        with open(d / f'{k}.csv', newline='') as fh:
            rd = csv.DictReader(fh)
            fields[k] = rd.fieldnames
            rows[k] += [r for r in rd if r['system'] == s]
    meta[s] = json.loads((d / 'itcz_meta.json').read_text())[s]
    link = out / f'itcz_perstart_{s}.npz'
    if link.is_symlink() or link.exists():
        link.unlink()
    link.symlink_to((d / f'itcz_perstart_{s}.npz').resolve())
for k, rr in rows.items():
    with open(out / f'{k}.csv', 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=fields[k])
        w.writeheader()
        w.writerows(rr)
(out / 'itcz_meta.json').write_text(json.dumps(meta, indent=1))
print({k: len(v) for k, v in rows.items()}, list(meta))
