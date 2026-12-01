"""Aurora IFS reforecasts (Bing, model version 2025, ECMWF S2S archive, Globus copy in ext/bing_ifs_20261112/, read only) ->
per-start GRIB parts in the ECDS split layout read by ``bing_scores.read_ifs``:

  <out>/<YYYYMMDD>/p1sfc.grib  2t (daily mean, 0-24 ... 1080-1104 h), tp (accumulated from 0), ttr (accumulated; Bing's MJO set,
                               only where it has the date)
  <out>/<YYYYMMDD>/p1pl.grib   gh 500 (00 UTC steps), u/v 200 and 850 (00 UTC steps)

Byte copies of the messages whose ``dataDate`` (= hindcast date) equals the start; no decoding or regridding (source = 1.5 deg
121 x 240, lat 90 -> -90, flipped on read). Input files: ec_s2s_model_2025_hindcast/ecmwf_rf_<fld>_{cf,pf}_<2025MMDD>_h<Y0>-<Y1>.grib
(hindcast years Y0..Y1 of model date 2025MMDD) and ec_s2s_hindcast_mjo/ecmwf_olr_{cf,pf}_<YYYYMMDD>.grib (one hindcast date).
One task = one rf (model date, year group); it writes every start of the list that falls in it. Written as .partial then renamed,
skipped when the start's ``done.json`` exists (resumable).

    python scripts/bing_ifs_rf_split.py tasks --src ext/bing_ifs_20261112 --starts runs/bing/starts/starts.csv --out runs/bing/ifs_rf/data
    python scripts/bing_ifs_rf_split.py run   --src ... --starts ... --out ... [--workers 32]
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

RF_FIELDS = {'t2m': 'p1sfc', 'tp': 'p1sfc', 'pl500_z': 'p1pl', 'uv200_850': 'p1pl'}


def starts_of(csv_path):
    """all starts of starts.csv before 2025 (source ifs, plus Monday gap starts the reforecast covers)."""
    return sorted({r['start'] for r in csv.DictReader(open(csv_path)) if r['start'] < '2025'})


def tasks(src: Path, starts):
    """-> {(model MMDD, Y0, Y1): [start YYYYMMDD, ...]} for the starts that have reforecast files."""
    rf = src / 'ec_s2s_model_2025_hindcast'
    groups = set()
    for f in os.listdir(rf):
        if f.startswith('ecmwf_rf_t2m_cf_') and f.endswith('.grib'):
            md, yy = f[:-5].split('_')[-2:]
            y0, y1 = map(int, yy[1:].split('-'))
            groups.add((md[4:], y0, y1))
    out = defaultdict(list)
    for s in starts:
        y, mmdd = int(s[:4]), s[5:7] + s[8:10]
        for (md, y0, y1) in groups:
            if md == mmdd and y0 <= y <= y1:
                out[(md, y0, y1)].append(s.replace('-', ''))
    return dict(out)


def _copy(fin, want, sinks, counts):
    import eccodes
    with open(fin, 'rb') as fh:
        while True:
            h = eccodes.codes_grib_new_from_file(fh)
            if h is None:
                break
            try:
                d = str(eccodes.codes_get(h, 'dataDate'))
                if d in want:
                    sinks[d].write(eccodes.codes_get_message(h))
                    counts[d][int(eccodes.codes_get(h, 'number'))] += 1
            finally:
                eccodes.codes_release(h)


def run_task(args):
    (md, y0, y1), sts, src, out = args
    src, out = Path(src), Path(out)
    todo = [s for s in sts if not (out / s / 'done.json').exists()]
    if not todo:
        return [(s, 'skip') for s in sts]
    t0 = time.time()
    want = set(todo)
    info = {s: {} for s in todo}
    for part in ('p1sfc', 'p1pl'):
        for s in todo:
            (out / s).mkdir(parents=True, exist_ok=True)
        sinks = {s: open(out / s / f'{part}.grib.partial', 'wb') for s in todo}
        try:
            for fld, p in RF_FIELDS.items():
                if p != part:
                    continue
                for kind in ('cf', 'pf'):
                    f = src / 'ec_s2s_model_2025_hindcast' / f'ecmwf_rf_{fld}_{kind}_2025{md}_h{y0}-{y1}.grib'
                    counts = {s: defaultdict(int) for s in todo}
                    if f.exists():
                        _copy(f, want, sinks, counts)
                    for s in todo:
                        info[s][f'{fld}_{kind}'] = {'file': f.name if f.exists() else None, 'members': sorted(counts[s]),
                                                    'msgs_per_member': sorted(set(counts[s].values()))}
            if part == 'p1sfc':
                for s in todo:
                    for kind in ('cf', 'pf'):
                        f = src / 'ec_s2s_hindcast_mjo' / f'ecmwf_olr_{kind}_{s}.grib'
                        counts = {s: defaultdict(int)}
                        if f.exists():
                            _copy(f, {s}, {s: sinks[s]}, counts)
                        info[s][f'olr_{kind}'] = {'file': f.name if f.exists() else None, 'members': sorted(counts[s]),
                                                  'msgs_per_member': sorted(set(counts[s].values()))}
        finally:
            for fo in sinks.values():
                fo.close()
        for s in todo:
            os.replace(out / s / f'{part}.grib.partial', out / s / f'{part}.grib')
    res = []
    for s in todo:
        (out / s / 'done.json').write_text(json.dumps(dict(start=s, model_date=f'2025{md}', group=f'{y0}-{y1}', parts=info[s],
                                                           seconds=round(time.time() - t0, 1))))
        res.append((s, 'ok'))
    return res


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('mode', choices=['tasks', 'run'])
    p.add_argument('--src', required=True)
    p.add_argument('--starts', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--workers', type=int, default=32)
    a = p.parse_args(argv)
    T = tasks(Path(a.src), starts_of(a.starts))
    n = sum(len(v) for v in T.values())
    print(f'{len(T)} tasks, {n} starts', flush=True)
    if a.mode == 'tasks':
        allst = starts_of(a.starts)
        cov = {s for v in T.values() for s in v}
        print('starts < 2025 without reforecast:', [s for s in allst if s.replace('-', '') not in cov])
        return
    with Pool(a.workers) as pool:
        for r in pool.imap_unordered(run_task, [(k, v, a.src, a.out) for k, v in sorted(T.items())]):
            print(r, flush=True)


if __name__ == '__main__':
    sys.path.insert(0, os.environ.get('AURORA_ROOT', '/lus/flare/projects/S2Storm/s2storm') + '/envs/bing_pylib')
    main()
