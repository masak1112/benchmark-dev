"""Driver of the period evaluation (configs/bing_eval/period_2025_26.yaml): the 2025-26 starts scored as their own period.

    python scripts/bing_period_scores.py setup    --config configs/bing_eval/period_2025_26.yaml --tag period_2025_26
    python scripts/bing_period_scores.py coverage --config ... --tag ... [--out DIR]   # IFS real-time coverage per start and field
    python scripts/bing_period_scores.py tables   --config ... --tag ... --out DIR [--pair A:B] [--field F] [--draws N]
    python scripts/bing_period_scores.py drift-check --config ... --tag ... --out DIR  # CRPSS under raw / LOYO 2025<->2026 / LOYO 2019-26 drift
    python scripts/bing_period_scores.py merge    --out DIR                             # concatenate the partial tables of `tables`

setup    creates <out_root>/<tag>/ and links the outputs of earlier runs it re-uses (config ``link_from``): symlinks for finished reduce / verification /
         score directories, a hard-linked copy (``cp -al``) of the IFS real-time reduce directory so that new starts can be added without touching a
         file of the original; nothing existing is modified.
coverage lists, for every 2025-26 start, the IFS real-time parts downloaded (runs/bing/ifs/data/<date>/*.grib), the fields and members reduced, and what
         is missing; also reports other IFS real-time folders found under runs/bing/ext/.
tables   per-system scores with block-bootstrap CI and paired differences (A - B on the common starts) with CI and grade, from the score
         directories of the tag (aurora_eval.bing_eval.scorecard; grading halves 2025 / 2026 and a cap at 'suggestive' for a half with < 20
         starts, both from the config).
Scoring itself uses the standard CLI: scripts/bing_eval.py tasks|run|local --config ... --tag ... (phase reduce for new IFS starts, phase 2 = score).
"""
from __future__ import annotations
import sys as _sys, pathlib as _pl
_A = next(q for q in _pl.Path(__file__).resolve().parents if (q / 'aurora_eval').is_dir())
_sys.path[:0] = [str(_A)] + [str(_A / d) for d in ('scripts', 'figures', 'figures/earlier_sets', 'figures/archive')]

import argparse
import csv
import glob
import json
import os
import subprocess
from pathlib import Path

for _k, _v in (('OMP_NUM_THREADS', '4'), ('MKL_NUM_THREADS', '4'), ('OPENBLAS_NUM_THREADS', '4'), ('HDF5_USE_FILE_LOCKING', 'FALSE')):
    os.environ.setdefault(_k, _v)

from aurora_eval.bing_eval import core as K  # noqa: E402
from aurora_eval.bing_eval import pipeline as P  # noqa: E402
from aurora_eval.bing_eval import scorecard as SC  # noqa: E402

PAIRS = [('ucs2s_v2b', 'ucs2s_plain'), ('ucs2s_v2b', 'fuxi'), ('ucs2s_v2b', 'ifs_rt_rf'), ('ucs2s_plain', 'ifs_rt_rf'), ('fuxi', 'ifs_rt_rf')]
# IFS real time enters the paired tables as ifs_rt_rf (corrected with the 2019-24 reforecast drift): with only 2025 starts its own leave-one-year-out correction does not exist
REGIONS = ['global', 'tropics', 'nh_extratropics', 'conus', 'land']
PART_FIELDS = {'p1d': ['t2m'], 'p1i': ['tp24', 'msl', 'olr'], 'p1z': ['z500'], 'p1u': ['u850', 'u200'], 'p2sfc': ['sst']}


def _link(src: Path, dst: Path):
    if dst.is_symlink() or dst.exists():
        return 'exists'
    P.mkdir(dst.parent)
    os.symlink(src, dst)
    return 'symlink'


def rebuild_meta(cfg, src: Path, dst: Path):
    """tag-local reduce directory for a system whose ``meta/<start>.json`` files in ``src`` no longer list every field that exists (e.g. ucs2s_plain: a later
    sst / swvl1 re-reduce rewrote the meta files with fields_written = [sst, swvl1] while the t2m ... npy files are still there): the field directories are
    symlinked, the meta files of the period's starts are copied with ``fields_written`` recomputed from the existing ``<field>/<start>.npy``. ``src`` is not touched."""
    if dst.exists():
        return 'exists'
    (dst / 'meta').mkdir(parents=True)
    for p in sorted(src.iterdir()):
        if p.is_dir() and p.name != 'meta':
            os.symlink(p, dst / p.name)
    n = 0
    for starts in P.all_starts(cfg):
        day = f'{starts:%Y%m%d}'
        mf = src / 'meta' / f'{day}.json'
        if not mf.exists():
            continue
        m = json.loads(mf.read_text())
        have = [f for f in cfg['fields'] if (src / f / f'{day}.npy').exists()]
        m['fields_written_in_source_meta'] = m.get('fields_written', [])
        m['fields_written'] = have
        m['note'] = 'fields_written recomputed from the existing <field>/<start>.npy by bing_period_scores.py setup (source meta lists only the last re-reduce)'
        (dst / 'meta' / f'{day}.json').write_text(json.dumps(m, indent=1))
        n += 1
    return f'rebuilt meta of {n} starts, fields from files'


def cmd_setup(cfg, tag):
    root = Path(cfg['root']) / 'runs' / 'bing'
    od = P.mkdir(P.out_dir(cfg, tag))
    lf = cfg['link_from']
    for sy, rel in lf.get('reduce_symlink', {}).items():
        if sy in lf.get('reduce_meta_rebuild', []):
            print('reduce', sy, rebuild_meta(cfg, root / rel, od / 'work' / 'reduce' / sy))
        else:
            print('reduce', sy, _link(root / rel, od / 'work' / 'reduce' / sy))
    for sy, rel in lf.get('reduce_hardlink', {}).items():
        dst = od / 'work' / 'reduce' / sy
        if dst.exists():
            print('reduce', sy, 'exists')
            continue
        P.mkdir(dst.parent)
        subprocess.run(['cp', '-al', str(root / rel), str(dst)], check=True)
        print('reduce', sy, 'hardlinked', len(list((dst / 'meta').glob('*.json'))), 'starts')
    for sy, tgt in lf.get('reduce_symlink_self', {}).items():
        dst = od / 'work' / 'reduce' / sy
        if not (dst.is_symlink() or dst.exists()):
            os.symlink(od / 'work' / 'reduce' / tgt, dst)
        print('reduce', sy, '-> reduce', tgt)
    if lf.get('verif_symlink'):
        print('verif', _link(root / lf['verif_symlink'], od / 'work' / 'verif'))
    for sy, rel in lf.get('score_symlink', {}).items():
        print('score', sy, _link(root / rel, od / 'score' / sy))
    return od


def cmd_coverage(cfg, tag, out):
    root = Path(cfg['root']) / 'runs' / 'bing'
    od = P.out_dir(cfg, tag)
    starts = P.system_starts(cfg, 'ifs_rt')
    rows = []
    for s in starts:
        d = f'{s:%Y%m%d}'
        parts = sorted(p.stem for p in (root / 'ifs' / 'data' / d).glob('*.grib')) if (root / 'ifs' / 'data' / d).is_dir() else []
        mf = od / 'work' / 'reduce' / 'ifs_rt' / 'meta' / f'{d}.json'
        meta = json.loads(mf.read_text()) if mf.exists() else None
        r = dict(start=str(s), parts_downloaded=' '.join(parts), reduced=bool(meta), members=meta['members'] if meta else '')
        for f in cfg['fields']:
            have_part = any(f in PART_FIELDS.get(p, []) for p in parts)
            r[f'{f}_downloaded'] = int(have_part)
            r[f'{f}_reduced'] = int(bool(meta) and f in meta.get('fields_written', []) and not meta.get('missing'))
        rows.append(r)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    SC.write_csv(rows, out / 'ifs_rt_coverage_by_start.csv')
    summ = []
    for f in cfg['fields']:
        n_dl = sum(r[f'{f}_downloaded'] for r in rows)
        n_rd = sum(r[f'{f}_reduced'] for r in rows)
        yrs = {y: sum(r[f'{f}_reduced'] for r in rows if r['start'].startswith(y)) for y in ('2025', '2026')}
        summ.append(dict(field=f, starts_in_period=len(rows), downloaded=n_dl, reduced_and_scoreable=n_rd, scoreable_2025=yrs['2025'], scoreable_2026=yrs['2026']))
    SC.write_csv(summ, out / 'ifs_rt_coverage_by_field.csv')
    other = [p for p in glob.glob(str(root / 'ext' / '*')) if 'ifs' in os.path.basename(p).lower() or 'realtime' in os.path.basename(p).lower()]
    print('starts in period', len(rows), '| other IFS real-time folders under runs/bing/ext:', other or 'none')
    for r in summ:
        print(r)


def _have(od, sy, f):
    return (od / 'score' / sy / f'{f}_g15' / 'done_dc.json').exists() and (od / 'score' / sy / f'{f}_g15' / 'perstart_dc.nc').exists()


def cmd_tables(cfg, tag, out, pair=None, field=None, draws=1000, what='both'):
    od = P.out_dir(cfg, tag)
    P.set_lsm(cfg)                                   # land / ocean masks of the regions
    out = Path(out)
    (out / 'partial').mkdir(parents=True, exist_ok=True)
    systems = list(cfg['run_systems'])
    fields = [field] if field else cfg['fields']
    if not pair and what in ('both', 'system'):
        for f in fields:
            for sy in systems:
                if not _have(od, sy, f):
                    continue
                rows = SC.system_rows(od, sy, f, regions=REGIONS, n_draws=draws)
                for r in rows:
                    r['members_scored'] = json.loads((od / 'score' / sy / f'{f}_g15' / 'done_dc.json').read_text())['members']
                SC.write_csv(rows, out / 'partial' / f'system__{sy}__{f}.csv')
                print('system', sy, f, len(rows), flush=True)
    for a, b in (([tuple(pair.split(':'))] if pair else PAIRS) if what in ('both', 'paired') else []):
        for f in fields:
            if not (_have(od, a, f) and _have(od, b, f)):
                continue
            rows = SC.paired_rows(od, a, b, f, regions=REGIONS, n_draws=draws, nino34=False)
            SC.write_csv(rows, out / 'partial' / f'paired__{a}__{b}__{f}.csv')
            print('paired', a, b, f, len(rows), flush=True)


def cmd_drift_check(cfg, tag, out):
    """CRPSS of the 2025-26 starts under the three drift choices: none (raw), LOYO 2025<->2026 (this period run), and the leave-one-year-out drift trained on all other years
    2019-26 (rows period '2025-26' of the 2019-26 runs, runs/bing/eval/v2b/scores.csv; for IFS real time the 2019-24 reforecast drift = ifs_rt_rf of this run).
    Globe, fair CRPS of all members (30; IFS 101), both references, windows w1 ... w6, w34, w56."""
    import pandas as pd
    root = Path(cfg['root']) / 'runs' / 'bing' / 'eval'
    cols = ['system', 'variable', 'grid', 'period', 'season', 'region', 'window', 'correction', 'members', 'reference', 'metric', 'value', 'n_starts']
    per = pd.read_csv(root / tag / 'scores.csv', usecols=cols)
    old = pd.read_csv(root / 'v2b' / 'scores.csv', usecols=cols)

    def pick(df, period, systems):
        q = df[(df.grid == 'g15') & (df.period == period) & (df.season == 'all') & (df.region == 'global') & (df.metric == 'crpss') & df.system.isin(systems) & df.reference.isin(['fixed', 'trend'])]
        return q[(q.members == 30) | (q.system.str.startswith('ifs') & (q.members == 101))]
    ai = ['ucs2s_v2b', 'ucs2s_plain', 'fuxi']
    a = pick(per, '2025-26', ai + ['ifs_rt', 'ifs_rt_rf'])
    b = pick(old, '2025-26', ai)
    key = ['system', 'variable', 'window', 'reference']
    ra = a[a.correction == 'raw'].set_index(key)[['value', 'n_starts']].rename(columns={'value': 'crpss_raw', 'n_starts': 'n_raw'})
    rd = a[(a.correction == 'dc')].set_index(key)[['value', 'n_starts']].rename(columns={'value': 'crpss_dc_this_run', 'n_starts': 'n_dc_this_run'})
    rb = b[b.correction == 'dc'].set_index(key)[['value', 'n_starts']].rename(columns={'value': 'crpss_dc_loyo_2019_26', 'n_starts': 'n_dc_loyo_2019_26'})
    t = ra.join(rd, how='outer').join(rb, how='outer').reset_index()
    t['dc_this_run_means'] = t.system.map({'ucs2s_v2b': 'LOYO 2025<->2026', 'ucs2s_plain': 'LOYO 2025<->2026', 'fuxi': 'LOYO 2025<->2026', 'ifs_rt_rf': '2019-24 IFS reforecast drift'})
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    SC.write_csv(t.to_dict('records'), out / 'crpss_by_drift_choice.csv')
    print('drift choice table', len(t), 'rows')


def cmd_merge(out):
    out = Path(out)
    for kind in ('system', 'paired'):
        rows = []
        for f in sorted((out / 'partial').glob(f'{kind}__*.csv')):
            rows += list(csv.DictReader(open(f)))
        if rows:
            SC.write_csv(rows, out / f'{kind}_scores.csv')
            print(kind, len(rows), 'rows')


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('cmd', choices=['setup', 'coverage', 'tables', 'merge', 'drift-check'])
    p.add_argument('--config', default=str(_A / 'configs/bing_eval/period_2025_26.yaml'))
    p.add_argument('--tag', default='period_2025_26')
    p.add_argument('--out', default=None)
    p.add_argument('--pair', default=None, help='A:B (tables)')
    p.add_argument('--field', default=None)
    p.add_argument('--draws', type=int, default=1000)
    p.add_argument('--what', default='both', choices=['both', 'system', 'paired'], help='tables: which tables')
    a = p.parse_args(argv)
    if a.cmd == 'merge':
        return cmd_merge(a.out)
    cfg = P.load_config(a.config)
    if a.cmd == 'setup':
        cmd_setup(cfg, a.tag)
    elif a.cmd == 'drift-check':
        cmd_drift_check(cfg, a.tag, a.out or P.out_dir(cfg, a.tag) / 'tables')
    elif a.cmd == 'coverage':
        cmd_coverage(cfg, a.tag, a.out or P.out_dir(cfg, a.tag) / 'tables')
    else:
        cmd_tables(cfg, a.tag, a.out or P.out_dir(cfg, a.tag) / 'tables', a.pair, a.field, a.draws, a.what)


if __name__ == '__main__':
    main()
