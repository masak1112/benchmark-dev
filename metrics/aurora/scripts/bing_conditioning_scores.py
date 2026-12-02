"""Driver of the conditioning v2c evaluation (configs/bing_eval/conditioning_v2c.yaml): plain vs SST-anomaly vs multi-condition UC-S2S, fixed inputs, on the subset starts.

    python scripts/bing_conditioning_scores.py setup    --config configs/bing_eval/conditioning_v2c.yaml --tag conditioning_v2c
    python scripts/bing_conditioning_scores.py headline --config ... --tag ... --out DIR            # the pre-registered headline: weeks 3-4, dc, CRPSS vs trend, 6 fields x globe / tropics
    python scripts/bing_conditioning_scores.py tables   --config ... --tag ... --out DIR [--pair A:B] [--field F] [--draws N] [--what system|paired]
    python scripts/bing_conditioning_scores.py merge    --out DIR

setup     creates <out_root>/<tag>/ and links the outputs of earlier runs it re-uses (config ``link_from``; symlinks only, nothing existing is modified).
headline  pre-registered (report 2026-11-11_aurora_bing-evaluation.md, section "Conditioning v2c"): SST-anomaly - plain and multi-condition - plain, paired per start on the
          subset starts, members 0-10 for every model, weeks 3-4, drift-corrected, CRPSS vs the trend-adjusted climatology, t2m / tp24 / z500 / sst / olr / u850 x globe / tropics,
          moving-block bootstrap (block 2 subset starts, 1,000 draws), grades robust / suggestive / noise (halves 2019-24 / 2025-26). Everything else is exploratory.
tables    per-system scores and paired differences (A - B on the common starts) for all windows and regions (aurora_eval.bing_eval.scorecard).
Scoring itself uses the standard CLI: scripts/bing_eval.py tasks|run|local --config ... --tag ... (phases reduce and score).
"""
from __future__ import annotations
import sys as _sys, pathlib as _pl
_A = next(q for q in _pl.Path(__file__).resolve().parents if (q / 'aurora_eval').is_dir())
_sys.path[:0] = [str(_A)] + [str(_A / d) for d in ('scripts', 'figures', 'figures/earlier_sets', 'figures/archive')]

import argparse
import csv
import os
from pathlib import Path

for _k, _v in (('OMP_NUM_THREADS', '4'), ('MKL_NUM_THREADS', '4'), ('OPENBLAS_NUM_THREADS', '4'), ('HDF5_USE_FILE_LOCKING', 'FALSE')):
    os.environ.setdefault(_k, _v)

import bing_period_scores as BPS  # noqa: E402  (setup / table helpers of the 2025-26 period evaluation)
from aurora_eval.bing_eval import pipeline as P  # noqa: E402
from aurora_eval.bing_eval import scorecard as SC  # noqa: E402
from aurora_eval.bing_eval import stats as ST  # noqa: E402

NEW = ['ucs2s_sstanom_v2c', 'ucs2s_multicond_v2c']
# main contrasts first (pre-registered), then exploratory and context pairs (each on the starts the two systems share)
PAIRS = [('ucs2s_sstanom_v2c', 'ucs2s_v2b'), ('ucs2s_multicond_v2c', 'ucs2s_v2b'), ('ucs2s_multicond_v2c', 'ucs2s_sstanom_v2c'),
         ('ucs2s_v2b', 'ucs2s_plain'), ('ucs2s_sstanom_v2c', 'ucs2s_sstanom'),
         ('ucs2s_v2b', 'fuxi'), ('ucs2s_sstanom_v2c', 'fuxi'), ('ucs2s_multicond_v2c', 'fuxi'),
         ('ucs2s_v2b', 'ifs_rf'), ('ucs2s_sstanom_v2c', 'ifs_rf'), ('ucs2s_multicond_v2c', 'ifs_rf')]
HEAD_FIELDS = ['t2m', 'tp24', 'z500', 'sst', 'olr', 'u850']
HEAD_REGIONS = ['global', 'tropics']
HEAD_PAIRS = PAIRS[:2]


def cmd_setup(cfg, tag):
    od = BPS.cmd_setup(cfg, tag)
    for sy in NEW:
        P.mkdir(P.reduce_root(cfg, tag) / sy)
    return od


def cmd_headline(cfg, tag, out, draws=1000):
    od = P.out_dir(cfg, tag)
    P.set_lsm(cfg)
    ST.HEADLINE['references'] = ['trend']
    ST.HEADLINE['n_draws'] = int(draws)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    allrows = []
    for a, b in HEAD_PAIRS:
        rows = ST.run_headline(od, a, b, fields=HEAD_FIELDS, regions=HEAD_REGIONS)
        for r in rows:
            r.update(system_a=a, system_b=b, window='w34', correction='dc', block=ST.HEADLINE['block'], draws=ST.HEADLINE['n_draws'],
                     preregistered=int(r['metric'] == 'crpss' and r['field'] in HEAD_FIELDS and r['region'] in HEAD_REGIONS))
        allrows += rows
    SC.write_csv(allrows, out / 'headline_conditioning_v2c.csv')
    print(len(allrows), 'rows ->', out / 'headline_conditioning_v2c.csv')
    return allrows


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('cmd', choices=['setup', 'headline', 'tables', 'merge'])
    p.add_argument('--config', default=str(_A / 'configs/bing_eval/conditioning_v2c.yaml'))
    p.add_argument('--tag', default='conditioning_v2c')
    p.add_argument('--out', default=None)
    p.add_argument('--pair', default=None, help='A:B (tables)')
    p.add_argument('--field', default=None)
    p.add_argument('--draws', type=int, default=1000)
    p.add_argument('--what', default='both', choices=['both', 'system', 'paired'])
    a = p.parse_args(argv)
    if a.cmd == 'merge':
        return BPS.cmd_merge(a.out)
    cfg = P.load_config(a.config)
    od = P.out_dir(cfg, a.tag)
    out = a.out or od / 'tables'
    if a.cmd == 'setup':
        cmd_setup(cfg, a.tag)
    elif a.cmd == 'headline':
        cmd_headline(cfg, a.tag, out, a.draws)
    else:
        BPS.PAIRS = PAIRS
        BPS.REGIONS = ['global', 'tropics', 'nh_extratropics', 'conus', 'land']
        BPS.cmd_tables(cfg, a.tag, out, a.pair, a.field, a.draws, a.what)


if __name__ == '__main__':
    main()
