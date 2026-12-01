"""Reliability counts and Murphy decomposition (REL / RES / UNC, BSS with CIs) for the 2025-26 period, from the counts of
``figures/bing_v6_R_counts.py run --score-tag period_2025_26`` (same events, regions, bins and bootstrap as the v6 R family; ``figures/bing_v6_R_rel.py`` functions are re-used).

    python scripts/bing_period_reliability.py --counts DIR --out DIR [--fields t2m tp24]

Two start sets per window: ``ai_only`` = starts common to the three AI systems (UC-S2S fixed / old inputs, FuXi), ``with_ifs_rt`` = also common to the IFS real-time
forecasts (system key ``ifs_rt_rf``: only the 2025 starts that were downloaded and reduced). IFS real time: variant "11" = members 0-10, variant "all" = the first 30 of 101
members. Drift correction of the counts: leave-one-year-out 2025 <-> 2026 for the AI systems; for IFS real time the drift of the 2019-24 IFS reforecasts (no 2026 start exists for
a leave-one-year-out estimate), i.e. the score directory of ``ifs_rt_rf``.
"""
from __future__ import annotations
import sys as _sys, pathlib as _pl
_A = next(q for q in _pl.Path(__file__).resolve().parents if (q / 'aurora_eval').is_dir())
_sys.path[:0] = [str(_A)] + [str(_A / d) for d in ('scripts', 'figures', 'figures/earlier_sets', 'figures/archive')]

import argparse
import csv
from pathlib import Path

import bing_v6_R_rel as RR  # noqa: E402


def stats(counts, fields, keys, label):
    cnt = Path(counts)
    S_all = {}
    rows = []
    for f in fields:
        S_all[f] = {k: RR.Sys(k, f, cnt) for k in keys if (cnt / f'counts_{k}_{f}.npz').exists()}
        for sy in S_all[f].values():
            sy.M = min(sy.M, 30)
    orig = RR.load
    try:
        RR.load = lambda f, keys=None, cnt=None: S_all[f]
        r = RR.all_stats(fields=tuple(fields))
    finally:
        RR.load = orig
    for x in r:
        x['start_set'] = label
    return r


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--counts', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--fields', nargs='+', default=['t2m', 'tp24'])
    a = p.parse_args(argv)
    rows = stats(a.counts, a.fields, ['ucs2s_v2b', 'ucs2s_plain', 'fuxi'], 'ai_only') + stats(a.counts, a.fields, ['ucs2s_v2b', 'ucs2s_plain', 'fuxi', 'ifs_rt_rf'], 'with_ifs_rt')
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / 'reliability_terms_2025_26.csv', 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(len(rows), 'rows')


if __name__ == '__main__':
    main()
