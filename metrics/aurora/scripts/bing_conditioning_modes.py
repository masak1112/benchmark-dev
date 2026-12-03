"""Modes of variability for the conditioning comparison (fixed inputs): MJO / RMM (COR and RMSE by lead, skill days) and NAO / PNA / AO / SAM (window indices,
all starts and DJF) of the plain model, the SST-anomaly model and the multi-condition model, on the subset starts, members 0-10 for every system.

    python scripts/bing_conditioning_modes.py --out DIR [--draws 1000] [--block 2]

Reads the per-start files written by ``bing_modes.py score`` (runs/bing/eval/modes[/v2b]/{mjo,tele}/perstart_*.nc); no forecast field is read again.
Reuses the functions of ``bing_period_modes`` (parametrised: subset of starts, first-N members, block, period label). Periods: all subset starts, 2019-24, 2025-26;
drift correction (leave-one-year-out within +-30 days) is trained on the starts of each period. Writes mjo_by_lead_<period>.csv, mjo_skill_days_<period>.csv,
tele_scores_<period>.csv (period = all | 2019_24 | 2025_26).
"""
from __future__ import annotations
import sys as _sys, pathlib as _pl
_A = next(q for q in _pl.Path(__file__).resolve().parents if (q / 'aurora_eval').is_dir())
_sys.path[:0] = [str(_A)] + [str(_A / d) for d in ('scripts', 'figures', 'figures/earlier_sets', 'figures/archive')]

import argparse
import csv
import os
from datetime import date
from pathlib import Path

import bing_period_modes as PM

ROOT = Path(os.environ.get('AURORA_ROOT', '/lus/flare/projects/S2Storm/s2storm'))
MODES = ROOT / 'runs' / 'bing' / 'eval' / 'modes'
SUBSET = Path(os.environ.get('AURORA_V2C_SUBSET', str(ROOT / 'runs/bing/hc_v2c/starts_subset.csv')))


def _find(d, stem):
    """``bing_modes.py score`` with a non-default system list appends '__<systems>' to the per-start file names of the later systems: take either name."""
    f = MODES / d / f'{stem}.nc'
    if f.exists():
        return f
    g = sorted((MODES / d).glob(f'{stem}__*.nc'))
    return g[0] if g else f


def _pair(key, label, mjo_dir, tele_dir):
    return key, (label, _find(mjo_dir, f'perstart_mjo_full_{key}'), _find(tele_dir, f'perstart_tele_{key}'))


SYSTEMS = dict([
    _pair('ucs2s_v2b', 'UC-S2S plain (fixed inputs; rollout 1000)', 'v2b/mjo', 'v2b/tele'),
    _pair('ucs2s_sstanom_v2c', 'UC-S2S SST-anomaly (fixed inputs; rollout 650)', 'mjo', 'tele'),
    _pair('ucs2s_multicond_v2c', 'UC-S2S multi-condition (fixed inputs; its own rollout)', 'mjo', 'tele'),
    _pair('ucs2s_plain', 'UC-S2S plain (old inputs; rollout 1000)', 'mjo', 'tele'),
    _pair('ucs2s_sstanom', 'UC-S2S SST-anomaly (old inputs; rollout 650)', 'mjo', 'tele'),
    _pair('fuxi', 'FuXi-S2S', 'mjo', 'tele'),
])
PERIODS = {'all': (date(2000, 1, 1), date(2100, 1, 1)), '2019_24': (date(2019, 1, 1), date(2024, 12, 31)), '2025_26': (date(2025, 1, 1), date(2026, 12, 31))}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--out', required=True)
    p.add_argument('--draws', type=int, default=1000)
    p.add_argument('--block', type=int, default=2)
    a = p.parse_args(argv)
    subset = {date.fromisoformat(r['start']) for r in csv.DictReader(open(SUBSET))}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    systems = {k: v for k, v in SYSTEMS.items() if v[1].exists() and v[2].exists()}
    print('systems', list(systems), 'subset starts', len(subset), flush=True)
    for pn, (f, l) in PERIODS.items():
        lead, sd = PM.mjo_rows(f, l, a.draws, systems=systems, subset=subset, nmem=11, block=a.block, period={'all': '2019-26'}.get(pn, pn.replace('_', '-')))
        PM.write_csv([r for r in lead if not (r['correction'] == 'dc' and r['n'] == 0)], out / f'mjo_by_lead_{pn}.csv')
        PM.write_csv([r for r in sd if r.get('lead') == 'w34'], out / f'mjo_w34_summary_{pn}.csv')
        PM.write_csv([r for r in sd if r.get('lead') != 'w34'], out / f'mjo_skill_days_{pn}.csv')
        PM.write_csv(PM.tele_rows(f, l, a.draws, systems=systems, subset=subset, nmem=11, block=a.block, period=pn), out / f'tele_scores_{pn}.csv')


if __name__ == '__main__':
    main()
