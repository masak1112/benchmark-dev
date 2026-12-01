#!/usr/bin/env python
"""v5 (baseline v2b): run the modes score parts (mjo, tele, enso) of bing_modes_score.py for ONE system into a separate output tree
(the old runs/bing/eval/modes/<part>/ files are never written). ERA5 inputs (modes/era5/*.pkl) and the extraction (modes/extract/<system>/)
are read from the old modes tree.
    python figures/archive/bing_v5_C_modes_score.py --system ucs2s_v2b --out runs/bing/eval/modes/v2b [--parts mjo tele enso]
(blocking test: --system ucs2s_plain --out <other dir> must reproduce modes/{mjo,tele,enso}/ files of that system.)"""
import sys as _sys, pathlib as _pl
_A = next(q for q in _pl.Path(__file__).resolve().parents if (q / 'aurora_eval').is_dir())
_sys.path[:0] = [str(_A)] + [str(_A / d) for d in ('scripts', 'figures', 'figures/earlier_sets', 'figures/archive')]
import argparse
import subprocess
import sys
import time
from pathlib import Path

import bing_modes_score as S  # noqa: E402
from aurora_eval import bing_scores as BS  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument('--system', required=True)
p.add_argument('--out', required=True)
p.add_argument('--parts', nargs='+', default=['mjo', 'tele', 'enso'])
p.add_argument('--exclude', nargs='*', default=[], help='start dates (YYYY-MM-DD) dropped (blocking test on the 402 starts of the old scoring run)')
a = p.parse_args()
OUTB = Path(a.out)
S.pdir = lambda part: BS.mkdir_striped(OUTB / part)          # outputs only; S.OUT (era5 pickles) stays the old modes tree
S.SUFFIX[0] = ''
_so = S.starts_of
S.starts_of = lambda system: [d for d in _so(system) if d.isoformat() not in a.exclude]
commit = subprocess.run(['git', '-C', str(Path(__file__).resolve().parents[1]), 'rev-parse', '--short', 'HEAD'], capture_output=True, text=True).stdout.strip()
for part in a.parts:
    t0 = time.time()
    S.PARTS[part]([a.system], commit)
    S.log('part', part, a.system, f'{time.time() - t0:.0f}s')
