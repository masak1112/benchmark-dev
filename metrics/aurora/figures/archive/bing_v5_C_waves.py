#!/usr/bin/env python
"""v5 (baseline v2b): (1) 15S-15N strip extraction ('extract') and (2) WK spectra / wave-band diagnostics ('waves') for one system, written to
a separate tree; the old runs/bing/eval/v1.5/helperC/{eq,waves} files are not written. ERA5 strips (helperC/era5_eq_*.npy) are read from there.
    python figures/archive/bing_v5_C_waves.py extract --system ucs2s_v2b --out OUTDIR --starts 2019-01-07 ...
    python figures/archive/bing_v5_C_waves.py waves   --system S --out OUTDIR [--eqdir DIR_WITH_eq/] [--workers N]
OUTDIR/eq/<system>/<date>.npz and OUTDIR/waves/<system>.npz (the latter is the same format as v1.5/helperC/waves/<system>.npz).
waves for ucs2s_plain (blocking test) reads the existing v1.5/helperC/eq/ucs2s_plain via --eqdir."""
import sys as _sys, pathlib as _pl
_A = next(q for q in _pl.Path(__file__).resolve().parents if (q / 'aurora_eval').is_dir())
_sys.path[:0] = [str(_A)] + [str(_A / d) for d in ('scripts', 'figures', 'figures/earlier_sets', 'figures/archive')]
import argparse
import sys
from datetime import date
from pathlib import Path

from aurora_eval import bing_waves as W  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument('cmd', choices=['extract', 'waves'])
p.add_argument('--system', required=True)
p.add_argument('--out', required=True)
p.add_argument('--eqdir', default=None)
p.add_argument('--starts', nargs='*', default=[])
p.add_argument('--workers', type=int, default=16)
a = p.parse_args()
out = Path(a.out)
eqdir = Path(a.eqdir) if a.eqdir else out
W.eq_path = lambda system, init: eqdir / 'eq' / system / f'{init:%Y%m%d}.npz'
if a.cmd == 'extract':
    for s in a.starts:
        d = date.fromisoformat(s)
        o = W.eq_path(a.system, d)
        if not o.exists():
            W.extract_eq_start(a.system, d, o)
else:
    import helperc_c03_waves as C3
    C3.OUT = out / 'waves'
    sys.argv = ['x', '--system', a.system, '--workers', str(a.workers)]
    C3.main()
