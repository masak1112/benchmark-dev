"""v4: weeks-1-2 and pattern-ACC rows for the plain - FuXi-S2S scorecards (A02a/b/c), via the v2 table code, written to the v4 tables dir
(v2 files untouched). python figures/archive/bing_v4_A_tables_v2pairs.py"""
import sys as _sys, pathlib as _pl
_A = next(q for q in _pl.Path(__file__).resolve().parents if (q / 'aurora_eval').is_dir())
_sys.path[:0] = [str(_A)] + [str(_A / d) for d in ('scripts', 'figures', 'figures/earlier_sets', 'figures/archive')]
import sys
from pathlib import Path
import bing_slides_v2_A_tables as T2  # noqa: E402
T2.OUT = T2.R / 'runs/bing/eval/v1.5/slides_v4/tables_A/v2pairs'
if __name__ == '__main__':
    T2.main(['--pairs', 'ucs2s_plain:fuxi'])
