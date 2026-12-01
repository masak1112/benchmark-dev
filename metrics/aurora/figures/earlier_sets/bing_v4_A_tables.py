"""v4 (UC-S2S plain vs FuXi-S2S vs IFS reforecast) tables for the A family: the v3 table code (bing_slides_v3_A_tables.py) re-run with the
SST-anomaly system removed from the system list, writing to NEW files in runs/bing/eval/v1.5/slides_v4/tables_A/ (v3 files untouched).

    python figures/earlier_sets/bing_v4_A_tables.py [system bss landocean paired]

* system / bss / landocean: common starts = ifs_rf starts that plain and FuXi also scored/used (no SST-anomaly constraint).
* paired: weeks-1-2 rows plain - ifs_rf (and a w34 check against ifs_paired_acc11_ucs2s_plain_ifs_rf.csv).
Same seed (20261113) and bootstrap code as v3, so every retained-system number must equal v3 (checked by bing_v4_A_check.py).
"""
import sys as _sys, pathlib as _pl
_A = next(q for q in _pl.Path(__file__).resolve().parents if (q / 'aurora_eval').is_dir())
_sys.path[:0] = [str(_A)] + [str(_A / d) for d in ('scripts', 'figures', 'figures/earlier_sets', 'figures/archive')]
import sys
from pathlib import Path

import bing_slides_v3_A_tables as T  # noqa: E402

T.AI = ['ucs2s_plain', 'fuxi']
T.OUT = T.R / 'runs/bing/eval/v1.5/slides_v4/tables_A'
T.OUT.mkdir(parents=True, exist_ok=True)

if __name__ == '__main__':
    want = sys.argv[1:] or ['system', 'bss', 'landocean', 'paired']
    if 'system' in want:
        T.system_rows()
    if 'bss' in want:
        T.bss_rows()
    if 'landocean' in want:
        T.landocean_rows()
    if 'paired' in want:
        T.paired_w12('ucs2s_plain', T.REF)
