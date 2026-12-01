"""v5 tables of the A family: the v4 table code (bing_v4_A_tables.py -> bing_slides_v3_A_tables.py, bing_slides_v2_A_tables.py) with the UC-S2S
system configurable (bing_v5_cfg.SYSKEY; ucs2s_v2b = new baseline, ucs2s_plain = blocking test), writing to bing_v5_cfg.TABLES.
Same seeds (v3 tables 20261113, v2 pairs 20261111) and bootstrap code as v4.

    python figures/earlier_sets/bing_v5_A_tables.py [system bss landocean paired v2pairs]
Needs first (bing_v5_A_run.py stage 1): work_A/bss, work_A/landocean, work_A/scorecard/paired_<sys>_vs_fuxi_<f>.csv, ev_ifs/compare/ifs_paired_acc11_<sys>_ifs_rf.csv.
"""
import sys as _sys, pathlib as _pl
_A = next(q for q in _pl.Path(__file__).resolve().parents if (q / 'aurora_eval').is_dir())
_sys.path[:0] = [str(_A)] + [str(_A / d) for d in ('scripts', 'figures', 'figures/earlier_sets', 'figures/archive')]
import sys
from pathlib import Path

import bing_v5_cfg as CFG  # noqa: E402
import bing_slides_v3_A_tables as T  # noqa: E402
import bing_slides_v2_A_tables as T2  # noqa: E402

CFG.setup_trees()
T.AI = [CFG.SYSKEY, 'fuxi']
T.OUT = CFG.TABLES
T.HA = CFG.WORK
T.EV = CFG.EV5
T.OUT.mkdir(parents=True, exist_ok=True)
T2.OD = CFG.OD5
T2.OUT = CFG.TABLES / 'v2pairs'
T2.CHK = CFG.WORK / 'scorecard'
T2.MODES = CFG.WORK / 'modes_view' if not CFG.TEST else CFG.EVAL / 'modes'

if __name__ == '__main__':
    want = sys.argv[1:] or ['system', 'bss', 'landocean', 'paired', 'v2pairs']
    if 'system' in want:
        T.system_rows()
    if 'bss' in want:
        T.bss_rows()
    if 'landocean' in want:
        T.landocean_rows()
    if 'paired' in want:
        T.paired_w12(CFG.SYSKEY, T.REF)
    if 'v2pairs' in want:
        T2.main(['--pairs', f'{CFG.SYSKEY}:fuxi'])
