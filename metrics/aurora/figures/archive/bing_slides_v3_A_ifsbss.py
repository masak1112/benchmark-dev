"""IFS-reforecast Brier scores for the v3 A04 figures: the helper-A ``edges`` and ``bss`` tasks (``bing_helperA.py``, unchanged code) run
against the IFS evaluation tree ``runs/bing/eval/ifs`` (score dirs, ERA5 verification with IFS sampling, member window-mean reduce
files), outputs into helper A's dirs (new files only):

    python figures/archive/bing_slides_v3_A_ifsbss.py edges t2m prev   # -> v1.5/helperA/work/qedges/t2m_prev/ (reference-ensemble q10/q90)
    python figures/archive/bing_slides_v3_A_ifsbss.py bss t2m           # -> v1.5/helperA/bss/bss_ifs_rf_t2m.npz
    python figures/archive/bing_slides_v3_A_ifsbss.py bss tp24          # (tp24 'prev' edges exist from the UC-S2S run)

Event edges: q10 / q90 of the 30-member ERA5 reference ensembles (1991-2020 fixed and trend-adjusted) of the same calendar window,
sampled like IFS's verification (t2m 'prev' = daily mean of the previous day, tp24 'prev' = 24 h total); drift handling as for the AI BSS
(the per-start drift bias of the score dir removed from every member; tp24 clipped at 0).
"""
import sys as _sys, pathlib as _pl
_A = next(q for q in _pl.Path(__file__).resolve().parents if (q / 'aurora_eval').is_dir())
_sys.path[:0] = [str(_A)] + [str(_A / d) for d in ('scripts', 'figures', 'figures/earlier_sets', 'figures/archive')]
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import bing_helperA as H  # noqa: E402

H.OD = Path(os.environ.get('AURORA_ROOT', '/lus/flare/projects/S2Storm/s2storm') + '/runs/bing/eval/ifs')
OUT = os.environ.get('AURORA_ROOT', '/lus/flare/projects/S2Storm/s2storm') + '/runs/bing/eval/v1.5/helperA'
if __name__ == '__main__':
    cmd, field = sys.argv[1], sys.argv[2]
    if cmd == 'edges':
        H.cmd_edges(SimpleNamespace(field=field, samp=sys.argv[3], out=OUT, limit=0))
    else:
        H.cmd_bss(SimpleNamespace(sys='ifs_rf', field=field, out=OUT, limit=0))
