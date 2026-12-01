"""v5 A 'anything odd': paired v2b - plain CRPSS / ACC (trend ref.) for the extra score fields (u50, z50, u200, u250, msl, t850) at w34 / w56,
global + tropics + NH extratropics, package code (scorecard.paired_rows), seed 20261111. Writes tables_A/paired_v2b_minus_plain_extra_fields.csv."""
import sys as _sys, pathlib as _pl
_A = next(q for q in _pl.Path(__file__).resolve().parents if (q / 'aurora_eval').is_dir())
_sys.path[:0] = [str(_A)] + [str(_A / d) for d in ('scripts', 'figures', 'figures/earlier_sets', 'figures/archive')]
import sys
from pathlib import Path
import bing_v5_cfg as CFG
from aurora_eval.bing_eval import scorecard as SC
rows = []
for f in ['u50', 'z50', 'u200', 'u250', 'msl', 't850']:
    rows += SC.paired_rows(CFG.OD5, 'ucs2s_v2b', 'ucs2s_plain', f, windows=['w12', 'w34', 'w56'] if False else ['w34', 'w56'],
                           regions=['global', 'tropics', 'nh_extratropics'], nino34=False, rpss=False)
SC.write_csv(rows, CFG.V5 / 'tables_A/paired_v2b_minus_plain_extra_fields.csv')
print(len(rows))
