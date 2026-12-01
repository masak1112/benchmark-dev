"""v5 configuration of the C / ITCZ family (baseline v2b). NEW = the system drawn as "UC-S2S" (env AURORA_NEW, default ucs2s_v2b; the blocking test
runs ucs2s_plain through the same code with its own re-scored files). Paths of the per-system inputs that are NOT in the old trees:
  modes scores (mjo/tele/enso perstart files): AURORA_MODES_NEW   default runs/bing/eval/modes/v2b                  (blocking: .../modes/v2b/blocking_plain)
  WK / wave diagnostics (waves/<sys>.npz):     AURORA_WAVES_NEW   default runs/bing/eval/modes/v2b/helperC/waves     (blocking: .../blocking_plain/waves)
All other systems (FuXi, IFS reforecast, old plain) are read from the old trees (runs/bing/eval/modes, v1.5/helperC)."""
import os
from pathlib import Path

R = Path(os.environ.get('AURORA_ROOT', '/lus/flare/projects/S2Storm/s2storm'))
EV = R / 'runs' / 'bing' / 'eval'
NEW = os.environ.get('AURORA_NEW', 'ucs2s_v2b')
LABELS = {'ucs2s_plain': 'UC-S2S plain', 'ucs2s_v2b': 'UC-S2S v2b'}
NEW_LABEL = LABELS[NEW]
MODES_NEW = Path(os.environ.get('AURORA_MODES_NEW', EV / 'modes' / 'v2b'))
WAVES_NEW = Path(os.environ.get('AURORA_WAVES_NEW', EV / 'modes' / 'v2b' / 'helperC' / 'waves'))
MODES_OLD = EV / 'modes'
WAVES_OLD = EV / 'v1.5' / 'helperC' / 'waves'
ENSO_NEW = Path(os.environ.get('AURORA_ENSO_NEW', EV / 'modes' / 'v2b' / 'helperC' / 'enso'))
ITCZ_NEW = Path(os.environ.get('AURORA_ITCZ_NEW', EV / 'itcz' / 'analysis_v2b'))
SLIDES = Path(os.environ.get('AURORA_SLIDES', EV / 'v1.5' / 'slides_v5'))
TABLES = Path(os.environ.get('AURORA_TABLES', SLIDES / 'tables_C'))


def mjo_file(system, index='full'):
    if system == NEW:
        return MODES_NEW / 'mjo' / f'perstart_mjo_{index}_{system}.nc'
    return MODES_OLD / 'mjo' / f'perstart_mjo_{index}_{system}.nc'


def tele_file(system):
    if system == NEW:
        return MODES_NEW / 'tele' / f'perstart_tele_{system}.nc'
    return MODES_OLD / 'tele' / f'perstart_tele_{system}.nc'


def waves_file(system):
    return (WAVES_NEW if system == NEW else WAVES_OLD) / f'{system}.npz'
