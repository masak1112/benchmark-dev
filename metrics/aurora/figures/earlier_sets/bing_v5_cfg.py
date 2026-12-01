"""Shared configuration of the v5 A-family scripts (baseline v2b).

Environment ``BING_V5_SYS`` selects the UC-S2S system key: ``ucs2s_v2b`` (default; new baseline) or ``ucs2s_plain`` (BLOCKING TEST: the
whole chain re-run with the old system must reproduce the v4 numbers; everything is then written under ``slides_v5/blocking_test/<sys>/``).
"""
import os
from pathlib import Path
from aurora_eval.sci import palette as PAL  # noqa: E402

R = Path(os.environ.get('AURORA_ROOT', '/lus/flare/projects/S2Storm/s2storm'))
SYSKEY = os.environ.get('BING_V5_SYS', 'ucs2s_v2b')
EVAL = R / 'runs/bing/eval'
V15 = EVAL / 'v1.5'
OD5 = EVAL / 'v2b'                                  # score tree: v1.5 hard links + ucs2s_v2b
V5 = V15 / 'slides_v5'
TEST = SYSKEY != 'ucs2s_v2b'
BASE = V5 / 'blocking_test' / SYSKEY if TEST else V5
FIGOUT = BASE / 'figs' if TEST else V5              # figures + captions
TABLES = BASE / 'tables_A'                          # tables read by the figures (+ v2pairs/)
WORK = BASE / 'work_A'                              # helperA-style package outputs (scorecard/ diffmaps/ bss/ landocean/ work/qedges)
EV5 = BASE / 'ev_ifs'                               # IFS-style eval tree: score/<sys> + work/reduce/<sys> symlinks, compare/ written here
LABEL = 'UC-S2S'
COLOR = PAL.CURRENT                                   # plain-UC-S2S colour, kept for the new baseline


def setup_trees():
    """symlink trees (idempotent). Never writes into old trees."""
    def ln(dst, src):
        dst = Path(dst)
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.is_symlink() or dst.exists():
            return
        dst.symlink_to(src)
    for n, src_score, src_red in (
            (SYSKEY, OD5 / 'score' / SYSKEY, OD5 / 'work/reduce' / SYSKEY),
            ('fuxi', V15 / 'score/fuxi', V15 / 'work/reduce/fuxi'),
            ('ifs_rf', EVAL / 'ifs/score/ifs_rf', EVAL / 'ifs/work/reduce/ifs_rf')):
        ln(EV5 / 'score' / n, src_score)
        ln(EV5 / 'work/reduce' / n, src_red)
    (EV5 / 'compare').mkdir(parents=True, exist_ok=True)
    (TABLES / 'v2pairs').mkdir(parents=True, exist_ok=True)
    for sub in ('scorecard', 'diffmaps', 'bss', 'landocean', 'work', 'logs'):
        (WORK / sub).mkdir(parents=True, exist_ok=True)
    ln(WORK / 'work/qedges', V15 / 'helperA/work/qedges')                 # q10/q90 edges: ERA5 only, system independent
    for sub, pat in (('bss', ['bss_fuxi_*.npz', 'bss_ifs_rf_*.npz']), ('landocean', ['lo_fuxi_*.npz'])):
        for pt in pat:
            for f in (V15 / 'helperA' / sub).glob(pt):
                ln(WORK / sub / f.name, f)


if __name__ == '__main__':
    setup_trees()
    print('SYSKEY', SYSKEY, 'BASE', BASE)
