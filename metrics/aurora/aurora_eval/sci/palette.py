"""Single source of truth for the model colours of every Aurora figure (DECISIONS 2026-11-24, "our model is black").

Current palette (default):
    UC-S2S current version   black solid         #000000
    UC-S2S older version     black dashed        (the old-inputs plain run, ``ucs2s_plain``)
    UC-S2S SST-anomaly       black dash-dot      (older variant; the dash-dot style is our choice, not a decision)
    FuXi-S2S                 #0072B2 solid
    IFS                      #CC79A7 solid
    ERA5                     #6B6B6B grey
    no green anywhere.

Legacy palettes reproduce earlier figure sets (``AURORA_PALETTE=legacy_v6`` or ``legacy_v5`` or ``legacy_v4`` in the environment, or
``palette.use('legacy_v6')`` before the colours are read):
    legacy_v6  fixed UC-S2S #0072B2, old UC-S2S #56B4E9 dashed (v6 section B also drew the old run in #E69F00: role ``old_alt``),
               FuXi black, IFS #CC79A7, ERA5 #6B6B6B
    legacy_v5  new baseline #0072B2, old run #E69F00 (one v5 figure used #9BC4E2), FuXi black, IFS #CC79A7, ERA5 #7a7a7a
    legacy_v4  plain #0072B2, SST-anomaly #D55E00, FuXi black, IFS #CC79A7, ERA5 #7a7a7a (figure sets v2-v4)

Usage in a figure script::

    from aurora_eval.sci import palette as PAL
    COLOR = PAL.colour('ucs2s_v2b')        # by system key, or by role: PAL.colour('current')
    ax.plot(x, y, **PAL.style('ucs2s_plain'))   # {'color': ..., 'ls': '--'}
    PAL.CURRENT, PAL.OLD, PAL.FUXI, PAL.IFS, PAL.ERA5   # colours of the active palette (module attributes)

Role of each system key: ``ucs2s_v2b`` = current (fixed inputs, 2026-11 baseline); ``ucs2s_plain`` = old (plain run with the
skin-temperature input error); ``ucs2s_sstanom`` = sstanom; ``fuxi``; ``ifs`` / ``ifs_rf`` / ``ifs_rt`` = ifs; ``era5``.
When a later run replaces ``ucs2s_v2b`` as the current model, change KEY_ROLE here (and nowhere else).
"""
from __future__ import annotations

import os

BLACK, GREY_ERA5 = '#000000', '#6B6B6B'

# role -> (colour, linestyle)
PALETTES = {
    'current': {'current': (BLACK, '-'), 'old': (BLACK, '--'), 'old_alt': (BLACK, '--'), 'sstanom': (BLACK, '-.'),
                'sstanom_v2c': (BLACK, '-.'), 'multicond_v2c': (BLACK, ':'), 'old_grey': (GREY_ERA5, '--'),
                'fuxi': ('#0072B2', '-'), 'ifs': ('#CC79A7', '-'), 'era5': (GREY_ERA5, '-')},
    'legacy_v6': {'current': ('#0072B2', '-'), 'old': ('#56B4E9', '--'), 'old_alt': ('#E69F00', '--'), 'sstanom': ('#D55E00', '-'),
                  'fuxi': ('#000000', '-'), 'ifs': ('#CC79A7', '-'), 'era5': ('#6B6B6B', '-')},
    'legacy_v5': {'current': ('#0072B2', '-'), 'old': ('#E69F00', '--'), 'old_alt': ('#E69F00', '--'), 'sstanom': ('#D55E00', '-'),
                  'fuxi': ('#000000', '-'), 'ifs': ('#CC79A7', '-'), 'era5': ('#7a7a7a', '-')},
    'legacy_v4': {'current': ('#0072B2', '-'), 'old': ('#0072B2', '-'), 'old_alt': ('#E69F00', '-'), 'sstanom': ('#D55E00', '-'),
                  'fuxi': ('#000000', '-'), 'ifs': ('#CC79A7', '-'), 'era5': ('#7a7a7a', '-')},
}
LEGACY_V6 = PALETTES['legacy_v6']
LEGACY_V5 = PALETTES['legacy_v5']
LEGACY_V4 = PALETTES['legacy_v4']

KEY_ROLE = {'ucs2s_sstanom_v2c': 'sstanom_v2c', 'ucs2s_multicond_v2c': 'multicond_v2c', 'ucs2s_v2b': 'current', 'ucs2s_plain': 'old', 'ucs2s_sstanom': 'sstanom', 'fuxi': 'fuxi',
            'ifs': 'ifs', 'ifs_rf': 'ifs', 'ifs_rt': 'ifs', 'ifs_rt_rf': 'ifs', 'ifs_rtgap': 'ifs', 'era5': 'era5', 'ERA5': 'era5'}
# the same by display label (labels used in the score tables)
LABEL_ROLE = {'UC-S2S': 'current', 'UC-S2S v2b': 'current', 'UC-S2S (fixed inputs)': 'current', 'UC-S2S plain': 'old',
              'UC-S2S (old inputs)': 'old', 'UC-S2S SST-anomaly': 'sstanom', 'FuXi-S2S': 'fuxi', 'IFS': 'ifs', 'IFS reforecast': 'ifs',
              'ERA5': 'era5'}

NAME = os.environ.get('AURORA_PALETTE', 'current')
if NAME not in PALETTES:
    raise ValueError(f'AURORA_PALETTE={NAME!r}: choose one of {sorted(PALETTES)}')
ACTIVE = PALETTES[NAME]


def use(name: str) -> None:
    """switch the active palette (call before the module attributes are read, e.g. at the top of a script)."""
    global NAME, ACTIVE
    if name not in PALETTES:
        raise ValueError(f'unknown palette {name!r}; choose one of {sorted(PALETTES)}')
    NAME, ACTIVE = name, PALETTES[name]
    _refresh()


def role(key: str) -> str:
    """role of a system key, display label or role name."""
    if key in ACTIVE:
        return key
    if key in KEY_ROLE:
        return KEY_ROLE[key]
    if key in LABEL_ROLE:
        return LABEL_ROLE[key]
    raise KeyError(f'no palette role for {key!r}')


def colour(key: str) -> str:
    return ACTIVE[role(key)][0]


def linestyle(key: str) -> str:
    return ACTIVE[role(key)][1]


def style(key: str, **kw) -> dict:
    """matplotlib kwargs for a line of system ``key``."""
    d = {'color': colour(key), 'ls': linestyle(key)}
    d.update(kw)
    return d


def _refresh():
    global CURRENT, OLD, OLD_ALT, SSTANOM, FUXI, IFS, ERA5, GREY
    CURRENT, OLD, OLD_ALT, SSTANOM = (ACTIVE[r][0] for r in ('current', 'old', 'old_alt', 'sstanom'))
    FUXI, IFS, ERA5 = (ACTIVE[r][0] for r in ('fuxi', 'ifs', 'era5'))
    GREY = ERA5


_refresh()
