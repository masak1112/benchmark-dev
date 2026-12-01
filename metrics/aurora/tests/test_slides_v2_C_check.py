"""The figure check of figures/earlier_sets/bing_slides_v2_C.py must flag missing units, missing labels, small text and a wrong canvas."""
import sys as _sys, pathlib as _pl
_A = next(q for q in _pl.Path(__file__).resolve().parents if (q / 'aurora_eval').is_dir())
_sys.path[:0] = [str(_A)] + [str(_A / d) for d in ('scripts', 'figures', 'figures/earlier_sets', 'figures/archive')]
import sys
from pathlib import Path

import bing_slides_v2_C as B  # noqa: E402


def test_check_flags_bad_figure(tmp_path):
    B.mark_colorbars()
    p = B.plt()
    f, ax = p.subplots(figsize=(6, 3))
    ax.plot([0, 1])
    ax.set_xlabel('lead')
    ax.text(0, 0, 'tiny', fontsize=9)
    f.colorbar(ax.imshow([[0, 1]]))
    path = tmp_path / 'bad.png'
    f.savefig(path, dpi=200)
    errs, _ = B.check('X', f, path)
    s = ' | '.join(errs)
    assert 'xlabel without units' in s and 'empty ylabel' in s and 'fontsize 9.0' in s and 'colorbar without label' in s and 'png size' in s


def test_check_passes_good_figure(tmp_path):
    B.mark_colorbars()
    p = B.plt()
    f, ax = p.subplots(figsize=B.FIGSIZE)
    ax.plot([0, 1])
    ax.set_xlabel('lead (days)')
    ax.set_ylabel('correlation with ERA5')
    f.colorbar(ax.imshow([[0, 1]])).set_label('OLR anomaly (W m⁻²)')
    path = tmp_path / 'good.png'
    f.savefig(path, dpi=B.DPI)
    errs, _ = B.check('Y', f, path)
    assert errs == []
