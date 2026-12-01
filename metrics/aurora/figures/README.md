# figures/

Figure scripts of the Aurora evaluation (see `../README.md`, "Script families", and `../PROVENANCE.md`).

| Folder | What | Move or delete? |
|---|---|---|
| `./` | latest sets: `bing_slides_v6_{A,B,C}.py` (figure families A, B, C), `bing_v6_*` (W by-week CRPSS and maps, R reliability, S spectra, M monsoon-box scores, A land / ocean, ITCZ), `bing_v6b_*` (land versions, MJO COR / RMSE by lead), helper-C scripts (`helperc_*`), `bing_weak_figs.py`, `bing_itcz_figs.py`, `plot_monsoon_v6c.py`, `plot_monsoon_v6d.py` (read Rajat's benchmark output) | current |
| `earlier_sets/` | v2-v5 modules that the v6 scripts still import (the v6 scripts are layered on them) | needed: do not move |
| `archive/` | scripts of the v2-v5 sets that no current script or test imports | safe to delete; history is in git (`git log --follow`) |

Every script starts with the same 3-line header that finds the `aurora_eval` package and these folders, so a script can be run from any directory:
`python figures/bing_slides_v6_C.py ...`. Paths of data and outputs come from the config / environment (`AURORA_ROOT`, see the README).
