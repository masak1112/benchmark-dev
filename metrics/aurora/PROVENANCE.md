# Provenance of `metrics/aurora/` (copied 2026-11-12, updated 2026-11-30)

The table directly below is the **2026-11-12 copy**; every row that was regenerated on 2026-11-30 is marked "superseded by the 2026-11-30 table" (rows are kept so
the history stays readable). The 2026-11-30 update is described at the end of this file (new table, rewrite rules, colours, new tests).

Self-contained copy of the Aurora evaluation code from the s2storm repository. Imports were rewritten mechanically
(`s2storm.metrics.bing_eval` → `aurora_eval.bing_eval`, `s2storm.metrics.<mod>` → `aurora_eval.<mod>`, `s2storm.sci` → `aurora_eval.sci`,
`s2storm.models.ucs2s_hindcast` → `aurora_eval.hindcast_grid`); no other change. Production-only scripts (hindcast task lists, ensemble
statistics, start list) were left out. `loaders/format_aurora.py`, `README.md`, this file and `environment.yml` are new.

| File here | Source repo | Branch | Commit | Source file | Imports rewritten | Status |
|---|---|---|---|---|---|---|
| `metrics/aurora/aurora_eval/bing_eval/__init__.py` | github.com/jhayron-perez/s2storm | bing-eval | `3cdf4a9763` | `s2storm/metrics/bing_eval/__init__.py` | no | superseded by the 2026-11-30 table |
| `metrics/aurora/aurora_eval/bing_eval/core.py` | github.com/jhayron-perez/s2storm | bing-eval | `3cdf4a9763` | `s2storm/metrics/bing_eval/core.py` | yes | superseded by the 2026-11-30 table |
| `metrics/aurora/aurora_eval/bing_eval/data.py` | github.com/jhayron-perez/s2storm | bing-eval | `3cdf4a9763` | `s2storm/metrics/bing_eval/data.py` | yes | superseded by the 2026-11-30 table |
| `metrics/aurora/aurora_eval/bing_eval/diffmaps.py` | github.com/jhayron-perez/s2storm | bing-eval | `3cdf4a9763` | `s2storm/metrics/bing_eval/diffmaps.py` | yes | superseded by the 2026-11-30 table |
| `metrics/aurora/aurora_eval/bing_eval/extremes.py` | github.com/jhayron-perez/s2storm | bing-eval | `3cdf4a9763` | `s2storm/metrics/bing_eval/extremes.py` | yes | superseded by the 2026-11-30 table |
| `metrics/aurora/aurora_eval/bing_eval/pipeline.py` | github.com/jhayron-perez/s2storm | bing-eval | `3cdf4a9763` | `s2storm/metrics/bing_eval/pipeline.py` | yes | superseded by the 2026-11-30 table |
| `metrics/aurora/aurora_eval/bing_eval/report.py` | github.com/jhayron-perez/s2storm | bing-eval | `3cdf4a9763` | `s2storm/metrics/bing_eval/report.py` | yes | superseded by the 2026-11-30 table |
| `metrics/aurora/aurora_eval/bing_eval/scorecard.py` | github.com/jhayron-perez/s2storm | bing-eval | `3cdf4a9763` | `s2storm/metrics/bing_eval/scorecard.py` | yes | superseded by the 2026-11-30 table |
| `metrics/aurora/aurora_eval/bing_eval/stats.py` | github.com/jhayron-perez/s2storm | bing-eval | `3cdf4a9763` | `s2storm/metrics/bing_eval/stats.py` | yes | superseded by the 2026-11-30 table |
| `metrics/aurora/aurora_eval/bing_weak.py` | github.com/jhayron-perez/s2storm | bing-eval | `3cdf4a9763` | `s2storm/metrics/bing_weak.py` | yes | superseded by the 2026-11-30 table |
| `metrics/aurora/aurora_eval/biascorr.py` | github.com/jhayron-perez/s2storm | bing-eval | `3cdf4a9763` | `s2storm/metrics/biascorr.py` | yes | superseded by the 2026-11-30 table |
| `metrics/aurora/aurora_eval/bing_modes.py` | github.com/jhayron-perez/s2storm | bing-modes-c | `e6e086500a` | `s2storm/metrics/bing_modes.py` | yes | superseded by the 2026-11-30 table |
| `metrics/aurora/aurora_eval/bing_scores.py` | github.com/jhayron-perez/s2storm | bing-modes-c | `e6e086500a` | `s2storm/metrics/bing_scores.py` | yes | superseded by the 2026-11-30 table |
| `metrics/aurora/aurora_eval/bing_waves.py` | github.com/jhayron-perez/s2storm | bing-modes-c | `e6e086500a` | `s2storm/metrics/bing_waves.py` | yes | superseded by the 2026-11-30 table |
| `metrics/aurora/aurora_eval/bing_helperc.py` | github.com/jhayron-perez/s2storm | bing-modes-c | `e6e086500a` | `s2storm/metrics/bing_helperc.py` | no | superseded by the 2026-11-30 table |
| `metrics/aurora/aurora_eval/sci/clim_trend.py` | github.com/jhayron-perez/s2storm | bing-eval | `3cdf4a9763` | `s2storm/sci/clim_trend.py` | yes | superseded by the 2026-11-30 table |
| `metrics/aurora/aurora_eval/sci/helperB_style.py` | github.com/jhayron-perez/s2storm | bing-eval | `3cdf4a9763` | `s2storm/sci/helperB_style.py` | no | superseded by the 2026-11-30 table |
| `metrics/aurora/aurora_eval/sci/helperc_style.py` | github.com/jhayron-perez/s2storm | bing-modes-c | `e6e086500a` | `s2storm/sci/helperc_style.py` | no | superseded by the 2026-11-30 table |
| `metrics/aurora/aurora_eval/hindcast_grid.py` | github.com/jhayron-perez/s2storm | bing-eval | `3cdf4a9763` | `s2storm/models/ucs2s_hindcast.py` | yes | superseded by the 2026-11-30 table |
| `metrics/aurora/scripts/bing_ablation_compare.py` | github.com/jhayron-perez/s2storm | bing-eval | `3cdf4a9763` | `scripts/bing_ablation_compare.py` | yes | superseded by the 2026-11-30 table |
| `metrics/aurora/scripts/bing_ablation_mjo.py` | github.com/jhayron-perez/s2storm | bing-eval | `3cdf4a9763` | `scripts/bing_ablation_mjo.py` | yes | superseded by the 2026-11-30 table |
| `metrics/aurora/scripts/bing_ablation_response.py` | github.com/jhayron-perez/s2storm | bing-eval | `3cdf4a9763` | `scripts/bing_ablation_response.py` | yes | superseded by the 2026-11-30 table |
| `metrics/aurora/scripts/bing_eval.py` | github.com/jhayron-perez/s2storm | bing-eval | `3cdf4a9763` | `scripts/bing_eval.py` | yes | superseded by the 2026-11-30 table |
| `metrics/aurora/scripts/bing_eval_stage.py` | github.com/jhayron-perez/s2storm | bing-eval | `3cdf4a9763` | `scripts/bing_eval_stage.py` | yes | superseded by the 2026-11-30 table |
| `metrics/aurora/scripts/bing_headline_mjo.py` | github.com/jhayron-perez/s2storm | bing-eval | `3cdf4a9763` | `scripts/bing_headline_mjo.py` | no | superseded by the 2026-11-30 table |
| `metrics/aurora/figures/archive/bing_helperA.py` | github.com/jhayron-perez/s2storm | bing-eval | `3cdf4a9763` | `figures/archive/bing_helperA.py` | yes | superseded by the 2026-11-30 table |
| `metrics/aurora/figures/archive/bing_helperA_figs.py` | github.com/jhayron-perez/s2storm | bing-eval | `3cdf4a9763` | `figures/archive/bing_helperA_figs.py` | yes | superseded by the 2026-11-30 table |
| `metrics/aurora/figures/earlier_sets/bing_helperA_mjo.py` | github.com/jhayron-perez/s2storm | bing-eval | `3cdf4a9763` | `figures/earlier_sets/bing_helperA_mjo.py` | no | superseded by the 2026-11-30 table |
| `metrics/aurora/scripts/bing_reseed_compare.py` | github.com/jhayron-perez/s2storm | bing-eval | `3cdf4a9763` | `scripts/bing_reseed_compare.py` | yes | superseded by the 2026-11-30 table |
| `metrics/aurora/scripts/bing_response_test.py` | github.com/jhayron-perez/s2storm | bing-eval | `3cdf4a9763` | `scripts/bing_response_test.py` | no | superseded by the 2026-11-30 table |
| `metrics/aurora/scripts/bing_scores.py` | github.com/jhayron-perez/s2storm | bing-eval | `3cdf4a9763` | `scripts/bing_scores.py` | yes | superseded by the 2026-11-30 table |
| `metrics/aurora/figures/archive/bing_slides_main.py` | github.com/jhayron-perez/s2storm | bing-eval | `3cdf4a9763` | `figures/archive/bing_slides_main.py` | no | superseded by the 2026-11-30 table |
| `metrics/aurora/scripts/bing_stage_era5.py` | github.com/jhayron-perez/s2storm | bing-eval | `3cdf4a9763` | `scripts/bing_stage_era5.py` | yes | superseded by the 2026-11-30 table |
| `metrics/aurora/scripts/bing_w7_extras.py` | github.com/jhayron-perez/s2storm | bing-eval | `3cdf4a9763` | `scripts/bing_w7_extras.py` | no | superseded by the 2026-11-30 table |
| `metrics/aurora/scripts/bing_weak.py` | github.com/jhayron-perez/s2storm | bing-eval | `3cdf4a9763` | `scripts/bing_weak.py` | yes | superseded by the 2026-11-30 table |
| `metrics/aurora/figures/bing_weak_figs.py` | github.com/jhayron-perez/s2storm | bing-eval | `3cdf4a9763` | `figures/bing_weak_figs.py` | yes | superseded by the 2026-11-30 table |
| `metrics/aurora/scripts/bing_modes.py` | github.com/jhayron-perez/s2storm | bing-modes-c | `e6e086500a` | `scripts/bing_modes.py` | yes | superseded by the 2026-11-30 table |
| `metrics/aurora/scripts/bing_modes_figs.py` | github.com/jhayron-perez/s2storm | bing-modes-c | `e6e086500a` | `scripts/bing_modes_figs.py` | yes | superseded by the 2026-11-30 table |
| `metrics/aurora/scripts/bing_modes_score.py` | github.com/jhayron-perez/s2storm | bing-modes-c | `e6e086500a` | `scripts/bing_modes_score.py` | yes | superseded by the 2026-11-30 table |
| `metrics/aurora/scripts/bing_modes_stage.py` | github.com/jhayron-perez/s2storm | bing-modes-c | `e6e086500a` | `scripts/bing_modes_stage.py` | yes | superseded by the 2026-11-30 table |
| `metrics/aurora/scripts/bing_modes_summary.py` | github.com/jhayron-perez/s2storm | bing-modes-c | `e6e086500a` | `scripts/bing_modes_summary.py` | yes | superseded by the 2026-11-30 table |
| `metrics/aurora/scripts/bing_waves.py` | github.com/jhayron-perez/s2storm | bing-modes-c | `e6e086500a` | `scripts/bing_waves.py` | yes | superseded by the 2026-11-30 table |
| `metrics/aurora/figures/helperc_c01_mjo.py` | github.com/jhayron-perez/s2storm | bing-modes-c | `e6e086500a` | `figures/helperc_c01_mjo.py` | yes | superseded by the 2026-11-30 table |
| `metrics/aurora/figures/helperc_c02_hov.py` | github.com/jhayron-perez/s2storm | bing-modes-c | `e6e086500a` | `figures/helperc_c02_hov.py` | yes | superseded by the 2026-11-30 table |
| `metrics/aurora/figures/helperc_c03_waves.py` | github.com/jhayron-perez/s2storm | bing-modes-c | `e6e086500a` | `figures/helperc_c03_waves.py` | yes | superseded by the 2026-11-30 table |
| `metrics/aurora/figures/helperc_c04_tele.py` | github.com/jhayron-perez/s2storm | bing-modes-c | `e6e086500a` | `figures/helperc_c04_tele.py` | yes | superseded by the 2026-11-30 table |
| `metrics/aurora/figures/helperc_c05_strat.py` | github.com/jhayron-perez/s2storm | bing-modes-c | `e6e086500a` | `figures/helperc_c05_strat.py` | yes | superseded by the 2026-11-30 table |
| `metrics/aurora/figures/helperc_c06_enso.py` | github.com/jhayron-perez/s2storm | bing-modes-c | `e6e086500a` | `figures/helperc_c06_enso.py` | yes | superseded by the 2026-11-30 table |
| `metrics/aurora/figures/helperc_c07_era5exp.py` | github.com/jhayron-perez/s2storm | bing-modes-c | `e6e086500a` | `figures/helperc_c07_era5exp.py` | yes | superseded by the 2026-11-30 table |
| `metrics/aurora/figures/helperc_c07_windows.py` | github.com/jhayron-perez/s2storm | bing-modes-c | `e6e086500a` | `figures/helperc_c07_windows.py` | yes | superseded by the 2026-11-30 table |
| `metrics/aurora/figures/helperc_figs.py` | github.com/jhayron-perez/s2storm | bing-modes-c | `e6e086500a` | `figures/helperc_figs.py` | yes | superseded by the 2026-11-30 table |
| `metrics/aurora/tests/test_bing_eval.py` | github.com/jhayron-perez/s2storm | bing-eval | `3cdf4a9763` | `tests/test_bing_eval.py` | yes | superseded by the 2026-11-30 table |
| `metrics/aurora/tests/test_bing_helperA.py` | github.com/jhayron-perez/s2storm | bing-eval | `3cdf4a9763` | `tests/test_bing_helperA.py` | yes | superseded by the 2026-11-30 table |
| `metrics/aurora/tests/test_bing_scores.py` | github.com/jhayron-perez/s2storm | bing-eval | `3cdf4a9763` | `tests/test_bing_scores.py` | yes | superseded by the 2026-11-30 table |
| `metrics/aurora/tests/test_bing_weak.py` | github.com/jhayron-perez/s2storm | bing-eval | `3cdf4a9763` | `tests/test_bing_weak.py` | yes | superseded by the 2026-11-30 table |
| `metrics/aurora/tests/test_bing_modes.py` | github.com/jhayron-perez/s2storm | bing-modes-c | `e6e086500a` | `tests/test_bing_modes.py` | yes | superseded by the 2026-11-30 table |
| `metrics/aurora/tests/test_bing_waves.py` | github.com/jhayron-perez/s2storm | bing-modes-c | `e6e086500a` | `tests/test_bing_waves.py` | yes | superseded by the 2026-11-30 table |
| `metrics/aurora/configs/bing_eval/aurora.yaml` | github.com/jhayron-perez/s2storm | bing-eval | `3cdf4a9763` | `configs/bing_eval/aurora.yaml` | yes | superseded by the 2026-11-30 table |
| `metrics/aurora/configs/bing_eval/derecho.yaml` | github.com/jhayron-perez/s2storm | bing-eval | `3cdf4a9763` | `configs/bing_eval/derecho.yaml` | yes | superseded by the 2026-11-30 table |

New files: `loaders/format_aurora.py`, `metrics/aurora/README.md`, `metrics/aurora/PROVENANCE.md`, `metrics/aurora/environment.yml`,
and empty `__init__.py` files for `aurora_eval/`, `aurora_eval/bing_eval/`, `aurora_eval/sci/` where the source had none.

## Update 2026-11-30 (code that produced the v2b scoring, IFS, ITCZ, land, figures v4-v6b)

All files below were regenerated from the s2storm repository (github.com/jhayron-perez/s2storm; Aurora clone `code/s41/eval`) with `git show <commit>:<path>`.
Base = branch `bing-eval` tip `8c16f0ca99` (contains the modes branch, figures v2-v4, IFS and ITCZ scripts). Newer versions of single files come from the
branch named in the row. Several figure helper branches carry identical copies of the same new files (they branched from the same commit `9f4a20c3b6`); the row
names the first of `bing-figs-v6-A, -B, -B-itcz, -C, -M, -R, -S, -W, v5-A, v5-B, v5-C` that has the file (blobs verified identical across them).
Branch tips used: bing-eval `8c16f0ca99`, bing-eval-v2b `72657b9d`, bing-modes-v2b-extract `54557d2dd1`, bing-itcz-v2b-extract `aac9701`, bing-figs-v4 `9f4a20c3b6`
(ancestor of bing-eval), v5-A `11087f8`, v5-B `fad1c46`, v5-C `286c863`, v6-A `6db9d30e52`, v6-B `08821c11ac`, v6-B-itcz `83c8975`, v6-C `83bb9e55e1`,
v6-M `8bb5590`, v6-R `4988c2b`, v6-S `8293512`, v6-W `68ef533`. Files taken from `bing-eval-v2b`, `bing-itcz-v2b-extract`, `bing-modes-v2b-extract` are the
only parts of those branches that are newer than `bing-eval` (their other files are older copies of files that `bing-eval` has since changed).
The v6b scripts (`bing_v6b_A_land*.py`, `bing_v6b_C_corrmse.py`) are on the v6-A and v6-C tips.

Rewrite rules (mechanical, applied by script, nothing else changed):
1. **imports**: `s2storm.metrics.bing_eval` -> `aurora_eval.bing_eval`, `s2storm.metrics.<mod>` -> `aurora_eval.<mod>`, `s2storm.sci` -> `aurora_eval.sci`,
   `s2storm.models.ucs2s_hindcast` -> `aurora_eval.hindcast_grid` (also in docstrings and strings, as in the 2026-11-12 copy).
2. **AURORA_ROOT**: a hard-coded `/lus/flare/projects/S2Storm/s2storm` in code (not in comments, docstrings or f-strings) became
   `os.environ.get('AURORA_ROOT', '/lus/flare/projects/S2Storm/s2storm')` (+ `import os` where missing); existing `os.environ.get('S2STORM_ROOT', <default>)` became
   `os.environ.get('AURORA_ROOT', os.environ.get('S2STORM_ROOT', <default>))`, so one variable, `AURORA_ROOT`, moves everything (the old `S2STORM_ROOT` still works). Strings that are
   shell/PBS text generated by a script (e.g. `bing_v5_A_run.py`) and `.yaml` configs keep the Aurora path (documented default in each config: edit `root`).
3. **colours via palette.py**: module-level system colours replaced by `PAL.<role>` of `aurora_eval/sci/palette.py` (see README, "Colours"); import line added.
   Wired: bing_slides_v5_A (FuXi, IFS), bing_slides_v5_C, bing_v5_cfg, bing_v5_itcz_analysis, bing_v5_itcz_figs, bing_slides_v6_A, bing_slides_v6_C, bing_v6_M_lib,
   bing_v6_M_figs (hatch edge), bing_v6_S_figs, bing_v6_R_rel, bing_v6_W_figs, bing_v6b_C_corrmse, bing_v6_itcz_figs. **Not wired** (colour logic keyed on the colour
   value or old/new pairs that need a dash/hatch redesign): bing_slides_v5_B, bing_slides_v6_B (dashes keyed on the old-run colour), the old/new bars in bing_slides_v5_A
   (`OLD, NEW = ...`), and the frozen figure sets v2-v4 (`bing_slides_v2_*`, `v3_*`, `v4_*`, `helperA/B/C` style modules, `bing_modes_figs.py`): they keep their original
   colours; `AURORA_PALETTE=legacy_v6|legacy_v5|legacy_v4` reproduces the v6/v5/v4 colours in the wired scripts. Figures were not regenerated.

`Status` = relation to the 2026-11-12 copy: `new` (file did not exist), `content unchanged` (identical after the same import rewrite), `content changed` (source changed).

| File here | Source repo | Branch | Commit | Source file | Rewrites | Status |
|---|---|---|---|---|---|---|
| `metrics/aurora/configs/bing_eval/aurora.yaml` | github.com/jhayron-perez/s2storm | bing-eval | `8c16f0ca99` | `configs/bing_eval/aurora.yaml` | imports | content unchanged |
| `metrics/aurora/configs/bing_eval/aurora_ablation.yaml` | github.com/jhayron-perez/s2storm | bing-eval | `8c16f0ca99` | `configs/bing_eval/aurora_ablation.yaml` | none | new |
| `metrics/aurora/configs/bing_eval/aurora_ifs.yaml` | github.com/jhayron-perez/s2storm | bing-eval | `8c16f0ca99` | `configs/bing_eval/aurora_ifs.yaml` | none | new |
| `metrics/aurora/configs/bing_eval/aurora_reseed.yaml` | github.com/jhayron-perez/s2storm | bing-eval | `8c16f0ca99` | `configs/bing_eval/aurora_reseed.yaml` | none | new |
| `metrics/aurora/configs/bing_eval/aurora_v15fix.yaml` | github.com/jhayron-perez/s2storm | bing-eval | `8c16f0ca99` | `configs/bing_eval/aurora_v15fix.yaml` | none | new |
| `metrics/aurora/configs/bing_eval/aurora_v2b.yaml` | github.com/jhayron-perez/s2storm | bing-eval-v2b | `72657b9e9d` | `configs/bing_eval/aurora_v2b.yaml` | imports | new |
| `metrics/aurora/configs/bing_eval/derecho.yaml` | github.com/jhayron-perez/s2storm | bing-eval | `8c16f0ca99` | `configs/bing_eval/derecho.yaml` | imports | content unchanged |
| `metrics/aurora/configs/bing_eval/v0reg.yaml` | github.com/jhayron-perez/s2storm | bing-eval | `8c16f0ca99` | `configs/bing_eval/v0reg.yaml` | imports | new |
| `metrics/aurora/aurora_eval/biascorr.py` | github.com/jhayron-perez/s2storm | bing-eval | `8c16f0ca99` | `s2storm/metrics/biascorr.py` | imports | content unchanged |
| `metrics/aurora/aurora_eval/bing_eval/__init__.py` | github.com/jhayron-perez/s2storm | bing-eval | `8c16f0ca99` | `s2storm/metrics/bing_eval/__init__.py` | none | content unchanged |
| `metrics/aurora/aurora_eval/bing_eval/core.py` | github.com/jhayron-perez/s2storm | bing-eval | `8c16f0ca99` | `s2storm/metrics/bing_eval/core.py` | imports | content unchanged |
| `metrics/aurora/aurora_eval/bing_eval/data.py` | github.com/jhayron-perez/s2storm | bing-eval | `8c16f0ca99` | `s2storm/metrics/bing_eval/data.py` | imports | content unchanged |
| `metrics/aurora/aurora_eval/bing_eval/diffmaps.py` | github.com/jhayron-perez/s2storm | bing-eval | `8c16f0ca99` | `s2storm/metrics/bing_eval/diffmaps.py` | imports | content unchanged |
| `metrics/aurora/aurora_eval/bing_eval/extremes.py` | github.com/jhayron-perez/s2storm | bing-eval | `8c16f0ca99` | `s2storm/metrics/bing_eval/extremes.py` | imports | content unchanged |
| `metrics/aurora/aurora_eval/bing_eval/pipeline.py` | github.com/jhayron-perez/s2storm | bing-eval | `8c16f0ca99` | `s2storm/metrics/bing_eval/pipeline.py` | imports | content changed |
| `metrics/aurora/aurora_eval/bing_eval/report.py` | github.com/jhayron-perez/s2storm | bing-eval | `8c16f0ca99` | `s2storm/metrics/bing_eval/report.py` | imports | content unchanged |
| `metrics/aurora/aurora_eval/bing_eval/scorecard.py` | github.com/jhayron-perez/s2storm | bing-eval | `8c16f0ca99` | `s2storm/metrics/bing_eval/scorecard.py` | imports | content unchanged |
| `metrics/aurora/aurora_eval/bing_eval/stats.py` | github.com/jhayron-perez/s2storm | bing-eval | `8c16f0ca99` | `s2storm/metrics/bing_eval/stats.py` | imports | content unchanged |
| `metrics/aurora/aurora_eval/bing_helperc.py` | github.com/jhayron-perez/s2storm | bing-eval | `8c16f0ca99` | `s2storm/metrics/bing_helperc.py` | AURORA_ROOT | content unchanged |
| `metrics/aurora/aurora_eval/bing_modes.py` | github.com/jhayron-perez/s2storm | bing-figs-v6-C | `83bb9e55e1` | `s2storm/metrics/bing_modes.py` | imports | content changed |
| `metrics/aurora/aurora_eval/bing_scores.py` | github.com/jhayron-perez/s2storm | bing-eval | `8c16f0ca99` | `s2storm/metrics/bing_scores.py` | imports, AURORA_ROOT | content changed |
| `metrics/aurora/aurora_eval/bing_waves.py` | github.com/jhayron-perez/s2storm | bing-eval | `8c16f0ca99` | `s2storm/metrics/bing_waves.py` | imports | content unchanged |
| `metrics/aurora/aurora_eval/bing_weak.py` | github.com/jhayron-perez/s2storm | bing-figs-v6-B | `08821c11ac` | `s2storm/metrics/bing_weak.py` | imports, AURORA_ROOT | content changed |
| `metrics/aurora/aurora_eval/hindcast_grid.py` | github.com/jhayron-perez/s2storm | bing-eval | `8c16f0ca99` | `s2storm/models/ucs2s_hindcast.py` | imports | content unchanged |
| `metrics/aurora/aurora_eval/sci/clim_trend.py` | github.com/jhayron-perez/s2storm | bing-eval | `8c16f0ca99` | `s2storm/sci/clim_trend.py` | imports | content unchanged |
| `metrics/aurora/aurora_eval/sci/helperB_style.py` | github.com/jhayron-perez/s2storm | bing-eval | `8c16f0ca99` | `s2storm/sci/helperB_style.py` | AURORA_ROOT | content unchanged |
| `metrics/aurora/aurora_eval/sci/helperc_style.py` | github.com/jhayron-perez/s2storm | bing-eval | `8c16f0ca99` | `s2storm/sci/helperc_style.py` | AURORA_ROOT | content unchanged |
| `metrics/aurora/scripts/bing_ablation_compare.py` | github.com/jhayron-perez/s2storm | bing-eval | `8c16f0ca99` | `scripts/bing_ablation_compare.py` | imports | content unchanged |
| `metrics/aurora/scripts/bing_ablation_mjo.py` | github.com/jhayron-perez/s2storm | bing-eval | `8c16f0ca99` | `scripts/bing_ablation_mjo.py` | imports, AURORA_ROOT | content unchanged |
| `metrics/aurora/scripts/bing_ablation_response.py` | github.com/jhayron-perez/s2storm | bing-eval | `8c16f0ca99` | `scripts/bing_ablation_response.py` | imports, AURORA_ROOT | content unchanged |
| `metrics/aurora/scripts/bing_eval.py` | github.com/jhayron-perez/s2storm | bing-eval | `8c16f0ca99` | `scripts/bing_eval.py` | imports, AURORA_ROOT | content unchanged |
| `metrics/aurora/scripts/bing_eval_stage.py` | github.com/jhayron-perez/s2storm | bing-eval | `8c16f0ca99` | `scripts/bing_eval_stage.py` | imports, AURORA_ROOT | content unchanged |
| `metrics/aurora/scripts/bing_headline_mjo.py` | github.com/jhayron-perez/s2storm | bing-eval | `8c16f0ca99` | `scripts/bing_headline_mjo.py` | none | content unchanged |
| `metrics/aurora/figures/archive/bing_helperA.py` | github.com/jhayron-perez/s2storm | bing-figs-v6-A | `6db9d30e52` | `figures/archive/bing_helperA.py` | imports, AURORA_ROOT | content changed |
| `metrics/aurora/figures/archive/bing_helperA_figs.py` | github.com/jhayron-perez/s2storm | bing-eval | `8c16f0ca99` | `figures/archive/bing_helperA_figs.py` | imports, AURORA_ROOT | content unchanged |
| `metrics/aurora/figures/earlier_sets/bing_helperA_mjo.py` | github.com/jhayron-perez/s2storm | bing-figs-v6-A | `6db9d30e52` | `figures/earlier_sets/bing_helperA_mjo.py` | none | content changed |
| `metrics/aurora/scripts/bing_ifs_compare.py` | github.com/jhayron-perez/s2storm | bing-eval | `8c16f0ca99` | `scripts/bing_ifs_compare.py` | imports, AURORA_ROOT | new |
| `metrics/aurora/scripts/bing_ifs_conversion_test.py` | github.com/jhayron-perez/s2storm | bing-eval | `8c16f0ca99` | `scripts/bing_ifs_conversion_test.py` | imports, AURORA_ROOT | new |
| `metrics/aurora/scripts/bing_ifs_diag_B.py` | github.com/jhayron-perez/s2storm | bing-eval | `8c16f0ca99` | `scripts/bing_ifs_diag_B.py` | imports | new |
| `metrics/aurora/scripts/bing_ifs_rf_split.py` | github.com/jhayron-perez/s2storm | bing-eval | `8c16f0ca99` | `scripts/bing_ifs_rf_split.py` | AURORA_ROOT | new |
| `metrics/aurora/scripts/bing_itcz_analysis.py` | github.com/jhayron-perez/s2storm | bing-eval | `8c16f0ca99` | `scripts/bing_itcz_analysis.py` | imports, AURORA_ROOT | new |
| `metrics/aurora/figures/archive/bing_itcz_caps_v4.py` | github.com/jhayron-perez/s2storm | bing-eval | `8c16f0ca99` | `figures/archive/bing_itcz_caps_v4.py` | AURORA_ROOT | new |
| `metrics/aurora/scripts/bing_itcz_extract.py` | github.com/jhayron-perez/s2storm | bing-itcz-v2b-extract | `aac97016e8` | `scripts/bing_itcz_extract.py` | imports, AURORA_ROOT | new |
| `metrics/aurora/figures/bing_itcz_figs.py` | github.com/jhayron-perez/s2storm | bing-eval | `8c16f0ca99` | `figures/bing_itcz_figs.py` | none | new |
| `metrics/aurora/figures/earlier_sets/bing_itcz_figs_v4.py` | github.com/jhayron-perez/s2storm | bing-eval | `8c16f0ca99` | `figures/earlier_sets/bing_itcz_figs_v4.py` | none | new |
| `metrics/aurora/scripts/bing_modes.py` | github.com/jhayron-perez/s2storm | bing-eval | `8c16f0ca99` | `scripts/bing_modes.py` | imports | content changed |
| `metrics/aurora/scripts/bing_modes_figs.py` | github.com/jhayron-perez/s2storm | bing-eval | `8c16f0ca99` | `scripts/bing_modes_figs.py` | imports | content unchanged |
| `metrics/aurora/scripts/bing_modes_score.py` | github.com/jhayron-perez/s2storm | bing-modes-v2b-extract | `54557d2dd1` | `scripts/bing_modes_score.py` | imports | content changed |
| `metrics/aurora/scripts/bing_modes_stage.py` | github.com/jhayron-perez/s2storm | bing-eval | `8c16f0ca99` | `scripts/bing_modes_stage.py` | imports, AURORA_ROOT | content unchanged |
| `metrics/aurora/scripts/bing_modes_summary.py` | github.com/jhayron-perez/s2storm | bing-eval | `8c16f0ca99` | `scripts/bing_modes_summary.py` | imports | content unchanged |
| `metrics/aurora/scripts/bing_reseed_compare.py` | github.com/jhayron-perez/s2storm | bing-eval | `8c16f0ca99` | `scripts/bing_reseed_compare.py` | imports, AURORA_ROOT | content unchanged |
| `metrics/aurora/scripts/bing_response_test.py` | github.com/jhayron-perez/s2storm | bing-eval | `8c16f0ca99` | `scripts/bing_response_test.py` | AURORA_ROOT | content unchanged |
| `metrics/aurora/scripts/bing_scores.py` | github.com/jhayron-perez/s2storm | bing-eval | `8c16f0ca99` | `scripts/bing_scores.py` | imports | content unchanged |
| `metrics/aurora/figures/archive/bing_slides_main.py` | github.com/jhayron-perez/s2storm | bing-eval | `8c16f0ca99` | `figures/archive/bing_slides_main.py` | AURORA_ROOT | content unchanged |
| `metrics/aurora/figures/earlier_sets/bing_slides_v2_A.py` | github.com/jhayron-perez/s2storm | bing-eval | `8c16f0ca99` | `figures/earlier_sets/bing_slides_v2_A.py` | AURORA_ROOT | new |
| `metrics/aurora/figures/earlier_sets/bing_slides_v2_A_tables.py` | github.com/jhayron-perez/s2storm | bing-figs-v6-A | `6db9d30e52` | `figures/earlier_sets/bing_slides_v2_A_tables.py` | imports, AURORA_ROOT | new |
| `metrics/aurora/figures/earlier_sets/bing_slides_v2_B.py` | github.com/jhayron-perez/s2storm | bing-figs-v6-B | `08821c11ac` | `figures/earlier_sets/bing_slides_v2_B.py` | imports, AURORA_ROOT | new |
| `metrics/aurora/figures/earlier_sets/bing_slides_v2_C.py` | github.com/jhayron-perez/s2storm | bing-eval | `8c16f0ca99` | `figures/earlier_sets/bing_slides_v2_C.py` | imports, AURORA_ROOT | new |
| `metrics/aurora/figures/earlier_sets/bing_slides_v3_A.py` | github.com/jhayron-perez/s2storm | bing-eval | `8c16f0ca99` | `figures/earlier_sets/bing_slides_v3_A.py` | none | new |
| `metrics/aurora/figures/archive/bing_slides_v3_A_ifsbss.py` | github.com/jhayron-perez/s2storm | bing-eval | `8c16f0ca99` | `figures/archive/bing_slides_v3_A_ifsbss.py` | AURORA_ROOT | new |
| `metrics/aurora/figures/earlier_sets/bing_slides_v3_A_tables.py` | github.com/jhayron-perez/s2storm | bing-eval | `8c16f0ca99` | `figures/earlier_sets/bing_slides_v3_A_tables.py` | imports, AURORA_ROOT | new |
| `metrics/aurora/figures/earlier_sets/bing_slides_v3_B.py` | github.com/jhayron-perez/s2storm | bing-eval | `8c16f0ca99` | `figures/earlier_sets/bing_slides_v3_B.py` | none | new |
| `metrics/aurora/figures/earlier_sets/bing_slides_v3_C.py` | github.com/jhayron-perez/s2storm | bing-eval | `8c16f0ca99` | `figures/earlier_sets/bing_slides_v3_C.py` | imports | new |
| `metrics/aurora/figures/earlier_sets/bing_slides_v4_A.py` | github.com/jhayron-perez/s2storm | bing-eval | `8c16f0ca99` | `figures/earlier_sets/bing_slides_v4_A.py` | none | new |
| `metrics/aurora/figures/earlier_sets/bing_slides_v4_B.py` | github.com/jhayron-perez/s2storm | bing-eval | `8c16f0ca99` | `figures/earlier_sets/bing_slides_v4_B.py` | none | new |
| `metrics/aurora/figures/earlier_sets/bing_slides_v4_C.py` | github.com/jhayron-perez/s2storm | bing-eval | `8c16f0ca99` | `figures/earlier_sets/bing_slides_v4_C.py` | imports | new |
| `metrics/aurora/figures/earlier_sets/bing_slides_v5_A.py` | github.com/jhayron-perez/s2storm | bing-figs-v6-A | `6db9d30e52` | `figures/earlier_sets/bing_slides_v5_A.py` | imports, colours via palette.py | new |
| `metrics/aurora/figures/earlier_sets/bing_slides_v5_B.py` | github.com/jhayron-perez/s2storm | bing-figs-v6-B | `08821c11ac` | `figures/earlier_sets/bing_slides_v5_B.py` | none | new |
| `metrics/aurora/figures/earlier_sets/bing_slides_v5_C.py` | github.com/jhayron-perez/s2storm | bing-figs-v6-B-itcz | `83c897598f` | `figures/earlier_sets/bing_slides_v5_C.py` | imports, colours via palette.py | new |
| `metrics/aurora/figures/bing_slides_v6_A.py` | github.com/jhayron-perez/s2storm | bing-figs-v6-A | `6db9d30e52` | `figures/bing_slides_v6_A.py` | imports, colours via palette.py | new |
| `metrics/aurora/figures/bing_slides_v6_B.py` | github.com/jhayron-perez/s2storm | bing-figs-v6-B | `08821c11ac` | `figures/bing_slides_v6_B.py` | none | new |
| `metrics/aurora/figures/bing_slides_v6_C.py` | github.com/jhayron-perez/s2storm | bing-figs-v6-C | `83bb9e55e1` | `figures/bing_slides_v6_C.py` | imports, AURORA_ROOT, colours via palette.py | new |
| `metrics/aurora/scripts/bing_stage_era5.py` | github.com/jhayron-perez/s2storm | bing-eval | `8c16f0ca99` | `scripts/bing_stage_era5.py` | imports, AURORA_ROOT | content unchanged |
| `metrics/aurora/figures/earlier_sets/bing_v4_A_check.py` | github.com/jhayron-perez/s2storm | bing-eval | `8c16f0ca99` | `figures/earlier_sets/bing_v4_A_check.py` | AURORA_ROOT | new |
| `metrics/aurora/figures/earlier_sets/bing_v4_A_tables.py` | github.com/jhayron-perez/s2storm | bing-eval | `8c16f0ca99` | `figures/earlier_sets/bing_v4_A_tables.py` | none | new |
| `metrics/aurora/figures/archive/bing_v4_A_tables_v2pairs.py` | github.com/jhayron-perez/s2storm | bing-eval | `8c16f0ca99` | `figures/archive/bing_v4_A_tables_v2pairs.py` | none | new |
| `metrics/aurora/figures/archive/bing_v4_C_compare.py` | github.com/jhayron-perez/s2storm | bing-eval | `8c16f0ca99` | `figures/archive/bing_v4_C_compare.py` | AURORA_ROOT | new |
| `metrics/aurora/figures/archive/bing_v4_C_startcheck.py` | github.com/jhayron-perez/s2storm | bing-eval | `8c16f0ca99` | `figures/archive/bing_v4_C_startcheck.py` | imports, AURORA_ROOT | new |
| `metrics/aurora/figures/earlier_sets/bing_v4_C_tables.py` | github.com/jhayron-perez/s2storm | bing-eval | `8c16f0ca99` | `figures/earlier_sets/bing_v4_C_tables.py` | imports, AURORA_ROOT | new |
| `metrics/aurora/figures/archive/bing_v4_commonstart_check.py` | github.com/jhayron-perez/s2storm | bing-eval | `8c16f0ca99` | `figures/archive/bing_v4_commonstart_check.py` | imports, AURORA_ROOT | new |
| `metrics/aurora/figures/archive/bing_v4_land_compute.py` | github.com/jhayron-perez/s2storm | bing-eval | `8c16f0ca99` | `figures/archive/bing_v4_land_compute.py` | imports, AURORA_ROOT | new |
| `metrics/aurora/figures/archive/bing_v4_land_figs.py` | github.com/jhayron-perez/s2storm | bing-eval | `8c16f0ca99` | `figures/archive/bing_v4_land_figs.py` | imports | new |
| `metrics/aurora/figures/earlier_sets/bing_v4_land_masks.py` | github.com/jhayron-perez/s2storm | bing-eval | `8c16f0ca99` | `figures/earlier_sets/bing_v4_land_masks.py` | AURORA_ROOT | new |
| `metrics/aurora/figures/archive/bing_v5_A_changed.py` | github.com/jhayron-perez/s2storm | bing-figs-v6-A | `6db9d30e52` | `figures/archive/bing_v5_A_changed.py` | none | new |
| `metrics/aurora/figures/archive/bing_v5_A_check.py` | github.com/jhayron-perez/s2storm | bing-figs-v6-A | `6db9d30e52` | `figures/archive/bing_v5_A_check.py` | AURORA_ROOT | new |
| `metrics/aurora/figures/archive/bing_v5_A_commonstart_check.py` | github.com/jhayron-perez/s2storm | bing-figs-v6-A | `6db9d30e52` | `figures/archive/bing_v5_A_commonstart_check.py` | imports | new |
| `metrics/aurora/figures/archive/bing_v5_A_extra_fields.py` | github.com/jhayron-perez/s2storm | bing-figs-v6-A | `6db9d30e52` | `figures/archive/bing_v5_A_extra_fields.py` | imports | new |
| `metrics/aurora/figures/earlier_sets/bing_v5_A_paired_old_new.py` | github.com/jhayron-perez/s2storm | bing-figs-v6-A | `6db9d30e52` | `figures/earlier_sets/bing_v5_A_paired_old_new.py` | imports | new |
| `metrics/aurora/figures/earlier_sets/bing_v5_A_run.py` | github.com/jhayron-perez/s2storm | bing-figs-v6-A | `6db9d30e52` | `figures/earlier_sets/bing_v5_A_run.py` | none | new |
| `metrics/aurora/figures/earlier_sets/bing_v5_A_tables.py` | github.com/jhayron-perez/s2storm | bing-figs-v6-A | `6db9d30e52` | `figures/earlier_sets/bing_v5_A_tables.py` | none | new |
| `metrics/aurora/figures/archive/bing_v5_B_aggregate.py` | github.com/jhayron-perez/s2storm | bing-figs-v6-B | `08821c11ac` | `figures/archive/bing_v5_B_aggregate.py` | imports | new |
| `metrics/aurora/figures/archive/bing_v5_B_check_start.py` | github.com/jhayron-perez/s2storm | bing-figs-v6-B | `08821c11ac` | `figures/archive/bing_v5_B_check_start.py` | none | new |
| `metrics/aurora/figures/archive/bing_v5_B_odd.py` | github.com/jhayron-perez/s2storm | bing-figs-v6-B | `08821c11ac` | `figures/archive/bing_v5_B_odd.py` | AURORA_ROOT | new |
| `metrics/aurora/figures/archive/bing_v5_B_regions.py` | github.com/jhayron-perez/s2storm | bing-figs-v6-B | `08821c11ac` | `figures/archive/bing_v5_B_regions.py` | AURORA_ROOT | new |
| `metrics/aurora/figures/earlier_sets/bing_v5_B_sst_lead.py` | github.com/jhayron-perez/s2storm | bing-figs-v6-B | `08821c11ac` | `figures/earlier_sets/bing_v5_B_sst_lead.py` | imports | new |
| `metrics/aurora/figures/earlier_sets/bing_v5_C_cfg.py` | github.com/jhayron-perez/s2storm | bing-figs-v6-B-itcz | `83c897598f` | `figures/earlier_sets/bing_v5_C_cfg.py` | AURORA_ROOT | new |
| `metrics/aurora/figures/archive/bing_v5_C_changed.py` | github.com/jhayron-perez/s2storm | bing-figs-v6-B-itcz | `83c897598f` | `figures/archive/bing_v5_C_changed.py` | none | new |
| `metrics/aurora/figures/archive/bing_v5_C_compare.py` | github.com/jhayron-perez/s2storm | bing-figs-v6-B-itcz | `83c897598f` | `figures/archive/bing_v5_C_compare.py` | none | new |
| `metrics/aurora/figures/earlier_sets/bing_v5_C_enso.py` | github.com/jhayron-perez/s2storm | bing-figs-v6-B-itcz | `83c897598f` | `figures/earlier_sets/bing_v5_C_enso.py` | imports | new |
| `metrics/aurora/figures/archive/bing_v5_C_modes_score.py` | github.com/jhayron-perez/s2storm | bing-figs-v6-B-itcz | `83c897598f` | `figures/archive/bing_v5_C_modes_score.py` | imports | new |
| `metrics/aurora/figures/earlier_sets/bing_v5_C_tables.py` | github.com/jhayron-perez/s2storm | bing-figs-v6-B-itcz | `83c897598f` | `figures/earlier_sets/bing_v5_C_tables.py` | imports | new |
| `metrics/aurora/figures/archive/bing_v5_C_waves.py` | github.com/jhayron-perez/s2storm | bing-figs-v6-B-itcz | `83c897598f` | `figures/archive/bing_v5_C_waves.py` | imports | new |
| `metrics/aurora/figures/earlier_sets/bing_v5_cfg.py` | github.com/jhayron-perez/s2storm | bing-figs-v6-A | `6db9d30e52` | `figures/earlier_sets/bing_v5_cfg.py` | AURORA_ROOT, colours via palette.py | new |
| `metrics/aurora/figures/archive/bing_v5_itcz_analysis.py` | github.com/jhayron-perez/s2storm | bing-figs-v6-B-itcz | `83c897598f` | `figures/archive/bing_v5_itcz_analysis.py` | imports, AURORA_ROOT, colours via palette.py | new |
| `metrics/aurora/figures/archive/bing_v5_itcz_caps.py` | github.com/jhayron-perez/s2storm | bing-figs-v6-B-itcz | `83c897598f` | `figures/archive/bing_v5_itcz_caps.py` | AURORA_ROOT | new |
| `metrics/aurora/figures/archive/bing_v5_itcz_changed.py` | github.com/jhayron-perez/s2storm | bing-figs-v6-B-itcz | `83c897598f` | `figures/archive/bing_v5_itcz_changed.py` | none | new |
| `metrics/aurora/figures/archive/bing_v5_itcz_figs.py` | github.com/jhayron-perez/s2storm | bing-figs-v6-B-itcz | `83c897598f` | `figures/archive/bing_v5_itcz_figs.py` | colours via palette.py | new |
| `metrics/aurora/figures/archive/bing_v5_itcz_merge.py` | github.com/jhayron-perez/s2storm | bing-figs-v6-B-itcz | `83c897598f` | `figures/archive/bing_v5_itcz_merge.py` | none | new |
| `metrics/aurora/figures/bing_v6_A_check.py` | github.com/jhayron-perez/s2storm | bing-figs-v6-A | `6db9d30e52` | `figures/bing_v6_A_check.py` | AURORA_ROOT | new |
| `metrics/aurora/figures/bing_v6_A_landocean.py` | github.com/jhayron-perez/s2storm | bing-figs-v6-A | `6db9d30e52` | `figures/bing_v6_A_landocean.py` | imports, AURORA_ROOT | new |
| `metrics/aurora/figures/bing_v6_B_numbers.py` | github.com/jhayron-perez/s2storm | bing-figs-v6-B | `08821c11ac` | `figures/bing_v6_B_numbers.py` | imports, AURORA_ROOT | new |
| `metrics/aurora/figures/bing_v6_C_numbers.py` | github.com/jhayron-perez/s2storm | bing-figs-v6-C | `83bb9e55e1` | `figures/bing_v6_C_numbers.py` | AURORA_ROOT | new |
| `metrics/aurora/figures/bing_v6_M_analysis.py` | github.com/jhayron-perez/s2storm | bing-figs-v6-M | `8bb55906ab` | `figures/bing_v6_M_analysis.py` | imports | new |
| `metrics/aurora/figures/bing_v6_M_extract.py` | github.com/jhayron-perez/s2storm | bing-figs-v6-M | `8bb55906ab` | `figures/bing_v6_M_extract.py` | imports | new |
| `metrics/aurora/figures/bing_v6_M_figs.py` | github.com/jhayron-perez/s2storm | bing-figs-v6-M | `8bb55906ab` | `figures/bing_v6_M_figs.py` | colours via palette.py | new |
| `metrics/aurora/figures/bing_v6_M_lib.py` | github.com/jhayron-perez/s2storm | bing-figs-v6-M | `8bb55906ab` | `figures/bing_v6_M_lib.py` | imports, AURORA_ROOT, colours via palette.py | new |
| `metrics/aurora/figures/bing_v6_M_text.py` | github.com/jhayron-perez/s2storm | bing-figs-v6-M | `8bb55906ab` | `figures/bing_v6_M_text.py` | none | new |
| `metrics/aurora/figures/bing_v6_R_counts.py` | github.com/jhayron-perez/s2storm | bing-figs-v6-R | `4988c2b576` | `figures/bing_v6_R_counts.py` | imports, AURORA_ROOT | new |
| `metrics/aurora/figures/bing_v6_R_rel.py` | github.com/jhayron-perez/s2storm | bing-figs-v6-R | `4988c2b576` | `figures/bing_v6_R_rel.py` | imports, AURORA_ROOT, colours via palette.py | new |
| `metrics/aurora/figures/bing_v6_S_extract.py` | github.com/jhayron-perez/s2storm | bing-figs-v6-S | `8293512988` | `figures/bing_v6_S_extract.py` | imports, AURORA_ROOT | new |
| `metrics/aurora/figures/bing_v6_S_figs.py` | github.com/jhayron-perez/s2storm | bing-figs-v6-S | `8293512988` | `figures/bing_v6_S_figs.py` | colours via palette.py | new |
| `metrics/aurora/figures/bing_v6_S_lib.py` | github.com/jhayron-perez/s2storm | bing-figs-v6-S | `8293512988` | `figures/bing_v6_S_lib.py` | none | new |
| `metrics/aurora/figures/bing_v6_S_numbers.py` | github.com/jhayron-perez/s2storm | bing-figs-v6-S | `8293512988` | `figures/bing_v6_S_numbers.py` | none | new |
| `metrics/aurora/figures/bing_v6_S_tests.py` | github.com/jhayron-perez/s2storm | bing-figs-v6-S | `8293512988` | `figures/bing_v6_S_tests.py` | none | new |
| `metrics/aurora/figures/bing_v6_W_blocking.py` | github.com/jhayron-perez/s2storm | bing-figs-v6-W | `68ef533946` | `figures/bing_v6_W_blocking.py` | AURORA_ROOT | new |
| `metrics/aurora/figures/bing_v6_W_figs.py` | github.com/jhayron-perez/s2storm | bing-figs-v6-W | `68ef533946` | `figures/bing_v6_W_figs.py` | AURORA_ROOT, colours via palette.py | new |
| `metrics/aurora/figures/bing_v6_W_maps.py` | github.com/jhayron-perez/s2storm | bing-figs-v6-W | `68ef533946` | `figures/bing_v6_W_maps.py` | imports, AURORA_ROOT | new |
| `metrics/aurora/figures/bing_v6_W_numbers.py` | github.com/jhayron-perez/s2storm | bing-figs-v6-W | `68ef533946` | `figures/bing_v6_W_numbers.py` | none | new |
| `metrics/aurora/figures/bing_v6_W_tables.py` | github.com/jhayron-perez/s2storm | bing-figs-v6-W | `68ef533946` | `figures/bing_v6_W_tables.py` | imports, AURORA_ROOT | new |
| `metrics/aurora/figures/bing_v6_itcz_figs.py` | github.com/jhayron-perez/s2storm | bing-figs-v6-B-itcz | `83c897598f` | `figures/bing_v6_itcz_figs.py` | colours via palette.py | new |
| `metrics/aurora/figures/bing_v6b_A_land.py` | github.com/jhayron-perez/s2storm | bing-figs-v6-A | `6db9d30e52` | `figures/bing_v6b_A_land.py` | imports, AURORA_ROOT | new |
| `metrics/aurora/figures/bing_v6b_A_landscore.py` | github.com/jhayron-perez/s2storm | bing-figs-v6-A | `6db9d30e52` | `figures/bing_v6b_A_landscore.py` | imports, AURORA_ROOT | new |
| `metrics/aurora/figures/bing_v6b_C_corrmse.py` | github.com/jhayron-perez/s2storm | bing-figs-v6-C | `83bb9e55e1` | `figures/bing_v6b_C_corrmse.py` | imports, AURORA_ROOT, colours via palette.py | new |
| `metrics/aurora/scripts/bing_w7_extras.py` | github.com/jhayron-perez/s2storm | bing-eval | `8c16f0ca99` | `scripts/bing_w7_extras.py` | AURORA_ROOT | content unchanged |
| `metrics/aurora/scripts/bing_waves.py` | github.com/jhayron-perez/s2storm | bing-eval | `8c16f0ca99` | `scripts/bing_waves.py` | imports | content unchanged |
| `metrics/aurora/scripts/bing_weak.py` | github.com/jhayron-perez/s2storm | bing-figs-v6-B | `08821c11ac` | `scripts/bing_weak.py` | imports | content changed |
| `metrics/aurora/figures/bing_weak_figs.py` | github.com/jhayron-perez/s2storm | bing-eval | `8c16f0ca99` | `figures/bing_weak_figs.py` | imports | content unchanged |
| `metrics/aurora/figures/helperc_c01_mjo.py` | github.com/jhayron-perez/s2storm | bing-eval | `8c16f0ca99` | `figures/helperc_c01_mjo.py` | imports | content unchanged |
| `metrics/aurora/figures/helperc_c02_hov.py` | github.com/jhayron-perez/s2storm | bing-eval | `8c16f0ca99` | `figures/helperc_c02_hov.py` | imports | content unchanged |
| `metrics/aurora/figures/helperc_c03_waves.py` | github.com/jhayron-perez/s2storm | bing-eval | `8c16f0ca99` | `figures/helperc_c03_waves.py` | imports | content unchanged |
| `metrics/aurora/figures/helperc_c04_tele.py` | github.com/jhayron-perez/s2storm | bing-eval | `8c16f0ca99` | `figures/helperc_c04_tele.py` | imports | content unchanged |
| `metrics/aurora/figures/helperc_c05_strat.py` | github.com/jhayron-perez/s2storm | bing-eval | `8c16f0ca99` | `figures/helperc_c05_strat.py` | imports | content unchanged |
| `metrics/aurora/figures/helperc_c06_enso.py` | github.com/jhayron-perez/s2storm | bing-eval | `8c16f0ca99` | `figures/helperc_c06_enso.py` | imports | content unchanged |
| `metrics/aurora/figures/helperc_c07_era5exp.py` | github.com/jhayron-perez/s2storm | bing-eval | `8c16f0ca99` | `figures/helperc_c07_era5exp.py` | imports | content unchanged |
| `metrics/aurora/figures/helperc_c07_windows.py` | github.com/jhayron-perez/s2storm | bing-eval | `8c16f0ca99` | `figures/helperc_c07_windows.py` | imports | content unchanged |
| `metrics/aurora/figures/helperc_figs.py` | github.com/jhayron-perez/s2storm | bing-eval | `8c16f0ca99` | `figures/helperc_figs.py` | imports | content unchanged |
| `metrics/aurora/figures/archive/helperc_v3_ifs_eq.py` | github.com/jhayron-perez/s2storm | bing-eval | `8c16f0ca99` | `figures/archive/helperc_v3_ifs_eq.py` | imports | new |
| `metrics/aurora/figures/earlier_sets/helperc_v3_tables.py` | github.com/jhayron-perez/s2storm | bing-eval | `8c16f0ca99` | `figures/earlier_sets/helperc_v3_tables.py` | imports | new |
| `metrics/aurora/scripts/pbs/s41e_v6_R_counts.pbs` | github.com/jhayron-perez/s2storm | bing-figs-v6-R | `4988c2b576` | `pbs/s41e_v6_R_counts.pbs` | none | new |
| `metrics/aurora/scripts/v6W_env.sh` | github.com/jhayron-perez/s2storm | bing-figs-v6-W | `68ef533946` | `scripts/v6W_env.sh` | none | new |
| `metrics/aurora/tests/test_bing_eval.py` | github.com/jhayron-perez/s2storm | bing-eval | `8c16f0ca99` | `tests/test_bing_eval.py` | imports, AURORA_ROOT | content unchanged |
| `metrics/aurora/tests/test_bing_helperA.py` | github.com/jhayron-perez/s2storm | bing-eval | `8c16f0ca99` | `tests/test_bing_helperA.py` | imports | content unchanged |
| `metrics/aurora/tests/test_bing_modes.py` | github.com/jhayron-perez/s2storm | bing-eval | `8c16f0ca99` | `tests/test_bing_modes.py` | imports | content unchanged |
| `metrics/aurora/tests/test_bing_scores.py` | github.com/jhayron-perez/s2storm | bing-eval | `8c16f0ca99` | `tests/test_bing_scores.py` | imports, AURORA_ROOT | content unchanged |
| `metrics/aurora/tests/test_bing_waves.py` | github.com/jhayron-perez/s2storm | bing-eval | `8c16f0ca99` | `tests/test_bing_waves.py` | imports | content unchanged |
| `metrics/aurora/tests/test_bing_weak.py` | github.com/jhayron-perez/s2storm | bing-eval | `8c16f0ca99` | `tests/test_bing_weak.py` | imports | content unchanged |
| `metrics/aurora/tests/test_slides_v2_C_check.py` | github.com/jhayron-perez/s2storm | bing-eval | `8c16f0ca99` | `tests/test_slides_v2_C_check.py` | none | new |

New files written for this update (not copied from s2storm): `aurora_eval/sci/palette.py`; tests `tests/test_palette.py`, `test_configs.py`, `test_v4_land_masks.py`, `test_v6_S_lib.py`, `test_v6_R_rel.py`; `configs/bing_eval/derecho_v2b.yaml` (derecho.yaml + the `ucs2s_v2b` system); `python-eccodes` line in `environment.yml`; README sections; `inference/baseline_v2/` (own `PROVENANCE.md` section in `inference/PROVENANCE.md`).
Not copied from the s2storm branches: `docs/` (captions, number tables, figures: figure files and tables stay in s2storm / Drive), `runs/`, production scripts (`bing_hc_tasks.py`, `bing_start_list.py` are in `inference/`).

## Update 2026-12-01 (tidy: names and folders only, no change of what the code computes)
Done on branch `aurora_tidy` so that this folder fits the repository (one folder per topic, no experiment ID in names). Git keeps the history of every
moved file (`git log --follow <new path>`); the first commit of the branch is a pure rename.
| Before (PR #1 / #2) | Now |
|---|---|
| `metrics/S41_aurora/` | `metrics/aurora/` |
| package `s41eval` (`from s41eval.bing_eval ...`) | `aurora_eval` (`from aurora_eval.bing_eval ...`) |
| `loaders/format_s41.py` | `loaders/format_aurora.py` |
| env vars `S41_ROOT`, `S41_PALETTE`, `S41_NEW`, `S41_OLDNEW`, `S41_MODES_NEW`, `S41_WAVES_NEW`, `S41_ENSO_NEW`, `S41_ITCZ_NEW`, `S41_SLIDES`, `S41_TABLES` | same names with `AURORA_` instead of `S41_` (no alias: set the new names) |
| `scripts/<name>.py` (121 files) | 24 analysis scripts stay in `scripts/`; 39 latest figure scripts in `figures/`; 29 v2-v5 modules still imported by the v6 scripts in `figures/earlier_sets/`; 29 not imported by anything in `figures/archive/` |
| 83 scripts / tests with `sys.path.insert(0, ...)` of their own folder | one 3-line header that finds `aurora_eval/` and puts `scripts/`, `figures/`, `figures/earlier_sets/`, `figures/archive/` on `sys.path` (so moving a script between those folders needs no edit) |
| text "S41" in docs and docstrings | "Aurora" (README, this file, docstrings); **kept**: on-disk run and file names (`S41u_plain_<date>`, `S41b_plain_*`, `S41a_*`, `S41e_*` task ids), the as-run job scripts in `inference/hpc/` (`s41_hc.pbs`, `#PBS -N s2storm_S41_hc`), and the logs they cite, because they name real files |
New files: `figures/plot_monsoon_v6c.py`, `figures/plot_monsoon_v6d.py` (monsoon figures of 2026-11-30 from Rajat's benchmark output; the only edit of the as-run copies is that the root and output folders come from `AURORA_ROOT`, `MONSOON_OUT`, `FIG_OUT`, and `float()` in the printed numbers; the PNGs regenerate byte-identical), `figures/README.md`.
Also touched outside this folder, only references: the repository `README.md` (section "Aurora evaluation", 3 lines) and path / name pointers in
`metrics/monsoon/README.md` and `metrics/monsoon/codes/ucs2s_benchmark/{README.md,bias_correct.py,config.py}` (they pointed to `metrics/S41_aurora/s41eval/biascorr.py`).
`inference/` is unchanged (self-contained and documented in its own three files).

## Update 2026-12-02 (branch `aurora_export_2526`: export of the pre-plot metrics and the 2025-26 period evaluation)
New code written for this task on top of `dev` (merge commit 16d594c of `aurora_tidy`); existing code changed only by default-off hooks (rows marked "edited"). Everything was run from this checkout
(the export README and `export_log.json` name the commit). One row per new file; none of it was ported from another repository.
| File | What | Status |
|---|---|---|
| `scripts/make_export.py` | one export script: reads the manifest, copies / converts the listed tables and derived arrays (never member-level fields), writes README.md, SHA256SUMS, export_log.json | new |
| `configs/export_metrics.yaml` | manifest of the pre-plot export (79 entries: what, dims, systems, starts, members, reference, drift, grading, producer, figures) | new |
| `configs/export_metrics_period_2025_26.yaml` | manifest of the 2025-26 export (same script) incl. the requirements of AIFS-ENS / FGN forecasts | new |
| `configs/bing_eval/period_2025_26.yaml` | period config: starts 2025-01-06 … 2026-09-21, systems ucs2s_v2b, ucs2s_plain, fuxi, ifs_rt, ifs_rt_rf (IFS with the 2019-24 reforecast drift), extra periods 2025 / 2026, grading halves, links to the earlier reduce / verification outputs | new |
| `scripts/bing_period_scores.py` | driver: `setup` (links, tag-local reduce meta), `coverage` (IFS real time per start and field), `tables` (system and paired scores with CI and grades), `merge` | new |
| `scripts/bing_period_modes.py` | MJO COR / RMSE by lead, skill days with CI, NAO / PNA / AO / SAM for the period from the per-start modes files (drift: LOYO 2025<->2026, IFS: reforecast drift) | new |
| `scripts/bing_period_reliability.py` | Murphy decomposition of the period counts (re-uses `figures/bing_v6_R_rel.py`) | new |
| `scripts/pbs/period_2025_26.pbs`, `period_2025_26_finish.pbs`, `period_2025_26_reliability.pbs`, `export_and_period_tables.pbs` | the debug-queue jobs as run (1 node each) | new |
| `figures/bing_period_figs.py` | figures P01-P09 of the 2025-26 set (palette of 2026-11-24) | new |
| `tests/test_period_export.py` | synthetic tests of the grading halves / cap, config hooks, reforecast drift, brace patterns, NetCDF round trip, converters, reliability driver, coverage table | new |
| `aurora_eval/bing_eval/pipeline.py` | `load_config`: optional keys `periods_extra`, `grade_halves`, `grade_min_half_starts` (3 lines + import of `stats`) | edited, default off |
| `aurora_eval/bing_eval/stats.py` | `HALVES`, `MIN_HALF_N`, `grade_by_halves` (default halves 2019-24 / 2025-26, no cap = unchanged results) | edited, default off |
| `aurora_eval/bing_eval/scorecard.py` | the four `ST.grade(..., means['2019-24'], means['2025-26'])` calls now call `ST.grade_by_halves(..., means, per)` | edited, same results by default |
| `aurora_eval/sci/palette.py` | role of `ifs_rt_rf` | edited |
| `figures/bing_v6_R_counts.py` | option `--score-tag` (read score / reduce / drift from another tag) and the "all members" variant limited to 30 members (k axis 0..30; unchanged for 30 and 11 members) | edited |
| `configs/bing_eval/conditioning_v2c.yaml` | evaluation config of the conditioning comparison (plain vs SST-anomaly vs multi-condition, fixed inputs): subset starts, 11 members, block 2, context systems | new |
| `scripts/bing_conditioning_scores.py` | driver of the conditioning comparison: setup, pre-registered headline (paired contrasts, subset starts), tables, merge | new |
| `scripts/bing_conditioning_modes.py` | MJO / RMM and NAO / PNA / AO / SAM scores of the conditioning comparison (subset starts, members 0-10, block 2; periods all, 2019-24, 2025-26) | new |
| `scripts/bing_period_modes.py` | `mjo_rows` / `tele_rows` take optional `systems`, `subset`, `nmem`, `block`, `period` | edited, defaults unchanged |
| `aurora_eval/bing_eval/pipeline.py` | `load_config`: optional `bootstrap_block`; `system_starts` honours optional `starts_subset` | edited, default off |
| `aurora_eval/bing_eval/scorecard.py` | `system_rows` bootstrap block follows `HEADLINE['block']` (was 4; same default) | edited |
| `aurora_eval/bing_modes.py` | `HC_V2C`, `UC_SUB`, `SAMPLING`, `SYSTEM_LABEL` entries of `ucs2s_sstanom_v2c`, `ucs2s_multicond_v2c` | edited |
| `scripts/bing_response_test.py` | option `--block` (default 4) | edited |
| `tests/test_conditioning_v2c.py` | synthetic tests of the conditioning-comparison hooks (config block / subset, per-start file lookup, parametrised period modes) | new |
