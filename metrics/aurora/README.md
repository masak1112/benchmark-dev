# aurora — evaluation of the UC-S2S hindcasts (SST-anomaly, plain, fixed-input baseline v2b) and FuXi-S2S / IFS, as run on Aurora (Nov 2026)

A self-contained copy of the evaluation used for the 2026-11 UC-S2S assessment (Jhayron's s2storm repository; every file, source branch and commit
is in `PROVENANCE.md`). Updated 2026-11-30 to the code that produced the latest results: the v2b scoring of the fixed-input baseline
(`ucs2s_v2b`), IFS reforecasts and real-time forecasts as reference systems, ITCZ, land-only scores, modes / MJO by lead, reliability, spectra,
and the figure scripts of the latest sets (v6, v6b; earlier sets in `figures/`). Nothing outside `metrics/aurora/` and `loaders/format_aurora.py` was added or changed by the
evaluation code (the monsoon reader hook, if present, is described in `metrics/monsoon/`).

**Systems:** `ucs2s_sstanom` (SST-anomaly model), `ucs2s_plain` (plain model, first production, inputs with the skin-temperature error),
**`ucs2s_v2b`** (plain model, corrected inputs, Bing's production script, per-start seeds: `inference/baseline_v2/`), `fuxi`, `ifs_rf` (IFS
reforecasts 2019-24, 11 members, Bing's files), `ifs_rt` (IFS real time 2025-26, 101 members).

## What is here
| Path | What |
|---|---|
| `aurora_eval/bing_eval/` | the config-driven, resumable evaluation package: readers (`data.py`), metrics and grids (`core.py`), pipeline (`pipeline.py`), paired statistics (`stats.py`), scorecards over weeks and system pairs (`scorecard.py`), extremes / RPSS (`extremes.py`), FDR difference maps (`diffmaps.py`), summary writer (`report.py`) |
| `aurora_eval/bing_modes.py`, `bing_waves.py`, `bing_helperc.py` | modes of variability (MJO RMM, NAO / PNA / AO / SAM, ENSO, stratosphere, land), Wheeler–Kiladis wave spectra and filtered waves, windows of opportunity |
| `aurora_eval/bing_weak.py` | weaknesses and ensemble quality: drift, bias, vertical profiles, QBO, precipitation distribution, spectra, rank histograms, reliability, members needed, member-offset diagnostic |
| `aurora_eval/bing_scores.py`, `biascorr.py`, `sci/clim_trend.py`, `hindcast_grid.py` | shared helpers: v0 scorer and reference ensembles, LOYO training sets, trend-adjusted climatology fit, the 1° → 1.5° conservative remap |
| `aurora_eval/sci/palette.py` | **single source of truth for the model colours** of every figure (see "Colours") |
| `scripts/` | command-line entry points of the analyses (pipeline `bing_eval.py`, modes / waves / weak points, IFS, ITCZ, ablation and reseed comparisons, ERA5 staging) and the two PBS / env helpers |
| `figures/` | the figure scripts of the latest sets (**v6, v6b**, helper-C MJO / waves / teleconnections, weak-point figures, monsoon `plot_monsoon_v6c.py` / `plot_monsoon_v6d.py`) with their table and number scripts. `figures/earlier_sets/` = the v2-v5 modules the v6 scripts still import (do not move); `figures/archive/` = scripts of earlier sets that nothing imports any more (kept for the record). All scripts find each other through a small header that puts `scripts/`, `figures/`, `figures/earlier_sets/` and `figures/archive/` on `sys.path`; run them from anywhere |
| `configs/bing_eval/` | site configs (every path the package reads or writes): `aurora.yaml` (v1.5 systems), **`aurora_v2b.yaml`** (adds `ucs2s_v2b`), `aurora_ifs.yaml` (IFS reforecast / real-time systems), `aurora_ablation.yaml`, `aurora_reseed.yaml`, `aurora_v15fix.yaml`, `v0reg.yaml` (regression vs the v0 scorer); **`derecho.yaml`** and **`derecho_v2b.yaml`** are templates (edit the `EDIT` lines) |
| `inference/` | how the hindcasts were produced on Aurora: first production (`code/`, `hpc/`), **`baseline_v2/`** (corrected inputs v6, upstream tip 78795b4, `--seed_offset N = 1 + start index`); `README.md`, `KNOWN_ISSUES.md`, `PROVENANCE.md` there. Production-only code (job farms, input builders, guards) lives here, not in `aurora_eval` |
| `scripts/make_export.py`, `configs/export_metrics*.yaml` | export of the pre-plot metrics for collaborators (README, checksums, manifest-driven; `PROVENANCE.md` 2026-12-02) |
| `configs/bing_eval/period_2025_26.yaml`, `scripts/bing_period_*.py`, `figures/bing_period_figs.py` | separate evaluation of the 2025-26 starts (own period, LOYO 2025<->2026, grading halves 2025 / 2026) |
| `tests/` | CPU tests (synthetic metric tests, palette, configs, land masks, spectra, reliability + data checks that need the Aurora files; see "Tests") |
| `../../loaders/format_aurora.py` | reader for the Aurora per-member file layout, returning xarray (OLR sign and land/sea masks handled) |

### Script families (`scripts/` and `figures/`)
| Files | What |
|---|---|
| `bing_eval.py`, `bing_eval_stage.py`, `bing_stage_era5.py`, `bing_scores.py`, `bing_headline_mjo.py` | pipeline CLI, ERA5 staging, v0 scorer, headline MJO part |
| `bing_modes*.py`, `bing_waves.py`, `helperc_*.py`, `bing_v5_C_*.py`, `bing_v6b_C_corrmse.py` | modes of variability, MJO (incl. COR / RMSE **by lead**), waves, windows of opportunity, helper-C figures |
| `bing_weak*.py`, `bing_helperA*.py`, `bing_slides_v2..v6_*.py`, `bing_v5_*`, `bing_v6_*` | weaknesses (drift, profiles, spread / error, rank histograms), figure sets v2-v6b and their table / number scripts; `bing_v6_R_*` reliability diagrams, `bing_v6_S_*` spatial and temporal spectra, `bing_v6_M_*` monsoon box scores, `bing_v6_W_*` by-week CRPSS and maps |
| `bing_ifs_*.py` | IFS: reforecast split (`bing_ifs_rf_split.py`), conversion tests (`bing_ifs_conversion_test.py`, needs eccodes and a real GRIB template), IFS vs UC-S2S / FuXi comparisons, daily-lead diagnostics |
| `bing_itcz_*.py`, `bing_v5_itcz_*.py`, `bing_v6_itcz_figs.py` | ITCZ: extraction of daily tropical fields (systems incl. `ucs2s_v2b`), analysis, figures |
| `bing_v4_land_*.py`, `bing_v6b_A_land*.py` | land-only scores (masks of `bing_v4_land_masks.py`: land without Antarctica and the Greenland ice sheet; tropics 20S-20N; CONUS box) |
| `pbs/s41e_v6_R_counts.pbs`, `v6W_env.sh` | the two eval-side job / env helpers of the v6 sets |

## Metrics (what each does)
- **Fair CRPS / CRPSS** (Ferro 2014 fair estimator): CRPSS = 1 − ΣCRPS(forecast) / ΣCRPS(reference), area-weighted sums over the region
  and starts. The reference is a 30-member **climatological ensemble of ERA5 on the same calendar date** (see References), so forecast
  and reference are scored the same way. Also with the spread inflated to spread/error = 1 (`crpss_inflated`) to separate calibration
  from resolution, and with random 11-member draws (comparability with 11-member IFS reforecasts).
- **ACC**: **centred** anomaly correlation per grid point across starts (the default; anomalies are drift-corrected forecast minus the
  reference climatology and ERA5 minus the same climatology, the mean over starts removed), then area-averaged. `acc_pattern` is the
  **uncentred** spatial pattern correlation per start (anomalies not centred over the area), averaged over starts. They answer different
  questions (temporal skill at a point vs pattern skill on a map); do not mix them.
- **RMSE, bias, spread, spread/error** (spread/error = sqrt(ensemble variance · (M+1)/M) / RMSE of the ensemble mean).
- **Tercile RPSS** (debiased, Weigel et al. 2007) and **BSS for weekly 10th/90th-percentile events** (thresholds from the reference
  ensembles; `extremes.py`).
- **Rank histograms** (cos-lat weighted), **reliability** (terciles, weeks 3–4), **members-needed** curves.
- **MJO**: RMM from 15°S–15°N OLR, u850, u200 (EOFs from ERA5 1979–2018, Wheeler & Hendon 2004 normalisation, one fixed 37.5°
  rotation to the BoM convention — provisional, identical for all systems); bivariate COR, RMSE, amplitude and phase error, skill day
  (COR = 0.5). u200 for UC-S2S / FuXi = log-p interpolation of u150 and u250.
- **Teleconnections**: NAO / PNA / AO / SAM weekly indices (rotated EOFs of ERA5 1979–2018 monthly z500), COR and skill days vs ERA5
  persistence. The NAO reference test against CPC passes only in DJF ("test failed" outside DJF).
- **Waves**: Wheeler–Kiladis symmetric/antisymmetric space–time spectra of 15°S–15°N OLR and u850, forecast/ERA5 power ratios in the MJO,
  Kelvin, ER and MRG bands, band variance by lead window, filtered-wave skill.
- **Paired comparisons** (`stats.py`, `scorecard.py`): system A − system B per start on common starts, **moving-block bootstrap over starts
  in date order (block 4, 1,000 draws), 95 % percentile CI**.

## Colours (figures from set v5 on; DECISIONS 2026-11-24)
All model colours come from **`aurora_eval/sci/palette.py`**: UC-S2S current version = black solid `#000000`; older UC-S2S (the old-inputs `ucs2s_plain`
run) = black dashed (the SST-anomaly model = black dash-dot, our choice); FuXi-S2S `#0072B2`; IFS `#CC79A7`; ERA5 grey `#6B6B6B`; no green.
Use `PAL.colour('ucs2s_v2b')`, `PAL.style('ucs2s_plain')` or the constants `PAL.CURRENT / OLD / FUXI / IFS / ERA5` in any new figure script
(`from aurora_eval.sci import palette as PAL`); when a later run replaces `ucs2s_v2b` as the current model, change `KEY_ROLE` in that file only.
To reproduce earlier figure sets with their original colours set `AURORA_PALETTE=legacy_v6` (fixed `#0072B2`, old `#56B4E9` dashed, FuXi black), `legacy_v5`
or `legacy_v4` in the environment. The scripts wired to the palette, and the ones that are not (and why), are listed in `PROVENANCE.md` ("colours via palette.py").
Figures were **not** regenerated when the palette was introduced.

## Conventions
- **Grid:** forecasts and ERA5 on a common **conservative 1.5°** grid (WeatherBench2 121 × 240, lat −90…90 ascending); 3° sensitivity.
  UC-S2S native 1° fields are masked outside their ERA5 domain before the remap (UC-S2S fills land SST and sea stl1 with 270 K and sea swvl1
  with 0; without the mask the fill leaks into coastal cells).
- **Windows:** week 1 = days 1–7 … week 6 = days 36–42; w34 = days 15–28, w56 = days 29–42. Verification sampling follows the model:
  UC-S2S 00 UTC states (daily means for fluxes), FuXi daily means.
- **Drift correction:** the lead-dependent mean error (per grid point, window and system) is removed **leave-one-year-out**, estimated from
  the starts of the other years within **±30 days of calendar date**. Scores are "raw" or "dc" (drift-corrected); conclusions use dc.
- **References:** (a) **fixed 1991–2020** climatology; (b) **trend-adjusted** climatology (harmonic seasonal cycle + linear trend fitted
  1991–2025, evaluated at the target year). Both are 30-member same-calendar-date ERA5 ensembles. Report both: the trend explains much of the
  skill against (a).
- **Grades:** **robust** = 95 % CI of the pooled mean difference excludes 0 **and** the mean difference has the same sign in both halves
  (2019–24 and 2025–26; for 2025–26-only experiments: 2025 and 2026); **suggestive** = CI excludes 0 only; **noise** = otherwise.
  Only comparisons fixed before computing are "pre-registered"; everything else is exploratory.
- **OLR** is positive up. The h25 files store ERA5's net TOA long-wave flux (negative); readers flip the sign. UC-S2S's saved OLR is the
  00 UTC hourly-mean quantity, so it has ≈ 2.5× more power than a daily mean at periods < 3 days.

## Caveats of the Aurora hindcasts
- **Fixed-input baseline (`ucs2s_v2b`):** uses per-start seeds (`--seed_offset N`, N = 1 + start index; `inference/baseline_v2/README.md`), so the
  member-offset caveat below applies to `ucs2s_sstanom` and `ucs2s_plain` only; the day-1 SST jump (+1.1 K) of those two came from the input files
  (`inference/KNOWN_ISSUES.md` §8).
- **Seeds (first production):** the Aurora runs used one start per run, so member m had the same random seed at every start (upstream seeds
  `100000 * batch_idx + m`, `batch_idx` = the date's index within one run). Members therefore carry start-independent offset patterns.
  A rerun with per-start seeds (89 starts × 10 members) left spread and skill unchanged except absolute SST skill (≈ 0.02 CRPSS lower with
  independent seeds). Paired comparisons with shared seeds are unaffected.
- 2026-09-21 was run with a zero 2026-11-04 boundary file (lead days ≥ 44 suspect; scores use ≤ 42); 2026-09-28 not run yet.

## Fixed-input baseline (v2b) flow
1. Hindcasts: `inference/baseline_v2/` (Aurora: `runs/bing/hc_v2/plain/S2S/S41b_plain_<date>/predictions/*_ens_<m>_h25.nc`, 30 members per start).
2. Scoring: same package, config `configs/bing_eval/aurora_v2b.yaml` (Derecho: `derecho_v2b.yaml`), tag `v2b`, `run_systems: [ucs2s_v2b]`; the other systems are
   linked from the v1.5 tree (`score/`, `work/reduce/`) so that paired comparisons use the same files. Phases as in "How to run".
3. Paired comparisons: `bing_eval.py headline --a ucs2s_v2b --b ucs2s_plain` (what the fix changed), `--b fuxi`, `--b ucs2s_sstanom`.
4. Modes / MJO / ITCZ: `scripts/bing_modes.py` and `bing_itcz_extract.py` know `ucs2s_v2b` (run names `S41b_plain_<date>`, root `hc_v2`; override with
   `BING_HC_V2`); `figures/archive/bing_v5_C_modes_score.py` runs the mjo / tele / enso parts for one system into its own tree.
5. Reference systems: IFS reforecasts via `bing_ifs_rf_split.py` (Bing's Globus copy -> `runs/bing/ifs_rf/data/<start>/`) and `configs/bing_eval/aurora_ifs.yaml`.
6. Figures: `scripts/bing_slides_v5_*.py`, `bing_slides_v6_*.py` and the `bing_v6*` helpers (families A-W; each docstring names its inputs and the tables it
   writes); they read the score trees of steps 2-5 and write under `<root>/runs/bing/eval/v1.5/slides_v5/` / `slides_v6/`.

## How to run
Every command reads one site config; outputs go to `<out_root>/<tag>/`. Tasks are independent and resumable (a task is skipped when its
`done` marker exists). On Aurora they were run with a simple MPI task farm (`s2storm.aurora.taskfarm`, copy in `inference/code/s2storm/aurora/taskfarm.py`); any farm, a job
array, or `bing_eval.py local` (sequential) works.

```bash
cd metrics/aurora
export PYTHONPATH=$PWD                                  # makes `aurora_eval` importable
export AURORA_ROOT=/glade/derecho/scratch/$USER/s2storm    # one variable for every script (default: the Aurora path /lus/flare/projects/S2Storm/s2storm); same as `root` in the config
CFG=configs/bing_eval/derecho.yaml                      # or derecho_v2b.yaml (fixed-input baseline), aurora.yaml, aurora_v2b.yaml

# 0. ERA5 staging (login / data node, needs internet): WB2 + ARCO -> the 1.5-degree verification store and references.
#    The staging, modes and figure scripts take their root from AURORA_ROOT (older name S2STORM_ROOT still works), not from the config.
python scripts/bing_eval_stage.py verif --workers 16 [--first 2019-01-01 --last 2026-11-04]
python scripts/bing_eval_stage.py clim
python scripts/bing_eval_stage.py lsm
# 1. task lists, then run them (phase 1 = member reduction + verification, phase 2 = scores + checks)
python scripts/bing_eval.py tasks --config $CFG --tag v1 --phase 1
python scripts/bing_eval.py tasks --config $CFG --tag v1 --phase 2
python scripts/bing_eval.py local --config $CFG --tag v1 --phase 1      # sequential; or feed tasks_phase1.jsonl to a farm / PBS array
python scripts/bing_eval.py local --config $CFG --tag v1 --phase 2
# 2. collect: scores.csv / scores.nc, fail_summary.csv, provenance.json, summary.md
python scripts/bing_eval.py collect --config $CFG --tag v1
# 3. paired headline (A - B, weeks 3-4, both references, CIs, grades) and its MJO part
python scripts/bing_eval.py headline --config $CFG --tag v1 --a ucs2s_sstanom --b ucs2s_plain [--grid g30]
python scripts/bing_headline_mjo.py --modes <out_root>/modes --a ucs2s_sstanom --b ucs2s_plain --out headline_mjo.csv
```
- **Derecho (PBS, NCAR):** copy `configs/bing_eval/derecho.yaml`, set `root`, `python`, `out_root` and the system `path` templates;
  run phases with a CPU job, e.g. `qsub -A <proj> -q main -l select=1:ncpus=128:mem=200GB -l walltime=02:00:00` running
  `bing_eval.py local ...` (or a job array over the lines of `tasks_phase*.jsonl`). Memory: score tasks hold all starts × members of one
  field (≈ 10–30 GB for 400 starts × 30 members at 1.5°).
- **Aurora (PBS, ALCF):** `module load frameworks/2026.1.0`; CPU task-farm jobs on `debug` / `debug-scaling` (12–24 ranks per node);
  `HDF5_USE_FILE_LOCKING=FALSE` on Lustre.
- Modes, waves and weaknesses: `scripts/bing_modes.py` / `bing_modes_score.py` / `bing_modes_figs.py`, `scripts/bing_waves.py`,
  `scripts/bing_weak.py` (see each script's `--help`). Every script and module takes its root from the environment variable `AURORA_ROOT`
  (default `/lus/flare/projects/S2Storm/s2storm`; `S2STORM_ROOT` is read as a fallback). Config files keep `root:` as their documented default.
- Monsoon benchmark on the fixed-input baseline: see `metrics/monsoon/README.md` (system `ucs2s_v2b`, path = `<root>/runs/bing/hc_v2/plain/S2S/` on Aurora).
- Reading member files from other code: `loaders/format_aurora.py` (`open_start(system, start, fields, regrid='1p5')`).

## Tests
`python -m pytest -q tests` (CPU, ≈ 1-4 min; on a login node run it niced; `PYTHONPATH=$PWD`, plus `<root>/envs/bing_pylib` on Aurora for the IFS GRIB tests that need eccodes).
**Aurora, 2026-11-30 (unified code, aurora-uan-0010): 86 passed, 2 failed.** The two failures are the documented reference tests in
`test_bing_modes.py`, which fail as specified: MJO vs BoM RMM (r 0.938 / 0.968 and 79 % phase match vs the required 0.95 / 90 %; accepted provisionally
with the fixed rotation) and NAO vs CPC (all-month r 0.745, DJF 0.882 vs 0.9). Earlier count (2026-11-12 copy): 54 passed, 2 failed; the difference is the
new tests: `test_palette.py`, `test_configs.py`, `test_v4_land_masks.py`, `test_v6_S_lib.py`, `test_v6_R_rel.py` (29 tests, synthetic input only) and three
tests that came with the newer `bing-eval` code (e.g. `test_slides_v2_C_check.py`). Tests that read data skip or fail without the
Aurora files; the synthetic metric tests (perfect forecast, fair-CRPS identities, bootstrap, spectra with prescribed Kelvin / ER / MRG waves,
BSS/RPSS, Murphy decomposition, Parseval identities, land masks) need no data.

**Smoke run (2026-11-30):** scoring package on 2 starts (2019-01-07 and 2020-01-13) of `ucs2s_v2b` with `configs/bing_eval/aurora_v2b.yaml` and
`--set` overrides (fields t2m, tp24, z500, sst, olr; grid g15): 7 phase-1 tasks (reduce + verification) and 15 phase-2 tasks ran with 0 errors, `collect`
wrote 83,040 score rows and an empty `fail_summary.csv`. Command pattern:
`python scripts/bing_eval.py local --config configs/bing_eval/aurora_v2b.yaml --tag smoke --phase 1 --set out_root=\"<dir>\" --set starts_csv=\"<2-start csv>\"
--set 'fields=["t2m","tp24"]' --set 'run_systems=["ucs2s_v2b"]'` (then `--phase 2`, then `collect`).
