# Baseline v2 (`ucs2s_v2b`): plain UC-S2S with corrected inputs, Bing's production script, per-start seeds

Added 2026-11-30. Read-only copy of the code and job scripts used on Aurora (project S2Storm) for the 2026-11-24 rerun of the plain UC-S2S
hindcasts after the day-1 SST jump was traced to our input files (`../KNOWN_ISSUES.md` §1, §2 and §8). The first production (`../README.md`,
`../code/`, s2storm 0b3e213) is kept unchanged. Files here are byte-identical copies from s2storm branch `bing-baseline-v2` at
**8763e68** (`github.com/jhayron-perez/s2storm`); `diffs/vs_0b3e213.diff` is the full difference to the first production for the three files
that exist in both. Nothing here edits upstream `masak1112/S2S`; no data, checkpoints or secrets are included.

## What differs from the first production
| | first production (`../`) | baseline v2 (this folder) |
|---|---|---|
| upstream | `masak1112/S2S` `uc-s2s_v3_multicond` db18364 | branch `bing_issue_latent_si_c1_condition_full_state_samplers_rollout_anyc_save_v2` tip **78795b4** (Aurora worktree `runs/bing/ext/S2S_prod_78795b4`) |
| script / flags | `exp16_nvidia_v3.yaml`, our flags | Bing's `v2.0/HPC_scripts/nvidia_brev_infer_full.sh` flags: `--blend 1.0 --feedback base --base_latent si --mc_dropout on --inference_steps 45`; yaml `v2.0/config/exp16_nvidia_v3_full.yaml`, section `S2S` |
| inputs | `aurora_bundle_v5/h5data` (`skin_temperature` finite over the ocean) | **`aurora_bundle_v6/h5data`**: `skin_temperature` = NaN wherever `sea_surface_temperature` is finite; everything else bitwise equal to v5 (`code/scripts/v6/`) |
| input builder | `era5_h5.py` masks only the two soil variables over the ocean | `LAND_ONLY = SOIL_VARS + ['skin_temperature']` (`code/s2storm/data/era5_h5.py`, 3 lines) |
| seeds | member m has seed `100000 * 0 + m` at every start (one start per run, `batch_idx` = 0) | **`--seed_offset N`, N = 1 + 0-based row index of the start in `starts/starts.csv`** (all 404 rows counted, also those not run): every `torch.manual_seed` call inside upstream `predict()` is shifted by `100000 * N`, so member m of start s has seed `100000 * N + m` |
| launcher | `ucs2s.py` for db18364 | `code/s2storm/models/ucs2s.py`: `--seed_offset` hook; runs upstream branches without `--sst_cond_mode` / `_base_step(step=)` (Bing's tip has neither) |
| members, starts, leads | 30, 403 starts, 45 daily steps | same pool (404 listed; `--exclude` for starts without inputs), 30 members, 45 steps |
| output | `runs/bing/hc/plain/S2S/S41u_plain_<date>/` | `runs/bing/hc_v2/plain/S2S/S41b_plain_<date>/predictions/*_ens_<m>_h25.nc` (same 27-field layout); evaluated as system `ucs2s_v2b` |

## How to run (Aurora, PBS)
Paths below are the Aurora defaults; `R=/lus/flare/projects/S2Storm/s2storm` (the scripts hard-code it as run; edit the `R=` / `Path(...)`
lines on another machine).
1. **Inputs v6** (once): `cd code/scripts/v6; qsub make_v6.pbs` (32 processes copy each v5 file and mask `skin_temperature`;
   resumable), then `test_v6.py <task> <ntasks>` (`test_v6.pbs`; blocking tests: NaN count of `skin_temperature` = 42,828 and positions =
   SST-finite positions in every file; all other keys bitwise equal to v5 on a sample of 50 files plus all day-0 files; the NaN pattern
   equals Bing's `2019_0008.h5`). Days that v5 does not have are built with the fixed `era5_h5.py` into `aurora_bundle_v6/h5new` and
   copied as they are.
2. **Task list:** `python scripts/bing_hc_v2_tasks.py --out $R/runs/bing/hc_v2/tasks.jsonl [--pin] [--exclude <dates>] [--only <dates>]`
   (one task per start and member; checks that all 46 input days of each start exist and are not on a bad OST; `--members 30`;
   `--data_dir` default `aurora_bundle_v6/h5data`; `--ckpt` default `/dev/shm/s41b/checkpoints_plain`). Each task runs
   `S2STORM_MEMBER_SHARD=<m>/30 python -m s2storm.models.ucs2s_xpu --mode dsi ... --seed_offset <N> -- --num_members 30
   --inference_steps 45 --blend 1.0 --feedback base --base_latent si --mc_dropout on` (the full command is printed into `tasks.jsonl`).
3. **Smoke test** (debug, 1 node): `qsub code/scripts/v2b/smoke.pbs`, then `python code/scripts/v2b/smoke_check.py` (login node). Pass =
   no NaN beyond the land mask, lead 0 = input, log shows `mc_dropout=True` and the tip hash, day-1 minus day-0 global-ocean SST within
   +-0.1 K of ERA5's, seeds differ between the two starts, 27-field layout as in the first production.
4. **Production:** `qsub code/scripts/v2b/s41b_hc.pbs` (queue and `select=` are overridden on the command line; 12 ranks per node, one per
   XPU tile, `--cpu-bind` list as in the first production; `hc_tile_v2.sh` copies the plain checkpoint bundle to `/dev/shm/s41b` once per node
   and starts `python -m s2storm.aurora.taskfarm` from `../code/s2storm/aurora/taskfarm.py`, which claims tasks with heartbeat files). Remaining
   tasks: `code/scripts/v2b/chain_v2b.sh <previous job id>` resubmits sized jobs one at a time; `guard_v2b.py` is the node-hour guard
   (cap 400, stop 380, job names `s2storm_S41b*`); `monitor_loop.sh` + `jump_monitor.py` log the day-1 minus day-0 ocean SST of every
   finished start (alert if > +0.3 K). Code worktree on Aurora: `code/s41/v2b` (set as `C=` in the job scripts).
5. **Post:** `qsub code/scripts/v2b/s41b_post.pbs` (per-start ensemble mean / SD with `scripts/bing_ens_stats.py`, the version here; it
   differs from the first production's, see `diffs/vs_0b3e213.diff`).
6. **Inputs tests that led to the fix** (kept for the record): `code/scripts/brevtest/` (Bing's script flags on her brev tip 831586d vs the
   first production; job 9121623) and `code/scripts/inputcmp/` (key-by-key comparison of Bing's `.h5` files with ours; job 9121756).

## Evaluation of the output
Score `ucs2s_v2b` with `../../configs/bing_eval/aurora_v2b.yaml` (see `../../README.md`, "Fixed-input baseline (v2b) flow").

## Software
As in `../README.md` (frameworks/2026.1.0, venv `runs/bing/env/ucs2s-xpu`, fp32, xccl, 1 tile per member). The only code differences to the
first production are in the three files of `diffs/vs_0b3e213.diff` plus the new scripts.
