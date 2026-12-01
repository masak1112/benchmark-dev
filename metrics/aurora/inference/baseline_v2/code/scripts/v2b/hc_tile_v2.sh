#!/bin/bash
# S41b baseline-v2 production, one rank per tile (as runs/bing/hc/hc_tile.sh of the previous production): local rank 0 copies the plain checkpoint
# bundle to /dev/shm once per node. Changes vs the old tile script: plain bundle only (/dev/shm/s41b), code = bing-baseline-v2 worktree, upstream =
# S2S_prod_78795b4, state in hc_v2/.
R=/lus/flare/projects/S2Storm/s2storm; H=$R/runs/bing/hc_v2
G=${PALS_RANKID:-0}; L=${PALS_LOCAL_RANKID:-0}
export ZE_AFFINITY_MASK=$(( L % 12 ))
S=/dev/shm/s41b
if [ $L = 0 ]; then
  rm -rf $S; mkdir -p $S
  cp -r $R/aurora_bundle_v5/checkpoints_plain_c16 $S/checkpoints_plain
  touch $S/READY
else
  w=0; while [ ! -f $S/READY ] && [ $w -lt 900 ]; do sleep 5; w=$((w+5)); done
fi
source $R/runs/bing/env/ucs2s-xpu/bin/activate
export S2STORM_CODE=$C UCS2S_REPO=$R/runs/bing/ext/S2S_prod_78795b4 UCS2S_CLIMATOLOGY=$R/data/placeholder/climatology_placeholder.nc S2STORM_CLIM=
export S2STORM_STATE=$H/state PYTHONPATH=$C OMP_NUM_THREADS=8 HDF5_USE_FILE_LOCKING=FALSE PYTHONPYCACHEPREFIX=$R/runs/bing/pycache
mkdir -p $H/state/timing
cd $C
python -m s2storm.aurora.taskfarm --tasks ${TASKS:-$H/tasks.jsonl} --state $H/state --min_left ${MIN_LEFT:-1250}
