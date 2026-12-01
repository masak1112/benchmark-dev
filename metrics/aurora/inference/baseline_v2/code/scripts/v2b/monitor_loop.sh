#!/bin/bash
# every 20 min: per-start day-1 SST jump log (jump_monitor.py), until all tasks are done
module avail frameworks >/dev/null 2>&1; module load frameworks/2026.1.0
source /lus/flare/projects/S2Storm/s2storm/runs/bing/env/ucs2s-xpu/bin/activate
export OMP_NUM_THREADS=2 HDF5_USE_FILE_LOCKING=FALSE
H=/lus/flare/projects/S2Storm/s2storm/runs/bing/hc_v2
while true; do
  nice -n 15 python /lus/flare/projects/S2Storm/s2storm/code/s41/v2b/scripts/v2b/jump_monitor.py >> $H/jump_monitor.log 2>&1
  [ "$(ls $H/state/*.done 2>/dev/null | wc -l)" -ge 12090 ] && { break; }
  sleep 1200
done
