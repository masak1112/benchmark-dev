#!/bin/bash
# S41b: after the previous job ends, submit the next debug-scaling job sized to the tasks left (2 tasks per tile per hour, 24 per node), guard-checked,
# stop when nothing is left or a round made no progress (max 5 rounds). One queued job at a time. Usage: chain_v2b.sh <previous job id>
R=/lus/flare/projects/S2Storm/s2storm; H=$R/runs/bing/hc_v2; C=$R/code/s41/v2b/scripts/v2b
P=/opt/aurora/26.181.0/frameworks/aurora_frameworks-2026.1.0/bin/python3
prev=$1; last=999999
left_now () { $P -c "
import json,os
print(sum(not os.path.exists('$H/state/'+json.loads(l)['id']+'.done') for l in open('$H/tasks.jsonl')))"; }
for round in 1 2 3 4 5; do
  while qstat $prev >/dev/null 2>&1 && ! qstat -x $prev | grep -q " F "; do sleep 120; done
  left=$(left_now); echo "$(date -u) round $round: $prev ended; tasks left $left" >> $H/chain.log
  [ "$left" -gt 0 ] || exit 0
  [ "$left" -lt "$last" ] || { echo "$(date -u) no progress, stop" >> $H/chain.log; exit 0; }
  last=$left
  N=$(( (left + 23) / 24 )); [ $N -gt 256 ] && N=256
  if $P $C/guard_v2b.py check $N 1.0 >> $H/chain.log 2>&1; then
    J=$(qsub -q debug-scaling -l select=$N -l walltime=01:00:00 $C/s41b_hc.pbs) || exit 1
    echo "$(date -u) submitted $J debug-scaling ${N}x1:00" >> $H/chain.log
    echo "$(date -u +%FT%TZ) $J s41b_hc debug-scaling ${N}x1:00 (chain round $round)" >> $R/runs/bing/guard_v2b/submitted.txt
    prev=${J%%.*}
  else echo "$(date -u) guard refused" >> $H/chain.log; exit 0; fi
done
