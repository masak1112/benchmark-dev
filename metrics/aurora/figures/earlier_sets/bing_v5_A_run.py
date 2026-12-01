"""v5 A family: writes the task lists + PBS script of the chain for one system (env BING_V5_SYS) and, with ``merge``, merges the per-field
IFS-comparison CSVs. Chain (all CPU, independent tasks, one node, xargs -P):
  stage1: helperA scorecard (sys vs fuxi, sys vs ucs2s_plain), bss, diffmap (sys vs fuxi), landocean; bing_ifs_compare (sys vs ifs_rf, per field)
  merge : ev_ifs/compare/ifs_paired_acc11_<sys>_ifs_rf.csv
  stage2: bing_v5_A_tables.py system | bss | landocean   (parallel)
  stage3: bing_v5_A_tables.py paired | v2pairs ; bing_v5_A_paired_old_new.py (v2b only)
    python figures/earlier_sets/bing_v5_A_run.py make        # writes work_A/jobs/{stage1,stage2,stage3}.txt, run.pbs
    python figures/earlier_sets/bing_v5_A_run.py merge
"""
import sys as _sys, pathlib as _pl
_A = next(q for q in _pl.Path(__file__).resolve().parents if (q / 'aurora_eval').is_dir())
_sys.path[:0] = [str(_A)] + [str(_A / d) for d in ('scripts', 'figures', 'figures/earlier_sets', 'figures/archive')]
import csv
import sys
from pathlib import Path

import bing_v5_cfg as CFG  # noqa: E402

S = CFG.SYSKEY
PY = '/opt/aurora/26.181.0/frameworks/aurora_frameworks-2026.1.0/bin/python3'
CODE = Path(__file__).resolve().parents[1]
SC = CODE / 'scripts'
FIELDS = ['t2m', 'tp24', 'z500', 'sst', 'olr', 'u850']
IFSF = ['t2m', 'tp24', 'z500', 'sst', 'olr', 'u850', 'u200']
J = CFG.WORK / 'jobs'


def make():
    CFG.setup_trees()
    J.mkdir(parents=True, exist_ok=True)
    h = f'{PY} {SC}/bing_helperA.py'
    o = f'--out {CFG.WORK}'
    s1 = []
    for f in ('t2m', 'tp24'):
        s1.append(f'{h} diffmap --a {S} --b fuxi --field {f} {o}')
        s1.append(f'{h} bss --sys {S} --field {f} {o}')
    for f in FIELDS:
        s1.append(f'{h} scorecard --a {S} --b fuxi --field {f} {o}')
        if S != 'ucs2s_plain':
            s1.append(f'{h} scorecard --a {S} --b ucs2s_plain --field {f} {o}')
        s1.append(f'{h} landocean --sys {S} --field {f} {o}')
    for f in IFSF:
        s1.append(f'{PY} {SC}/bing_ifs_compare.py --eval {CFG.EV5} --out {CFG.EV5}/compare --a {S} --b ifs_rf --fields {f} --name _{S}_ifs_rf_{f}')
    t = f'{PY} {SC}/bing_v5_A_tables.py'
    s2 = [f'{t} system', f'{t} bss', f'{t} landocean']
    s3 = [f'{t} paired', f'{t} v2pairs']
    if S == 'ucs2s_v2b':
        s3.append(f'{PY} {SC}/bing_v5_A_paired_old_new.py')
    for n, L in (('stage1', s1), ('stage2', s2), ('stage3', s3)):
        (J / f'{n}.txt').write_text('\n'.join(L) + '\n')
    merge = f'{PY} {SC}/bing_v5_A_run.py merge'
    chain = f"""#!/bin/bash
# chain for system {S} (run inside a PBS job: module + env set by the caller or below)
R=/lus/flare/projects/S2Storm/s2storm
export BING_V5_SYS={S} BING_EVAL_OD={CFG.OD5}
mkdir -p {CFG.WORK}/logs/tasks
run() {{ L={CFG.WORK}/logs/tasks/$(echo "$*" | md5sum | cut -c1-8).log; echo "start $(date -u +%T) $*" >> {CFG.WORK}/logs/tasks/index.txt;
        "$@" > $L 2>&1; echo "end $(date -u +%T) rc=$? log=$L $*" >> {CFG.WORK}/logs/tasks/index.txt; }}
export -f run
for ST in stage1 merge stage2 stage3; do
  echo "{S} $ST start $(date -u)"
  if [ $ST = merge ]; then {merge}; else xargs -P ${{NPAR:-24}} -I{{}} bash -c 'run {{}}' < {J}/$ST.txt; fi
  echo "{S} $ST end $(date -u)"
done
"""
    (J / 'chain.sh').write_text(chain)
    pbs = f"""#!/bin/bash
#PBS -A S2Storm
#PBS -q debug
#PBS -l select=1
#PBS -l walltime=01:00:00
#PBS -l filesystems=home:flare
#PBS -N s2storm_S41b_fig_A_{'v2b' if S == 'ucs2s_v2b' else 'test'}
#PBS -j oe
#PBS -o {CFG.WORK}/logs/
R=/lus/flare/projects/S2Storm/s2storm
module avail frameworks >/dev/null 2>&1; module load frameworks/2026.1.0
export PYTHONPATH=$R/envs/bing_pylib:{CODE} PYTHONPYCACHEPREFIX=$R/runs/bing/pycache HDF5_USE_FILE_LOCKING=FALSE
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
echo "job $PBS_JOBID code $(git -C {CODE} rev-parse --short HEAD) start $(date -u)"
bash {J}/chain.sh
echo "end $(date -u)"
"""
    (J / 'run.pbs').write_text(pbs)
    print('wrote', J)


def merge():
    cdir = CFG.EV5 / 'compare'
    rows, keys = [], None
    for f in IFSF:
        p = cdir / f'ifs_paired_acc11_{S}_ifs_rf_{f}.csv'
        if not p.exists():
            print('missing', p)
            continue
        for r in csv.DictReader(open(p)):
            rows.append(r)
            keys = keys or list(r)
    out = cdir / f'ifs_paired_acc11_{S}_ifs_rf.csv'
    with open(out, 'w', newline='') as fo:
        w = csv.DictWriter(fo, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print('merged', len(rows), 'rows ->', out)


if __name__ == '__main__':
    {'make': make, 'merge': merge}[sys.argv[1]]()
