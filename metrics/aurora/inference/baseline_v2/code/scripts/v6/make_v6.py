"""Build aurora_bundle_v6/h5data from aurora_bundle_v5/h5data: copy each file, set skin_temperature = NaN wherever sea_surface_temperature
is finite (ocean), nothing else changed (in-place rewrite of that one dataset). v5 untouched. Days built later with the fixed builder
(aurora_bundle_v6/h5new) are copied as they are. Usage: make_v6.py <task> <ntasks>   (resumable; files written as .partial then renamed)"""
import os, sys, shutil, h5py, numpy as np
R = '/lus/flare/projects/S2Storm/s2storm'
V5, V6, NEW = R + '/aurora_bundle_v5/h5data', R + '/aurora_bundle_v6/h5data', R + '/aurora_bundle_v6/h5new'
task, nt = int(sys.argv[1]), int(sys.argv[2])
os.makedirs(V6, exist_ok=True)
names = sorted(f for f in os.listdir(V5) if f.endswith('.h5'))
new = sorted(f for f in os.listdir(NEW) if f.endswith('.h5')) if os.path.isdir(NEW) else []
jobs = [(V5, f) for f in names] + [(NEW, f) for f in new if f not in set(names)]
bad = 0
for i, (src, f) in enumerate(jobs):
    if i % nt != task:
        continue
    dst = f'{V6}/{f}'
    if os.path.exists(dst):
        continue
    tmp = dst + '.partial'
    shutil.copyfile(f'{src}/{f}', tmp)
    with h5py.File(tmp, 'r+') as h:
        sst = h['input/sea_surface_temperature'][:]
        skt = h['input/skin_temperature']
        a = skt[:]
        a[np.isfinite(sst)] = np.nan
        skt[:] = a
    os.replace(tmp, dst)
    if i % 100 == task:
        print('done', i, f, flush=True)
print('task', task, 'finished', flush=True)
