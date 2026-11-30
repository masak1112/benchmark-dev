module avail frameworks >/dev/null 2>&1; module load frameworks/2026.1.0 >/dev/null 2>&1
source /lus/flare/projects/S2Storm/s2storm/runs/bing/env/ucs2s-xpu/bin/activate
export PYTHONPYCACHEPREFIX=/lus/flare/projects/S2Storm/s2storm/runs/bing/pycache HDF5_USE_FILE_LOCKING=FALSE
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
