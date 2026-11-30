"""Per finished start (30 member _h25 files + all state .done): global-ocean SST day-1 - day-0 (cos-lat, 1.5 deg h25 grid) of every member, appended to
hc_v2/jump_log.csv; alert line in hc_v2/jump_alert.txt if any start's member exceeds +0.3 K (brief §6). Light; run niced on a login node every ~20 min.
Uses the netCDF4 of the ucs2s-xpu venv (needs frameworks module)."""
import os, csv, json, glob, numpy as np, netCDF4
R = '/lus/flare/projects/S2Storm/s2storm'; H = R + '/runs/bing/hc_v2'
lat = np.linspace(-90, 90, 121); w = np.cos(np.deg2rad(lat))[:, None] * np.ones((1, 240))
done = {}
if os.path.exists(H + '/jump_log.csv'):
    done = {r['start'] for r in csv.DictReader(open(H + '/jump_log.csv'))}
starts = sorted({json.loads(l)['start'] for l in open(H + '/tasks.jsonl')})
new = []
for s in starts:
    n = s.replace('-', '')
    if s in done or len(glob.glob(f'{H}/state/S41b_plain_{n}_m*.done')) < 30:
        continue
    js = []
    for m in range(30):
        f = f'{H}/plain/S2/S41b_plain_{n}'.replace('S2/', 'S2S/') + f'/predictions/pangu_plasim_S41b_plain_{n}_24h_45step_{n}00_ens_{m}_h25.nc'
        with netCDF4.Dataset(f) as a:
            a.set_auto_mask(False)
            v = a['sst']; x = np.asarray(v[0:2], np.float64)
            fv = getattr(v, '_FillValue', None)
        # lead axis of sst in h25 files = 46 leads on the 1.5 deg grid; mask NaN (land)
        ny = x.shape[-2]; lt = np.linspace(-89.5, 89.5, 180) if ny == 180 else np.linspace(-90, 90, ny)
        w = np.cos(np.deg2rad(lt))[:, None] * np.ones((1, x.shape[-1]))
        d = x[1] - x[0]; ok = np.isfinite(d) & (np.abs(x[0]) < 1e10)
        js.append(float((np.where(ok, d, 0) * w).sum() / (w * ok).sum()))
    new.append((s, float(np.mean(js)), float(np.max(js)), float(np.min(js))))
if new:
    first = not os.path.exists(H + '/jump_log.csv')
    with open(H + '/jump_log.csv', 'a') as f:
        if first: f.write('start,mean_jump,max_jump,min_jump\n')
        for r in new: f.write('%s,%.4f,%.4f,%.4f\n' % r)
    bad = [r for r in new if r[2] > 0.3]
    if bad:
        with open(H + '/jump_alert.txt', 'a') as f:
            for r in bad: f.write('ALERT start %s max member jump %.3f K (mean %.3f)\n' % (r[0], r[2], r[1]))
print(len(new), 'new starts logged')
