"""numbers_v6_S.md from the summary CSVs. Usage: bing_v6_S_numbers.py <tables_dir> <out.md> <selection.json> <jobinfo string>"""
import sys, csv, json
tabs, outf, selj, jobinfo = sys.argv[1:5]
SL = {'ucs2s_v2b': 'UC-S2S (fixed inputs)', 'ucs2s_plain': 'UC-S2S (old inputs)', 'fuxi': 'FuXi-S2S', 'ifs_rf': 'IFS reforecast'}
S1 = list(csv.DictReader(open(f'{tabs}/S01_spatial_spectra_summary.csv')))
S2 = list(csv.DictReader(open(f'{tabs}/S02_temporal_spectra_summary.csv')))
sel = json.load(open(selj))
def f(x, n=2):
    x = float(x); return 'none' if x != x else f'{x:.{n}f}'
def k(x):
    x = float(x); return 'none' if x != x else f'{int(x)}'
o = []
o.append('# numbers_v6_S: spectral diagnostics (S01 spatial, S02 temporal), family S, helper S, v6 figures\n')
o.append(f"Source tables: `{tabs}/S01_spatial_spectra_summary.csv` and `S02_temporal_spectra_summary.csv`; spectra `work_S/spectra/<system>/<start>.npz`; code worktree `code/s41/figs_v6_S` (scripts `bing_v6_S_*.py`); {jobinfo}.\n")
o.append(f"**Sample.** The {sel['common_starts']} starts present for all four systems (v2b, old plain, FuXi, IFS reforecast), every {sel['stride']}th (offset {sel['offset']}): {len(sel['selected'])} starts, "
         f"{sel['selected'][0]} to {sel['selected'][-1]} (list in `work_S/spectra/selection.json`). Members 0..{len(sel['members'])-1} (11) of every system (IFS reforecast has 11). "
         "IFS OLR is unusable for some starts (no `ttr` in the GRIB): n per system is in the tables. All numbers are descriptive/exploratory (no bootstrap grades; ratio of start-averaged spectra, each system against ERA5 sampled with the system's own time convention at the same valid dates).\n")
o.append("**Method.** Daily fields (UC-S2S/FuXi 1 deg or 1.5 deg files via `read_h25_daily` with conservative regrid to 1.5 deg; IFS reforecast GRIB via `bing_scores.ifs_var_daily`; ERA5 from `data/era5_bing_1p5`), raw (not anomalies). "
         "S01: zonal-wavenumber power by FFT along longitude (N = 240), one-sided, k = 0..120, Parseval-normalised so sum over k of P_k = mean over longitude of x^2 (including k = 0); band spectrum = cos(lat)-weighted mean over the latitude rows of the band. "
         "Bands: global (all rows), NH 30-60N, SH 30-60S, tropics 15S-15N. Figures use the global band. 'members' = average over the 11 members of each member's spectrum then over starts; 'ensmean' = spectrum of the 11-member mean field. "
         "Wavenumber k is zonal (circles around the latitude), so the wavelength at 45 deg is about 28,300/k km. 'k below 0.5' = first k >= 2 where the power ratio to ERA5 is < 0.5 for 3 consecutive wavenumbers; 'k above 2' likewise for ratio > 2. "
         "S02: tropical (15S-15N cos-lat mean) daily series, lead days 1-45 (45 values per start; day 0 excluded), per member and start: linear detrend, Hann taper, one-sided periodogram normalised as a PSD estimate (sum over frequencies = variance of the detrended series for a rectangular taper), "
         "averaged over members and starts (Welch-like averaging over starts); windows days 1-45, 1-22, 24-45 (the halves have only 22 values per series: resolution 0.045 cycles/day). Ratio = model PSD / ERA5 PSD. Period bands: 2-5 d (0.2-0.5 cpd), 5-10 d, 10-22 d, > 22 d.\n")
o.append("**Blocking tests** (`blocking_test_S/tests_S.json`, code `bing_v6_S_tests.py`): ERA5 passed through the same pipeline as a 'model' gives ratio = 1 (max |ratio - 1| = TESTR1); Parseval spatial max relative error TESTR2, temporal TESTR3 (limit 1e-6); sinusoid of amplitude 3 at k = 5 gives P_5 = 4.5.\n")
for v, nm in (('z500', 'z500'), ('t2m', 't2m'), ('tp24', 'rainfall'), ('u850', 'u850')):
    for kind in ('members', 'ensmean'):
        o.append(f"\n## S01 {nm}, {kind}, global band: first wavenumber with ratio < 0.5 / first with ratio > 2 (persistent), ratio at k = 10, 30, 60, 100, total-variance ratio, by lead\n")
        o.append('| system | n starts | lead d | k<0.5 | k>2 | ratio k=10 | k=30 | k=60 | k=100 | variance ratio (k >= 1, zonal mean excluded) | ERA5 variance (k >= 1) |\n|---|---|---|---|---|---|---|---|---|---|---|')
        for s in SL:
            for r in S1:
                if r['field'] == v and r['system'] == s and r['kind'] == kind and r['band'] == 'global':
                    o.append(f"| {SL[s]} | {r['n_starts']} | {r['lead']} | {k(r['k_below_half'])} | {k(r['k_above_double'])} | {f(r['ratio_k10'])} | {f(r['ratio_k30'])} | {f(r['ratio_k60'])} | {f(r['ratio_k100'])} | {f(r['var_ratio'],3)} | {float(r['era5_var']):.4g} |")
o.append("\n## S01 other bands (members): k<0.5 / k>2 / ratio at k=30 by lead (days 1, 7, 14, 28, 42)\n")
o.append('| field | band | system | k<0.5 by lead | k>2 by lead | ratio k=30 by lead |\n|---|---|---|---|---|---|')
for v in ('z500', 't2m', 'tp24', 'u850'):
    for b in ('NH30-60', 'SH30-60', 'TR15'):
        for s in SL:
            rr = [r for r in S1 if r['field'] == v and r['system'] == s and r['kind'] == 'members' and r['band'] == b]
            o.append(f"| {v} | {b} | {SL[s]} | {' / '.join(k(r['k_below_half']) for r in rr)} | {' / '.join(k(r['k_above_double']) for r in rr)} | {' / '.join(f(r['ratio_k30']) for r in rr)} |")
o.append('\n## S02 temporal spectra, tropics 15S-15N: power ratio to ERA5 by period band\n')
o.append('| field | window | system | n starts | members | variance ratio | 2-5 d | 5-10 d | 10-22 d | > 22 d | ERA5 variance (detrended, mean of per-start) |\n|---|---|---|---|---|---|---|---|---|---|---|')
for r in S2:
    o.append(f"| {r['field']} | {r['window']} | {SL[r['system']]} | {r['n_starts']} | {r['n_members']} | {f(r['var_ratio'],3)} | {f(r['ratio_period_2_5d'])} | {f(r['ratio_period_5_10d'])} | {f(r['ratio_period_10_22d'])} | {f(r['ratio_period_gt22d'])} | {float(r['era5_var']):.4g} |")
open(outf, 'w').write('\n'.join(o) + '\n')
