"""v6 family S figures + numbers from <work>/spectra/<system>/<start>.npz.  Usage: bing_v6_S_figs.py <spectra_dir> <out_dir> <tables_dir>"""
import sys as _sys, pathlib as _pl
_A = next(q for q in _pl.Path(__file__).resolve().parents if (q / 'aurora_eval').is_dir())
_sys.path[:0] = [str(_A)] + [str(_A / d) for d in ('scripts', 'figures', 'figures/earlier_sets', 'figures/archive')]
import os, sys, glob, json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as p
from matplotlib.ticker import NullFormatter
import bing_v6_S_lib as L
from aurora_eval.sci import palette as PAL  # noqa: E402

sd, out, tabs = sys.argv[1:4]
os.makedirs(tabs, exist_ok=True)
p.rcParams.update({'font.size': 12, 'axes.labelsize': 12, 'xtick.labelsize': 12, 'ytick.labelsize': 12, 'legend.fontsize': 12,
                   'axes.spines.top': False, 'axes.spines.right': False})
FIGSIZE = (6.1, 3.43)
SYSS = ['ucs2s_v2b', 'ucs2s_plain', 'fuxi', 'ifs_rf']
LAB = {'ucs2s_v2b': 'UC-S2S (fixed inputs)', 'ucs2s_plain': 'UC-S2S (old inputs)', 'fuxi': 'FuXi-S2S', 'ifs_rf': 'IFS reforecast'}
COL = {'ucs2s_v2b': PAL.CURRENT, 'ucs2s_plain': PAL.OLD, 'fuxi': PAL.FUXI, 'ifs_rf': PAL.IFS}
LS = {'ucs2s_v2b': '-', 'ucs2s_plain': '--', 'fuxi': '-', 'ifs_rf': '-'}
ERA = PAL.ERA5
LEADS = [1, 7, 14, 28, 42]
FIELDS = {'z500': ('z500', 'z500 (m² s⁻²)', 'm⁴ s⁻⁴'), 't2m': ('t2m', '2 m temperature', 'K²'), 'tp24': ('rainfall', 'rainfall', '(mm/day)²'), 'u850': ('u850', 'u850', 'm² s⁻²')}
UNITS = {'z500': 'm⁴ s⁻⁴', 't2m': 'K²', 'tp24': '(mm day⁻¹)²', 'u850': 'm² s⁻²'}
BAND = 'global'
bi = L.BAND_NAMES.index(BAND)
K = np.arange(121)

D = {}      # D[sys][kind_field] = mean over starts [5, 4, 121]
STARTS = {}
for s in SYSS:
    fs = sorted(glob.glob(f'{sd}/{s}/*.npz'))
    fs = [f for f in fs if not f.endswith('.tmp.npz')]
    STARTS[s] = [os.path.basename(f)[:8] for f in fs]
    Z = [np.load(f) for f in fs]
    D[s] = {}
    for v in FIELDS:
        for kind in ('mm', 'em', 'er'):
            D[s][f'{kind}_{v}'] = np.stack([z[f'{kind}_{v}'] for z in Z])          # [S, 5, 4, 121]
    for v in ('olr', 'u850', 'tp24'):
        D[s][f'tsm_{v}'] = np.stack([z[f'ts_m_{v}'] for z in Z])                  # [S, M, 45]
        D[s][f'tse_{v}'] = np.stack([z[f'ts_e_{v}'] for z in Z])                  # [S, 45]
n_starts = {s: len(STARTS[s]) for s in SYSS}


def avg(s, kind, v):
    """mean over starts that are finite in both model and ERA5 -> [5, 4, 121] (model / era5 use the same mask)"""
    a = D[s][f'{kind}_{v}']; e = D[s][f'er_{v}']
    ok = np.isfinite(a).all(-1) & np.isfinite(e).all(-1)                       # [S, 5, 4]
    w = ok[..., None]
    n = ok.sum(0)[..., None]
    return np.where(n > 0, np.where(w, a, 0).sum(0) / np.maximum(n, 1), np.nan), np.where(n > 0, np.where(w, e, 0).sum(0) / np.maximum(n, 1), np.nan)


def lighten(c, f):
    import matplotlib.colors as mc
    r = np.array(mc.to_rgb(c)); return tuple(r + (1 - r) * f)


def spec_ax(ax, v, kind, li):
    for s in SYSS:
        m, e = avg(s, kind, v)
        ax.plot(K[1:], m[li, bi, 1:], color=COL[s], ls=LS[s], lw=1.6, label=LAB[s])
    ax.plot(K[1:], e[li, bi, 1:], color=ERA, lw=2.4, label='ERA5', zorder=0)
    ax.set_xscale('log'); ax.set_yscale('log')


def legend_top(f, era=True):
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color=COL[x], ls=LS[x], lw=1.8, label=LAB[x]) for x in SYSS]
    if era:
        h.append(Line2D([], [], color=ERA, lw=2.4, label='ERA5'))
    f.legend(handles=h, loc='upper center', ncol=3, frameon=False, handlelength=1.1, columnspacing=0.8, labelspacing=0.15, borderaxespad=0.0, fontsize=12)
    f.tight_layout(pad=0.4, w_pad=0.8, rect=[0, 0, 1, 0.84])


def ratio_yticks(ax):
    lo, hi = ax.get_ylim()
    t = [x for x in (0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50, 100, 200, 500, 1000) if lo * 0.999 <= x <= hi * 1.001]
    ax.set_yticks(t); ax.set_yticklabels([('%g' % x) for x in t]); ax.yaxis.set_minor_formatter(NullFormatter())


def finish_xlabel(ax):
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel('zonal wavenumber k')
    ax.set_xticks([1, 3, 10, 30, 100]); ax.set_xticklabels(['1', '3', '10', '30', '100'])


def fig_ratio(v, kind, name, ylim):
    f, axs = p.subplots(1, 2, figsize=FIGSIZE)
    spec_ax(axs[0], v, kind, LEADS.index(28))
    axs[0].set_ylabel(f'power ({UNITS[v]})'); finish_xlabel(axs[0])
    axs[0].text(0.04, 0.05, 'day 28', transform=axs[0].transAxes)
    ax = axs[1]
    for s in SYSS:
        m, e = avg(s, kind, v)
        for li, al in ((0, 0.4), (4, 1.0)):
            ax.plot(K[1:], (m / e)[li, bi, 1:], color=COL[s], ls=LS[s], lw=1.6, alpha=al)
    ax.axhline(1, color=ERA, lw=1.5); ax.axhline(0.5, color=ERA, lw=0.8, ls=':')
    ax.set_xscale('log'); ax.set_yscale('log'); ax.set_ylim(*ylim); finish_xlabel(ax); ratio_yticks(ax)
    ax.set_ylabel('power / ERA5 power')
    ax.text(0.04, 0.95, 'pale: day 1\ndark: day 42', transform=ax.transAxes, va='top')
    legend_top(f)
    f.savefig(f'{out}/{name}.png', dpi=300); p.close(f)


def fig_lead(v, name, ylim):
    f, axs = p.subplots(1, 2, figsize=FIGSIZE, sharey=True)
    for ax, kind in zip(axs, ('mm', 'em')):
        for s in SYSS:
            m, e = avg(s, kind, v)
            for k, mk in ((10, 'o'), (30, 's'), (60, '^')):
                ax.plot(LEADS, (m / e)[:, bi, k], color=COL[s], ls=LS[s], marker=mk, ms=4.5, lw=1.4)
        ax.axhline(1, color=ERA, lw=1.5); ax.set_yscale('log'); ax.set_xlabel('lead (days)')
        ax.set_xticks(LEADS); ax.margins(y=0.15)
        ax.text(0.04, 0.96, 'members' if kind == 'mm' else 'ensemble mean', transform=ax.transAxes, va='top')
    ratio_yticks(axs[0]); axs[0].set_ylabel('power / ERA5 power'); axs[0].text(0.96, 0.04, 'circle k=10\nsquare k=30\ntriangle k=60', transform=axs[0].transAxes, va='bottom', ha='right')
    legend_top(f, era=False)
    f.savefig(f'{out}/{name}.png', dpi=300); p.close(f)


def persistent(ratio, thr, below=True, run=3, kmin=2):
    """first k >= kmin with ratio < thr (above: > thr) for `run` consecutive wavenumbers, else nan"""
    c = (ratio < thr) if below else (ratio > thr)
    for k in range(kmin, len(ratio) - run + 1):
        if c[k:k + run].all():
            return k
    return np.nan


rows = []
for v in FIELDS:
    lim = {}
    for kind, tag in (('mm', ''), ('em', 'b')):
        allr = np.concatenate([(lambda m, e: (m / e)[:, bi, 1:].ravel())(*avg(s, kind, v)) for s in SYSS])
        lo, hi = np.nanpercentile(allr, 1), np.nanpercentile(allr, 99)
        lim[kind] = (10 ** np.floor(np.log10(max(lo, 1e-4)) * 2) ** 0.5 if False else max(0.01, 2 ** np.floor(np.log2(lo))), min(1e3, 2 ** np.ceil(np.log2(hi))))
    fig_ratio(v, 'mm', f'S01_spatial_spectra_{v if v != "tp24" else "rainfall"}', lim['mm'])
    fig_ratio(v, 'em', f'S01b_spatial_spectra_ensmean_{v if v != "tp24" else "rainfall"}', lim['em'])
    fig_lead(v, f'S01c_spectral_ratio_vs_lead_{v if v != "tp24" else "rainfall"}', (min(lim['mm'][0], lim['em'][0]), max(lim['mm'][1], lim['em'][1])) if False else lim['mm'])
    for s in SYSS:
        for kind in ('mm', 'em'):
            m, e = avg(s, kind, v)
            for li, ld in enumerate(LEADS):
                for b, bn in enumerate(L.BAND_NAMES):
                    r = m[li, b] / e[li, b]
                    rows.append(dict(field=v, system=s, kind={'mm': 'members', 'em': 'ensmean'}[kind], lead=ld, band=bn, n_starts=int(np.isfinite(D[s][f'{kind}_{v}'][:, li, b]).all(-1).sum()),
                                     k_below_half=persistent(r, 0.5), k_above_double=persistent(r, 2.0, below=False),
                                     ratio_k10=r[10], ratio_k30=r[30], ratio_k60=r[60], ratio_k100=r[100],
                                     var_ratio=m[li, b, 1:].sum() / e[li, b, 1:].sum(), var_ratio_k_ge_2=m[li, b, 2:].sum() / e[li, b, 2:].sum(), era5_var=e[li, b, 1:].sum(),
                                     power_k_gt_30_ratio=m[li, b, 31:].sum() / e[li, b, 31:].sum()))
import csv
with open(f'{tabs}/S01_spatial_spectra_summary.csv', 'w') as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

# ------------------------------------------------------------------ S02 temporal spectra
VARS2 = {'olr': ('olr', 'OLR', 'W² m⁻⁴'), 'u850': ('u850', 'u850', 'm² s⁻²'), 'tp24': ('rainfall', 'rainfall', '(mm day⁻¹)²')}
WINS = {'d1-45': slice(0, 45), 'd1-22': slice(0, 22), 'd24-45': slice(23, 45)}
T = {}
for v in VARS2:
    for s in SYSS:
        m = D[s][f'tsm_{v}']; e = D[s][f'tse_{v}']                                 # [S, M, 45], [S, 45]
        ok = np.isfinite(e).all(-1) & np.isfinite(m).all((-1, -2))
        for wn, sl in WINS.items():
            fm, Sm = L.periodogram(m[ok][..., sl]); _, Se = L.periodogram(e[ok][..., sl])
            T[(v, s, wn)] = (fm, Sm.mean((0, 1)), Se.mean(0), int(ok.sum()), Sm.shape[1])
            T[(v, 'era5_' + s, wn)] = Se.mean(0)
trows = []
for v, (nm, lab, un) in VARS2.items():
    f, axs = p.subplots(1, 2, figsize=FIGSIZE)
    for s in SYSS:
        fq, Sm, Se, n, nm_ = T[(v, s, 'd1-45')]
        axs[0].plot(fq[1:], Sm[1:], color=COL[s], ls=LS[s], lw=1.6, label=LAB[s])
        axs[1].plot(fq[1:], (Sm / Se)[1:], color=COL[s], ls=LS[s], lw=1.6)
        fq2, Sm2, Se2, *_ = T[(v, s, 'd24-45')]
        axs[1].plot(fq2[1:], (Sm2 / Se2)[1:], color=COL[s], ls=LS[s], lw=1.6, alpha=0.4)
    axs[0].plot(fq[1:], Se[1:], color=ERA, lw=2.4, label='ERA5', zorder=0)    # ERA5 of the last system's sampling (00z for IFS; per-system refs in tables)
    axs[0].set_xscale('log'); axs[0].set_yscale('log'); axs[1].set_xscale('log'); axs[1].set_yscale('log')
    for ax in axs:
        ax.set_xlabel('frequency (cycles day⁻¹)'); ax.set_xticks([0.05, 0.1, 0.2, 0.5]); ax.set_xticklabels(['0.05', '0.1', '0.2', '0.5'])
        ax.xaxis.set_minor_formatter(NullFormatter())
    axs[0].set_ylabel(f'tropical {lab} power ({un} day)'.replace(' day)', ')') if False else f'power density ({un} / cpd)')
    axs[1].set_ylabel('power / ERA5 power'); axs[1].axhline(1, color=ERA, lw=1.5); ratio_yticks(axs[1])
    axs[1].text(0.04, 0.04, 'dark: days 1-45\npale: days 24-45', transform=axs[1].transAxes, va='bottom')
    legend_top(f)
    f.savefig(f'{out}/S02_temporal_spectra_{nm}.png', dpi=300); p.close(f)
    for s in SYSS:
        for wn in WINS:
            fq, Sm, Se, n, nm_ = T[(v, s, wn)]
            def bandr(lo, hi):
                m_ = (fq >= lo - 1e-9) & (fq < hi) & (fq > 0)
                return Sm[m_].sum() / Se[m_].sum()
            trows.append(dict(field=v, system=s, window=wn, n_starts=n, n_members=nm_, var_ratio=Sm[1:].sum() / Se[1:].sum(), era5_var=Se[1:].sum(),
                              ratio_period_2_5d=bandr(0.2, 0.51), ratio_period_5_10d=bandr(0.1, 0.2), ratio_period_10_22d=bandr(0.045, 0.1), ratio_period_gt22d=bandr(0.0, 0.045)))
with open(f'{tabs}/S02_temporal_spectra_summary.csv', 'w') as fh:
    w = csv.DictWriter(fh, fieldnames=list(trows[0])); w.writeheader(); w.writerows(trows)
json.dump(dict(n_starts=n_starts, starts=STARTS), open(f'{tabs}/S_starts.json', 'w'))
print('done', n_starts)
