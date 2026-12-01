"""Figures of the 2025-26 period evaluation (tables of ``scripts/bing_period_scores.py`` / ``bing_period_modes.py`` / ``bing_period_reliability.py``).

    python figures/bing_period_figs.py --tables DIR --out DIR [--ids P01 P02 ...]

Colours from ``aurora_eval/sci/palette.py`` (UC-S2S fixed inputs black solid, old inputs black dashed, FuXi #0072B2, IFS #CC79A7, ERA5 grey; no green). 6.1 x 3.43 in, fonts >= 12 pt,
n (number of starts) on every figure. IFS real time is drawn with the drift of the 2019-24 reforecasts (``ifs_rt_rf``: no 2026 start, so no leave-one-year-out correction exists) and has
only the 2025 starts that were downloaded (see ifs_rt_coverage_by_*.csv). Grades: filled marker = robust, open marker = suggestive, grey cross = noise (halves 2025 / 2026, cap at
"suggestive" for a half with < 20 starts). Writes <id>_<name>.png and captions_2526.md (one caption per figure with the numbers behind it).

  P01 CRPSS by lead week (t2m, tp24)      P02 CRPSS by lead week (z500, olr)      P03 weeks 3-4 / 5-6 CRPSS, all fields (global)
  P04 paired differences fixed - others (common starts, with CI and grade)        P05 spread/error ratio by week            P06 drift (bias) by lead week
  P10 T2m CRPSS under three drift choices
  P07 MJO COR / RMSE by lead              P08 NAO / PNA / AO / SAM, DJF           P09 reliability (REL, RES) weeks 3-4
"""
from __future__ import annotations
import sys as _sys, pathlib as _pl
_A = next(q for q in _pl.Path(__file__).resolve().parents if (q / 'aurora_eval').is_dir())
_sys.path[:0] = [str(_A)] + [str(_A / d) for d in ('scripts', 'figures', 'figures/earlier_sets', 'figures/archive')]

import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from aurora_eval.sci import palette as PAL  # noqa: E402

FS = 12
plt.rcParams.update({'font.size': FS, 'axes.labelsize': FS, 'xtick.labelsize': FS, 'ytick.labelsize': FS, 'legend.fontsize': FS, 'axes.titlesize': FS,
                     'font.family': ['Open Sans', 'DejaVu Sans'], 'axes.spines.top': False, 'axes.spines.right': False})
SYS = [('ucs2s_v2b', 'UC-S2S fixed inputs', 2.0), ('ucs2s_plain', 'UC-S2S old inputs', 1.6), ('fuxi', 'FuXi-S2S', 1.6), ('ifs_rt_rf', 'IFS real time', 1.6)]
SHORT = {'ucs2s_v2b': 'fixed', 'ucs2s_plain': 'old', 'fuxi': 'FuXi', 'ifs_rt_rf': 'IFS rt', 'ifs_rt': 'IFS rt'}
FLAB = {'t2m': '2 m temperature', 'tp24': 'rainfall', 'z500': 'Z500', 'sst': 'SST', 'olr': 'OLR', 'u850': 'u850', 'u200': 'u200', 'msl': 'MSLP'}
WK = ['w1', 'w2', 'w3', 'w4', 'w5', 'w6']
CAP = []


def sty(k, **kw):
    return PAL.style(k, **kw)


def fig2(w=6.1, h=3.43, n=2, share=False):
    f, ax = plt.subplots(1, n, figsize=(w, h), dpi=200, sharey=share)
    return f, np.atleast_1d(ax)


def legend(f, keys, ncol=4, y=1.0):
    from matplotlib.lines import Line2D
    hs = [Line2D([], [], lw=2, **sty(k)) for k, _, _ in SYS if k in keys]
    f.legend(hs, [l for k, l, _ in SYS if k in keys], loc='upper center', ncol=2, frameon=False, bbox_to_anchor=(0.5, y), fontsize=FS - 1, columnspacing=1.0)
    f.subplots_adjust(top=0.78, wspace=0.35)


def save(f, out, fid, name, cap):
    out.mkdir(parents=True, exist_ok=True)
    p = out / f'{fid}_{name}.png'
    f.savefig(p, bbox_inches='tight')
    plt.close(f)
    CAP.append(f'**{fid}_{name}** — {cap}\n')
    return p


def load(tables):
    t = Path(tables)
    d = dict(sys=pd.read_csv(t / 'system_scores.csv'), pair=pd.read_csv(t / 'paired_scores.csv'))
    for k, f in (('scores', 'scores_period.csv'), ('mjo', 'mjo_by_lead_2025_26.csv'), ('skill', 'mjo_skill_days_2025_26.csv'), ('tele', 'tele_scores_2025_26.csv'),
                 ('rel', 'reliability_terms_2025_26.csv'), ('cov', 'ifs_rt_coverage_by_field.csv'), ('drift', 'crpss_by_drift_choice.csv')):
        d[k] = pd.read_csv(t / f) if (t / f).exists() else None
    return d


def crpss_lines(d, out, fid, name, fields, ref='trend'):
    S = d['sys']
    f, axs = fig2(n=len(fields), share=False)
    ns = {}
    for ax, fld in zip(axs, fields):
        for k, lab, lw in SYS:
            r = S[(S.system == k) & (S.field == fld) & (S.region == 'global') & (S.metric == 'crpss') & (S.reference == ref) & S.window.isin(WK)].set_index('window').reindex(WK)
            if r.value.notna().sum() == 0:
                continue
            x = np.arange(1, 7)
            ax.plot(x, r.value, lw=lw, **sty(k))
            ax.fill_between(x, r.ci_lo, r.ci_hi, color=PAL.colour(k), alpha=0.12, lw=0)
            ns.setdefault(k, {})[fld] = int(r.n_starts.dropna().iloc[0])
        ax.axhline(0, color=PAL.ERA5, lw=0.8)
        ax.set_xlabel('lead week')
        ax.text(0.97, 0.97, FLAB[fld], transform=ax.transAxes, ha='right', va='top')
    axs[0].set_ylabel(f'CRPSS vs {"trend-adj." if ref == "trend" else "1991–2020"} clim.')
    ntxt = '; '.join(f"{SHORT[k]} n = {'/'.join(str(v[fl]) for fl in fields if fl in v)}" for k, v in ns.items())
    f.text(0.5, -0.04, f'n starts ({", ".join(FLAB[x] for x in fields)}): {ntxt}', ha='center', va='top', fontsize=FS - 2)
    legend(f, list(ns))
    save(f, out, fid, name, f'CRPSS by lead week, 2025-26 starts, drift-corrected (LOYO 2025<->2026; IFS real time with the 2019-24 reforecast drift), area mean over the globe, reference: {ref}-adjusted climatology; shading = 95 % moving-block bootstrap CI; {ntxt}.')


def fig_w34w56(d, out):
    S = d['sys']
    fields = ['t2m', 'tp24', 'z500', 'olr', 'u850', 'sst']
    f, axs = fig2(n=2)
    ns = {}
    for ax, wn in zip(axs, ('w34', 'w56')):
        xs = np.arange(len(fields))
        for j, (k, lab, lw) in enumerate(SYS):
            r = S[(S.system == k) & (S.region == 'global') & (S.metric == 'crpss') & (S.reference == 'trend') & (S.window == wn)].set_index('field').reindex(fields)
            if r.value.notna().sum() == 0:
                continue
            xo = xs + (j - 1.5) * 0.19
            ax.errorbar(xo, r.value, yerr=[r.value - r.ci_lo, r.ci_hi - r.value], fmt='o' if k != 'ucs2s_plain' else 's', ms=4, capsize=2, lw=1, **{'color': PAL.colour(k), 'mfc': PAL.colour(k) if k != 'ucs2s_plain' else 'none'})
            ns[k] = (int(r.n_starts.min()), int(r.n_starts.max()))
        ax.axhline(0, color=PAL.ERA5, lw=0.8)
        ax.set_xticks(xs)
        ax.set_xticklabels([FLAB[x].replace('2 m temperature', 'T2m').replace('rainfall', 'rain') for x in fields], rotation=60, ha='right')
        ax.text(0.03, 0.97, 'weeks 3–4' if wn == 'w34' else 'weeks 5–6', transform=ax.transAxes, va='top')
    axs[0].set_ylabel('CRPSS vs trend-adj. clim.')
    ntxt = '; '.join(f'{SHORT[k]} n = {a}' + (f'–{b}' if b != a else '') for k, (a, b) in ns.items())
    f.text(0.5, -0.14, ntxt, ha='center', va='top', fontsize=FS - 2)
    legend(f, list(ns))
    save(f, out, 'P03', 'crpss_w34_w56', f'CRPSS vs trend-adjusted climatology, weeks 3-4 and 5-6, globe, 2025-26 starts, drift-corrected; bars = 95 % block-bootstrap CI; {ntxt}.')


def fig_paired(d, out):
    P = d['pair']
    P = P[(P.a_sys == 'ucs2s_v2b') & (P.region == 'global') & (P.metric == 'crpss') & (P.reference == 'trend') & P.window.isin(['w34', 'w56']) & P.field.isin(['t2m', 'tp24', 'z500', 'olr'])]
    f, axs = fig2(n=2)
    fields = ['t2m', 'tp24', 'z500', 'olr']
    lines = []
    for ax, wn in zip(axs, ('w34', 'w56')):
        for j, b in enumerate(['ucs2s_plain', 'fuxi', 'ifs_rt_rf']):
            r = P[(P.b_sys == b) & (P.window == wn)].set_index('field').reindex(fields)
            xs = np.arange(len(fields)) + (j - 1) * 0.22
            for x, (fl, row) in zip(xs, r.iterrows()):
                if not np.isfinite(row['diff']):
                    continue
                g = row['grade']
                col = PAL.colour(b)
                ax.plot([x, x], [row.ci_lo, row.ci_hi], color=col, lw=1.2)
                ax.plot([x], [row['diff']], marker='o' if g != 'noise' else 'x', mfc=col if g == 'robust' else 'none', mec=col if g != 'noise' else PAL.ERA5, ms=5, ls='')
                lines.append(f'{wn} {fl} fixed − {SHORT.get(b, b)}: {row["diff"]:+.3f} [{row.ci_lo:+.3f}, {row.ci_hi:+.3f}] {g}, n = {int(row.n_starts)}')
        ax.axhline(0, color=PAL.ERA5, lw=0.8)
        ax.set_xticks(range(len(fields)))
        ax.set_xticklabels([FLAB[x].replace('2 m temperature', 'T2m').replace('rainfall', 'rain') for x in fields], rotation=45, ha='right')
        ax.text(0.03, 0.03, 'weeks 3–4' if wn == 'w34' else 'weeks 5–6', transform=ax.transAxes, va='bottom')
    axs[0].set_ylabel('CRPSS difference, fixed − other')
    from matplotlib.lines import Line2D
    hs = [Line2D([], [], marker='s', ls='', color=PAL.colour(k), label=l) for k, l in (('ucs2s_plain', 'minus old inputs'), ('fuxi', 'minus FuXi'), ('ifs_rt_rf', 'minus IFS real time'))]
    f.legend(handles=hs, loc='upper center', ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.0), fontsize=FS - 2)
    ns = sorted({(b, int(P[P.b_sys == b].n_starts.min()), int(P[P.b_sys == b].n_starts.max())) for b in P.b_sys.unique()})
    f.text(0.5, -0.17, 'common starts: ' + '; '.join(f'vs {SHORT.get(b, b)} n = {a}–{c}' if a != c else f'vs {SHORT.get(b, b)} n = {a}' for b, a, c in ns) + ' · filled = robust, open = suggestive, × = noise', ha='center', va='top', fontsize=FS - 3)
    save(f, out, 'P04', 'paired_fixed_minus_others', 'CRPSS difference of UC-S2S fixed inputs minus each other system on the starts both have, globe, trend-adjusted reference, drift-corrected; 95 % block-bootstrap CI; grade by halves 2025 / 2026 (cap at suggestive when a half has < 20 starts). ' + '; '.join(lines))


def fig_by_week(d, out, fid, name, metric, ylab, fields, region='global', correction='dc', ref=None, hline=None, period='2025-26'):
    S = d['scores']
    if S is None:
        return
    f, axs = fig2(n=len(fields))
    ns = {}
    for ax, fld in zip(axs, fields):
        for k, lab, lw in SYS:
            q = S[(S.system == k) & (S.variable == fld) & (S.region == region) & (S.metric == metric) & (S.correction == correction) & (S.period == period) & (S.season == 'all') & S.window.isin(WK)]
            if ref is not None:
                q = q[q.reference == ref]
            if metric in ('ssr', 'spread', 'rmse'):
                q = q[q.members == q.members.max()] if k != 'ifs_rt_rf' else q[q.members == 11]
            q = q.groupby('window').value.mean().reindex(WK)
            if q.notna().sum() == 0:
                continue
            ax.plot(np.arange(1, 7), q.values, lw=lw, **sty(k))
            ns.setdefault(k, int(S[(S.system == k) & (S.variable == fld) & (S.period == period)].n_starts.max()))
        if hline is not None:
            ax.axhline(hline, color=PAL.ERA5, lw=0.8)
        ax.set_xlabel('lead week')
        ax.text(0.97, 0.03 if metric == 'ssr' else 0.97, FLAB[fld], transform=ax.transAxes, ha='right', va='bottom' if metric == 'ssr' else 'top')
    axs[0].set_ylabel(ylab)
    ntxt = '; '.join(f'{SHORT[k]} n = {v}' for k, v in ns.items())
    f.text(0.5, -0.04, ntxt, ha='center', va='top', fontsize=FS - 2)
    legend(f, list(ns))
    save(f, out, fid, name, f'{ylab}, 2025-26 starts, {region}, {"drift-corrected" if correction == "dc" else "raw"}; {ntxt}; IFS real time: 11 members for the ensemble-mean statistics.')


def fig_mjo(d, out):
    M, SK = d['mjo'], d['skill']
    if M is None:
        return
    f, axs = fig2(n=2)
    ns = {}
    for k, lab, lw in SYS:
        key = {'ucs2s_v2b': 'ucs2s_v2b', 'ucs2s_plain': 'ucs2s_plain', 'fuxi': 'fuxi', 'ifs_rt_rf': 'ifs_rt_rf'}[k]
        q = M[(M.system_key == key) & (M.group == 'all') & (M.correction == 'dc') & (M.members == 11) & (M.period == '2025-26') & (M.lead.astype(str).str.isdigit())]
        if q.empty:
            continue
        q = q.assign(lead=q.lead.astype(int)).sort_values('lead')
        axs[0].plot(q.lead, q.cor, lw=lw, **sty(k))
        axs[1].plot(q.lead, q.rmse, lw=lw, **sty(k))
        ns[k] = int(q.n.max())
    axs[0].axhline(0.5, color=PAL.ERA5, lw=0.8)
    axs[1].axhline(1.4, color=PAL.ERA5, lw=0.8)
    axs[0].set_ylabel('bivariate COR')
    axs[1].set_ylabel('bivariate RMSE')
    for a in axs:
        a.set_xlabel('lead (days)')
    ntxt = '; '.join(f'{SHORT[k]} n = {v}' for k, v in ns.items())
    sk = ''
    if SK is not None:
        r = SK[(SK.group == 'all')]
        sk = ' Skill day (COR = 0.5), all starts: ' + ', '.join(f'{SHORT.get(a, a)} {b:.1f} d [{c:.1f}, {e:.1f}]' for a, b, c, e in zip(r.system_key, r.skill_day, r.ci_lo, r.ci_hi))
    f.text(0.5, -0.04, ntxt, ha='center', va='top', fontsize=FS - 2)
    legend(f, list(ns))
    save(f, out, 'P07', 'mjo_cor_rmse_by_lead', f'MJO (RMM, EOFs 1979–2018) COR and RMSE by lead of the 11-member ensemble mean, drift-corrected, 2025-26 starts; {ntxt}.{sk}')


def fig_tele(d, out):
    T = d['tele']
    if T is None:
        return
    f, axs = fig2(n=1, w=6.1, h=3.43)
    ax = axs[0]
    idx = ['nao', 'pna', 'ao', 'sam']
    ns = {}
    for j, (k, lab, lw) in enumerate(SYS):
        q = T[(T.system_key == k) & (T.correction == 'dc') & (T.group == 'DJF') & (T.window == 'w34')].set_index('index').reindex(idx)
        if q.cor30.notna().sum() == 0:
            continue
        x = np.arange(4) + (j - 1.5) * 0.18
        ax.errorbar(x, q.cor30, yerr=[q.cor30 - q.cor30_ci_lo, q.cor30_ci_hi - q.cor30], fmt='o' if k != 'ucs2s_plain' else 's', ms=4, capsize=2, lw=1, color=PAL.colour(k), mfc=PAL.colour(k) if k != 'ucs2s_plain' else 'none')
        ns[k] = int(q.n.iloc[0])
    ax.axhline(0, color=PAL.ERA5, lw=0.8)
    ax.set_xticks(range(4))
    ax.set_xticklabels([x.upper() for x in idx])
    ax.set_ylabel('COR, weeks 3–4 index (DJF)')
    ntxt = '; '.join(f'{SHORT[k]} n = {v}' for k, v in ns.items())
    f.text(0.5, -0.04, ntxt + ' (DJF starts)', ha='center', va='top', fontsize=FS - 2)
    legend(f, list(ns))
    save(f, out, 'P08', 'teleconnections_djf', f'Correlation of the ensemble-mean weeks 3-4 NAO / PNA / AO / SAM index with ERA5, DJF starts of 2025-26, drift-corrected; bars = 95 % block-bootstrap CI (few starts: exploratory); {ntxt}.')


def fig_rel(d, out):
    R = d['rel']
    if R is None:
        return
    q = R[(R.start_set == 'ai_only') & (R.field == 't2m') & (R.window == 'w34') & (R.region == 'global') & (R.reference == 'trend') & (R.event.isin(['tlo', 'thi'])) & (R.members == 11)]
    f, axs = fig2(n=2)
    for ax, col, lab in zip(axs, ('REL', 'RES'), ('reliability term REL (lower is better)', 'resolution term RES (higher is better)')):
        for j, (k, l, lw) in enumerate(SYS[:3]):
            r = q[q.system == k].groupby('event')[col].mean().reindex(['tlo', 'thi'])
            ax.bar(np.arange(2) + (j - 1) * 0.25, r.values, 0.22, color='white' if k == 'ucs2s_plain' else PAL.colour(k), edgecolor=PAL.colour(k), hatch='//' if k == 'ucs2s_plain' else None)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(['lower tercile', 'upper tercile'])
        ax.set_ylabel(lab, fontsize=FS - 2)
    n = int(q.n_starts.max()) if len(q) else 0
    f.text(0.5, -0.04, f'T2m, weeks 3–4, globe, 11-member counts, n = {n} common AI starts', ha='center', va='top', fontsize=FS - 2)
    legend(f, ['ucs2s_v2b', 'ucs2s_plain', 'fuxi'])
    save(f, out, 'P09', 'reliability_terms_t2m_w34', f'Murphy REL and RES of tercile events, T2m weeks 3-4, globe, 2025-26 AI-system common starts (n = {n}); IFS real time has too few reduced starts (see coverage) for this panel.')


def fig_drift(d, out):
    D = d.get('drift')
    if D is None:
        return
    f, axs = fig2(n=2)
    cols = [('crpss_raw', 'no correction', 0.0), ('crpss_dc_this_run', 'LOYO 2025↔2026 (main)', 0.5), ('crpss_dc_loyo_2019_26', 'LOYO 2019–26', 1.0)]
    keys = ['ucs2s_v2b', 'ucs2s_plain', 'fuxi', 'ifs_rt_rf']
    ns = []
    for ax, wn in zip(axs, ('w34', 'w56')):
        q = D[(D.variable == 't2m') & (D.window == wn) & (D.reference == 'trend')].set_index('system')
        for j, (c, lab, shade) in enumerate(cols):
            xs = np.arange(len(keys)) + (j - 1) * 0.26
            v = [q[c].get(k, np.nan) if k in q.index else np.nan for k in keys]
            ax.bar(xs, v, 0.24, color=[PAL.colour(k) for k in keys], alpha=0.35 + 0.325 * j, edgecolor='none')
        ax.axhline(0, color=PAL.ERA5, lw=0.8)
        ax.set_xticks(range(len(keys)))
        ax.set_xticklabels([SHORT[k] for k in keys])
        ax.text(0.03, 0.03, 'weeks 3–4' if wn == 'w34' else 'weeks 5–6', transform=ax.transAxes, va='bottom')
    axs[0].set_ylabel('T2m CRPSS vs trend-adj. clim.')
    n = D[(D.variable == 't2m') & (D.window == 'w34') & (D.reference == 'trend')].set_index('system')
    ntxt = '; '.join(f"{SHORT[k]} n = {int(n.loc[k, 'n_raw']) if k in n.index else 0}" for k in keys)
    f.text(0.5, -0.06, 'bars per system, light to dark: no correction, LOYO 2025↔2026, LOYO 2019–26 (IFS: 2019–24 reforecast drift in the middle bar). ' + ntxt, ha='center', va='top', fontsize=FS - 3, wrap=True)
    save(f, out, 'P10', 'crpss_by_drift_choice', f'T2m CRPSS (globe, trend-adjusted reference) of the 2025-26 starts for three drift choices: none, leave-one-year-out 2025↔2026 trained on one other year (main of this evaluation) and leave-one-year-out trained on all other years 2019–26 (2019–26 runs). {ntxt}. The two-year correction costs the AI systems 0.1–0.2 CRPSS at weeks 3–6.')


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--tables', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--ids', nargs='*')
    a = ap.parse_args(argv)
    d, out = load(a.tables), Path(a.out)
    want = lambda i: not a.ids or i in a.ids  # noqa: E731
    if want('P01'):
        crpss_lines(d, out, 'P01', 'crpss_by_week_t2m_tp24', ['t2m', 'tp24'])
    if want('P02'):
        crpss_lines(d, out, 'P02', 'crpss_by_week_z500_olr', ['z500', 'olr'])
    if want('P03'):
        fig_w34w56(d, out)
    if want('P04'):
        fig_paired(d, out)
    if want('P05'):
        fig_by_week(d, out, 'P05', 'spread_error_ratio', 'ssr', 'spread / error ratio (1 = reliable)', ['t2m', 'tp24'], hline=1.0)
    if want('P06'):
        fig_by_week(d, out, 'P06', 'drift_bias_by_week', 'bias', 'raw bias of the ensemble mean (K, mm/day)', ['t2m', 'tp24'], correction='raw', hline=0.0)
    if want('P07'):
        fig_mjo(d, out)
    if want('P08'):
        fig_tele(d, out)
    if want('P09'):
        fig_rel(d, out)
    if want('P10'):
        fig_drift(d, out)
    (out / 'captions_2526.md').write_text('\n'.join(CAP))


if __name__ == '__main__':
    main()
