"""v6 family R: reliability diagrams (W04) and Murphy decomposition summary (W05) from the member-count histograms of
``bing_v6_R_counts.py`` (login-node plotting / tables only; the heavy loop ran as a PBS job).

    python figures/bing_v6_R_rel.py test          # blocking tests: A04 BSS reproduction + synthetic reliability  (before publishing)
    python figures/bing_v6_R_rel.py tables        # numbers_v6_R.md, tables_R/*.csv
    python figures/bing_v6_R_rel.py figs          # W04*, W05*

Method.  Common starts = the starts scored (and used) in the window by all four systems and by the IFS reforecast (A04 convention; n
stated on every figure).  Forecast probability = k / m, k = number of the m members beyond the edge (m = 11: members 0..10 for the AI
systems, all 11 of the IFS reforecast; m = 30 for the appendix).  Points pooled over the globe / tropics (|lat| <= 20) / land with
cos-lat weights and over starts; observed frequency per probability bin = sum(w * o) / sum(w).  Murphy decomposition of the pooled
Brier score, BS = REL - RES + UNC, exact because the forecast probability takes only the m + 1 values k / m (bins = values).
Uncertainty: moving-block bootstrap over the starts in date order (block 4, 1,000 draws, seed 20261125 = the package scheme with
its block length); bars / CIs = 2.5-97.5 % percentiles of the bootstrap draws (resampling variability of the pooled curve over
starts, not a resampling of the forecasts under the reliability hypothesis).  Reference ensemble for the events: trend-adjusted ERA5
(fixed 1991-2020 versions are in the tables).
"""
from __future__ import annotations
import sys as _sys, pathlib as _pl
_A = next(q for q in _pl.Path(__file__).resolve().parents if (q / 'aurora_eval').is_dir())
_sys.path[:0] = [str(_A)] + [str(_A / d) for d in ('scripts', 'figures', 'figures/earlier_sets', 'figures/archive')]

import csv
import json
import os
import sys
from pathlib import Path

import numpy as np  # noqa: E402

from aurora_eval.bing_eval import stats as ST  # noqa: E402
from aurora_eval.sci import palette as PAL  # noqa: E402

R = Path(os.environ.get('AURORA_ROOT', '/lus/flare/projects/S2Storm/s2storm'))
V6 = R / 'runs/bing/eval/v1.5/slides_v6'
CNT = V6 / 'work_R/counts'
TAB = V6 / 'tables_R'
SEED = 20261125
NB = 1000
SYS4 = [('ucs2s_v2b', 'UC-S2S (fixed inputs)', PAL.CURRENT, '-', 'o'), ('ucs2s_plain', 'UC-S2S (old inputs)', PAL.OLD, '--', 's'),
        ('fuxi', 'FuXi-S2S', PAL.FUXI, '-', '^'), ('ifs_rf', 'IFS reforecast', PAL.IFS, '-', 'D')]
SYSKEYS = [s[0] for s in SYS4]
WINS, REFS, EVENTS, REGS = ['w34', 'w56'], ['fixed', 'trend'], ['tlo', 'thi', 'q10', 'q90'], ['global', 'tropics', 'land']
FNAME = {'t2m': 't2m', 'tp24': 'rainfall'}
EVID = {'tlo': 'lowerTercile', 'thi': 'upperTercile', 'q10': 'p10', 'q90': 'p90'}
EVLAB = {'tlo': 'below lower tercile', 'thi': 'above upper tercile', 'q10': 'below 10th percentile', 'q90': 'above 90th percentile'}
EVSHORT = {'tlo': 'lower\ntercile', 'thi': 'upper\ntercile', 'q10': '10 %', 'q90': '90 %'}
EVPC = {'tlo': 1 / 3, 'thi': 1 / 3, 'q10': 0.1, 'q90': 0.1}
RLAB = {'global': 'globe', 'tropics': 'tropics', 'land': 'land'}
WLAB = {'w34': 'weeks 3-4', 'w56': 'weeks 5-6'}


# ------------------------------------------------------------------ data
class Sys:
    def __init__(self, key, field, cnt=CNT):
        d = np.load(cnt / f'counts_{key}_{field}.npz')
        self.key, self.field = key, field
        self.counts, self.used, self.done = d['counts'], d['used'], d['done']
        self.starts = [str(s) for s in d['starts']]
        self.M = int(d['members'])
        self.pos = {s: i for i, s in enumerate(self.starts)}


def load(field, keys=SYSKEYS, cnt=CNT):
    return {k: Sys(k, field, cnt) for k in keys}


def common_starts(S, w, ref_key='ifs_rf'):
    base = set(S[ref_key].starts if ref_key in S else next(iter(S.values())).starts)
    com = sorted(base.intersection(*[set(s.starts) for s in S.values()]))
    return [s for s in com if all(sy.used[sy.pos[s], w] and sy.done[sy.pos[s]] for sy in S.values())]


def sel(sy, st, variant, win, ref, ev, reg):
    """counts [n, 31, 2] and m for one system."""
    v = 0 if variant == 11 or sy.M <= 11 else 1
    m = 11 if variant == 11 else sy.M
    ix = np.array([sy.pos[s] for s in st])
    return sy.counts[ix, v, WINS.index(win), REFS.index(ref), EVENTS.index(ev), REGS.index(reg)], min(m, sy.M)


# ------------------------------------------------------------------ scores
def bs_per_start(c, m, pc=None):
    """per-start region-mean Brier score (and of the constant probability pc) from counts [n, 31, 2]."""
    p = np.arange(c.shape[1]) / m
    p[p > 1] = np.nan
    W, WO = c[..., 0], c[..., 1]
    tot = W.sum(1)
    pn = np.nan_to_num(p)
    bs = ((W * pn ** 2).sum(1) - 2 * (pn * WO).sum(1) + WO.sum(1)) / np.where(tot > 0, tot, np.nan)
    if pc is None:
        return bs
    bc = (pc ** 2 * tot - 2 * pc * WO.sum(1) + WO.sum(1)) / np.where(tot > 0, tot, np.nan)
    return bs, bc


def bss_d(bs, bc, m, pc=0.1):
    ok = np.isfinite(bs) & np.isfinite(bc)
    return 1 - bs[ok].mean() / (bc[ok].mean() + pc * (1 - pc) / m)


def murphy(pooled, m):
    """pooled [..., 31, 2] -> dict BS, REL, RES, UNC, obar, N (array [...])."""
    W, WO = pooled[..., 0], pooled[..., 1]
    p = np.arange(pooled.shape[-2]) / m
    msk = p <= 1
    W, WO, p = W[..., msk], WO[..., msk], p[msk]
    N = W.sum(-1)
    ob = WO.sum(-1) / N
    with np.errstate(invalid='ignore', divide='ignore'):
        ok = np.where(W > 0, WO / W, 0.0)
    rel = (W * (p - ok) ** 2).sum(-1) / N
    res = (W * (ok - ob[..., None]) ** 2).sum(-1) / N
    unc = ob * (1 - ob)
    bs = ((W * p ** 2).sum(-1) - 2 * (p * WO).sum(-1) + WO.sum(-1)) / N
    return dict(BS=bs, REL=rel, RES=res, UNC=unc, obar=ob, N=N)


def boot_pooled(c, seed=SEED, nb=NB):
    """c [n, 31, 2] -> (pooled [31, 2], draws [nb, 31, 2]) pooled over starts, moving-block bootstrap."""
    n = c.shape[0]
    idx = ST.mbb_indices(n, 4, nb, seed)
    mult = np.zeros((nb, n))
    for i in range(nb):
        mult[i] = np.bincount(idx[i], minlength=n)
    flat = c.reshape(n, -1)
    return c.sum(0), (mult @ flat).reshape(nb, *c.shape[1:])


def groups(m):
    """bin groups of the k = 0..m values: native (m <= 11) or 11 bins round(10 k / m) (m = 30)."""
    k = np.arange(m + 1)
    return k if m <= 11 else np.round(10 * k / m).astype(int)


def curve(pooled, m):
    """[31, 2] -> (p_mean, obs_freq, share) per group (NaN where empty)."""
    g = groups(m)
    k = np.arange(m + 1)
    W, WO = pooled[:m + 1, 0], pooled[:m + 1, 1]
    ng = g.max() + 1
    Wg = np.bincount(g, weights=W, minlength=ng)
    pk = np.bincount(g, weights=W * k / m, minlength=ng)
    og = np.bincount(g, weights=WO, minlength=ng)
    with np.errstate(invalid='ignore', divide='ignore'):
        return pk / Wg, og / Wg, Wg / Wg.sum()


def curve_boot(draws, m):
    g = groups(m)
    k = np.arange(m + 1)
    ng = g.max() + 1
    W, WO = draws[:, :m + 1, 0], draws[:, :m + 1, 1]
    G = np.zeros((m + 1, ng))
    G[k, g] = 1
    Wg, og = W @ G, WO @ G
    with np.errstate(invalid='ignore', divide='ignore'):
        f = og / Wg
    return np.nanpercentile(f, [2.5, 97.5], axis=0)


# ------------------------------------------------------------------ blocking tests
def test_bss():
    """A04 BSS (weeks 3-4, t2m, events < q10 / > q90, globe + tropics, fixed + trend) of the three v5 systems from the counts."""
    ref = {(r['system'], r['field'], r['window'], r['reference'], r['region'], r['event']): r
           for r in csv.DictReader(open(R / 'runs/bing/eval/v1.5/slides_v5/tables_A/bss_common.csv'))}
    S = load('t2m', ['ucs2s_v2b', 'fuxi', 'ifs_rf'])
    # common_starts uses the index into the count windows (0 = w34, 1 = w56)
    st = common_starts(S, 0)
    rows, mx, mxci = [], 0.0, 0.0
    for key in S:
        for rf in REFS:
            for rg in ('global', 'tropics'):
                for ev, evn in (('q10', 'lo'), ('q90', 'hi')):
                    c, m = sel(S[key], st, 'all', 'w34', rf, ev, rg)
                    bs, bc = bs_per_start(c, m, 0.1)
                    ok = np.flatnonzero(np.isfinite(bs) & np.isfinite(bc))
                    full, ci, _ = ST.boot_scalar(lambda q: bss_d(bs[ok][q], bc[ok][q], m), ok.size, 4, 1000, 20261113)
                    r = ref[(key, 't2m', 'w34', rf, rg, evn)]
                    d = abs(full - float(r['bss_d']))
                    dci = max(abs(ci[0] - float(r['ci_lo'])), abs(ci[1] - float(r['ci_hi'])))
                    mx, mxci = max(mx, d), max(mxci, dci)
                    rows.append((key, rf, rg, evn, ok.size, int(r['n_starts']), m, full, float(r['bss_d']), d, dci))
    return rows, mx, mxci, len(st)


def test_synth(seed=7):
    """probabilities drawn from a perfectly reliable model (forecast prob k/m = the true event probability, obs ~ Bernoulli(k/m)) through the
    same count -> pooled -> bootstrap-bar code: points on the diagonal within the bars; negative control: overconfident forecasts fall outside."""
    rng = np.random.default_rng(seed)
    out = {}
    for m in (11, 30):
        for name, shrink in (('reliable', 1.0), ('overconfident', 0.6)):
            n, npt = 307, 3000
            c = np.zeros((n, 31, 2))
            a = 0.6
            for s in range(n):
                k = rng.binomial(m, rng.beta(a, 2.5 * a, npt))                 # skewed spread of forecast probabilities
                p = k / m
                ptrue = 0.5 + shrink * (p - 0.5) if shrink != 1.0 else p        # observed probability = forecast (reliable) or pulled to 0.5
                o = rng.random(npt) < ptrue
                w = np.cos(np.deg2rad(rng.uniform(-90, 90, npt)))
                c[s, :m + 1, 0] = np.bincount(k, weights=w, minlength=m + 1)
                c[s, :m + 1, 1] = np.bincount(k, weights=w * o, minlength=m + 1)
            pooled, dr = boot_pooled(c, SEED)
            pm, of, sh = curve(pooled, m)
            lo, hi = curve_boot(dr, m)
            use = sh > 5e-4
            inb = (pm >= 0) & (lo <= pm) & (pm <= hi)
            out[(m, name)] = dict(nbins=int(use.sum()), inside=int((inb & use).sum()), maxdev=float(np.nanmax(np.abs(of - pm)[use])),
                                  maxwidth=float(np.nanmax((hi - lo)[use])))
    return out


# ------------------------------------------------------------------ tables
def all_stats(fields=('t2m', 'tp24'), variants=(11, 'all')):
    """-> list of row dicts: system, field, window, region, event, reference, members, n_starts, BS, REL, RES, UNC, obar, BSS_D + CIs."""
    rows = []
    for f in fields:
        S = load(f)
        for w in WINS:
            st = common_starts(S, WINS.index(w))
            for var in variants:
                for key, sy in S.items():
                    if var == 'all' and sy.M <= 11:
                        continue
                    for rf in REFS:
                        for ev in EVENTS:
                            for rg in REGS:
                                c, m = sel(sy, st, var, w, rf, ev, rg)
                                pooled, dr = boot_pooled(c)
                                a, b = murphy(pooled, m), murphy(dr, m)
                                bs, bc = bs_per_start(c, m, EVPC[ev])
                                ci = {k: np.nanpercentile(b[k], [2.5, 97.5]) for k in ('REL', 'RES', 'BS')}
                                rows.append(dict(system=key, field=f, window=w, region=rg, event=ev, reference=rf, members=m, n_starts=len(st),
                                                 BS=float(a['BS']), REL=float(a['REL']), RES=float(a['RES']), UNC=float(a['UNC']),
                                                 obar=float(a['obar']), BSS_D_ref_pc=float(bss_d(bs, bc, m, EVPC[ev])),
                                                 REL_lo=ci['REL'][0], REL_hi=ci['REL'][1], RES_lo=ci['RES'][0], RES_hi=ci['RES'][1],
                                                 BS_lo=ci['BS'][0], BS_hi=ci['BS'][1], resolution_check=float(a['REL'] - a['RES'] + a['UNC'] - a['BS'])))
        print('stats', f, flush=True)
    return rows


def write_csv(rows, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', newline='') as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)


# ------------------------------------------------------------------ figures
def style():
    import bing_slides_v2_A as V2
    V2.OUT = Path(os.environ.get('BING_V6_R_OUT', V6))
    return V2


def fig_w04(field, ev, win, variant=11, ref='trend', S=None, st=None):
    V2 = style()
    p, f = V2.new_fig()
    import matplotlib.lines as ml
    S = S or load(field)
    keys = [k for k in SYSKEYS if k in S and not (variant == 30 and S[k].M <= 11)]
    st = st or common_starts({k: S[k] for k in SYSKEYS if k in S}, WINS.index(win))
    gs = f.add_gridspec(2, 3, left=0.15, right=0.975, top=0.815, bottom=0.185, wspace=0.10, hspace=0.07, height_ratios=[3, 1.15])
    nm = 11 if variant == 11 else 30
    ax0 = None
    nsum = {}
    obarr = {}
    for j, rg in enumerate(REGS):
        ax = f.add_subplot(gs[0, j], sharey=ax0)
        sx = f.add_subplot(gs[1, j], sharex=ax, sharey=None if j == 0 else sx0)
        if j == 0:
            ax0, sx0 = ax, sx
        ax.plot([0, 1], [0, 1], color='#444444', lw=1.0)
        base = []
        for ki, key in enumerate(keys):
            _, lab, col, ls, mk = next(s for s in SYS4 if s[0] == key)
            c, m = sel(S[key], st, variant if variant == 11 else 'all', win, ref, ev, rg)
            pooled, dr = boot_pooled(c)
            pm, of, sh = curve(pooled, m)
            lo, hi = curve_boot(dr, m)
            use = sh > 5e-4
            dx = (ki - (len(keys) - 1) / 2) * 0.008
            ax.errorbar(pm[use] + dx, of[use], yerr=[np.clip(of[use] - lo[use], 0, None), np.clip(hi[use] - of[use], 0, None)], color=col, lw=1.6, ls=ls,
                        marker=mk, ms=3.5, elinewidth=1.0, capsize=0, zorder=3 + ki)
            sx.plot(pm[use], sh[use], color=col, lw=1.4, ls=ls, marker=mk, ms=2.5)
            base.append(murphy(pooled, m)['obar'])
        oc = float(np.mean(base))
        obarr[rg] = oc
        ax.plot([0, 1], [oc / 2, (1 + oc) / 2], color='#444444', lw=1.0, ls=(0, (1, 1.6)))
        ax.axhline(oc, color='#b0b0b0', lw=0.7)
        ax.set_xlim(-0.03, 1.03)
        ax.set_ylim(-0.03, 1.03)
        ax.set_xticks([0, 0.5, 1])
        ax.set_yticks([0, 0.5, 1])
        ax.set_yticklabels(['0', '0.5', '1'])
        ax.tick_params(labelbottom=False)
        ax.text(0.03, 0.97, RLAB[rg], transform=ax.transAxes, ha='left', va='top', fontsize=V2.FS_PANEL)
        sx.set_yscale('log')
        sx.set_ylim(3e-4, 1.2)
        sx.set_yticks([1e-3, 1e-1])
        sx.set_yticklabels([r'$10^{-3}$', r'$10^{-1}$'])
        if j:
            ax.tick_params(labelleft=False)
            sx.tick_params(labelleft=False)
        sx.set_xticks([0, 0.5, 1])
        sx.set_xticklabels(['0', '0.5', '1'])
        if j == 0:
            sx.text(0.04, 0.04, 'fraction of forecasts', transform=sx.transAxes, ha='left', va='bottom', fontsize=V2.FS_TICK)
    hs = [ml.Line2D([], [], color=s[2], lw=1.8, ls=s[3], marker=s[4], ms=3.5, label=s[1]) for s in SYS4 if s[0] in keys]
    f.legend(handles=hs, loc='upper left', ncol=2, frameon=False, bbox_to_anchor=(0.08, 1.02), fontsize=V2.FS_TICK, columnspacing=1.0)
    f.text(0.995, 0.99, f'{nm} members\nn = {len(st)} starts', ha='right', va='top', fontsize=V2.FS_TICK, linespacing=1.0)
    f.supxlabel('forecast probability', fontsize=V2.FS_LABEL, y=0.0)
    f.supylabel('observed frequency', fontsize=V2.FS_LABEL, x=0.005, y=0.61)
    tag = 'W04' if variant == 11 else 'W04app'
    fid = f'{tag}_reliability_{FNAME[field]}_{EVID[ev]}_{win}'
    V2.save(f, fid.split('_')[0], fid[len(fid.split('_')[0]) + 1:])
    return fid, len(st), obarr


def fig_w05(field, region, rows, fid):
    V2 = style()
    p, f = V2.new_fig()
    gs = f.add_gridspec(2, 2, left=0.125, right=0.99, top=0.80, bottom=0.185, wspace=0.34, hspace=0.12)
    bw = 0.8 / 4
    for i, w in enumerate(WINS):
        for j, term in enumerate(('REL', 'RES')):
            ax = f.add_subplot(gs[i, j])
            for ki, (key, lab, col, ls, mk) in enumerate(SYS4):
                v, lo, hi = [], [], []
                for ev in EVENTS:
                    r = [x for x in rows if x['system'] == key and x['field'] == field and x['window'] == w and x['region'] == region
                         and x['event'] == ev and x['reference'] == 'trend' and x['members'] == 11][0]
                    v.append(r[term] * 1e3)
                    lo.append(r[term + '_lo'] * 1e3)
                    hi.append(r[term + '_hi'] * 1e3)
                v, lo, hi = map(np.array, (v, lo, hi))
                x = np.arange(4) + (ki - 1.5) * bw
                ax.bar(x, v, width=bw * 0.92, color=col, alpha=0.55 if key == 'ucs2s_plain' else 1.0, hatch='////' if key == 'ucs2s_plain' else None,
                       edgecolor='white' if key != 'ucs2s_plain' else col, lw=0.5)
                ax.errorbar(x, v, yerr=[v - lo, hi - v], fmt='none', ecolor='#d0d0d0' if key == 'fuxi' else '#555555', elinewidth=1.0, capsize=0)
            ax.set_xticks(np.arange(4))
            if i == 1:
                ax.set_xticklabels([EVSHORT[e] for e in EVENTS], fontsize=V2.FS_TICK, linespacing=0.95)
            else:
                ax.tick_params(labelbottom=False)
            ax.text(0.02, 0.97, WLAB[w], transform=ax.transAxes, ha='left', va='top', fontsize=V2.FS_PANEL)
            ax.set_ylabel(('REL' if term == 'REL' else 'RES') + r' ($\times10^{-3}$)', fontsize=V2.FS_LABEL)
            ax.set_ylim(0, ax.get_ylim()[1] * 1.28)
            from matplotlib.ticker import MaxNLocator
            ax.yaxis.set_major_locator(MaxNLocator(3, prune='upper'))
    import matplotlib.patches as mp
    hs = [mp.Patch(facecolor=s[2], edgecolor=s[2] if s[0] == 'ucs2s_plain' else 'white', alpha=0.55 if s[0] == 'ucs2s_plain' else 1,
                   hatch='////' if s[0] == 'ucs2s_plain' else None, label=s[1]) for s in SYS4]
    f.legend(handles=hs, loc='upper left', ncol=2, frameon=False, bbox_to_anchor=(0.09, 1.02), fontsize=V2.FS_TICK, columnspacing=1.0)
    n = [x for x in rows if x['field'] == field and x['window'] == 'w34'][0]['n_starts']
    n2 = [x for x in rows if x['field'] == field and x['window'] == 'w56'][0]['n_starts']
    f.text(0.995, 0.99, f'{RLAB[region]}, 11 members\nn = {int(n)} / {int(n2)} starts', ha='right', va='top', fontsize=V2.FS_TICK, linespacing=1.0)
    f.supxlabel('event', fontsize=V2.FS_LABEL, y=0.0)
    V2.save(f, fid.split('_')[0], fid[len(fid.split('_')[0]) + 1:])


def main(argv):
    cmd = argv[1]
    TAB.mkdir(parents=True, exist_ok=True)
    if cmd == 'test':
        rows, mx, mxci, n = test_bss()
        syn = test_synth()
        lines = [f'# blocking tests family R', '', f'## 1. A04 BSS reproduction (t2m weeks 3-4, common starts n = {n}, native member count, bootstrap block 4 / 1000 / seed 20261113)', '',
                 f'max |BSS_D - A04 value| = {mx:.3e}; max |CI end difference| = {mxci:.3e}', '',
                 '| system | ref | region | event | n (mine) | n (A04) | M | BSS_D mine | BSS_D A04 | abs diff | CI diff |', '|---|---|---|---|---|---|---|---|---|---|---|']
        lines += [f'| {r[0]} | {r[1]} | {r[2]} | {r[3]} | {r[4]} | {r[5]} | {r[6]} | {r[7]:.6f} | {r[8]:.6f} | {r[9]:.2e} | {r[10]:.2e} |' for r in rows]
        lines += ['', '## 2. synthetic reliability (307 starts x 3000 points, same pooled/bootstrap code)', '',
                  '| m | forecast | bins used | bins with diagonal inside 95 % bars | max abs deviation | max bar width |', '|---|---|---|---|---|---|']
        for (m, nme), v in syn.items():
            lines.append(f'| {m} | {nme} | {v["nbins"]} | {v["inside"]} | {v["maxdev"]:.4f} | {v["maxwidth"]:.4f} |')
        (V6 / 'blocking_test_R/blocking_test_R.md').write_text('\n'.join(lines) + '\n')
        print('\n'.join(lines))
    elif cmd == 'tables':
        rows = all_stats()
        write_csv(rows, TAB / 'reliability_terms.csv')
    elif cmd == 'figs':
        rows = list(csv.DictReader(open(TAB / 'reliability_terms.csv')))
        for r in rows:
            for k in r:
                if k not in ('system', 'field', 'window', 'region', 'event', 'reference'):
                    r[k] = float(r[k])
            r['members'] = int(r['members'])
        info = {}
        for field in ('t2m', 'tp24'):
            S = load(field)
            for win in WINS:
                st = common_starts(S, WINS.index(win))
                for ev in EVENTS:
                    for var in (11, 30):
                        info[fig_w04(field, ev, win, var, S=S, st=st)[0]] = len(st)
        for field in ('t2m', 'tp24'):
            for rg, tag in (('global', 'W05_reliability_summary'), ('tropics', 'W05b_reliability_summary_tropics'), ('land', 'W05c_reliability_summary_land')):
                fig_w05(field, rg, rows, f'{tag}_{FNAME[field]}' if tag == 'W05_reliability_summary' else f'{tag}_{FNAME[field]}')
        json.dump(info, open(TAB / 'w04_figures.json', 'w'), indent=1)


if __name__ == '__main__':
    main(sys.argv)
