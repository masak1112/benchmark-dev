#!/usr/bin/env python
"""C01L: MJO bivariate COR and RMSE by lead (11-member ensemble means, drift-corrected, 4 systems), block-bootstrap CI (same draws as C01: mbb_indices(n,4,1000,seed=1)).
Uses the v5 tables module (AURORA_OLDNEW=1: v2b, old plain, FuXi, IFS on the common starts). Blocking test: skill days / CIs must equal tables_C_oldnew v5_skill_day_by_group.csv."""
import sys as _sys, pathlib as _pl
_A = next(q for q in _pl.Path(__file__).resolve().parents if (q / 'aurora_eval').is_dir())
_sys.path[:0] = [str(_A)] + [str(_A / d) for d in ('scripts', 'figures', 'figures/earlier_sets', 'figures/archive')]
import os, sys, json
os.environ['AURORA_OLDNEW'] = '1'
from pathlib import Path
import numpy as np
import bing_v5_C_tables as T
from aurora_eval import bing_helperc as HC
import bing_slides_v2_C as V2
from aurora_eval.sci import palette as PAL  # noqa: E402
R = Path(os.environ.get('AURORA_ROOT', '/lus/flare/projects/S2Storm/s2storm') + '/runs/bing/eval/v1.5')
OUT = R / 'slides_v6b'
SYS = [('ucs2s_v2b', 'UC-S2S (fixed inputs)', PAL.CURRENT, '-'), ('ucs2s_plain', 'UC-S2S (old inputs)', PAL.OLD, '--'), ('fuxi', 'FuXi-S2S', PAL.FUXI, '-'), ('ifs_rf', 'IFS reforecast (11 m.)', PAL.IFS, '-')]
LEADS = T.LEADS


def curves(f, o):
    """f [S,D,L,2] draws of 11-member mean, o [S,L,2] -> COR[L], RMSE[L] averaged over draws (leads 1..45)."""
    cor = np.nanmean([HC.cor_curve(f[:, k, 1:], o[:, 1:]) for k in range(f.shape[1])], 0)
    err = ((f[:, :, 1:] - o[:, None, 1:]) ** 2).sum(-1)            # [S,D,L]
    rm = np.sqrt(np.nanmean(err, 0)).mean(0)                        # per draw sqrt(mean over starts), mean over draws
    return cor, rm


def cross_up(y, thr):
    for j in range(len(y)):
        if y[j] > thr:
            if j == 0:
                return float(LEADS[0])
            a, b = y[j - 1], y[j]
            return float(LEADS[j - 1] + (thr - a) / (b - a) * (LEADS[j] - LEADS[j - 1]))
    return float('nan')


def run(group):
    D, starts = T.mjo_common('full')
    G, amp, ph = T.groups_of(starts, D[T.NEW]['init'])
    sel = np.flatnonzero(G[group])
    n = len(sel)
    bidx = HC.mbb_indices(n, 4, 1000, seed=1)
    res = {}
    for key, *_ in SYS:
        f, o = D[key]['dc'][sel], D[key]['obs'][sel]
        c, r = curves(f, o)
        cs, rs, sds, rds = [], [], [], []
        for b in bidx:
            cb, rb = curves(f[b], o[b])
            cs.append(cb); rs.append(rb); sds.append(HC.skill_day(cb, LEADS)); rds.append(cross_up(rb, 1.4))
        res[key] = dict(cor=c, rmse=r, cor_ci=np.quantile(cs, [0.025, 0.975], 0), rmse_ci=np.quantile(rs, [0.025, 0.975], 0),
                        sd=HC.skill_day(c, LEADS), sd_ci=HC.ci_of(sds), rd=cross_up(r, 1.4), rd_ci=HC.ci_of(rds))
        print(group, key, n, round(res[key]['sd'], 2), [round(x, 2) for x in res[key]['sd_ci']], 'rmse1.4', round(res[key]['rd'], 2), flush=True)
    return res, n


def plot(res, n, fid, name):
    p = V2.plt()
    f, axs = p.subplots(1, 2, figsize=V2.FIGSIZE)
    f.subplots_adjust(left=0.12, right=0.99, top=0.72, bottom=0.30, wspace=0.34)
    for key, lab, col, ls in SYS:
        r = res[key]
        for ax, k, ci, sd in ((axs[0], 'cor', 'cor_ci', 'sd'), (axs[1], 'rmse', 'rmse_ci', 'rd')):
            ax.plot(LEADS, r[k], color=col, ls=ls, lw=1.8, label=lab)
            ax.fill_between(LEADS, r[ci][0], r[ci][1], color=col, alpha=0.12 if ls == '-' else 0.07, lw=0)
            if np.isfinite(r[sd]):
                ax.plot([r[sd]], [0.5 if k == 'cor' else 1.4], marker='v' if k == 'cor' else '^', color=col, ms=6, clip_on=False, zorder=5)
                ax.plot([r[sd], r[sd]], [ax.get_ylim()[0] if False else (0 if k == 'cor' else 0.6)] * 2, alpha=0)
    for ax, y, yl in ((axs[0], 0.5, 'MJO COR (RMM)'), (axs[1], 1.4, 'MJO RMSE (RMM units)')):
        ax.axhline(y, color='#6B6B6B', lw=1, ls=':')
        ax.set_ylabel(yl); ax.set_xlabel('lead (days)'); ax.set_xlim(1, 45); ax.set_xticks([1, 10, 20, 30, 40])
    axs[0].set_ylim(0, 1.0); axs[1].set_ylim(0.4, 2.2)
    # skill days as ticks on the x-axis
    for key, lab, col, ls in SYS:
        for ax, sd in ((axs[0], res[key]['sd']), (axs[1], res[key]['rd'])):
            if np.isfinite(sd):
                ax.plot([sd], [0], marker='|', color=col, ms=12, mew=2.5, transform=ax.get_xaxis_transform(), clip_on=False, zorder=6)
    f.text(0.5, 0.012, f'markers: lead where COR falls to 0.5 / RMSE rises to 1.4 · n = {n} starts', ha='center', va='bottom', fontsize=12)
    h, l_ = axs[0].get_legend_handles_labels()
    f.legend(h, l_, loc='upper center', ncol=2, bbox_to_anchor=(0.55, 1.0), handlelength=1.8, columnspacing=0.9)
    path = OUT / f'{fid}_{name}.png'
    f.savefig(path, dpi=300)
    errs, info = V2.check(fid, f, path)
    print(path.name, info[:3], errs)
    return path


if __name__ == '__main__':
    grp = sys.argv[1] if len(sys.argv) > 1 else 'all'
    res, n = run(grp)
    import csv
    tab = {(r['group'], r['system']): r for r in csv.DictReader(open(R / 'slides_v5' / 'tables_C_oldnew' / 'mjo' / 'v5_skill_day_by_group.csv'))}
    lab = {'ucs2s_v2b': 'UC-S2S v2b', 'ucs2s_plain': 'UC-S2S plain', 'fuxi': 'FuXi-S2S', 'ifs_rf': 'IFS reforecast'}
    bt = {}
    for k, v in res.items():
        t = tab[(grp, lab[k])]
        bt[k] = dict(sd=v['sd'], sd_table=float(t['skill_day']), ci=list(v['sd_ci']), ci_table=[float(t['ci_lo']), float(t['ci_hi'])],
                     maxdiff=max(abs(v['sd'] - float(t['skill_day'])), abs(v['sd_ci'][0] - float(t['ci_lo'])), abs(v['sd_ci'][1] - float(t['ci_hi']))))
    (OUT / 'blocking_test_C' / f'bt_{grp}.json').write_text(json.dumps(bt, indent=1))
    mx = max(x['maxdiff'] for x in bt.values())
    print('BLOCKING max |diff| =', mx)
    if mx > 1e-4:   # csv tables carry 6 significant digits
        sys.exit('blocking test failed')
    np.save(OUT / 'work_C' / f'res_{grp}.npy', res, allow_pickle=True)
    fid = 'C01L_4s' if grp == 'all' else 'C01La_4s'
    nm = 'mjo_cor_rmse_by_lead' if grp == 'all' else 'mjo_cor_rmse_by_lead_active'
    plot(res, n, fid, nm)
    rows = ' / '.join(f"{lab_} COR0.5 {res[k]['sd']:.1f} d [{res[k]['sd_ci'][0]:.1f}, {res[k]['sd_ci'][1]:.1f}], RMSE1.4 {('%.1f d [%.1f, %.1f]' % (res[k]['rd'], res[k]['rd_ci'][0], res[k]['rd_ci'][1])) if np.isfinite(res[k]['rd']) else 'not reached by day 45'}" for k, lab_, *_ in SYS)
    line = (f"- **{fid}** (`{fid}_{nm}.png`): MJO bivariate RMM correlation (left) and RMSE (right) of the 11-member ensemble mean (drift-corrected; UC-S2S and FuXi: mean over 10 random 11-member draws of 30; IFS reforecast 11 members, model version 2025) vs lead 1-45 d, "
            f"n = {n} {'common starts' if grp == 'all' else 'active-MJO starts (of 185 common)'}, shading 95 % block bootstrap (blocks of 4, 1000 draws, same draws as C01_4s); lines COR 0.5 and RMSE 1.4; markers = crossing day. Fixed / old / FuXi / IFS: {rows} · exploratory · "
            f"`figures/bing_v6b_C_corrmse.py`, tables `v1.5/slides_v5/tables_C_oldnew`, blocking test `slides_v6b/blocking_test_C/bt_{grp}.json` (skill days and CIs identical to C01_4s)\n")
    cp = OUT / 'captions_v6b_C.md'
    old = cp.read_text() if cp.exists() else '# Captions v6b, C (MJO COR / RMSE by lead)\n'
    open(cp, 'w').write(''.join(l + '\n' for l in old.splitlines() if not l.startswith(f'- **{fid}**')) + line)
