"""v5 A family: 'what changed vs v4' table. Every number a slide may quote, old (v4, system ucs2s_plain) -> new (v5, ucs2s_v2b), with the file
and row key it comes from. Writes tables_A/what_changed_vs_v4_A.csv and .md (slides_v5). Only reads tables / score files.
    python figures/archive/bing_v5_A_changed.py
"""
import sys as _sys, pathlib as _pl
_A = next(q for q in _pl.Path(__file__).resolve().parents if (q / 'aurora_eval').is_dir())
_sys.path[:0] = [str(_A)] + [str(_A / d) for d in ('scripts', 'figures', 'figures/earlier_sets', 'figures/archive')]
import csv
import json
import sys
from pathlib import Path

import numpy as np  # noqa: E402

import bing_v5_cfg as CFG  # noqa: E402

R = CFG.R
V4 = CFG.V15 / 'slides_v4' / 'tables_A'
V5 = CFG.V5 / 'tables_A'
W5 = CFG.V5 / 'work_A'
OLD, NEW = 'ucs2s_plain', 'ucs2s_v2b'
FL = ['t2m', 'tp24', 'z500', 'sst', 'olr', 'u850']
FN = {'t2m': 't2m', 'tp24': 'rainfall', 'z500': 'z500', 'sst': 'SST', 'olr': 'OLR', 'u850': 'u850'}
OUT = []


def rd(p):
    return list(csv.DictReader(open(p)))


def f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return float('nan')


def add(fig, q, o, n, src_o, src_n, olo=None, ohi=None, nlo=None, nhi=None, ogr='', ngr=''):
    OUT.append(dict(figure=fig, quantity=q, old=o, old_ci_lo=olo, old_ci_hi=ohi, old_grade=ogr, new=n, new_ci_lo=nlo, new_ci_hi=nhi,
                    new_grade=ngr, delta=(n - o) if (o is not None and n is not None) else None, source_old=src_o, source_new=src_n))


def sysrows(path, system):
    return {(r['field'], r['window'], r['region'], r['metric'], r['reference']): r for r in rd(path) if r['system'] == system}


def main():
    # ---- A03 / A09 / A04 RPSS: system_common
    so, sn = sysrows(V4 / 'system_common.csv', OLD), sysrows(V5 / 'system_common.csv', NEW)
    for k in sorted(so):
        fld, win, rg, met, ref = k
        if k not in sn or rg not in ('global', 'tropics') or ref != 'trend' and met == 'crpss' and win != 'w34':
            continue
        a, b = so[k], sn[k]
        if met == 'crpss' and fld == 't2m' and win in ('w1', 'w2', 'w3', 'w4', 'w5', 'w6'):
            fig = 'A03'
        elif met == 'crpss' and win == 'w34' and ref == 'trend':
            fig = 'A09/A03' if fld == 't2m' else 'A09'
        elif met == 'rpss' and win == 'w34' and fld in ('t2m', 'tp24') and rg == 'global':
            fig = 'A04a' if fld == 't2m' else 'A04b'
        elif met == 'crpss' and win == 'w56' and ref == 'trend':
            fig = '(text) weeks 5-6'
        else:
            continue
        add(fig, f'{FN[fld]} {met.upper()} {win} {rg} vs {ref} clim. (IFS-reforecast common starts, n={a["n_starts"]}->{b["n_starts"]})',
            f(a['value']), f(b['value']), f'{V4}/system_common.csv', f'{V5}/system_common.csv', f(a['ci_lo']), f(a['ci_hi']), f(b['ci_lo']), f(b['ci_hi']))
    # ---- A04 BSS
    bo = {(r['field'], r['window'], r['reference'], r['region'], r['event']): r for r in rd(V4 / 'bss_common.csv') if r['system'] == OLD}
    bn = {(r['field'], r['window'], r['reference'], r['region'], r['event']): r for r in rd(V5 / 'bss_common.csv') if r['system'] == NEW}
    for k in sorted(bo):
        if k in bn and k[1] == 'w34' and k[3] == 'global':
            add('A04a' if k[0] == 't2m' else 'A04b', f'{FN[k[0]]} BSS {k[4]} 10 % w34 global vs {k[2]} clim.', f(bo[k]['bss_d']), f(bn[k]['bss_d']),
                f'{V4}/bss_common.csv', f'{V5}/bss_common.csv', f(bo[k]['ci_lo']), f(bo[k]['ci_hi']), f(bn[k]['ci_lo']), f(bn[k]['ci_hi']))
    # ---- A07 land/ocean
    lo = {(r['field'], r['region'], r['surface'], r['reference']): r for r in rd(V4 / 'landocean_common.csv') if r['system'] == OLD}
    ln = {(r['field'], r['region'], r['surface'], r['reference']): r for r in rd(V5 / 'landocean_common.csv') if r['system'] == NEW}
    for k in sorted(lo):
        if k in ln and k[3] == 'trend':
            add('A07', f'{FN[k[0]]} CRPSS w34 {k[1]} {k[2]} vs trend clim.', f(lo[k]['crpss']), f(ln[k]['crpss']), f'{V4}/landocean_common.csv',
                f'{V5}/landocean_common.csv', f(lo[k]['ci_lo']), f(lo[k]['ci_hi']), f(ln[k]['ci_lo']), f(ln[k]['ci_hi']))
    # ---- maps (A05, A05sb) and difference-map fractions (A06)
    import xarray as xr
    def amean(z, lat):
        w = np.cos(np.deg2rad(lat))[:, None] * np.isfinite(z)
        return float((np.nan_to_num(z) * w).sum() / w.sum())
    for fld in ('t2m',):
        for key, sub, tag in ((OLD, '2019-24|all', 'A05'), (NEW, '2019-24|all', 'A05')):
            pass
        po = CFG.V15 / 'score' / OLD / f'{fld}_g15' / 'maps_dc.nc'
        pn = CFG.OD5 / 'score' / NEW / f'{fld}_g15' / 'maps_dc.nc'
        do, dn = xr.open_dataset(po), xr.open_dataset(pn)
        for sub, tag in [('2019-24|all', 'A05')] + [(f'pooled|{s}', 'A05sb') for s in ('DJF', 'MAM', 'JJA', 'SON')]:
            add(tag, f'{FN[fld]} CRPSS (trend) w34 cos-lat area mean of point CRPSS, subset {sub}',
                amean(do['crpss_trend_dc'].sel(subset=sub, window='w34').values, do.lat.values),
                amean(dn['crpss_trend_dc'].sel(subset=sub, window='w34').values, dn.lat.values), str(po), str(pn))
    for fld, nm, fid in (('t2m', 't2m', 'A06a'), ('tp24', 'rainfall', 'A06b')):
        po = CFG.V15 / 'helperA/diffmaps' / f'diff_{OLD}_vs_fuxi_{fld}.nc'
        pn = W5 / 'diffmaps' / f'diff_{NEW}_vs_fuxi_{fld}.nc'
        if not pn.exists():
            continue
        vals = []
        for p in (po, pn):
            ds = xr.open_dataset(p)
            d = ds['crpss_trend_d'].sel(subset='all', window='w34').values
            sg = ds['crpss_trend_sig'].sel(subset='all', window='w34').values
            wgt = np.cos(np.deg2rad(ds.lat.values))[:, None] * np.isfinite(d)
            vals.append((float((wgt * ((sg > 0) & (d > 0))).sum() / wgt.sum()), float((wgt * ((sg > 0) & (d < 0))).sum() / wgt.sum()),
                         amean(d, ds.lat.values)))
        add(fid, f'{nm} w34: area fraction significantly better (UC-S2S - FuXi, FDR 0.1)', vals[0][0], vals[1][0], str(po), str(pn))
        add(fid, f'{nm} w34: area fraction significantly worse (UC-S2S - FuXi, FDR 0.1)', vals[0][1], vals[1][1], str(po), str(pn))
        add(fid, f'{nm} w34: area mean of ΔCRPSS (UC-S2S - FuXi)', vals[0][2], vals[1][2], str(po), str(pn))
    # ---- scorecards (A02 vs FuXi; A08 vs IFS reforecast)
    def cells(paths, a_sys):
        idx = {}
        for p in paths:
            if not Path(p).exists():
                continue
            for r in rd(p):
                if r['window'] in ('w12', 'w34', 'w56') and r['region'] in ('global', 'tropics', 'nino34', 'mjo'):
                    idx[(r['field'], r['region'], r['metric'], r['reference'], r['window'])] = dict(r, src=str(p))
        return idx
    def fuxi_cells(root, v2dir, a_sys):
        ps = [root / 'scorecard' / f'paired_{a_sys}_vs_fuxi_{fl}.csv' for fl in FL] + [v2dir / f'paired_v2_{a_sys}_vs_fuxi.csv', v2dir / f'mjo_v2_{a_sys}_vs_fuxi.csv',
                                                                                     root / 'scorecard' / 'mjo_windows.csv']
        idx = {}
        for p in ps:
            if not Path(p).exists():
                continue
            for r in rd(p):
                if r.get('window') not in ('w12', 'w34', 'w56'):
                    continue
                if 'mjo' in r['field']:
                    if r['field'] != 'mjo_full' or r.get('a_sys') != a_sys or r.get('b_sys') != 'fuxi':
                        continue
                    kk = ('mjo', 'mjo', 'acc', 'trend', r['window'])
                else:
                    if r['region'] not in ('global', 'tropics', 'nino34') or r['reference'] != 'trend':
                        continue
                    kk = (r['field'], r['region'], r['metric'], r['reference'], r['window'])
                idx[kk] = dict(r, src=str(p))
        return idx
    for tag, o_idx, n_idx in (
            ('A02', fuxi_cells(CFG.V15 / 'helperA', V4 / 'v2pairs', OLD), fuxi_cells(W5, V5 / 'v2pairs', NEW)),
            ('A08', cells([R / 'runs/bing/eval/ifs/compare' / f'ifs_paired_acc11_{OLD}_ifs_rf.csv', V4 / f'paired_w12_{OLD}_ifs_rf.csv'], OLD),
             cells([CFG.EV5 / 'compare' / f'ifs_paired_acc11_{NEW}_ifs_rf.csv', V5 / f'paired_w12_{NEW}_ifs_rf.csv'], NEW))):
        cnt = {}
        for k in sorted(o_idx):
            if k not in n_idx or k[3] != 'trend':
                continue
            if tag == 'A02' and k[2] not in ('crpss', 'acc', 'acc_pattern'):
                continue
            ro, rn = o_idx[k], n_idx[k]
            do, dn = f(ro['diff']), f(rn['diff'])
            fid = {'crpss': tag + 'a', 'acc': tag + 'b', 'acc_pattern': tag + 'c'}[k[2]]
            if k[0] in ('mjo', 'nino34'):
                fid = tag + 'b'
            nm = FN.get(k[0], k[0])
            add(fid, f'{nm} {k[1]} {k[4]} {k[2]} diff x100 (UC-S2S - {"FuXi" if tag == "A02" else "IFS reforecast"})', 100 * do, 100 * dn, ro['src'], rn['src'],
                100 * f(ro['ci_lo']), 100 * f(ro['ci_hi']), 100 * f(rn['ci_lo']), 100 * f(rn['ci_hi']), ro['grade'], rn['grade'])
            if k[0] in FL:
                for tg, rr, dd in (('old', ro, do), ('new', rn, dn)):
                    c = cnt.setdefault((fid, k[4], tg), [0, 0])
                    if rr['grade'] == 'robust':
                        c[0 if dd > 0 else 1] += 1
        for (fid, w, _), _v in sorted(cnt.items()):
            pass
        for (fid, w) in sorted({(a, b) for a, b, _ in cnt}):
            o, n = cnt[(fid, w, 'old')], cnt[(fid, w, 'new')]
            OUT.append(dict(figure=fid, quantity=f'robust better / worse count of field cells, {w}', old=f'{o[0]}/{o[1]}', new=f'{n[0]}/{n[1]}',
                            source_old='counted from the cell rows above (field cells only)', source_new='same'))
    keys = ['figure', 'quantity', 'old', 'old_ci_lo', 'old_ci_hi', 'old_grade', 'new', 'new_ci_lo', 'new_ci_hi', 'new_grade', 'delta', 'source_old', 'source_new']
    with open(V5 / 'what_changed_vs_v4_A.csv', 'w', newline='') as fo:
        w = csv.DictWriter(fo, fieldnames=keys)
        w.writeheader()
        for r in OUT:
            w.writerow({k: (f'{v:.4f}' if isinstance(v, float) else v) for k, v in r.items() if k in keys})
    def fm(v, lo=None, hi=None, gr=''):
        if isinstance(v, str):
            return v
        if v is None or v != v:
            return 'n/a'
        s = f'{v:+.3f}'
        if lo is not None and lo == lo:
            s += f' ({lo:+.3f} … {hi:+.3f})'
        return s + (f' {gr}' if gr else '')
    L = ['# What changed vs v4, A family (old = v4 `ucs2s_plain`, new = v5 `ucs2s_v2b`)', '',
         'Every row: the quantity as quoted in the v4 / v5 captions, old -> new, with its source file (full paths in `what_changed_vs_v4_A.csv`). CRPSS / RPSS / BSS in '
         'score units, scorecard cells (Δ vs FuXi or vs IFS reforecast) x 100. FuXi and IFS values are unchanged from v4.', '',
         '| figure | quantity | old (v4) | new (v5) | new − old | grades old -> new |', '|---|---|---|---|---|---|']
    for r in OUT:
        d = r.get('delta')
        g = f"{r.get('old_grade', '')} -> {r.get('new_grade', '')}" if r.get('old_grade') or r.get('new_grade') else ''
        L.append(f"| {r['figure']} | {r['quantity']} | {fm(r['old'], r.get('old_ci_lo'), r.get('old_ci_hi'))} | {fm(r['new'], r.get('new_ci_lo'), r.get('new_ci_hi'))} | "
                 f"{'' if d is None or isinstance(d, str) else f'{d:+.3f}'} | {g} |")
    (V5 / 'what_changed_vs_v4_A.md').write_text('\n'.join(L) + '\n')
    print('rows', len(OUT))


if __name__ == '__main__':
    main()
