"""v5 table 'old vs new paired': UC-S2S baseline v2b minus the old plain run (same starts, drift-corrected, each system vs its own
ERA5-based reference = identical verification), by field x region (global, tropics, NH extratropics, CONUS) x weeks 1-2 / 3-4 / 5-6.
Same stats code as the package (scorecard / bing_slides_v2_A_tables.pair_rows): moving-block bootstrap over starts in date order (block 4,
1,000 draws, 95 % CI), seed 20261111 (the seed of the package scorecards and of v4's weeks-1-2 pairs), grade robust / suggestive / noise.
Writes <slides_v5>/tables_A/paired_v2b_minus_plain.csv (all crpss + centred-acc rows, both references) and .md (CRPSS vs trend-adjusted
clim., x 100). Check: the w34 / w56 rows equal the package rows of work_A/scorecard/paired_ucs2s_v2b_vs_ucs2s_plain_<field>.csv.

    python figures/earlier_sets/bing_v5_A_paired_old_new.py
"""
import sys as _sys, pathlib as _pl
_A = next(q for q in _pl.Path(__file__).resolve().parents if (q / 'aurora_eval').is_dir())
_sys.path[:0] = [str(_A)] + [str(_A / d) for d in ('scripts', 'figures', 'figures/earlier_sets', 'figures/archive')]
import csv
import sys
from pathlib import Path

import bing_v5_cfg as CFG  # noqa: E402
import bing_slides_v2_A_tables as T2  # noqa: E402
from aurora_eval.bing_eval import scorecard as SC  # noqa: E402

A, B = 'ucs2s_v2b', 'ucs2s_plain'
T2.OD = CFG.OD5
T2.REGIONS = ['global', 'tropics', 'nh_extratropics', 'conus']
OUT = CFG.V5 / 'tables_A'
FNAME = {'t2m': 't2m', 'tp24': 'rainfall', 'z500': 'z500', 'sst': 'SST', 'olr': 'OLR', 'u850': 'u850'}
RNAME = {'global': 'globe', 'tropics': 'tropics (20S-20N)', 'nh_extratropics': 'NH extratropics (20-90N)', 'conus': 'CONUS'}
WNAME = {'w12': 'weeks 1-2', 'w34': 'weeks 3-4', 'w56': 'weeks 5-6'}


def main():
    CFG.setup_trees() if not CFG.TEST else None
    OUT.mkdir(parents=True, exist_ok=True)
    out, chk = T2.pair_rows(A, B)
    rows = [r for r in out + chk if r['metric'] in ('crpss', 'acc') and r['field'] in T2.FIELDS]
    keep = ['field', 'region', 'window', 'metric', 'reference', 'a_sys', 'b_sys', 'n_starts', 'a', 'b', 'diff', 'ci_lo', 'ci_hi',
            'diff_2019-24', 'diff_2025-26', 'grade', 'status']
    rows = [{k: r.get(k) for k in keep} for r in rows]
    order = {w: i for i, w in enumerate(('w12', 'w34', 'w56'))}
    rows.sort(key=lambda r: (T2.FIELDS.index(r['field']), T2.REGIONS.index(r['region']), order[r['window']], r['metric'], r['reference']))
    with open(OUT / 'paired_v2b_minus_plain.csv', 'w', newline='') as fo:
        w = csv.DictWriter(fo, fieldnames=keep)
        w.writeheader()
        w.writerows(rows)
    # check against the package rows (w34, w56)
    mx, ng, n = 0.0, 0, 0
    for r in chk:
        if r['metric'] not in ('crpss', 'acc'):
            continue
        pk = [x for x in csv.DictReader(open(CFG.WORK / 'scorecard' / f'paired_{A}_vs_{B}_{r["field"]}.csv'))
              if x['window'] == r['window'] and x['region'] == r['region'] and x['metric'] == r['metric']
              and x['reference'] == r['reference']]
        if not pk:
            continue
        n += 1
        mx = max(mx, abs(r['diff'] - float(pk[0]['diff'])))
        ng += r['grade'] != pk[0]['grade']
    print(f'check vs package rows: {n} rows, max |diff| {mx:.2e}, grade mismatches {ng}')
    # markdown (CRPSS vs trend-adjusted climatology, x 100)
    L = ['# Old vs new, paired: UC-S2S baseline v2b minus old plain run (`ucs2s_v2b` - `ucs2s_plain`), weeks 1-2 / 3-4 / 5-6',
         '',
         'Cells: dCRPSS x 100 (CRPSS vs the trend-adjusted climatology of v2b minus that of the old run; > 0: the fix improved CRPSS) with 95 % CI '
         '(moving-block bootstrap over starts in date order, block 4, 1,000 draws, seed 20261111) and grade: **robust** = CI excludes 0 and the '
         'sign agrees in 2019-24 and 2025-26; suggestive = CI only; noise = CI includes 0. Same starts (n in the last columns; both runs 403 starts x 30 '
         'members, drift-corrected). Weeks 1-2 = weekly CRPS of weeks 1 and 2 pooled. All exploratory (not pre-registered). SST, swvl1, stl1 '
         'of the old run are pre-mask (coastal contamination, bing-eval 4b9a4ea), the new run is post-mask in the score files: SST differences '
         'are not only the fix. The new run also differs from the old one in more than the input files: V2 production code (tip 78795b4), MC dropout on, independent seeds per start, so the table is the effect of the whole baseline change, not of the input fix alone. Source: `tables_A/paired_v2b_minus_plain.csv` (code `figures/earlier_sets/bing_v5_A_paired_old_new.py`).', '']
    nn = {(r['field'], r['window']): r['n_starts'] for r in rows}
    L.append('| field | region | ' + ' | '.join(WNAME.values()) + ' |')
    L.append('|---|---|' + '---|' * 3)
    for f in T2.FIELDS:
        for rn in T2.REGIONS:
            cells = []
            for wn in WNAME:
                r = [x for x in rows if x['field'] == f and x['region'] == rn and x['window'] == wn and x['metric'] == 'crpss'
                     and x['reference'] == 'trend']
                if not r:
                    cells.append('n/a')
                    continue
                r = r[0]
                g = {'robust': '**robust**', 'suggestive': 'suggestive', 'noise': 'noise'}[r['grade']]
                cells.append(f"{100 * r['diff']:+.2f} ({100 * r['ci_lo']:+.2f} ... {100 * r['ci_hi']:+.2f}) {g}")
            L.append(f'| {FNAME[f]} | {RNAME[rn]} | ' + ' | '.join(cells) + ' |')
    L += ['', 'Number of paired starts: ' + '; '.join(f"{FNAME[f]} " + '/'.join(str(nn[(f, w)]) for w in WNAME) + ' (w12/w34/w56)' for f in T2.FIELDS) + '.']
    (OUT / 'paired_v2b_minus_plain.md').write_text('\n'.join(L) + '\n')
    print('wrote', OUT / 'paired_v2b_minus_plain.csv')


if __name__ == '__main__':
    main()
