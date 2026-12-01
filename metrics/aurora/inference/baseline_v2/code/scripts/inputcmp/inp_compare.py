"""Bing input files test: day-1 minus day-0 SST per variant (a: her day-0 file, b: skt NaN over ocean as hers, b2: skt wholly hers, c: control, ours),
brev setup, 2019-01-03, members 0-1, 15 steps. Reader/grid/ERA5/area means as brev_compare.py. -> inputcmp/summary.json, red.npz"""
import sys, os, json, datetime as dt, numpy as np
sys.path.insert(0,'/lus/flare/projects/S2Storm/s2storm/runs/bing/brevtest'); sys.path.insert(0,'/lus/flare/projects/S2Storm/s2storm/code/s41/eval')
import brev_compare as C
import netCDF4, h5py
R='/lus/flare/projects/S2Storm/s2storm'; B=R+'/runs/bing/inputcmp'; S='2019-01-03'; n8='20190103'; init=dt.date(2019,1,3)
NS=15
def p_in(v,m,h25=True):
    return f'{B}/out/S2S/inp_{v}_{n8}/predictions/pangu_plasim_inp_{v}_{n8}_24h_{NS}step_{n8}00_ens_{m}'+('_h25.nc' if h25 else '.nc')
def p_brev(m,h25=True):   # existing 45-step brev-test files (our inputs)
    return C.p_new(S,m,'brev_full_pp_si',h25)
def rd(path):
    d,ld,_=C.D.read_h25_daily(path,init,C.FIELDS,regrid=True); assert list(ld)==list(range(len(ld))),ld[:4]; return d
dirs={'a':B+'/data_a/2019_0008.h5','b':B+'/data_b/2019_0008.h5','b2':B+'/data_b2/2019_0008.h5','c':R+'/aurora_bundle_v5/h5data/2019_0008.h5'}
obs={f:np.stack([C.eday(f,init,k) for k in range(16)]) for f in ('sst','t2m')}
res={}; red={}
for v,ms in (('c',[0]),('a',[0,1]),('b',[0,1]),('b2',[0,1])):
    for m in ms:
        key=f'{v}_m{m}'
        if not os.path.exists(p_in(v,m)): res[key]='missing'; continue
        d=rd(p_in(v,m)); r={}
        # blocking: lead-0 SST of the full file == SST of this variant's day-0 file; 35 vars; NaN
        with netCDF4.Dataset(p_in(v,m,False)) as a:
            a.set_auto_mask(False); x0=np.asarray(a['sea_surface_temperature'][0],np.float64); la=np.asarray(a['latitude'][:]); nv=len([k for k in a.variables])
            nan=int(sum(np.isnan(a[k][1:]).sum() for k in a.variables if a[k].ndim>=3))
        if la[0]>la[-1]: x0=x0[::-1]
        xi=h5py.File(dirs[v],'r')['input/sea_surface_temperature'][()].astype(np.float64); ok=np.isfinite(xi)&np.isfinite(x0)
        r['block']=dict(n_vars=nv,nan_after_lead0=nan,lead0_sst_maxabs=float(np.abs(x0[ok]-xi[ok]).max()),pts=int(ok.sum()))
        for f in ('sst','t2m'):
            for rn,reg in (('glob',None),('trop',C.trop)):
                r[f'jump_{f}_{rn}']=C.amean(d[f][1],reg)-C.amean(d[f][0],reg)
        for rn,reg in (('glob',None),('trop',C.trop)):
            r[f'sst_{rn}_leads_0_1_2_7_14']=[C.amean(d['sst'][k],reg) for k in (0,1,2,7,14)]
        red[f'map_{key}']=d['sst'][1]-d['sst'][0]
        # control equivalence with the 45-step brev-test file (first 16 days)
        if v=='c':
            o=rd(p_brev(m)); r['c_vs_brev45_bitwise_days0_15']={f:bool(np.array_equal(d[f][:16],o[f][:16],equal_nan=True)) for f in C.FIELDS}
        else:
            c=rd(p_in('c',0)) if os.path.exists(p_in('c',0)) else None
            if c is not None and m==0:
                r['day0_vs_c_bitwise']={f:bool(np.array_equal(d[f][0],c[f][0],equal_nan=True)) for f in C.FIELDS}
                dd=d['sst'][1]-c['sst'][1]; r['day1_sst_minus_c']=dict(glob=C.amean(dd),trop=C.amean(dd,C.trop),rms=float(np.sqrt(C.amean(dd**2))))
        res[key]=r
        print(key,{k:round(x,4) for k,x in r.items() if k.startswith('jump_')},flush=True)
res['era5']={f'jump_{f}_{rn}':C.amean(obs[f][1],reg)-C.amean(obs[f][0],reg) for f in ('sst','t2m') for rn,reg in (('glob',None),('trop',C.trop))}
res['era5']['sst_glob_leads']=[C.amean(obs['sst'][k]) for k in (0,1,2,7,14)]; res['era5']['sst_trop_leads']=[C.amean(obs['sst'][k],C.trop) for k in (0,1,2,7,14)]
red['map_era']=obs['sst'][1]-obs['sst'][0]
json.dump(res,open(B+'/summary.json','w'),indent=1); np.savez_compressed(B+'/red.npz',**red)
