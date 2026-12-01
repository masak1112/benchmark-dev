"""Key-by-key comparison of Bing's training-store h5 files with ours (read only). Usage: cmp_keys.py -> inputcmp/cmp_*.json/md"""
import h5py, numpy as np, json
R='/lus/flare/projects/S2Storm/s2storm'; H=R+'/ext/bing_h5_20261123'; O=R+'/aurora_bundle_v5/h5data'
def load(p):
    f=h5py.File(p,'r')['input']; return {k:f[k][()] for k in f}
def cmp(hp,op,only=None,mask_src=None):
    h=load(hp); o=load(op); out={}
    lsm=o['land_sea_mask']; 
    ocean=np.isnan(h.get('sea_surface_temperature',np.zeros(1))) is None
    sst_h=h['sea_surface_temperature']; ocean_m=np.isfinite(sst_h); land_m=~ocean_m   # ocean = where her SST is defined
    for k in sorted(set(h)|set(o)):
        if only and k not in only: continue
        r={'in':('both' if k in h and k in o else 'hers only' if k in h else 'ours only')}
        if r['in']!='both': 
            if k in h: r['dtype_h']=str(h[k].dtype)
            else: r['dtype_o']=str(o[k].dtype)
            out[k]=r; continue
        a,b=h[k],o[k]
        if isinstance(a,(bytes,str)) or isinstance(b,(bytes,str)): r['equal']=bool(a==b); r['h']=str(a); r['o']=str(b); out[k]=r; continue
        if a.dtype.kind=='S' or a.ndim==0: r['equal']=bool(np.all(a==b)); out[k]=r; continue
        r.update(dtype_h=str(a.dtype),dtype_o=str(b.dtype),nan_h=int(np.isnan(a).sum()),nan_o=int(np.isnan(b).sum()),nan_pos_match=bool(np.array_equal(np.isnan(a),np.isnan(b))))
        v=np.isfinite(a)&np.isfinite(b); d=(b.astype(np.float64)-a.astype(np.float64))   # ours - hers
        for tag,m in (('all',v),('ocean',v&ocean_m),('land',v&land_m)):
            if m.sum()==0: r[tag]=None; continue
            x=d[m]; r[tag]=dict(n=int(m.sum()),maxabs=float(np.abs(x).max()),mean=float(x.mean()),rms=float(np.sqrt((x**2).mean())),mean_h=float(a[m].astype(np.float64).mean()))
        # cells finite in one only
        r['finite_ours_nan_hers']=int((np.isfinite(b)&np.isnan(a)).sum()); r['finite_hers_nan_ours']=int((np.isfinite(a)&np.isnan(b)).sum())
        if r['finite_ours_nan_hers']:
            m=np.isfinite(b)&np.isnan(a); r['ours_value_where_hers_nan']=dict(ocean_cells=int((m&ocean_m).sum()),land_cells=int((m&land_m).sum()),mean=float(b[m].mean()),min=float(b[m].min()),max=float(b[m].max()))
        out[k]=r
    return out
res=cmp(H+'/2019_0008.h5',O+'/2019_0008.h5')
res0=cmp(H+'/1979_0000.h5',O+'/2019_0000.h5',only={'land_sea_mask','geopotential_at_surface'})
json.dump(dict(f2019_0008=res,const=res0),open('cmp_keys.json','w'),indent=1)
h=load(H+'/2019_0008.h5'); print('her NaN: sst',int(np.isnan(h['sea_surface_temperature']).sum()),'skt',int(np.isnan(h['skin_temperature']).sum()),'stl1',int(np.isnan(h['soil_temperature_level_1']).sum()),'swvl1',int(np.isnan(h['volumetric_soil_water_layer_1']).sum()),'siconc',int(np.isnan(h['sea_ice_cover']).sum()))
rows=[]
for k,r in res.items():
    if r['in']!='both' or 'all' not in r or r['all'] is None: continue
    rows.append((r['all']['maxabs'],k,r))
rows.sort(reverse=True)
print('TOP10 by max|diff| (ours-hers) over cells valid in both')
for mx,k,r in rows[:10]:
    print(f"{k:42s} max {mx:10.4g} mean {r['all']['mean']:10.4g} | ocean max {r['ocean']['maxabs'] if r['ocean'] else float('nan'):9.4g} mean {r['ocean']['mean'] if r['ocean'] else float('nan'):9.4g} | land max {r['land']['maxabs'] if r['land'] else float('nan'):9.4g} mean {r['land']['mean'] if r['land'] else float('nan'):9.4g} | nan h/o {r['nan_h']}/{r['nan_o']} match {r['nan_pos_match']}")
print('\nSPECIFIC')
for k in ['sea_surface_temperature','skin_temperature','soil_temperature_level_1','volumetric_soil_water_layer_1','sea_ice_cover','land_sea_mask','geopotential_at_surface','snow_depth']:
    print(k,json.dumps({a:b for a,b in res[k].items()}))
print('\nONE-SIDED',{k:r['in'] for k,r in res.items() if r['in']!='both'})
print('\nCONST (hers 1979_0000 vs ours 2019_0000)',json.dumps(res0))
neq=[k for k,r in res.items() if r['in']=='both' and r.get('all') and r['all']['maxabs']==0 and r['nan_pos_match']]
print('\nIDENTICAL keys',len(neq))
