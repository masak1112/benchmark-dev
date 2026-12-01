"""Monsoon (Rajat's benchmark run on Aurora, four systems, runs/bing/monsoon_v2b/output) in the 11-24 palette: current UC-S2S black, old black dashed, FuXi #0072B2."""
import csv, os, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
R=os.environ.get('AURORA_ROOT','/lus/flare/projects/S2Storm/s2storm')  # project root on Aurora
O=os.environ.get('MONSOON_OUT',R+'/runs/bing/monsoon_v2b/output_common_all')  # Rajat's benchmark output (metrics/monsoon/codes/ucs2s_benchmark)
OUT=os.environ.get('FIG_OUT',R+'/runs/bing/eval/v1.5/slides_v6d')
SYS=[('ucs2s_v2b','UC-S2S (fixed inputs)','#000000','-','o'),('ucs2s_plain','UC-S2S (old inputs)','#000000','--','s'),('fuxi','FuXi-S2S','#0072B2','-','^'),('ifs_rf','IFS reforecast','#CC79A7','-','D')]
plt.rcParams.update({'font.size':12,'axes.labelsize':12,'legend.fontsize':11,'xtick.labelsize':12,'ytick.labelsize':12})
def onset(m): return list(csv.DictReader(open(f'{O}/onset/common/{m}/binned_skill_scores_{m}_common_weekly_28day.csv')))
def rain(m): return [r for r in csv.DictReader(open(f'{O}/raw_metrics/common_m567/{m}/scores.csv')) if r['window']=='weekly']
def style(ax): ax.spines[['top','right']].set_visible(False); ax.grid(alpha=.25)
nums=[]
# onset
fig,ax=plt.subplots(1,2,figsize=(6.1,3.43),dpi=300)
for m,l,c,ls,mk in SYS:
    R=onset(m); x=np.arange(len(R))
    bss=[100*float(r['Fair_Brier_Skill_Score']) for r in R]; auc=[float(r['AUC']) for r in R]
    ax[0].plot(x,bss,color=c,ls=ls,marker=mk,ms=5,label=l); ax[1].plot(x,auc,color=c,ls=ls,marker=mk,ms=5)
    nums.append((m,'onset_BSS_pct',[round(v,1) for v in bss])); nums.append((m,'onset_AUC',[round(v,3) for v in auc]))
auc_cl=[float(r['AUC_Climatology']) for r in onset('ucs2s_v2b')]
ax[1].plot(x,auc_cl,color='#6B6B6B',ls=':',lw=2,label='IMD climatology'); ax[0].axhline(0,color='#6B6B6B',lw=1)
labs=[r['Bin'].replace('Days ','') for r in onset('ucs2s_v2b')]
for a in ax: a.set_xticks(x); a.set_xticklabels(labs); a.set_xlabel('Lead of onset (days)'); style(a)
ax[0].set_ylabel('Fair Brier skill score (%)'); ax[1].set_ylabel('AUC')
h0,l0=ax[0].get_legend_handles_labels(); h1,l1=ax[1].get_legend_handles_labels()
fig.legend(h0+h1[-1:],l0+l1[-1:],loc='lower center',ncol=2,frameon=False,bbox_to_anchor=(.5,-.02))
fig.tight_layout(rect=(0,.17,1,1)); fig.savefig(f'{OUT}/MN1d_monsoon_onset_bss_auc.png'); plt.close(fig)
# rain
fig,ax=plt.subplots(1,2,figsize=(6.1,3.43),dpi=300)
for i,(m,l,c,ls,mk) in enumerate(SYS):
    R=rain(m); x=np.arange(1,7)+(i-1.5)*0.07
    cr=np.array([float(r['crpss']) for r in R]); lo=np.array([float(r['crpss_lo']) for r in R]); hi=np.array([float(r['crpss_hi']) for r in R])
    ac=np.array([float(r['acc']) for r in R]); al=np.array([float(r['acc_lo']) for r in R]); ah=np.array([float(r['acc_hi']) for r in R])
    ax[0].errorbar(x,cr,yerr=[cr-lo,hi-cr],color=c,ls=ls,marker=mk,ms=5,capsize=2,lw=1.5,label=l)
    ax[1].errorbar(x,ac,yerr=[ac-al,ah-ac],color=c,ls=ls,marker=mk,ms=5,capsize=2,lw=1.5)
    nums.append((m,'rain_CRPSS_w1-6',[round(float(v),2) for v in cr])); nums.append((m,'rain_ACC_w1-6',[round(float(v),2) for v in ac]))
ax[0].axhline(0,color='#6B6B6B',lw=1)
for a in ax: a.set_xticks(range(1,7)); a.set_xlabel('Lead week'); style(a)
ax[0].set_ylabel('CMZ rainfall CRPSS'); ax[1].set_ylabel('CMZ rainfall ACC')
fig.legend(*ax[0].get_legend_handles_labels(),loc='lower center',ncol=2,frameon=False,fontsize=11,bbox_to_anchor=(.5,-.02))
fig.tight_layout(rect=(0,.17,1,1)); fig.savefig(f'{OUT}/MN2d_monsoon_cmz_rain_crpss_acc.png'); plt.close(fig)
with open(f'{OUT}/numbers_v6d.md','w') as f:
    f.write('# numbers_v6d (monsoon, Aurora run; source runs/bing/monsoon_v2b/output_common_all (all members; 76 common starts); 2019-24 May-Jul starts, 78 starts x 30 members)\nOnset order of bins: days 1-7, 8-14, 15-21, 22-28; rain: weeks 1-6.\n\n')
    for m,k,v in nums: f.write(f'- {m} {k}: {v}\n')
