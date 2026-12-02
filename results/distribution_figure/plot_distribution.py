from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
D=Path(__file__).resolve().parent
with (D/'source_summary.csv').open() as f: rows=list(csv.DictReader(f))
mu=np.array([float(r['mean_relative_l2']) for r in rows])
sd=np.array([float(r['sample_sd']) for r in rows])
plt.rcParams.update({'font.family':'Arial','font.size':10,'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none','axes.spines.top':False,'axes.spines.right':False})
# One joint plot, not three panels: location encodes availability AND error.
fig,ax=plt.subplots(figsize=(7.25,3.35))
blue='#286582';red='#B94C35';green='#588571';ink='#263C49'
ax.axvline(20,color=green,lw=1.4,ls=(0,(4,3)),zorder=1)
ax.text(20.8,.310,'Target: 20% per source',color=green,fontsize=9,va='center')
x=np.array([50,25,12,8,5]);colors=[blue,'#507E96','#708D8A','#BA8061',red]
for k in range(5):
    ax.errorbar(x[k],mu[k],yerr=sd[k],fmt='o',ms=7.5,color=colors[k],ecolor=colors[k],capsize=3,lw=1.4,zorder=3)
labels=['R0  Smooth / low gradient\n50% of pool; error 0.132','R1  Smooth / high amplitude','R2  Persistent multiscale','R3  Localized steep','R4  Mixed near-shock\n5% of pool; error 0.280']
offsets=[(-9,14),(12,0),(12,-9),(16,6),(18,8)]
for k in range(5):
    ax.annotate(labels[k],(x[k],mu[k]),xytext=offsets[k],textcoords='offset points',ha='right' if k==0 else 'left',va='bottom' if k in [0,4] else 'center',fontsize=9,color=colors[k],linespacing=1.35,bbox=dict(fc='white',ec='none',pad=1.4,alpha=.93))
ax.set(xlim=(0,56),ylim=(.110,.325),xlabel='Candidate-pool share (%)',ylabel='Mean relative solution error')
ax.set_xticks([5,10,20,30,40,50]);ax.set_yticks([.12,.16,.20,.24,.28,.32]);ax.grid(alpha=.13);ax.set_axisbelow(True)
ax.set_title('Burgers  |  DeepONet  |  Target-mass Random  |  1,024 training pairs',loc='left',fontsize=10,pad=11,color=ink)
fig.subplots_adjust(left=.105,right=.985,bottom=.17,top=.88)
for ext in ['pdf','svg','png']:fig.savefig(D/('fig_pool_target_distribution.'+ext),dpi=180)
plt.close(fig)
