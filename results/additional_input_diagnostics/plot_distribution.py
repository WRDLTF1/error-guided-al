"""Redraw manuscript Figure 1 using the supplied frozen numerical values."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parent
with np.load(ROOT/'distribution_figure_values.npz') as d:
    features={'train':d['pool_gradient'],'val':d['validation_gradient'],'test':d['test_gradient']}
    selected={'Error-Guided AL':d['error_guided_source_counts'],'Target-mass Random':d['target_mass_source_counts']}
plt.rcParams.update({'font.family':'Arial','font.size':9,'pdf.fonttype':42,'ps.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.7})
fig, axes = plt.subplots(1,3,figsize=(7.25,2.65),gridspec_kw={'width_ratios':[1,1.15,1.15]})
x=np.arange(5); blue='#31688e'; green='#5e8b79'; orange='#b43b25'; gray='#666666'
axes[0].bar(x, np.array([50,25,12,8,5]), color=blue,width=.64,label='Candidate pool')
axes[0].axhline(20,color=green,ls='--',lw=1.5,label='Validation / test')
axes[0].set(xticks=x,xticklabels=[f'R{i}' for i in x],ylabel='Source proportion (%)',ylim=(0,57),xlabel='Generator source')
axes[0].set_title('(a) Pool and target mixtures',loc='left',fontsize=9.5,pad=11)
axes[0].legend(frameon=False,fontsize=8,loc='upper right',handlelength=1.1)
for i,v in enumerate([50,25,12,8,5]): axes[0].text(i,v+1,str(v),ha='center',fontsize=8)
for split,label,color,style in [('train','Pool',blue,'-'),('val','Validation',green,'--'),('test','Test',orange,':')]:
    v=np.sort(features[split]); axes[1].step(v,np.arange(1,len(v)+1)/len(v),where='post',label=label,color=color,ls=style,lw=1.5)
axes[1].set(xlabel=r'Initial-gradient RMS',ylabel='Cumulative fraction',ylim=(0,1.02))
axes[1].set_title('(b) Input distribution: Burgers',loc='left',fontsize=9.5,pad=11)
axes[1].legend(frameon=False,fontsize=8,loc='lower right',handlelength=1.4)
for offset,(label,color) in zip([-.18,.18],[('Target-mass Random',blue),('Error-Guided AL',orange)]):
    axes[2].bar(x+offset,100*selected[label]/1024,width=.34,color=color,label=label)
axes[2].axhline(20,color=green,ls='--',lw=1.2)
axes[2].set(xticks=x,xticklabels=[f'R{i}' for i in x],xlabel='Generator source',ylabel='Selected training inputs (%)',ylim=(0,57))
axes[2].set_title('(c) Acquired sets: Burgers',loc='left',fontsize=9.5,pad=11)
axes[2].legend(frameon=False,fontsize=7.7,loc='upper right',handlelength=1)
for ax in axes: ax.grid(axis='y',alpha=.16); ax.set_axisbelow(True); ax.tick_params(labelsize=8)
fig.subplots_adjust(left=.07,right=.993,bottom=.19,top=.85,wspace=.49)
fig.savefig(ROOT/'fig_pool_target_distribution.pdf')
plt.close(fig)
