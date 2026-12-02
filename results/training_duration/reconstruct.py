"""Verify the supplied CSVs against saved records and rebuild the audit figure."""
from pathlib import Path
import csv,json,math,statistics
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

R=Path(__file__).resolve().parent
records=json.loads((R/'records.json').read_text())
methods=['residual_tail_static_allocation','target_mass_random','ensemble_uncertainty']
labels=['Error-Guided AL','Target-mass Random','Ensemble uncertainty']
colors=['#b23b2c','#316789','#61876b']
idx={(r['seed'],r['budget'],r['method'],r['epochs']):r for r in records}
assert len(idx)==36
for seed in [42,43,44]:
    for budget in [1024,4096]:
        for method in methods:
            old,new=[idx[seed,budget,method,e] for e in [400,800]]
            assert old['selected_indices']==new['selected_indices']
            assert len(set(old['selected_indices']))==budget
            assert new['training']['config']==dict(old['training']['config'],epochs=800)
            for r in [old,new]:
                assert [x['epoch'] for x in r['training']['history']]==list(range(1,r['epochs']+1))
                vals=[x for x in r['training']['history'] if 'val_relative_l2' in x]
                best=min(vals,key=lambda x:x['val_relative_l2'])
                assert best['epoch']==r['training']['best_epoch']

def close(a,b):assert math.isclose(float(a),float(b),rel_tol=1e-10,abs_tol=1e-12),(a,b)
with (R/'test_cells_400_800.csv').open() as f:
    rows=list(csv.DictReader(f));assert len(rows)==36
    for r in rows:
        d=idx[int(r['seed']),int(r['budget']),r['method'],int(r['epochs'])]
        assert int(r['best_epoch'])==d['training']['best_epoch']
        for metric in ['relative_l2','relative_l2_cvar90']:close(r[metric],d['test'][metric])
with (R/'paired_gains_400_800.csv').open() as f:
    rows=list(csv.DictReader(f));assert len(rows)==16
    for r in rows:
        b,e=int(r['budget']),int(r['epochs']);metric=r['metric']
        gains=[100*(1-idx[s,b,methods[0],e]['test'][metric]/idx[s,b,r['baseline'],e]['test'][metric]) for s in [42,43,44]]
        close(r['mean_paired_gain_percent'],statistics.mean(gains));close(r['seed_sd_percent'],statistics.stdev(gains))
        assert int(r['wins'])==sum(v>0 for v in gains) and int(r['n'])==3
with (R/'training_validation_histories.csv').open() as f:
    rows=list(csv.DictReader(f));assert len(rows)==21600
    for r in rows:
        d=idx[int(r['seed']),int(r['budget']),r['method'],int(r['epochs'])]['training']['history'][int(r['epoch'])-1]
        close(r['train_loss'],d['train_loss'])
        if r['val_relative_l2']:close(r['val_relative_l2'],d['val_relative_l2'])
        else:assert 'val_relative_l2' not in d

plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.titlesize':9,'axes.labelsize':8,
                     'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none','axes.spines.top':False,'axes.spines.right':False})
fig,axs=plt.subplots(2,2,figsize=(7.0,4.9))
for col,budget in enumerate([1024,4096]):
    for method,label,color in zip(methods,labels,colors):
        for epochs,style in [(400,'--'),(800,'-')]:
            histories=[{h['epoch']:h['val_relative_l2'] for h in idx[s,budget,method,epochs]['training']['history'] if 'val_relative_l2' in h and h['epoch']>=200} for s in [42,43,44]]
            x=sorted(histories[0]);y=np.array([[h[e] for e in x] for h in histories])
            axs[0,col].plot(x,y.mean(axis=0),style,color=color,lw=1.5)
        y=np.array([[idx[s,budget,method,e]['test']['relative_l2_cvar90'] for e in [400,800]] for s in [42,43,44]])
        for row in y:axs[1,col].plot([400,800],row,color=color,alpha=.28,lw=.8,marker='o',ms=2.5)
        axs[1,col].plot([400,800],y.mean(axis=0),color=color,lw=2.1,marker='o',ms=4)
    axs[0,col].set(title=f'({chr(97+col)}) Validation, B = {budget:,}',xlabel='Epoch',ylabel='Mean relative error',xlim=(185,815))
    axs[0,col].set_xticks([200,400,600,800])
    axs[1,col].set(title=f'({chr(99+col)}) Test tail error, B = {budget:,}',xlabel='Training schedule (epochs)',ylabel='CVaR90',xlim=(360,840))
    axs[1,col].set_xticks([400,800])
    for ax in axs[:,col]:ax.grid(axis='y',alpha=.18);ax.tick_params(labelsize=8)
fig.legend([Line2D([0],[0],color=c,lw=2) for c in colors],labels,ncol=3,loc='upper center',bbox_to_anchor=(.5,1.0),frameon=False,fontsize=8)
fig.legend([Line2D([0],[0],color='#555555',ls=s) for s in ['--','-']],['400-epoch schedule','800-epoch schedule'],ncol=2,loc='lower center',bbox_to_anchor=(.5,0),frameon=False,fontsize=8)
fig.subplots_adjust(top=.87,bottom=.14,left=.09,right=.98,hspace=.61,wspace=.32)
for ext in ['pdf','svg','png']:fig.savefig(R/f'fig_training_duration.{ext}',dpi=200)
print('Verified 36 records, 18 matched selections, all checkpoints, 16 paired summaries and 21600 history rows; rebuilt figure.')
