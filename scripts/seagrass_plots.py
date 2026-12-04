"""Comparative publication figures, always pairing invasion and persistence."""
import csv
from collections import defaultdict
import numpy as np
from scripts.seagrass_runner import aggregate_threshold,probability
from model.seagrass_config import DIRECTION

COLORS=('#198754','#2878b5')
METRICS=('invasion','persistence')
LABELS=('Invasion','Persistence')


def save(fig,folder,name):
    fig.tight_layout();fig.savefig(folder/(name+'.png'),dpi=200);fig.savefig(folder/(name+'.pdf'));import matplotlib.pyplot as plt;plt.close(fig)


def render(folder,kind,v,groups):
    import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize
    curves=defaultdict(list); maps=[]; aggregate=[]; probrows=[]
    for g in groups:
        (curves[g['key']].append(g) if g['kind']=='curve' else maps.append(g))
        for mi,metric in enumerate(METRICS):
            lo,hi=probability(g['results'][...,mi]);
            for ix in np.ndindex(lo.shape):
                x=g['xs'][ix[-1]]; y=g['ys'][ix[0]] if g['kind']=='map' else None
                probrows.append(dict(kind=g['kind'],focal=g['key'],context=g['context'],formulation=g['form'],metric=metric,x=x,y_axis=g.get('ykey',''),y=y,lower=lo[ix],upper=hi[ix]))
            if g['kind']=='curve':
                for direction in (-1,1):
                    a=aggregate_threshold(g['thresholds'],metric,direction)
                    aggregate.append(dict(focal=g['key'],context=g['context'],formulation=g['form'],metric=metric,direction=direction,**a))
    def write(name,rows):
        if not rows:return
        with (folder/name).open('w',newline='',encoding='utf-8') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    write('threshold_summary.csv',aggregate);write('probability_bounds.csv',probrows)
    for key,gg in curves.items():
        contexts=list(dict.fromkeys(g['context'] for g in gg)); forms=list(dict.fromkeys(g['form'] for g in gg))
        # Show both directions explicitly, as no monotonicity is assumed.
        fig,axs=plt.subplots(2,2,figsize=(11,7),sharey='row',squeeze=False)
        for di,direction in enumerate((-1,1)):
            for mi,metric in enumerate(METRICS):
                ax=axs[di,mi]
                for fi,form in enumerate(forms):
                    rows=[next(a for a in aggregate if a['focal']==key and a['context']==c and a['formulation']==form and a['metric']==metric and a['direction']==direction) for c in contexts]
                    x=np.arange(len(contexts)) if contexts[0] is None else np.asarray(contexts,dtype=float)
                    med=np.array([np.nan if a['median'] is None else a['median'] for a in rows]);low=np.array([np.nan if a['q10'] is None else a['q10'] for a in rows]);high=np.array([np.nan if a['q90'] is None else a['q90'] for a in rows])
                    color=COLORS[mi] if len(forms)==1 else plt.get_cmap('tab10')(fi)
                    xx=x+(fi-(len(forms)-1)/2)*.07 if len(contexts)==1 and len(forms)>1 else x
                    ax.errorbar(xx,med,yerr=[med-low,high-med],fmt='o-',color=color,capsize=3,label=form)
                    for xi,yi,a in zip(xx,med,rows):
                        if np.isfinite(yi):ax.annotate(f"{a['n_single']}/{a['n_total']}",(xi,yi),xytext=(0,6),textcoords='offset points',fontsize=6,ha='center',color=color)
                ax.set_title(f'{LABELS[mi]} · {"loss" if direction==-1 else "gain"} as {key} increases');ax.set_ylabel(f'Critical {key}');ax.grid(alpha=.22)
                if key=='K_z':ax.set_yscale('log')
                if contexts[0] is None:ax.set_xticks([0],['Unconditioned'])
                else:ax.set_xlabel(v['context_axis']);ax.set_xticks(contexts)
                if len(forms)>1 and di==0 and mi==1:ax.legend(fontsize=7)
        fig.suptitle(f'{key}: conditional median and 10–90% range · labels = resolved single transitions / ensemble size',fontsize=11)
        save(fig,folder,'threshold_'+key)
        if v['probability_curves']:
            for ci,c in enumerate(contexts):
                fig,axs=plt.subplots(1,2,figsize=(10,4),sharey=True)
                for mi,ax in enumerate(axs):
                    for fi,form in enumerate(forms):
                        g=next(g for g in gg if g['context']==c and g['form']==form);lo,hi=probability(g['results'][...,mi]);color=COLORS[mi] if len(forms)==1 else plt.get_cmap('tab10')(fi)
                        ax.plot(g['xs'],lo,color=color,label=form);ax.fill_between(g['xs'],lo,hi,color=color,alpha=.16)
                    ax.set(title=LABELS[mi],xlabel=key,ylim=(-.02,1.02));ax.grid(alpha=.2)
                    if key=='K_z':ax.set_xscale('log')
                axs[0].set_ylabel('Ensemble fraction');
                if len(forms)>1:axs[1].legend(fontsize=7)
                fig.suptitle(f'{key} · {v["context_axis"]}={c if c is not None else "unconditioned"} · shaded = unresolved range',fontsize=11);save(fig,folder,f'probability_{key}_{ci+1:02d}')
    for ci,g in enumerate(maps):
        fig,axs=plt.subplots(2,2,figsize=(10,8),sharex=True,sharey=True)
        for mi in range(2):
            lo,hi=probability(g['results'][...,mi])
            for ri,data in enumerate((lo,hi-lo)):
                ax=axs[ri,mi];im=ax.pcolormesh(g['xs'],g['ys'],data,shading='auto',cmap='viridis' if ri==0 else 'magma',norm=Normalize(0,1));fig.colorbar(im,ax=ax,label='Fraction');ax.set(title=LABELS[mi]+(' · detected yes' if ri==0 else ' · unresolved'),xlabel=g['key'],ylabel=g['ykey'])
        fig.suptitle(f'Interaction robustness · {v["context_axis"]}={g["context"]}');save(fig,folder,f'robustness_{ci+1:02d}')
