"""Time-resolved diagnostics reusing the continuation flux definitions."""
from dataclasses import asdict
from pathlib import Path
import csv
import numpy as np
from scripts.continuation_fluxes import evaluate_fluxes, SPECIES, NAMES, panel_spec


def export_fluxes(folder,h,t,y,parameters,history=None,events=()):
    from scripts.continuation_plots import plt,save
    folder=Path(folder);history=history or ['sample']*len(t)
    # Group consecutive parameter regimes; ordinary runs evaluate in one vectorized call.
    data={};start=0
    while start<len(t):
        p=parameters[start];end=start+1
        while end<len(t) and parameters[end]==p:end+=1
        vals=evaluate_fluxes(y[:3,start:end]/np.array([1.,1.,h])[:,None],p, y[4,start:end]/h if p.tau_D else 0.)
        for k,v in vals.items():data.setdefault(k,np.empty((3,len(t))))[:,start:end]=v
        start=end
    with (folder/f'timeseries_fluxes_H{h:g}.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.writer(f);w.writerow(['time_days','sample_side','species',*data])
        for n,day in enumerate(t):
            for i,c in enumerate(SPECIES):w.writerow([day,history[n],c,*[float(v[i,n]) if np.isfinite(v[i,n]) else '' for v in data.values()]])
    # Record model parameters actually used at every saved state (including pre/post intervention).
    if events:
        with (folder/f'timeseries_parameters_H{h:g}.csv').open('w',newline='',encoding='utf-8') as f:
            keys=list(asdict(parameters[0]));w=csv.writer(f);w.writerow(['time_days','sample_side',*keys])
            for day,side,p in zip(t,history,parameters):w.writerow([day,side,*[getattr(p,k) for k in keys]])
    fig,axes=plt.subplots(3,4,figsize=(15,9),sharex=True,layout='constrained')
    titles=('Areal flux balance','Per-capita rates','Resource factors','Optical depth')
    units=('mmol N m$^{-2}$ d$^{-1}$','d$^{-1}$','Dimensionless','Dimensionless')
    for i,c in enumerate(SPECIES):
        for j,ax in enumerate(axes[i]):
            if i==0:ax.set_title(titles[j])
            ax.set_ylabel((NAMES[i]+'\n' if j==0 else '')+units[j]);ax.grid(alpha=.14)
            if i==2:ax.set_xlabel('Time (days)')
            if j<=1:ax.axhline(0,color='.6',lw=.6)
            if j==2:ax.set_ylim(-.03,1.03)
            for key,label,color in panel_spec(i,j):ax.plot(t,data[key][i],color=color,lw=1.3,label=label)
            if j==3:
                if 'atten_detritus' in data:
                    ax.plot(t,data['atten_detritus'][i],label='Detritus',color='#876644')
                ax.set_ylim(bottom=0)
            for e in events:
                if 'start_day' not in e:continue
                ax.axvline(e['start_day'],color='.4',ls='--',lw=.7)
                if e.get('end_day',e['start_day'])>e['start_day']:ax.axvspan(e['start_day'],e['end_day'],color='.5',alpha=.08)
            ax.legend(fontsize=7,frameon=False,loc='best')
    fig.suptitle(f'SIMP time-series flux diagnostics · H = {h:g} m')
    fig.supxlabel('Biological fluxes only; intervention increments are recorded separately in scenario events.',fontsize=8)
    save(fig,folder/'figures',f'timeseries_fluxes_H{h:g}')
