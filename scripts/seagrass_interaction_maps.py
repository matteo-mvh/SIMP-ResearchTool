"""Interaction map figures and maximum-interference slices; no model solves."""
import csv
import math
from collections import defaultdict
from pathlib import Path
import numpy as np


def read_table(folder, name):
    with (Path(folder)/name).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def context_value(row):
    return None if row['context'] in ('', None) else float(row['context'])


def context_label(v, c):
    if c is None:
        return 'Fixed conditions'
    if v['context_axis'] == 'H':
        return f'Depth = {c:g} m'
    from scripts.seagrass_plots import axis_label
    return f'{axis_label(v["context_axis"])} = {c:g}'


def context_tag(v, c):
    if c is None:
        return 'fixed_conditions'
    number = format(c, '.17g') if not math.isclose(c, float(format(c,'.12g')), rel_tol=1e-14, abs_tol=0) else format(c,'.12g')
    number = number.replace('-', 'minus').replace('.', 'p').replace('+', '')
    return f'depth_{number}m' if v['context_axis']=='H' else f'{v["context_axis"]}_{number}'


def save_figure(fig, folder, name):
    import matplotlib.pyplot as plt
    try:
        for ext in ('png','pdf'):
            path = folder / f'{name}.{ext}'
            tmp = folder / f'.{name}.tmp.{ext}'
            fig.savefig(tmp, dpi=190, bbox_inches='tight', facecolor='white')
            tmp.replace(path)
    finally:
        plt.close(fig)


def prepare_maps(joint, prob):
    """Use joint classifications and metric-specific probability bounds.
    Never infer bistability from a difference of marginal probabilities.
    Accept old maps with reversed axes; skip independent sweeps.
    """
    def coords(r):
        if r['kind'] != 'map':
            return None
        if (r['focal'],r['y_axis']) == ('g_M','m_SM'):
            x,y = float(r['x']),float(r['y'])
        elif (r['focal'],r['y_axis']) == ('m_SM','g_M'):
            y,x = float(r['x']),float(r['y'])
        else:
            return None
        return (r['formulation'],context_value(r),x,y)
    bounds = {}
    for r in prob:
        k=coords(r)
        if k is None:continue
        k=(*k,r['metric'])
        if k in bounds:raise ValueError(f'Duplicate probability coordinate: {k}')
        bounds[k]=(float(r['lower']),float(r['upper']))
    grouped=defaultdict(dict)
    for r in joint:
        k=coords(r)
        if k is None:continue
        form,c,x,y=k
        d=grouped[form,c]
        if (x,y) in d:raise ValueError(f'Duplicate interaction coordinate: {k}')
        b=float(r['bistability_detected']);u=float(r['bistability_unresolved'])
        d[x,y]=(*bounds[(*k,'invasion')],*bounds[(*k,'persistence')],b,min(1.,b+u))
    if not grouped:raise ValueError('No g_M × m_SM interaction map in saved results')
    out=defaultdict(list)
    for (form,c),rows in grouped.items():
        xs=sorted({x for x,y in rows});ys=sorted({y for x,y in rows})
        if len(rows)!=len(xs)*len(ys):raise ValueError(f'Incomplete interaction map at {c}')
        a=np.array([[rows[x,y] for x in xs] for y in ys],dtype=float)
        if not np.all(np.isfinite(a)) or np.any(a< -1e-10) or np.any(a>1+1e-10) or np.any(a[...,1::2]<a[...,::2]-1e-10):
            raise ValueError(f'Invalid probability bounds at {c}')
        out[form].append((c,np.asarray(xs),np.asarray(ys),a))
    for maps in out.values():maps.sort(key=lambda t:-math.inf if t[0] is None else t[0])
    return out


TITLES=('Invasion','Persistence','Bistability (direct / inferred)')
X_LABEL=r'$g_M$ (d$^{-1}$)'
Y_LABEL=r'$m_{SM}$ ($10^{-6}$ m$^2$ mmol N$^{-1}$ d$^{-1}$)'


def draw_map(ax,x,y,lo,hi,title):
    im=ax.pcolormesh(x,y*1e6,lo,shading='nearest',cmap='viridis',vmin=0,vmax=1,rasterized=True)
    # Mark unresolved cells without suggesting unobserved values or interpolation.
    mask=(hi-lo)>1e-10
    if np.any(mask):
        from matplotlib.patches import Rectangle
        dx=np.diff(x);dy=np.diff(y*1e6)
        xe=np.r_[x[0]-dx[0]/2,(x[1:]+x[:-1])/2,x[-1]+dx[-1]/2]
        yy=y*1e6;ye=np.r_[yy[0]-dy[0]/2,(yy[1:]+yy[:-1])/2,yy[-1]+dy[-1]/2]
        for i,j in np.argwhere(mask):
            ax.add_patch(Rectangle((xe[j],ye[i]),xe[j+1]-xe[j],ye[i+1]-ye[i],facecolor='none',edgecolor='#d9d9d9',hatch='///',linewidth=0))
    ax.set(title=title,xlim=(x[0],x[-1]),ylim=(y[0]*1e6,y[-1]*1e6))
    return im


def render(folder,v,joint=None):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter
    from matplotlib.colors import Normalize
    from matplotlib.cm import ScalarMappable
    folder=Path(folder);figures=folder/'figures';figures.mkdir(exist_ok=True)
    joint=read_table(folder,'joint_outcomes.csv') if joint is None else list(joint)
    inferred=any(float(r.get('event_interval_fraction') or 0)>0 for r in joint if r['kind']=='map')
    provenance='\nEvent-guided estimates include inferred outcomes; see joint_outcomes.csv for provenance.' if inferred else ''
    maps=prepare_maps(joint,read_table(folder,'probability_bounds.csv'))
    expected=[]
    for fi,(form,items) in enumerate(maps.items(),1):
        suffix='' if len(maps)==1 else '_'+''.join(c if c.isalnum() else '_' for c in form).strip('_')
        form_title='' if form=='Current formulation' else f' · {form}'
        unresolved=any(np.any(a[...,1::2]-a[...,::2]>1e-10) for c,x,y,a in items)
        note='\nHatching marks cells with additional unresolved cases.' if unresolved else ''
        # One compact figure per context. Identical scale across metrics and depths.
        for c,x,y,a in items:
            fig,axs=plt.subplots(1,3,figsize=(11.5,3.8),sharex=True,sharey=True,layout='constrained')
            for i,ax in enumerate(axs):
                im=draw_map(ax,x,y,a[...,2*i],a[...,2*i+1],TITLES[i]);ax.set_xlabel(X_LABEL)
            axs[0].set_ylabel(Y_LABEL)
            fig.colorbar(im,ax=list(axs),format=PercentFormatter(1),label='Fraction of parameter sets',shrink=.88)
            name='robustness_'+context_tag(v,c)+suffix;save_figure(fig,figures,name);expected.append(name)
        # Single cross-depth bistability overview, rather than duplicated six-panel figures.
        n=len(items);nc=min(4,n);nr=(n+nc-1)//nc
        fig,axs=plt.subplots(nr,nc,figsize=(3.25*nc+1,3.05*nr+.5),sharex=True,sharey=True,squeeze=False,layout='constrained')
        active=[]
        for ax,(c,x,y,a) in zip(axs.flat,items):
            im=draw_map(ax,x,y,a[...,4],a[...,5],context_label(v,c));active.append(ax)
            ax.set_xlabel(X_LABEL)
            if len(active)%nc==1 or nc==1:ax.set_ylabel(Y_LABEL)
        for ax in list(axs.flat)[n:]:ax.set_visible(False)
        fig.colorbar(im,ax=active,format=PercentFormatter(1),label='Bistability fraction',shrink=.88)
        name='robustness_all_'+('depths' if v['context_axis']=='H' else 'conditions')+suffix;save_figure(fig,figures,name);expected.append(name)
        # Use the exact top row of each existing map. No adaptive scans or re-solving.
        ymax=max(y[-1] for c,x,y,a in items)
        if any(not np.isclose(y[-1],ymax,rtol=1e-12,atol=0) for c,x,y,a in items):
            raise ValueError('Interaction maps do not share the maximum m_SM')
        fig,axs=plt.subplots(1,3,figsize=(12,3.8),sharex=True,sharey=True,layout='constrained')
        cmap=plt.get_cmap('viridis');colors=cmap(np.linspace(.12,.87,n))
        for color,(c,x,y,a) in zip(colors,items):
            for i,ax in enumerate(axs):
                lo,hi=a[-1,:,2*i],a[-1,:,2*i+1]
                ax.plot(x,lo,color=color,marker='o',ms=3,lw=1.8,label=context_label(v,c))
                if np.any(hi-lo>1e-10):ax.fill_between(x,lo,hi,color=color,alpha=.16)
        for i,ax in enumerate(axs):
            ax.set(title=TITLES[i],xlabel=X_LABEL,ylim=(-.025,1.025));ax.yaxis.set_major_formatter(PercentFormatter(1));ax.grid(alpha=.18);ax.spines[['top','right']].set_visible(False)
        axs[0].set_ylabel('Fraction of parameter sets')
        # SIMP interaction plot styling v3.1
        handles, _ = axs[0].get_legend_handles_labels()
        axis = v['context_axis']
        if axis == 'H':
            legend_title = 'Depth (m)'
        elif axis == 'N_wc':
            legend_title = r'N inventory (mmol N m$^{-2}$)'
        else:
            from scripts.seagrass_plots import axis_label
            legend_title = 'Conditions' if axis == 'None' else axis_label(axis)
        labels = ['Fixed' if c is None else f'{c:g}' for c,_,_,_ in items]
        # Reserve a separate axes for the legend, so it never covers data.
        cols = max(1, math.ceil(n/13))
        fig.set_size_inches(11.5 + 1.35*cols, max(3.8, .25*math.ceil(n/cols)+.65))
        gs = fig.add_gridspec(1, 4, width_ratios=(1,1,1,.48*cols))
        for i, ax in enumerate(axs):
            ax.set_subplotspec(gs[0,i])
        legend_ax = fig.add_subplot(gs[3]); legend_ax.axis('off')
        legend_ax.legend(handles, labels, loc='center left', frameon=False,
                         fontsize=8, title=legend_title, title_fontsize=8,
                         ncol=cols, columnspacing=.8, handlelength=2.2)
        name='grazing_profiles_max_m_SM'+suffix;save_figure(fig,figures,name);expected.append(name)
    return expected
