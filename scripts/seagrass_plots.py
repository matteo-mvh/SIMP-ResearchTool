"""Seagrass figures: paired metrics, exported tables, and plotting-only replay."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

METRICS = ('invasion', 'persistence')
LABELS = ('Invasion', 'Persistence')
COLORS = ('#2878b5', '#198754')
STYLES = ('-', '--')
MARKERS = ('o', 's')
AXES = {
    'N_wc': r'Nitrogen inventory (mmol N m$^{-2}$)', 'H': 'Water depth (m)',
    'kw': r'Background light attenuation (m$^{-1}$)',
    'I_0': r'Surface irradiance ($\mu$mol photons m$^{-2}$ s$^{-1}$)',
    'tau_D': 'DON turnover time (d)', 'K_z': r'Vertical diffusivity (m$^2$ s$^{-1}$)',
    'g_M': r'Macroalgal grazing $g_M$ (d$^{-1}$)',
    'm_SM': r'Macroalgal interference $m_{SM}$ (m$^2$ mmol N$^{-1}$ d$^{-1}$)',
    'g_P': r'Phytoplankton grazing $g_P$ (d$^{-1}$)',
    'alpha_G': r'Quadratic grazing fraction $\alpha_G$',
    'K_G_S': r'Reference seagrass biomass (mmol N m$^{-2}$)',
    'k_M': r'Macroalgal shading $k_M$ (m$^2$ mmol N$^{-1}$)',
    'k_P': r'Phytoplankton shading $k_P$ (m$^2$ mmol N$^{-1}$)',
    'k_S': r'Seagrass shading $k_S$ (m$^2$ mmol N$^{-1}$)',
    'k_D': r'Detritus shading $k_D$ (m$^2$ mmol N$^{-1}$)',
}
STATUS_LABELS = ('Loss threshold', 'Gain threshold', 'Always yes', 'Always no', 'Multiple', 'Unresolved')
STATUS_COLORS = ('#426c95', '#83a9c8', '#5a9a78', '#b9bec5', '#c79243', '#806e95')


def axis_label(key):
    return AXES.get(key, str(key))


def _context(row):
    c = row['context']
    return None if c in ('', None) else float(c)


def _context_title(v, c):
    return 'No additional conditioning' if c is None else f'{axis_label(v["context_axis"])} = {c:g}'


def _number(x):
    return np.nan if x in ('', None) else float(x)


def _style(ax):
    ax.spines[['top', 'right']].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis='y', alpha=.17)


def save(fig, folder, name):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    # Remove figure headings. Multi-panel identifiers remain as small labels
    # inside the axes, so the maps are still interpretable.
    if fig._suptitle is not None:fig._suptitle.remove();fig._suptitle=None
    for ax in fig.axes:
        title=ax.get_title();ax.set_title('')
        if title and title!='Current formulation':
            ax.text(.025,.97,title,transform=ax.transAxes,ha='left',va='top',fontsize=8,
                    bbox=dict(facecolor='white',edgecolor='none',alpha=.85,pad=2))
    # Save to temporary siblings and replace completed files, avoiding partially
    # written images if the viewer refreshes during a replot.
    import matplotlib.pyplot as plt
    try:
        for ext in ('png', 'pdf'):
            path = folder / f'{name}.{ext}'
            tmp = folder / f'.{name}.tmp.{ext}'
            fig.savefig(tmp, dpi=220, bbox_inches='tight', facecolor='white')
            tmp.replace(path)
    finally:
        plt.close(fig)


def render(folder, kind, v, groups):
    # Preserve the shared runner's aggregation and original table schema.
    from scripts.seagrass_runner import aggregate_threshold, probability
    folder = Path(folder)
    aggregate, probrows = [], []
    for g in groups:
        for mi, metric in enumerate(METRICS):
            lo, hi = probability(g['results'][..., mi])
            for ix in np.ndindex(lo.shape):
                x = g['xs'][ix[-1]]
                y = g['ys'][ix[0]] if g['kind'] == 'map' else None
                probrows.append(dict(kind=g['kind'], focal=g['key'], context=g['context'],
                                     formulation=g['form'], metric=metric, x=x,
                                     y_axis=g.get('ykey', ''), y=y, lower=lo[ix], upper=hi[ix]))
            if g['kind'] == 'curve':
                for direction in (-1, 1):
                    a = aggregate_threshold(g['thresholds'], metric, direction)
                    aggregate.append(dict(focal=g['key'], context=g['context'], formulation=g['form'],
                                          metric=metric, direction=direction, **a))
    for name, rows in (('threshold_summary.csv', aggregate), ('probability_bounds.csv', probrows)):
        if rows:
            with (folder / name).open('w', newline='', encoding='utf-8') as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    if kind!='seagrass_interactions':
        plot_tables(folder, v, aggregate, probrows)


def _threshold_panel(ax, v, key, contexts, lookup, direction):
    from matplotlib.patches import Rectangle
    for mi, metric in enumerate(METRICS):
        rows = [lookup[c, metric, direction] for c in contexts]
        med, lo, hi = (np.array([_number(r[k]) for r in rows]) for k in ('median', 'q10', 'q90'))
        valid = np.isfinite(med) & np.isfinite(lo) & np.isfinite(hi)
        color = COLORS[mi]
        if len(contexts) == 1:
            # A single conditioning value has a distribution, not a curve.
            y = 1-mi
            if valid[0]:
                ax.add_patch(Rectangle((lo[0], y-.14), hi[0]-lo[0], .28,
                                       facecolor=color, alpha=.28, edgecolor=color, lw=1.5))
                ax.plot(med[0], y, marker=MARKERS[mi], color=color, ms=7, zorder=4)
                ax.annotate(f'{med[0]:.4g}  ({rows[0]["n_single"]}/{rows[0]["n_total"]})',
                            (med[0], y), xytext=(0, 12), textcoords='offset points', ha='center', color=color, fontsize=9)
            else:
                ax.text(.5, y, 'No resolved threshold', transform=ax.get_yaxis_transform(), ha='center', va='center', color=color)
            ax.set(yticks=[0, 1], yticklabels=LABELS[::-1], ylim=(-.55, 1.55), xlabel=axis_label(key))
            ax.autoscale_view(scaley=False)
            if key == 'K_z': ax.set_xscale('log')
        else:
            x = np.asarray(contexts, dtype=float)
            # Linear interpolation only between adjacent resolved grid points;
            # NaNs break the ribbon and line. No smoothing across missing results.
            ax.fill_between(x, lo, hi, where=valid, color=color, alpha=.22)
            ax.plot(x, np.where(valid, med, np.nan), STYLES[mi], color=color,
                    lw=2.1, marker=MARKERS[mi], ms=3.5, label=LABELS[mi], zorder=3+mi)
            adjacent = np.r_[False, valid[:-1]] | np.r_[valid[1:], False]
            isolated = valid & ~adjacent
            if isolated.any():
                ax.errorbar(x[isolated], med[isolated], yerr=[med[isolated]-lo[isolated], hi[isolated]-med[isolated]],
                            fmt='none', ecolor=color, capsize=3, alpha=.85)
            if not valid.any():
                ax.text(.03, .94-mi*.08, f'{LABELS[mi]}: no resolved threshold', transform=ax.transAxes, va='top', color=color, fontsize=9)
            ax.set(xlabel=axis_label(v['context_axis']), ylabel='Critical ' + axis_label(key))
            if key == 'K_z': ax.set_yscale('log')
            if v['context_axis'] == 'K_z': ax.set_xscale('log')
            ax.legend(frameon=False, loc='best')
    ax.set_title(('Loss' if direction == -1 else 'Gain') + ' as the parameter increases\nMedian and 10–90% range')
    _style(ax)
    if len(contexts) == 1: ax.grid(axis='x', alpha=.17); ax.grid(axis='y', visible=False)


def _coverage(ax, v, contexts, lookup):
    from matplotlib.patches import Patch
    from matplotlib.ticker import PercentFormatter
    n = len(contexts)
    for mi, metric in enumerate(METRICS):
        data = []
        for c in contexts:
            a, b = lookup[c, metric, -1], lookup[c, metric, 1]
            counts = [int(a['n_single']), int(b['n_single'])] + [int(a['n_'+s]) for s in ('all_yes','all_no','multiple','unresolved')]
            total = int(a['n_total'])
            if sum(counts) != total: raise ValueError('Threshold outcome counts do not sum to ensemble size')
            data.append(np.asarray(counts, dtype=float)/total)
        x = np.arange(n) + (-.19 if mi == 0 else .19)
        bottom = np.zeros(n)
        for j, color in enumerate(STATUS_COLORS):
            height = np.asarray(data)[:, j]
            ax.bar(x, height, bottom=bottom, color=color, width=.34,
                   edgecolor=COLORS[mi], linewidth=.5, hatch='' if mi == 0 else '//')
            bottom += height
    ax.set(ylim=(0,1.04), xticks=np.arange(n),
           xticklabels=['Fixed' if c is None else f'{c:g}' for c in contexts],
           ylabel='Ensemble fraction', title='Threshold coverage | left = invasion, right = persistence (hatched)')
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    if n > 1: ax.set_xlabel(axis_label(v['context_axis']))
    if n > 10: ax.tick_params(axis='x', labelrotation=45)
    ax.legend(handles=[Patch(facecolor=c, label=s) for c,s in zip(STATUS_COLORS, STATUS_LABELS)],
              loc='upper center', bbox_to_anchor=(.5,-.32 if n>10 else -.24), ncol=3, frameon=False, fontsize=8)
    _style(ax)


def _threshold_figure(plt, folder, v, key, form, rows, suffix):
    contexts = sorted({_context(r) for r in rows}, key=lambda c: -np.inf if c is None else c)
    lookup = {(_context(r), r['metric'], int(r['direction'])):r for r in rows}
    directions = [d for d in (-1,1) if any(int(r['direction']) == d and int(r['n_single']) for r in rows)]
    ncol = max(1, len(directions))
    fig = plt.figure(figsize=(max(8, 5.9*ncol, min(15, .42*len(contexts)+4)), 7.3), layout='constrained')
    gs = fig.add_gridspec(2, ncol, height_ratios=(2.0, 1.15))
    fig.suptitle(f'{axis_label(key)} | Invasion and persistence\n{form} · {"comparison across fixed conditions" if len(contexts)>1 else _context_title(v,contexts[0])}', fontweight='bold', fontsize=13)
    if directions:
        for i, d in enumerate(directions): _threshold_panel(fig.add_subplot(gs[0,i]),v,key,contexts,lookup,d)
    else:
        ax=fig.add_subplot(gs[0,:]); ax.axis('off')
        ax.text(.5,.57,'No resolved single threshold within the tested range',transform=ax.transAxes,ha='center',fontsize=14,fontweight='bold')
        ax.text(.5,.39,'See the coverage below for always-yes, always-no, multiple or unresolved outcomes.',transform=ax.transAxes,ha='center',fontsize=10)
    _coverage(fig.add_subplot(gs[1,:]),v,contexts,lookup)
    save(fig,folder,'threshold_'+key+suffix)


def _probability_figure(plt, folder, v, key, c, rows, index):
    from matplotlib.ticker import PercentFormatter
    forms=list(dict.fromkeys(r['formulation'] for r in rows)); nc=min(3,len(forms)); nr=(len(forms)+nc-1)//nc
    fig,axs=plt.subplots(nr,nc,figsize=(max(8,4.7*nc),3.7*nr+.5),sharey=True,squeeze=False,layout='constrained')
    for ax,form in zip(axs.flat,forms):
        for mi,metric in enumerate(METRICS):
            rr=sorted((r for r in rows if r['formulation']==form and r['metric']==metric),key=lambda r:float(r['x']))
            x,lo,hi=(np.asarray([float(r[k]) for r in rr]) for k in ('x','lower','upper'))
            ax.fill_between(x,lo,hi,color=COLORS[mi],alpha=.22)
            ax.plot(x,lo,STYLES[mi],color=COLORS[mi],lw=2.1,marker=MARKERS[mi],ms=3,label=LABELS[mi],zorder=3+mi)
        ax.set(xlabel=axis_label(key),ylim=(-.025,1.025),title=form)
        ax.yaxis.set_major_formatter(PercentFormatter(1));_style(ax)
        if key=='K_z':ax.set_xscale('log')
        ax.legend(frameon=False,loc='best')
    for ax in list(axs.flat)[len(forms):]:ax.set_visible(False)
    for ax in axs[:,0]:ax.set_ylabel('Ensemble fraction')
    fig.suptitle(f'{_context_title(v,c)}\nInvasion and persistence | shading = unresolved-case bounds',fontweight='bold')
    save(fig,folder,f'probability_{key}_{index+1:02d}')


def _robustness_figure(plt,folder,v,rows,index):
    from matplotlib.colors import Normalize
    from matplotlib.ticker import PercentFormatter
    key,ykey,c=rows[0]['focal'],rows[0]['y_axis'],_context(rows[0])
    xs=sorted({float(r['x']) for r in rows});ys=sorted({float(r['y']) for r in rows})
    fig,axs=plt.subplots(2,2,figsize=(10,7.8),sharex=True,sharey=True,layout='constrained')
    for mi,metric in enumerate(METRICS):
        lookup={(float(r['x']),float(r['y'])):r for r in rows if r['metric']==metric}
        lo=np.array([[float(lookup[x,y]['lower']) for x in xs] for y in ys]);hi=np.array([[float(lookup[x,y]['upper']) for x in xs] for y in ys])
        for ri,data in enumerate((lo,hi-lo)):
            ax=axs[ri,mi];im=ax.pcolormesh(xs,ys,data,shading='auto',cmap='viridis' if ri==0 else 'magma',norm=Normalize(0,1))
            ax.set_title(LABELS[mi]+(' | detected yes' if ri==0 else ' | unresolved'))
            if ri:ax.set_xlabel(axis_label(key))
            if mi==0:ax.set_ylabel(axis_label(ykey))
            if mi==1:fig.colorbar(im,ax=axs[ri,:],format=PercentFormatter(1),label='Ensemble fraction')
    fig.suptitle(f'Interaction robustness | {_context_title(v,c)}\n{rows[0]["formulation"]}',fontweight='bold')
    save(fig,folder,f'robustness_{index+1:02d}')


def plot_tables(folder,v,aggregate,probrows):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    folder=Path(folder)/'figures';folder.mkdir(parents=True,exist_ok=True)
    thresholds,curves,maps=defaultdict(list),defaultdict(list),defaultdict(list)
    for r in aggregate:thresholds[r['focal'],r['formulation']].append(r)
    for r in probrows:
        key,c,form=r['focal'],_context(r),r['formulation']
        if r['kind']=='curve':curves[key,c].append(r)
        elif r['kind']=='map':maps[key,c,form,r['y_axis']].append(r)
    if str(v.get('probability_curves',True)).lower() in ('true','1','yes'):
        for key in dict.fromkeys(k for k,c in curves):
            contexts=sorted((c for k,c in curves if k==key),key=lambda c:-np.inf if c is None else c)
            for i,c in enumerate(contexts):_probability_figure(plt,folder,v,key,c,curves[key,c],i)
    for i,rows in enumerate(maps.values()):_robustness_figure(plt,folder,v,rows,i)


def replot(folder):
    """Rebuild figures from saved tables, without running any equilibrium solver."""
    folder=Path(folder)
    config=json.loads((folder/'config.json').read_text(encoding='utf-8-sig'))
    v=config['parameters']
    if config.get('analysis_id')=='seagrass_interactions':
        from scripts.seagrass_interaction_maps import render as render_maps
        return render_maps(folder,v)
    def read(name):
        with (folder/name).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
    plot_tables(folder,v,read('threshold_summary.csv'),read('probability_bounds.csv'))
    from scripts.seagrass_paired import render as render_paired
    render_paired(folder,v)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description='Regenerate seagrass plots from saved result tables.')
    parser.add_argument('folder',type=Path)
    replot(parser.parse_args().folder)
