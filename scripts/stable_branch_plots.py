"""Nutrient diagnostics on connected stable equilibrium segments."""
from dataclasses import dataclass, field, replace
from itertools import groupby
import numpy as np
from matplotlib.lines import Line2D

from model.loop_analysis import LOOPS, DON_LOOPS, DON_CYCLES, ORDERS, analyse
from model.shared_eqn import jacobian
from scripts.continuation_fluxes import NAMES, SHADE_COLORS, evaluate_fluxes, panel_spec
from scripts.continuation_plots import STATE_COLORS, VARIABLE_COLORS, EVENT_STYLES, plt, save
from scripts.loop_analysis_plots import LOOP_COLORS, normalized_gains, scale_if_needed, split_modes

BRANCH_STYLES = ('-', '--', ':', '-.')

@dataclass
class Segment:
    face: str
    rows: list
    events: list = field(default_factory=lambda: [None, None])


def _boundary_event(path, endpoint, direction, events):
    """Match the local continuation step in both parameter and biomass space."""
    row = path[endpoint]
    face = row['community']
    keys = 'MSPD' if 'D' in row else 'MSP'
    state = lambda r: np.array([float(r[k]) for k in keys])
    neighbor = endpoint + direction
    bracket = 0 <= neighbor < len(path)
    if bracket:
        while (path[neighbor]['stability']=='nonhyperbolic'
               and 0 <= neighbor+direction < len(path)):
            neighbor += direction
    if not bracket:
        neighbor = endpoint - direction
    if not 0 <= neighbor < len(path):
        return None
    other = path[neighbor]
    dx = other['x'] - row['x']
    delta = state(other) - state(row)
    candidates = []
    for i, e in enumerate(events):
        faces = [e['community']]
        if e['kind'] == 'invasion':
            faces.append(''.join(c for c in 'MSP' if c in e['community'] or c == e['invader']))
        if face not in faces:
            continue
        offset = e['x'] - row['x']
        # A fold can turn just outside the parameter interval of adjacent
        # samples. A species-presence endpoint is already close to the event.
        if e['kind'] == 'fold' and bracket:
            if abs(offset) > 2*abs(dx)+1e-7*max(1.,abs(row['x'])):
                continue
            fraction = np.clip(offset/dx if dx else 0., 0, 1)
        else:
            fraction = offset/dx if dx else 0.
            if abs(dx)<1e-15 and abs(offset)>1e-10:
                continue
            margin = 1e-7*max(1.,abs(row['x'])) if other['stability']=='nonhyperbolic' else 1e-12
            if bracket and not (min(0.,dx)-margin <= offset <= max(0.,dx)+margin):
                continue
            if not bracket and abs(offset)>max(1e-6*max(1.,abs(row['x'])), .2*abs(dx)):
                continue
        err = abs(state(e)-state(row)-fraction*delta)
        scale = .00001*(1+abs(state(row))) + (.8 if bracket else .25)*abs(delta)
        mismatch = max(err/scale)
        if mismatch <= 1:
            candidates.append((mismatch,abs(offset),i))
    return min(candidates)[2] if candidates else None


def stable_tracks(paths, events):
    """Join stable arms only at the same corrected invasion event."""
    segments = []
    for path in paths:
        for stable, group in groupby(range(len(path)), lambda i: path[i]['stability']=='stable'):
            indices = list(group)
            if not stable:
                continue
            if path[indices[0]]['x'] > path[indices[-1]]['x']:
                indices.reverse()
            direction = 1 if len(indices)==1 or indices[-1]>indices[0] else -1
            rows = [path[i] for i in indices]
            ends = [_boundary_event(path,i,step,events) for i,step in
                    ((indices[0],-direction),(indices[-1],direction))]
            for side,event_id in enumerate(ends):
                if event_id is None:
                    continue
                event = dict(events[event_id], community=rows[0]['community'])
                # Replace a nearly coincident sample, but never reverse the
                # order of the segment to reach an unrelated candidate.
                idx = 0 if side==0 else -1
                if abs(event['x']-rows[idx]['x']) <= 1e-7*max(1.,abs(event['x'])):
                    rows[idx] = event
                elif (side==0 and event['x']<rows[0]['x']) or (side==1 and event['x']>rows[-1]['x']):
                    if side==0:
                        rows.insert(0,event)
                    else:
                        rows.append(event)
                else:
                    ends[side] = None
            segments.append(Segment(rows[0]['community'], rows, ends))
    ordered = sorted(segments,key=lambda s:(s.rows[0]['x'], -s.rows[0]['S'], s.face))
    tracks = []
    for seg in ordered:
        start = seg.events[0]
        previous = [t for t in tracks if start is not None and t[-1].events[1]==start
                    and t[-1].face!=seg.face and events[start]['kind']=='invasion']
        if len(previous)==1:
            previous[0].append(seg)
        else:
            tracks.append([seg])
    return tracks


def _values(seg, base):
    previous = None
    for row in seg.rows:
        p = replace(base,N_wc=row['x'])
        state = np.array([row[k] for k in ('MSPD' if p.tau_D else 'MSP')])
        row['flux'] = {k:v[:,0] for k,v in evaluate_fluxes(state[:3],p,row.get('D',0.)).items()}
        gain,eig,mu = analyse(jacobian(state,p), previous)
        row.update(gains=gain, eig=eig, mu=mu, lead=int(np.lexsort((-eig.imag,-eig.real))[0]))
        previous = eig


def annotate_states(header, axes, tracks, selected, events, axis):
    """Use the same community intervals and event guides on every figure."""
    header.set_ylim(-.5,len(selected)-.5 if selected else .5)
    header.axis('off')
    marked = set()
    for lane,idx in enumerate(selected):
        if len(selected)>1:
            header.text(-.012,lane,f'B{idx+1}',transform=header.get_yaxis_transform(),
                        ha='right',va='center',fontsize=8)
        for seg in tracks[idx]:
            a,b = seg.rows[0]['x'],seg.rows[-1]['x']
            color = STATE_COLORS[seg.face]
            header.annotate('',(b,lane),(a,lane),arrowprops=dict(
                arrowstyle='<->' if b-a>.045*(axis.high-axis.low) else '|-|',
                color=color,lw=.8,ls=BRANCH_STYLES[idx%len(BRANCH_STYLES)],
                mutation_scale=7,shrinkA=0,shrinkB=0))
            header.text((a+b)/2,lane,seg.face,ha='center',va='center',color=color,
                        fontsize=8,bbox=dict(facecolor='white',edgecolor='none',pad=.5))
            marked.update(i for i in seg.events if i is not None)
    event_handles = {}
    from scripts.bifurcation_classification import LABELS, COLORS
    for i in sorted(marked):
        e=events[i]
        ls,_,color,label = EVENT_STYLES[e['kind']]
        category=e.get('classification')
        if e.get('classification_status')=='verified' and category in LABELS:
            color,label=COLORS[category],LABELS[category]
        if category != 'transcritical_forward':
            event_handles[label]=Line2D([],[],ls=ls,color=color,lw=.9,label=label)
        for ax in axes:
            ax.axvline(e['x'],ls=ls,color=color,lw=.85,alpha=.72,zorder=1)
    return event_handles


def render(data, base, axis, folder, checkpoint=lambda _:None):
    base = replace(base,H=data['H'])
    events = data.get('events',[])
    # Plot annotations and diagnostic arrays belong to these copies only.
    tracks = stable_tracks([[dict(r) for r in path] for path in data['paths']], events)
    for track in tracks:
        for seg in track:
            _values(seg,base)
    styles = BRANCH_STYLES
    producers = [VARIABLE_COLORS[k] for k in ('M','S','P_area')]
    loop_names = DON_LOOPS if base.tau_D else LOOPS
    orders = np.array([len(c) for c in DON_CYCLES]) if base.tau_D else ORDERS
    loop_colors = LOOP_COLORS + tuple(plt.get_cmap('tab20').colors)
    output = []

    def line(ax, rows, values, color, label, track):
        ax.plot([r['x'] for r in rows],values,color=color,label=label,
                ls=styles[track%len(styles)],lw=1.55,marker='.' if len(rows)==1 else None)

    def finish(fig, axes, name, selected):
        # One strip per coexisting trajectory, using the same order and line
        # conventions throughout. Event marks are restricted to its endpoints.
        strips = axes[0].get_subplotspec().get_gridspec()
        header = fig.add_subplot(strips[0],sharex=axes[0])
        event_handles = annotate_states(header, axes, tracks, selected, events, axis)
        for ax in axes:
            ax.set_xlim(axis.low,axis.high)
            ax.grid(axis='y',alpha=.15)
            handles, labels = ax.get_legend_handles_labels()
            unique = dict(zip(labels,handles))
            if unique:
                ax.legend(unique.values(),unique.keys(),loc='upper left',bbox_to_anchor=(1.01,1),
                          frameon=False,fontsize=8,ncol=2 if len(unique)>10 else 1)
        for ax in axes[:-1]:
            ax.tick_params(labelbottom=False)
        axes[-1].set_xlabel(r'Total nitrogen inventory $N_{wc}$ (mmol N m$^{-2}$)')
        handles = ([Line2D([],[],color='.25',ls=styles[i%len(styles)],label=f'Branch {i+1}')
                    for i in selected] if len(tracks)>1 else [])
        handles.extend(event_handles.values())
        if handles:
            fig.legend(handles=handles,loc='outside lower center',ncol=min(5,len(handles)),frameon=False,fontsize=8)
        stem=f'stable_{name}_N_wc_H{base.H:g}'
        save(fig,folder,stem)
        output.append(stem)

    def canvas(n, ntracks):
        fig=plt.figure(figsize=(9,1.48*n+.83+.16*ntracks),layout='constrained')
        gs=fig.add_gridspec(n+1,1,height_ratios=[.12*max(1,ntracks)]+[1]*n)
        axes=[]
        for i in range(n):
            axes.append(fig.add_subplot(gs[i+1],sharex=axes[0] if axes else None))
        return fig,axes

    all_tracks=list(range(len(tracks)))
    families = ('biomass','area_fluxes','per_capita_rates','resource_limitations','leea','experienced_light')
    for family in families:
        checkpoint(f'Plotting stable {family} at H={base.H:g} m')
        fig,axes=canvas(1 if family=='experienced_light' else 3,len(tracks))
        for j,ax in enumerate(axes):
            if family=='leea':
                ax.set_ylabel(('Ecological feedback strength','Equilibrium stability','Feedback influence on stability')[j]+'\n(d$^{-1}$)')
            elif family=='experienced_light':
                ax.set_ylabel('Experienced light\n($\\mu$mol photons m$^{-2}$ s$^{-1}$)')
            else:
                unit={'biomass':'mmol N m$^{-2}$','area_fluxes':'mmol N m$^{-2}$ d$^{-1}$',
                      'per_capita_rates':'d$^{-1}$','resource_limitations':'factor'}[family]
                ax.set_ylabel(f'{NAMES[j]}\n({unit})')
            for idx,track in enumerate(tracks):
                for seg in track:
                    rows=seg.rows
                    if family=='leea':
                        if j==1:
                            eig=np.sort([r['eig'].real for r in rows],axis=1)[:,::-1]
                            for k,col in enumerate(('#202020','#7774ac','#b8813b','#4a8891')[:eig.shape[1]]):
                                line(ax,rows,eig[:,k],col,f'Re($\\lambda_{k+1}$)',idx)
                            imag=np.max(np.abs([r['eig'].imag for r in rows]),axis=1)
                            if np.any(imag>1e-9):
                                line(ax,rows,np.where(imag>1e-9,imag,np.nan),'#888888',
                                     'Max |Im($\\lambda$)|',idx)
                        else:
                            for piece in (split_modes(rows) if j==2 else [rows]):
                                values=(np.array([r['mu'][r['lead']].real for r in piece]) if j==2
                                        else normalized_gains([r['gains'] for r in piece],orders))
                                for k,name in enumerate(loop_names):
                                    if np.any(abs(values[:,k])>1e-12):
                                        line(ax,piece,values[:,k],loop_colors[k],name,idx)
                    elif family=='experienced_light':
                        for k in range(3):
                            line(ax,rows,[r['flux']['I'][k] for r in rows],producers[k],NAMES[k],idx)
                    elif family=='biomass':
                        line(ax,rows,[r['flux']['biomass_area'][j] for r in rows],producers[j],'_nolegend_',idx)
                    else:
                        panel={'area_fluxes':0,'per_capita_rates':1,'resource_limitations':2}[family]
                        for key,label,color in panel_spec(j,panel):
                            line(ax,rows,[r['flux'][key][j] for r in rows],color,label,idx)
            if family=='leea':
                scale_if_needed(ax,[np.asarray(series.get_ydata()) for series in ax.lines])
                ax.axhline(0., color='.35', lw=.85, ls='--', zorder=1.5)
                if j == 2:
                    for label, offset, align in [('Destabilising', 3, 'bottom'), ('Stabilising', -3, 'top')]:
                        ax.annotate(label, (.985, 0), xycoords=ax.get_yaxis_transform(),
                                    xytext=(0, offset), textcoords='offset points', ha='right',
                                    va=align, fontsize=8, fontstyle='italic')
        finish(fig,axes,family,all_tracks)

    # Each coexisting branch needs its own stack to keep the additive areas
    # readable. Split all water-column contributions at the P midpoint.
    fig,axes=canvas(max(1,len(tracks)),len(tracks))
    for idx,track in enumerate(tracks):
        ax=axes[idx]
        for seg in track:
            rows=seg.rows
            x=np.array([r['x'] for r in rows])
            total=np.zeros(len(rows))
            def layer(key, fraction, color, label):
                nonlocal total
                thick=np.array([r['flux'].get(key,(0,0,0))[1] for r in rows])*fraction
                if np.any(thick):
                    ax.fill_between(x,total,total+thick,color=color,alpha=.38,label=label,lw=0)
                total=total+thick
            for half in range(2):
                layer('atten_water',.5,SHADE_COLORS[0],'Water')
                layer('atten_phyto',.5,SHADE_COLORS[1],'Phytoplankton')
                layer('atten_detritus',.5,'#94735e','Organic N')
                if half==0:
                    line(ax,rows,total,producers[2],'P depth',idx)
            layer('atten_macro',.5,SHADE_COLORS[2],'Macroalgae')
            line(ax,rows,total,producers[0],'M depth',idx)
            layer('atten_macro',.5,SHADE_COLORS[2],'Macroalgae')
            layer('atten_seagrass',1.,SHADE_COLORS[3],'Eelgrass')
            line(ax,rows,total,producers[1],'S depth',idx)
        ax.set_ylabel('Optical depth' if len(tracks)==1 else f'Branch {idx+1}\nOptical depth')
    ceiling=max(ax.get_ylim()[1] for ax in axes)
    for ax in axes:
        ax.set_ylim(0,ceiling)
    finish(fig,axes,'optical_depth',all_tracks)
    return dict(figures=output, tracks=[[dict(community=s.face,low=s.rows[0]['x'],high=s.rows[-1]['x'])
                                       for s in track] for track in tracks])
