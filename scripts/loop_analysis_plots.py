"""Community/stability-separated LEEA figures and CSV replotting. No equilibrium solves."""
import csv
import json
from collections import defaultdict
from pathlib import Path
import numpy as np
from model.loop_analysis import LOOPS, ORDERS, DON_LOOPS, DON_CYCLES

LOOP_COLORS = ('#d58b32','#278360','#3c72bf','#a23e70','#7c58ac','#429a97')
ZERO_TOL = 1e-12  # display-only threshold, in d^-1


def normalized_gains(gains, orders=ORDERS):
    """Signed geometric mean of link gains, not a change to the LEEA calculation."""
    gains = np.asarray(gains, dtype=float)
    return np.sign(gains) * np.abs(gains)**(1.0 / orders)


def state_segments(paths, community='All'):
    """Split original sampled paths at every change of community or stability."""
    groups = defaultdict(list)
    for path in paths:
        part = []
        key = None
        for row in path:
            new = (row['community'], row['stability'])
            if new != key and part:
                groups[key].append(part); part = []
            key = new
            if community == 'All' or row['community'] == community:
                part.append(row)
        if part:
            groups[key].append(part)
    return dict(groups)


def mode_key(row):
    """Identify a leading invasion mode even when nearest-eigenvalue tracking swaps labels."""
    z = row['eig'][row['lead']]
    for j, species in enumerate('MSP'):
        if species not in row['community'] and np.isclose(z, row['gains'][j], atol=1e-10, rtol=1e-7):
            # At exact ties the mode attribution is not unique; LEEA handles repeated roots.
            return ('invasion', species)
    # On a boundary, resident modes cannot be mistaken for absent-species invasion.
    return ('resident',) if row['community'] != 'MSP' else ('mode', row['lead'])


def split_modes(path):
    start = 0
    for i in range(1,len(path)):
        if mode_key(path[i]) != mode_key(path[i-1]):
            yield path[start:i]; start = i
    if path:
        yield path[start:]


def local_limits(paths, lo, hi):
    """Zoom narrow state ranges, using the full run limits for broad ranges."""
    x = [r['x'] for path in paths for r in path]
    if not x or max(x)-min(x) >= .7*(hi-lo):
        return lo,hi
    pad = max(.035*(max(x)-min(x)),.001*(hi-lo))
    return max(lo,min(x)-pad),min(hi,max(x)+pad)


def line(ax, path, vals, **kwargs):
    """Line only, without point markers. NaNs naturally break the line."""
    if len(path) >= 2:
        ax.plot([r['x'] for r in path], np.asarray(vals, float), lw=kwargs.pop('lw', 1.65), **kwargs)


def active_loops(arrays):
    """Hide curves that are zero (within display tolerance) everywhere finite."""
    if not arrays:
        return []
    a = np.concatenate(arrays, axis=0)
    return [j for j in range(a.shape[1]) if np.any(np.isfinite(a[:,j]) & (np.abs(a[:,j]) > ZERO_TOL))]


def scale_if_needed(ax, arrays):
    """Make small rates readable when decades of magnitude coexist, without losing signs."""
    if not arrays:
        return False
    a = np.abs(np.concatenate([np.ravel(v) for v in arrays]))
    a = a[np.isfinite(a) & (a > ZERO_TOL)]
    if len(a) and a.max() > .1 and a.max()/max(np.percentile(a, 10), ZERO_TOL) > 100:
        ax.set_yscale('symlog', linthresh=.01, linscale=1.0)
        return True
    return False


def plot_state(folder, segments, H, lo, hi, state, stability, axis=None):
    from scripts.continuation_plots import save
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    folder = Path(folder)
    lo,hi = local_limits(segments,lo,hi)
    modes = len(segments[0][0]['eig']) if segments else 3
    loops = DON_LOOPS if modes == 4 else LOOPS
    orders = np.array([len(c) for c in DON_CYCLES]) if modes == 4 else ORDERS
    loop_colors = LOOP_COLORS + tuple(plt.get_cmap('tab20').colors)
    gains = [normalized_gains([r['gains'] for r in path], orders) for path in segments]
    # Rank by real part rather than colour-switching at eigenmode crossings.
    eigs = [np.sort(np.array([r['eig'].real for r in path]),axis=1)[:,::-1] for path in segments]
    imag = [np.max(np.abs(np.array([r['eig'].imag for r in path])),axis=1) for path in segments]
    influence_paths = [piece for path in segments for piece in split_modes(path)]
    mus = [np.array([r['mu'][r['lead']].real for r in path]) for path in influence_paths]
    active_gain = active_loops(gains)
    active_mu = active_loops(mus)
    singleton_count = sum(len(p)==1 for p in segments)
    exchanges = len(influence_paths)-len(segments)
    xlabel = r'Total nitrogen inventory $N_{wc}$' + '\n' + r'(mmol N m$^{-2}$)'
    if axis is not None:
        from scripts.continuation_plots import axis_label
        xlabel = axis_label(axis, multiline=True)
    subtitle = f'H = {H:g} m | {state} | {stability.upper()}'
    note = f'{sum(map(len,segments))} sampled equilibria | {len(segments)} sampled segment(s)'
    if exchanges:
        note += f' | {exchanges} leading-mode switch(es)'
    if singleton_count:
        note += f' | {singleton_count} isolated sample(s); no point markers'

    styles = {}
    ranges = [(min(r['x'] for r in path), max(r['x'] for r in path)) for path in segments]
    overlap = any(max(a,c) <= min(b,d) for i,(a,b) in enumerate(ranges) for c,d in ranges[i+1:])
    if overlap:
        dash = ('-', '--', ':', '-.')
        for k,path in enumerate(segments): styles[id(path)] = dash[k%len(dash)]
        # Influence subsegments inherit the style of their original segment.
        for piece in influence_paths:
            for path in segments:
                if any(piece[0] is r for r in path):
                    styles[id(piece)] = styles[id(path)]; break

    def loop_handles(ids):
        return [Line2D([],[],color=loop_colors[j],lw=1.65,label=f'L{j+1}: {loops[j]}') for j in ids]

    def panel(ax, kind):
        handles = []
        if kind == 0:
            for path, z in zip(segments, gains):
                for j in active_gain:
                    line(ax,path,z[:,j],color=loop_colors[j],ls=styles.get(id(path),'-'))
            signed_log = scale_if_needed(ax, [z[:,active_gain] for z in gains] if active_gain else [])
            ax.set_title('a) Normalised loop gains' + (' (signed log scale)' if signed_log else ''),loc='left',fontsize=11)
            ax.set_ylabel(r'$\mathrm{sign}(L_j)|L_j|^{1/n_j}$' + '\n' + r'(d$^{-1}$)')
            handles = loop_handles(active_gain)
        elif kind == 1:
            colors = ('#202020','#7774ac','#b8813b')
            names = ('Largest real part (stability)','Middle real part','Smallest real part')
            if modes == 4:
                colors = ('#202020','#7774ac','#b8813b','#4a8891')
                names = ('Largest real part (stability)','Second real part','Third real part','Smallest real part')
            for path,z in zip(segments,eigs):
                for j,c in enumerate(colors):
                    line(ax,path,z[:,j],color=c,lw=2.2 if j==0 else 1.15,ls=styles.get(id(path),'-'))
            handles = [Line2D([],[],color=c,lw=2.2 if j==0 else 1.15,label=names[j]) for j,c in enumerate(colors)] if segments else []
            has_imag = any(np.any(a>1e-9) for a in imag)
            if has_imag:
                for path,a in zip(segments,imag):
                    line(ax,path,np.where(a>1e-9,a,np.nan),color='#777777',ls='--',lw=1.)
                handles.append(Line2D([],[],color='#777777',ls='--',label='Max |imaginary part|'))
            signed_log = scale_if_needed(ax,eigs+(imag if has_imag else []))
            ax.set_title('b) Eigenvalues' + (' (signed log scale)' if signed_log else ''),loc='left',fontsize=11)
            ax.set_ylabel(r'$\lambda$ (d$^{-1}$)')
        else:
            for path,z in zip(influence_paths,mus):
                for j in active_mu:
                    line(ax,path,z[:,j],color=loop_colors[j],ls=styles.get(id(path),'-'))
            handles = loop_handles(active_mu)
            signed_log = scale_if_needed(ax,[z[:,active_mu] for z in mus] if active_mu else [])
            ax.set_title('c) Loop influence on the leading eigenvalue' + (' (signed log scale)' if signed_log else ''),loc='left',fontsize=11)
            ax.set_ylabel(r'Re($L_j\,\partial\lambda/\partial L_j$)' + '\n' + r'(d$^{-1}$)')
        ax.axhline(0,color='.55',lw=.7,zorder=0)
        ax.grid(axis='y',alpha=.15); ax.set_xlim(lo,hi)
        if handles:
            ax.legend(handles=handles,ncol=min(3,len(handles)),fontsize=8,loc='best',frameon=False)
        if not segments:
            ax.text(.5,.5,'No sampled equilibrium',transform=ax.transAxes,ha='center')
        elif kind in (0,2) and not handles:
            ax.text(.5,.5,'No finite nonzero loop values to display',transform=ax.transAxes,ha='center')
        elif not any(len(p)>1 for p in (influence_paths if kind==2 else segments)):
            # No curve can be drawn from one point; show exact sampled values as text.
            a = gains if kind==0 else eigs if kind==1 else mus
            ids = active_gain if kind==0 else range(modes) if kind==1 else active_mu
            names = [f'L{j+1}' if kind!=1 else f'λ{j+1}' for j in ids]
            vals = []
            pp = influence_paths if kind==2 else segments
            for path,z in list(zip(pp,a))[:4]:
                vals.append(f"{axis.name if axis else 'N_wc'}={path[0]['x']:.4g}: " + ' | '.join(f'{name}: {z[0,j]:+.4g}' for name,j in zip(names,ids)))
            if len(pp)>4: vals.append('Additional isolated values in CSV')
            ax.text(.5,.53,'Isolated samples; no line\n'+'\n'.join(vals),transform=ax.transAxes,ha='center',va='center',fontsize=8,wrap=True)
        if overlap and kind==0:
            ax.text(.99,.02,'Different line styles = overlapping sampled branches',transform=ax.transAxes,ha='right',va='bottom',fontsize=7)

    with plt.rc_context({'font.size':10,'pdf.fonttype':42,'ps.fonttype':42}):
        fig,axes = plt.subplots(3,1,figsize=(10,9),sharex=True,layout='constrained')
        for j,ax in enumerate(axes): panel(ax,j)
        axes[-1].set_xlabel(xlabel)
        fig.suptitle(f'Structural loop analysis | {subtitle}\n{note}',fontsize=12)
        save(fig,folder/'figures',f'loop_analysis_H{H:g}_{state}_{stability}')


def plot(folder, paths, H, lo, hi, community='All', individual=False):
    """One combined three-panel figure per community and stability; old flag ignored."""
    from scripts.continuation_plots import save, STATE_COLORS, STYLES
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    folder=Path(folder)
    groups=state_segments(paths,community)
    for (state,stability),segments in sorted(groups.items()):
        plot_state(folder,segments,H,lo,hi,state,stability)
    # Single biomass overview, not one duplicate biomass figure per state.
    xlabel=r'Total nitrogen inventory $N_{wc}$' + '\n' + r'(mmol N m$^{-2}$)'
    with plt.rc_context({'font.size':10,'pdf.fonttype':42,'ps.fonttype':42}):
        fig,axes=plt.subplots(3,1,figsize=(10,7),sharex=True,layout='constrained')
        for i,ax in enumerate(axes):
            species='MSP'[i]
            for (state,stability),segments in groups.items():
                for path in segments:
                    if species in state:
                        line(ax,path,[r['y'][i]*(H if i==2 else 1) for r in path],
                             color=STATE_COLORS.get(state,'.4'),ls=STYLES.get(stability,'--'))
            ax.set_ylabel(f'{species} (mmol N m$^{{-2}}$)'); ax.set_xlim(lo,hi);ax.grid(axis='y',alpha=.15)
            if not groups: ax.text(.5,.5,'No sampled equilibrium for selected community',transform=ax.transAxes,ha='center')
        states=sorted({state for state,_ in groups})
        classes=sorted({stability for _,stability in groups})
        handles=[Line2D([],[],color=STATE_COLORS.get(c,'.4'),label=c) for c in states if c!='0']
        handles += [Line2D([],[],color='.25',ls=STYLES.get(s,'--'),label=s) for s in classes]
        if handles: axes[0].legend(handles=handles,ncol=4,frameon=False,fontsize=8)
        axes[-1].set_xlabel(xlabel)
        fig.suptitle(f'Equilibrium biomass overview | H = {H:g} m | {community}\nPositive resident biomass; isolated samples in CSV',fontsize=12)
        save(fig,folder/'figures',f'equilibrium_branches_H{H:g}')


def load_paths(file):
    """Restore all previously exported data; keep order and branch IDs."""
    groups = defaultdict(list)
    with Path(file).open(encoding='utf-8-sig',newline='') as stream:
        for r in csv.DictReader(stream):
            modes = 4 if 'eig4_real' in r else 3
            loops = len(DON_LOOPS) if modes == 4 else len(LOOPS)
            eig = np.array([complex(float(r[f'eig{i}_real']),float(r[f'eig{i}_imag'])) for i in range(1,modes+1)])
            mu = np.array([[complex(float(r[f'mu{i}_L{j}_real']),float(r[f'mu{i}_L{j}_imag'])) for j in range(1,loops+1)] for i in range(1,modes+1)])
            groups[int(r['branch'])].append(dict(x=float(r.get('x',r['N_wc'])),branch=int(r['branch']),community=r['community'],stability=r['stability'],
                y=np.array([float(r[k]) for k in ('MSPD' if modes==4 else 'MSP')]),gains=np.array([float(r[f'L{j}']) for j in range(1,loops+1)]),
                eig=eig,mu=mu,lead=int(r['dominant_mode'])-1))
    if not groups: raise ValueError(f'No equilibrium rows in {file}')
    return list(groups.values())


def replot(folder, output=None):
    """Read settings and CSVs from an existing run. No model evaluation."""
    folder = Path(folder)
    summary = json.loads((folder/'summary.json').read_text(encoding='utf-8'))
    settings = summary.get('settings', {})
    files = sorted(folder.glob('loop_analysis_H*.csv'))
    if not files: raise ValueError(f'No structural loop analysis CSVs in {folder}')
    for file in files:
        H = float(file.stem.removeprefix('loop_analysis_H'))
        if 'axes' in summary:
            from model.continuation_config import Axis
            axis = Axis(**summary['axes'][0])
            for (face, stability), segments in state_segments(load_paths(file)).items():
                plot_state(output or folder, segments, H, axis.low, axis.high, face, stability, axis)
            continue
        plot(Path(output) if output is not None else folder,load_paths(file),H,float(settings['x_min']),float(settings['x_max']),settings.get('community','All'))
