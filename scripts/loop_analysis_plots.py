"""Stable-only LEEA figures and CSV replotting. No equilibrium solves."""
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from model.loop_analysis import LOOPS, ORDERS

LOOP_COLORS = ('#d58b32','#278360','#3c72bf','#a23e70','#7c58ac','#429a97')
ZERO_TOL = 1e-12  # display-only threshold, in d^-1


def normalized_gains(gains):
    """Signed geometric mean of link gains, not a change to the LEEA calculation."""
    gains = np.asarray(gains, dtype=float)
    return np.sign(gains) * np.abs(gains)**(1.0 / ORDERS)


def stable_segments(paths, community='All'):
    """Never bridge unstable/marginal samples or different sampled branches."""
    result = []
    for path in paths:
        part = []
        for r in path:
            if r['stability'] == 'stable' and (community == 'All' or r['community'] == community):
                part.append(r)
            elif part:
                result.append(part); part = []
        if part:
            result.append(part)
    return result


def split_modes(path):
    """Leading-mode influence can jump at a mode exchange: don't interpolate across it."""
    start = 0
    for i in range(1, len(path)):
        if path[i]['lead'] != path[i-1]['lead']:
            yield path[start:i]; start = i
    if path:
        yield path[start:]


def line(ax, path, vals, **kwargs):
    """Line only, without point markers. NaNs naturally break the line."""
    if len(path) >= 2:
        ax.plot([r['x'] for r in path], np.asarray(vals, float), lw=kwargs.pop('lw', 1.65), **kwargs)


def active_loops(arrays):
    """Hide curves that are zero (within display tolerance) everywhere finite."""
    if not arrays:
        return []
    a = np.concatenate(arrays, axis=0)
    return [j for j in range(len(LOOPS)) if np.any(np.isfinite(a[:,j]) & (np.abs(a[:,j]) > ZERO_TOL))]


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


def plot(folder, paths, H, lo, hi, community, individual):
    from scripts.continuation_plots import save, VARIABLE_COLORS
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    folder = Path(folder)
    stable = stable_segments(paths, community)
    gains = [normalized_gains([r['gains'] for r in path]) for path in stable]
    # Rank by real part rather than colour-switching at eigenmode crossings.
    eigs = [np.sort(np.array([r['eig'].real for r in path]),axis=1)[:,::-1] for path in stable]
    imag = [np.max(np.abs(np.array([r['eig'].imag for r in path])),axis=1) for path in stable]
    influence_paths = [piece for path in stable for piece in split_modes(path)]
    mus = [np.array([r['mu'][r['lead']].real for r in path]) for path in influence_paths]
    active_gain = active_loops(gains)
    active_mu = active_loops(mus)
    counts = Counter(r['community'] for path in stable for r in path)
    communities = ', '.join(f'{c} ({n})' for c,n in counts.items()) or 'none'
    singleton_count = sum(len(p)==1 for p in stable)
    xlabel = r'Total nitrogen inventory $N_{wc}$ (mmol N m$^{-2}$)'
    subtitle = f'H = {H:g} m | Stable only | {community}'
    note = f'Stable samples: {communities}'
    if singleton_count:
        note += f' | {singleton_count} isolated sample(s) in CSV only'

    def loop_handles(ids):
        return [Line2D([],[],color=LOOP_COLORS[j],lw=1.65,label=f'L{j+1}: {LOOPS[j]}') for j in ids]

    def panel(ax, kind):
        handles = []
        if kind == 0:
            for path, z in zip(stable, gains):
                for j in active_gain:
                    line(ax,path,z[:,j],color=LOOP_COLORS[j])
            signed_log = scale_if_needed(ax, [z[:,active_gain] for z in gains] if active_gain else [])
            ax.set_title('a) Normalised loop gains' + (' (signed log scale)' if signed_log else ''),loc='left',fontsize=11)
            ax.set_ylabel(r'$\mathrm{sign}(L_j)|L_j|^{1/n_j}$ (d$^{-1}$)')
            handles = loop_handles(active_gain)
        elif kind == 1:
            colors = ('#202020','#7774ac','#b8813b')
            names = ('Largest real part (stability)','Middle real part','Smallest real part')
            for path,z in zip(stable,eigs):
                for j,c in enumerate(colors):
                    line(ax,path,z[:,j],color=c,lw=2.2 if j==0 else 1.15)
            handles = [Line2D([],[],color=c,lw=2.2 if j==0 else 1.15,label=names[j]) for j,c in enumerate(colors)] if stable else []
            has_imag = any(np.any(a>1e-9) for a in imag)
            if has_imag:
                for path,a in zip(stable,imag):
                    line(ax,path,np.where(a>1e-9,a,np.nan),color='#777777',ls='--',lw=1.)
                handles.append(Line2D([],[],color='#777777',ls='--',label='Max |imaginary part|'))
            signed_log = scale_if_needed(ax,eigs+(imag if has_imag else []))
            ax.set_title('b) Eigenvalues' + (' (signed log scale)' if signed_log else ''),loc='left',fontsize=11)
            ax.set_ylabel(r'$\lambda$ (d$^{-1}$)')
        else:
            for path,z in zip(influence_paths,mus):
                for j in active_mu:
                    line(ax,path,z[:,j],color=LOOP_COLORS[j])
            handles = loop_handles(active_mu)
            signed_log = scale_if_needed(ax,[z[:,active_mu] for z in mus] if active_mu else [])
            ax.set_title('c) Loop influence on the leading eigenvalue' + (' (signed log scale)' if signed_log else ''),loc='left',fontsize=11)
            ax.set_ylabel(r'Re($L_j\,\partial\lambda/\partial L_j$) (d$^{-1}$)')
        ax.axhline(0,color='.55',lw=.7,zorder=0)
        ax.grid(axis='y',alpha=.15); ax.set_xlim(lo,hi)
        if handles:
            ax.legend(handles=handles,ncol=min(3,len(handles)),fontsize=8,loc='best',frameon=False)
        if not stable:
            ax.text(.5,.5,'No strictly stable sampled equilibrium',transform=ax.transAxes,ha='center')
        elif kind in (0,2) and not handles:
            ax.text(.5,.5,'No finite nonzero loop values to display',transform=ax.transAxes,ha='center')
        elif not any(len(p)>1 for p in stable):
            ax.text(.5,.5,'Isolated samples only; see CSV',transform=ax.transAxes,ha='center')

    with plt.rc_context({'font.size':10,'pdf.fonttype':42,'ps.fonttype':42}):
        fig,axes = plt.subplots(3,1,figsize=(10,9),sharex=True,layout='constrained')
        for j,ax in enumerate(axes): panel(ax,j)
        axes[-1].set_xlabel(xlabel)
        fig.suptitle(f'Structural loop analysis | {subtitle}\n{note}',fontsize=12)
        save(fig,folder/'figures',f'loop_analysis_H{H:g}')
        if individual:
            for j,name in enumerate(('loop_gains','eigenvalues','loop_influence')):
                fig,ax = plt.subplots(figsize=(10,3.8),layout='constrained')
                panel(ax,j); ax.set_xlabel(xlabel); fig.suptitle(f'{subtitle}\n{note}',fontsize=11)
                save(fig,folder/'figures',f'{name}_H{H:g}')
        fig,axes = plt.subplots(3,1,figsize=(9,7),sharex=True,layout='constrained')
        for i,(ax,k) in enumerate(zip(axes,('M','S','P_area'))):
            for path in stable:
                line(ax,path,[r['y'][i]*(H if i==2 else 1) for r in path],color=VARIABLE_COLORS[k])
            ax.set_ylabel(f'{"MSP"[i]} (mmol N m$^{{-2}}$)'); ax.set_xlim(lo,hi); ax.grid(axis='y',alpha=.15)
            if not stable: ax.text(.5,.5,'No strictly stable sampled equilibrium',transform=ax.transAxes,ha='center')
        axes[-1].set_xlabel(xlabel)
        fig.suptitle(f'Stable equilibrium branches | {subtitle}\n{note}',fontsize=12)
        save(fig,folder/'figures',f'equilibrium_branches_H{H:g}')


def load_paths(file):
    """Restore all previously exported data; keep order and branch IDs."""
    groups = defaultdict(list)
    with Path(file).open(encoding='utf-8-sig',newline='') as stream:
        for r in csv.DictReader(stream):
            eig = np.array([complex(float(r[f'eig{i}_real']),float(r[f'eig{i}_imag'])) for i in range(1,4)])
            mu = np.array([[complex(float(r[f'mu{i}_L{j}_real']),float(r[f'mu{i}_L{j}_imag'])) for j in range(1,7)] for i in range(1,4)])
            groups[int(r['branch'])].append(dict(x=float(r['N_wc']),community=r['community'],stability=r['stability'],
                y=np.array([float(r[k]) for k in 'MSP']),gains=np.array([float(r[f'L{j}']) for j in range(1,7)]),
                eig=eig,mu=mu,lead=int(r['dominant_mode'])-1))
    if not groups: raise ValueError(f'No equilibrium rows in {file}')
    return [sorted(p,key=lambda r:r['x']) for p in groups.values()]


def replot(folder, output=None):
    """Read settings and CSVs from an existing run. No model evaluation."""
    folder = Path(folder)
    summary = json.loads((folder/'summary.json').read_text(encoding='utf-8'))
    settings = summary['settings']
    files = sorted(folder.glob('loop_analysis_H*.csv'))
    if not files: raise ValueError(f'No structural loop analysis CSVs in {folder}')
    for file in files:
        H = float(file.stem.removeprefix('loop_analysis_H'))
        plot(Path(output) if output is not None else folder,load_paths(file),H,float(settings['x_min']),float(settings['x_max']),settings['community'],settings['individual_plots']=='on')
