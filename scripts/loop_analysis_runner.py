"""Independent reduced equilibrium solves and analytical structural loop influence."""
import csv
import json
from dataclasses import asdict, replace
from pathlib import Path
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
import numpy as np
from scipy.optimize import linear_sum_assignment
from model.loop_analysis import LOOPS, ORDERS, analyse
from model.loop_analysis_config import parse
from model.backend import get_backend
from app.core.control import run_cli


def solve_point(task):
    p,mode=task
    backend=get_backend(p)
    roots=backend.solve_equilibria(grid_points=257 if mode=='fast' else 513,search_mode=mode)
    rows=[]
    for e in roots:
        y=np.asarray(e.biomass)
        rows.append(dict(community=e.community, y=y, J=backend.jacobian(y),
                         stability=e.stability.classification, residual=e.residual_norm,
                         N=e.nitrogen))
    return rows


def assign_paths(samples):
    """Connect adjacent grid points only; break at root-count changes or large jumps.
    These are sampled branches, not pseudo-arclength continuation curves.
    """
    paths=[]; previous={}
    for x,rows in samples:
        groups=defaultdict(list)
        for row in rows: groups[row['community']].append(row)
        current={}
        for community,rr in groups.items():
            old=previous.get(community,[]); assigned={}
            if old and len(old)==len(rr):
                d=np.max(abs(np.log1p([r['y'] for r in rr])[:,None,:]-
                             np.log1p([paths[k][-1]['y'] for k in old])[None,:,:]),axis=2)
                ii,jj=linear_sum_assignment(d)
                assigned={i:old[j] for i,j in zip(ii,jj) if d[i,j]<1.0}
            current[community]=[]
            for i,r in enumerate(rr):
                k=assigned.get(i)
                if k is None: k=len(paths);paths.append([])
                prev=paths[k][-1]['eig'] if paths[k] else None
                l,eig,mu=analyse(r['J'],prev)
                # For conjugate modes with tied real parts, prefer positive imaginary part.
                lead=int(np.lexsort((-eig.imag,-eig.real))[0])
                paths[k].append(dict(r,x=float(x),branch=k+1,gains=l,eig=eig,mu=mu,lead=lead))
                current[community].append(k)
        previous=current
    return paths


def export(folder,paths,H):
    fields=['H','N_wc','branch','community','stability','M','S','P','P_area','N','residual','dominant_mode']
    fields += [f'L{j+1}' for j in range(6)]
    for i in range(3):
        fields += [f'eig{i+1}_real',f'eig{i+1}_imag']
        for j in range(6):fields += [f'mu{i+1}_L{j+1}_real',f'mu{i+1}_L{j+1}_imag']
    with (folder/f'loop_analysis_H{H:g}.csv').open('w',newline='',encoding='utf-8') as fp:
        w=csv.DictWriter(fp,fieldnames=fields);w.writeheader()
        for path in paths:
            for r in path:
                M,S,P=r['y']; row=dict(H=H,N_wc=r['x'],branch=r['branch'],community=r['community'],stability=r['stability'],M=M,S=S,P=P,P_area=P*H,N=r['N'],residual=r['residual'],dominant_mode=r['lead']+1)
                row.update({f'L{j+1}':v for j,v in enumerate(r['gains'])})
                for i,z in enumerate(r['eig']):
                    row.update({f'eig{i+1}_real':z.real,f'eig{i+1}_imag':z.imag})
                    for j,m in enumerate(r['mu'][i]):
                        row.update({f'mu{i+1}_L{j+1}_real':m.real,f'mu{i+1}_L{j+1}_imag':m.imag})
                w.writerow(row)


def plot(folder,paths,H,lo,hi,community,individual):
    from scripts.continuation_plots import save,VARIABLE_COLORS,STYLES
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    colors=['#d58b32','#278360','#3c72bf','#a23e70','#7c58ac','#429a97']
    modes=['#333333','#7774ac','#b8813b']
    selected=[p for p in paths if community=='All' or p[0]['community']==community]
    xlabel=r'Total nitrogen inventory $N_{wc}$ (mmol N m$^{-2}$)'
    styles=[Line2D([],[],color='.25',ls=STYLES[k],label=k) for k in ('stable','unstable','nonhyperbolic')]
    def draw(ax,path,vals,color,mode_break=False):
        x=np.array([r['x'] for r in path]); z=np.asarray(vals,float)
        # Never bridge a change of dominant mode or stability class.
        # A tiny marker also preserves isolated finite samples near repeated roots.
        start=0
        for i in range(1,len(x)+1):
            change=i==len(x) or path[i]['stability']!=path[i-1]['stability'] or (mode_break and path[i]['lead']!=path[i-1]['lead'])
            if change:
                if i-start==1:ax.plot(x[start:i],z[start:i],'.',color=color,ms=2)
                else:ax.plot(x[start:i],z[start:i],ls=STYLES[path[start]['stability']],color=color,lw=1.2,alpha=.85,marker='.',ms=1.5)
                start=i
    def panel(ax,kind):
        if kind==0:
            for path in selected:
                for j,color in enumerate(colors):draw(ax,path,[r['gains'][j] for r in path],color)
            ax.set_ylabel('Signed loop gain')
            handles=[Line2D([],[],color=c,label=f'L{j+1}: {name} (d$^{{-{ORDERS[j]}}}$)') for j,(name,c) in enumerate(zip(LOOPS,colors))]
            ax.set_title('a) Loop gains (different loop lengths have different units)',loc='left',fontsize=10)
        elif kind==1:
            for path in selected:
                for j,color in enumerate(modes):draw(ax,path,[r['eig'][j].real for r in path],color)
            has_imag=False
            for path in selected:
                for j,color in enumerate(modes):
                    imag=np.asarray([r['eig'][j].imag for r in path]); has_imag |= bool(np.any(abs(imag)>1e-9))
                    if np.any(abs(imag)>1e-9):
                        ax.plot([r['x'] for r in path],np.where(abs(imag)>1e-9,imag,np.nan),ls='-.',color=color,lw=.8,alpha=.55)
            ax.set_ylabel(r'$\lambda$ (d$^{-1}$)')
            handles=[Line2D([],[],color=c,label=f'Mode {j+1}') for j,c in enumerate(modes)]
            if has_imag:handles.append(Line2D([],[],color='.4',ls='-.',label='Imaginary part'))
            ax.set_title('b) Eigenvalues (all modes)',loc='left',fontsize=10)
        else:
            for path in selected:
                for j,color in enumerate(colors):draw(ax,path,[r['mu'][r['lead'],j].real for r in path],color,True)
            ax.set_ylabel(r'Re($L_j\,\partial\lambda/\partial L_j$) (d$^{-1}$)')
            handles=[Line2D([],[],color=c,label=f'L{j+1}: {name}') for j,(name,c) in enumerate(zip(LOOPS,colors))]
            ax.set_title('c) Loop influence on the leading eigenvalue',loc='left',fontsize=10)
        ax.axhline(0,color='.55',lw=.65,zorder=0); ax.grid(alpha=.14);ax.set_xlim(lo,hi)
        ax.legend(handles=handles,ncol=3,fontsize=7,loc='best',frameon=False)
        if not selected:ax.text(.5,.5,'No sampled equilibrium for this community',transform=ax.transAxes,ha='center')
    with plt.rc_context({'font.size':9,'pdf.fonttype':42,'ps.fonttype':42}):
        fig,ax=plt.subplots(3,1,figsize=(10,9),sharex=True,layout='constrained')
        for j,a in enumerate(ax):panel(a,j)
        ax[-1].set_xlabel(xlabel)
        fig.suptitle(f'Structural loop analysis · H = {H:g} m · {community}\nSolid: stable · dotted: unstable · dashed: marginal; sampled branches')
        save(fig,folder/'figures',f'loop_analysis_H{H:g}')
        if individual:
            for j,name in enumerate(('loop_gains','eigenvalues','loop_influence')):
                fig,a=plt.subplots(figsize=(10,3.8),layout='constrained');panel(a,j);a.set_xlabel(xlabel)
                fig.suptitle(f'H = {H:g} m · {community} · solid stable / dotted unstable / dashed marginal')
                save(fig,folder/'figures',f'{name}_H{H:g}')
        fig,ax=plt.subplots(3,1,figsize=(9,7),sharex=True,layout='constrained')
        for i,(a,k) in enumerate(zip(ax,('M','S','P_area'))):
            for path in paths:
                if 'MSP'[i] in path[0]['community']:
                    draw(a,path,[r['y'][i]*(H if i==2 else 1) for r in path],VARIABLE_COLORS[k])
            a.set_ylabel(f'{"MSP"[i]} (mmol N m$^{{-2}}$)');a.set_xlim(lo,hi);a.grid(alpha=.14)
        ax[0].legend(handles=styles,frameon=False,ncol=3);ax[-1].set_xlabel(xlabel)
        fig.suptitle(f'All sampled equilibrium branches · H = {H:g} m (positive biomass shown)')
        save(fig,folder/'figures',f'equilibrium_branches_H{H:g}')


def run(values,ctx):
    p,depths,lo,hi,n,v=parse(values)
    from app.core.worker_tuning import effective_workers
    workers=effective_workers(v['workers'],n)
    folder=Path(ctx.folder);folder.mkdir(parents=True,exist_ok=True)
    x=np.linspace(lo,hi,n); done=0;counts=[]
    pool=ProcessPoolExecutor(max_workers=workers,mp_context=mp.get_context('spawn')) if workers>1 else None
    try:
        for H in depths:
            samples=[]
            # Bound submitted work and check pause/stop between returned points.
            for start in range(0,n,max(1,workers*4)):
                xs=x[start:start+max(1,workers*4)]
                tasks=[(replace(p,H=H,N_wc=float(t)),v['accuracy'].lower()) for t in xs]
                results=pool.map(solve_point,tasks) if pool else map(solve_point,tasks)
                for t,rows in zip(xs,results):
                    samples.append((t,rows));done+=1
                    ctx.checkpoint(85*done/(n*len(depths)),f'Equilibria {done}/{n*len(depths)} · H={H:g} m')
            paths=assign_paths(samples);export(folder,paths,H)
            ctx.checkpoint(85*done/(n*len(depths)),f'Plotting H={H:g} m',force=True)
            plot(folder,paths,H,lo,hi,v['community'],v['individual_plots']=='on')
            counts.append(dict(H=H,points=n,roots=sum(map(len,paths)),sampled_segments=len(paths),undefined_modes=sum(int(np.sum(~np.isfinite(r['mu']).all(axis=1))) for path in paths for r in path)))
    finally:
        if pool:pool.shutdown(wait=True,cancel_futures=True)
    (folder/'summary.json').write_text(json.dumps(dict(method='Shared reduced scalar equilibrium search; analytical six-loop LEEA',parameters=asdict(p),settings=v,workers_used=workers,depths=counts,limitations='Finite nitrogen and scalar root sampling; no continuation, exact fold location, or orbit stability. Branch matching is heuristic. Loop gains have length-dependent units; influence uses simple eigenvalues only. All three complex modes and influences exported; leading real influence plotted. Mixed three-state only.'),indent=2),encoding='utf-8')
    ctx.checkpoint(100,'Structural loop analysis completed',force=True)


def main():
    mp.freeze_support();return run_cli(run)
