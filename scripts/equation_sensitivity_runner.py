"""Stable eelgrass branches and potential hysteresis fields; no duplicated ODEs."""
from dataclasses import asdict, replace
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import csv
import json
import math
import numpy as np
from model.shared_eqn import solve_equilibria
from model.equation_sensitivity_config import parse_job
from model.parameter_metadata import parameter_schema


def assess(equilibria, tol):
    """Only distinct strictly stable eelgrass levels indicate potential hysteresis."""
    stable=[e for e in equilibria if e.stability.classification=='stable']
    marginal=sum(e.stability.classification=='nonhyperbolic' for e in equilibria)
    levels=sorted(float(e.biomass[1]) for e in stable)
    delta=levels[-1]-levels[0] if levels else None
    # A verified stable pair remains evidence even if another root is marginal.
    status='multiple_S' if delta is not None and delta>tol else 'unresolved' if marginal or not levels else 'single_S'
    return dict(status=status,stable_count=len(stable),marginal_count=marginal,
                S_min=levels[0] if levels else None,S_max=levels[-1] if levels else None,
                delta_S=delta,stable=stable)


def evaluate(task):
    vid,p,kind,depth_index,i,j,x,y,grid,refine,tol=task
    row=dict(variant=vid,kind=kind,depth_index=depth_index,i=i,j=j,x=x,y=y,H=p.H)
    try:
        result=assess(solve_equilibria(p,grid_points=grid,refinement_levels=refine),tol)
        stable=result.pop('stable')
        states=[dict(community=e.community,M=e.biomass[0],S=e.biomass[1],P=e.biomass[2],
                     N=e.nitrogen,max_real_eigenvalue=e.stability.spectral_abscissa,
                     residual=e.residual_norm) for e in stable]
        row.update(result,error='')
    except (ValueError,ArithmeticError,RuntimeError,np.linalg.LinAlgError) as exc:
        row.update(status='unresolved',stable_count=0,marginal_count=0,S_min=None,S_max=None,delta_S=None,error=f'{type(exc).__name__}: {exc}')
        states=[]
    return row,states


def axis_label(name):
    unit=parameter_schema()[name].get('unit','')
    return name + (f' ({unit})' if unit else '')


def intervals(rows):
    """Grid runs of detected multiple S levels, with bracketing sample locations."""
    rows=sorted(rows,key=lambda r:r['i']);out=[];i=0
    while i<len(rows):
        if rows[i]['status']!='multiple_S':i+=1;continue
        j=i
        while j+1<len(rows) and rows[j+1]['status']=='multiple_S':j+=1
        out.append(dict(x_first=rows[i]['x'],x_last=rows[j]['x'],sample_span=rows[j]['x']-rows[i]['x'],
                        left_neighbor=rows[i-1]['x'] if i else None,right_neighbor=rows[j+1]['x'] if j+1<len(rows) else None,
                        left_status=rows[i-1]['status'] if i else 'scan_limit',right_status=rows[j+1]['status'] if j+1<len(rows) else 'scan_limit'))
        i=j+1
    return out


def save_fig(fig,folder,name):
    fig.savefig(folder/(name+'.png'),dpi=240,bbox_inches='tight')
    fig.savefig(folder/(name+'.pdf'),bbox_inches='tight')
    import matplotlib.pyplot as plt
    plt.close(fig)


def plot_branches(folder,variants,depths,v,rows,states):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.colors import to_hex
    n=len(variants);colors=[to_hex(plt.get_cmap('tab10')(k%10)) if k<10 else to_hex(plt.get_cmap('tab20')(k%20)) for k in range(n)]
    for d,h in enumerate(depths):
        fig,(ax,strip)=plt.subplots(2,1,figsize=(11,max(5.8,3.8+.29*n)),sharex=True,gridspec_kw={'height_ratios':[3,max(1,.22*n)]},layout='constrained')
        # Plot points, not interpolated branch connections: branches can fold or cross.
        for k,(name,p) in enumerate(variants):
            ss=states.get((k,d),[])
            if ss:ax.scatter([s['x'] for s in ss],[s['S'] for s in ss],s=10 if k else 19,marker=['o','s','^','D','v','P','X'][k%7],facecolors='none' if k==0 else colors[k],edgecolors=colors[k],linewidths=.85,alpha=.82,zorder=4 if k==0 else 2)
            rr=rows.get((k,d),[])
            for status,color,marker in [('multiple_S',colors[k],'s'),('unresolved','#999999','x')]:
                xs=[r['x'] for r in rr if r['status']==status]
                if xs:strip.scatter(xs,[k]*len(xs),s=18,marker=marker,color=color,linewidths=.7)
        ax.set(ylabel='Stable eelgrass S (mmol N/m²)',xlim=(v['x_min'],v['x_max']))
        ax.set_ylim(bottom=-max(.5,ax.get_ylim()[1]*.025));ax.grid(alpha=.18)
        handles=[Line2D([],[],color=c,marker=['o','s','^','D','v','P','X'][k%7],ls='none',label=name,markerfacecolor='none' if k==0 else c) for k,((name,p),c) in enumerate(zip(variants,colors))]
        ax.legend(handles=handles,loc='upper left',bbox_to_anchor=(1.01,1),fontsize=8,frameon=False)
        strip.set_yticks(range(n),[name for name,p in variants],fontsize=8);strip.set_ylim(n-.5,-.5);strip.grid(axis='x',alpha=.15)
        strip.set_xlabel(axis_label(v['x_parameter']));strip.set_title('Potential hysteresis: distinct stable S levels · grey × = unresolved',fontsize=9,loc='left')
        fig.suptitle('Stable eelgrass equilibria · equation comparison'+('' if v['x_parameter']=='H' else f' · H = {h:g} m'))
        save_fig(fig,folder,f'equation_branches_{d+1:02d}')
        # A separate panel per variant makes coincident stable branches visible.
        cols=min(3,n);nr=math.ceil(n/cols)
        fig,axs=plt.subplots(nr,cols,figsize=(4.1*cols,2.8*nr),sharex=True,sharey=True,squeeze=False,layout='constrained')
        for k,ax in enumerate(axs.flat):
            if k>=n:ax.set_visible(False);continue
            rr=rows.get((k,d),[]);ss=states.get((k,d),[])
            for a in intervals(rr):
                # Only shade between detected positive samples, not beyond brackets.
                if a['x_last']>a['x_first']:ax.axvspan(a['x_first'],a['x_last'],color=colors[k],alpha=.13,lw=0)
                else:ax.axvline(a['x_first'],color=colors[k],alpha=.5,lw=.8)
            if ss:ax.scatter([s['x'] for s in ss],[s['S'] for s in ss],s=8,color=colors[k])
            unknown=[r['x'] for r in rr if r['status']=='unresolved']
            if unknown:ax.scatter(unknown,[.035]*len(unknown),transform=ax.get_xaxis_transform(),marker='x',color='#888888',s=13)
            ax.set_title(variants[k][0],fontsize=10);ax.set_xlim(v['x_min'],v['x_max']);ax.grid(alpha=.15)
        fig.supxlabel(axis_label(v['x_parameter']));fig.supylabel('Stable eelgrass S (mmol N/m²)');fig.suptitle('Stable branches by equation · shaded: potential hysteresis')
        save_fig(fig,folder,f'equation_branches_panels_{d+1:02d}')


def plot_maps(folder,variants,v,maps):
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap,BoundaryNorm,Normalize
    from matplotlib.patches import Patch
    xs=np.linspace(v['x_min'],v['x_max'],v['map_x_points']);ys=np.linspace(v['y_min'],v['y_max'],v['map_y_points'])
    n=len(variants);cols=min(3,n);nr=math.ceil(n/cols)
    def mesh(rows,mode):
        arr=np.full((len(ys),len(xs)),np.nan)
        for r in rows:
            if r['status']=='unresolved':continue
            arr[r['j'],r['i']]=(1 if r['status']=='multiple_S' else 0) if mode=='status' else (r['delta_S'] if r['status']=='multiple_S' else 0)
        return arr
    delta_max=max([r['delta_S'] for rr in maps.values() for r in rr if r['status']=='multiple_S'] or [1.])
    for mode in ('status','delta'):
        fig,axs=plt.subplots(nr,cols,figsize=(4.2*cols,3.25*nr),sharex=True,sharey=True,squeeze=False,layout='constrained')
        cmap=ListedColormap(['#f5f5f3','#276b52']) if mode=='status' else plt.get_cmap('viridis').copy()
        cmap.set_bad('#b7b7b7');norm=BoundaryNorm([-.5,.5,1.5],2) if mode=='status' else Normalize(0,delta_max)
        for k,ax in enumerate(axs.flat):
            if k>=n:ax.set_visible(False);continue
            rr=maps.get(k,[]);a=mesh(rr,mode)
            im=ax.pcolormesh(xs,ys,np.ma.masked_invalid(a),shading='nearest',cmap=cmap,norm=norm,rasterized=True)
            ax.set(xlim=(xs[0],xs[-1]),ylim=(ys[0],ys[-1]));ax.set_title(variants[k][0],fontsize=10)
        if mode=='status':fig.legend(handles=[Patch(color='#276b52',label='Multiple distinct stable S levels'),Patch(color='#f5f5f3',label='No distinct stable S pair detected'),Patch(color='#b7b7b7',label='Unresolved')],loc='outside lower center',ncol=3,fontsize=8,frameon=False)
        else:
            fig.colorbar(im,ax=list(axs.flat)[:n],label='ΔS (mmol N/m²)',shrink=.8)
            fig.legend(handles=[Patch(color='#b7b7b7',label='Unresolved')],loc='outside lower center',fontsize=8,frameon=False)
        for k,ax in enumerate(axs.flat):
            if k<n and k+cols>=n:
                ax.set_xlabel(axis_label(v['x_parameter']));ax.tick_params(labelbottom=True)
        fig.supylabel(axis_label(v['y_parameter']))
        fig.suptitle('Potential hysteresis fields' if mode=='status' else 'Difference between highest and lowest stable eelgrass biomass')
        save_fig(fig,folder,'equation_fields_'+mode)


def run(values,ctx):
    base,variants,depths,v,total=parse_job(values)
    folder=Path(ctx.folder);folder.mkdir(parents=True,exist_ok=True);figures=folder/'figures';figures.mkdir(exist_ok=True)
    (folder/'equation_variants.json').write_text(json.dumps([dict(id=k,name=name,parameters=asdict(p)) for k,(name,p) in enumerate(variants)],indent=2),encoding='utf-8')
    xname,yname=v['x_parameter'],v['y_parameter'];g,r,tol=v['root_grid_points'],v['root_refinement'],v['S_difference_tol']
    def tasks():
        for k,(name,p) in enumerate(variants):
            for d,h in enumerate(depths):
                for i,x in enumerate(np.linspace(v['x_min'],v['x_max'],v['branch_points'])):
                    yield k,replace(p,**{'H':h,xname:float(x)}),'branch',d,i,0,float(x),None,g,r,tol
            if v['map_enabled']:
                for j,y in enumerate(np.linspace(v['y_min'],v['y_max'],v['map_y_points'])):
                    for i,x in enumerate(np.linspace(v['x_min'],v['x_max'],v['map_x_points'])):
                        yield k,replace(p,**{xname:float(x),yname:float(y)}),'map',-1,i,j,float(x),float(y),g,r,tol
    branch_rows={};branch_states={};maps={};errors=0;done=0;stable_count=0;summary=[]
    rowkeys=['variant','kind','depth_index','i','j','x','y','H','status','stable_count','marginal_count','S_min','S_max','delta_S','error']
    statekeys=['variant','kind','depth_index','i','j','x','y','H','community','M','S','P','N','max_real_eigenvalue','residual']
    from itertools import islice
    pool=ProcessPoolExecutor(max_workers=v['workers']) if v['workers']>1 else None
    try:
        with (folder/'equation_grid.csv').open('w',newline='',encoding='utf-8') as f,(folder/'stable_equilibria.csv').open('w',newline='',encoding='utf-8') as fs:
            w=csv.DictWriter(f,fieldnames=rowkeys);w.writeheader();ws=csv.DictWriter(fs,fieldnames=statekeys);ws.writeheader()
            it=iter(tasks());batch_size=max(1,min(64,v['workers']*8))
            while batch:=list(islice(it,batch_size)):
                ctx.checkpoint(85*done/total,f'Equation sensitivity · {done:,}/{total:,} equilibrium solves')
                results=pool.map(evaluate,batch,chunksize=2) if pool else map(evaluate,batch)
                for row,ss in results:
                    w.writerow(row);errors+=bool(row['error']);done+=1;stable_count+=len(ss)
                    key=(row['variant'],row['depth_index'])
                    if row['kind']=='branch':branch_rows.setdefault(key,[]).append(row)
                    else:maps.setdefault(row['variant'],[]).append(row)
                    for s in ss:
                        state={**{k:row[k] for k in statekeys[:8]},**s};ws.writerow(state)
                        if row['kind']=='branch':branch_states.setdefault(key,[]).append(state)
                f.flush();fs.flush()
    finally:
        if pool:pool.shutdown(wait=True,cancel_futures=True)
    if errors==total:raise RuntimeError('All equilibrium solves failed; inspect equation_grid.csv')
    for k,(name,p) in enumerate(variants):
        for d,h in enumerate(depths):
            rr=branch_rows[k,d];summary.append(dict(variant=k,name=name,kind='branch',H=None if xname=='H' else h,**summarize(rr),intervals=intervals(rr)))
        if v['map_enabled']:summary.append(dict(variant=k,name=name,kind='map',**summarize(maps[k])))
    report=dict(analysis='equation_sensitivity',x_parameter=xname,y_parameter=yname if v['map_enabled'] else None,solves=done,errors=errors,stable_equilibria=stable_count,
                S_difference_tol=tol,base=asdict(base),settings=v,comparisons=summary,
                limitation='Equilibrium scan only: detected coexistence of distinct stable S levels is potential hysteresis, not proof of directional hysteresis. Grid may miss narrow branches; no cycles or unstable branches plotted. Fractions are sampled-grid fractions, not certified areas.')
    (folder/'summary.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    ctx.checkpoint(86,'Plotting stable eelgrass branches',force=True)
    import matplotlib
    matplotlib.use('Agg',force=True)
    import matplotlib.pyplot as plt
    with plt.rc_context({'pdf.fonttype':42,'font.size':10}):
        plot_branches(figures,variants,depths,v,branch_rows,branch_states)
        if v['map_enabled']:
            ctx.checkpoint(94,'Plotting potential hysteresis fields',force=True)
            plot_maps(figures,variants,v,maps)
    ctx.checkpoint(100,'Completed equation sensitivity',force=True)
    return report


def summarize(rows):
    counts={s:sum(r['status']==s for r in rows) for s in ('multiple_S','single_S','unresolved')}
    known=counts['multiple_S']+counts['single_S']
    return dict(samples=len(rows),**counts,known_grid_fraction=counts['multiple_S']/known if known else None,
                max_delta_S=max([r['delta_S'] for r in rows if r['status']=='multiple_S'] or [0.]))
