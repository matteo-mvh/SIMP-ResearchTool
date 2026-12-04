"""Independent 2D equilibrium grid. No native continuation or integration."""
import csv
import json
import time
from dataclasses import asdict
from pathlib import Path
from collections import Counter
import numpy as np
from model.equilibrium_grid_config import parse_grid
from scripts.sensitivity_runner import batch_evaluate, run_parallel
from app.core.control import run_cli

BATCH=32


def classify_result(status, count, marginal, states):
    """Preserve duplicate communities: MSP+MSP is also bistability."""
    if status=='error': return '?', 'error'
    if count != len(states): raise ValueError('Worker stable-count mismatch')
    # Match continuation convention: any marginal equilibrium is unresolved.
    if marginal or status=='marginal': return '?', 'marginal'
    signature='+'.join(sorted(s['community'] for s in states)) or '∅'
    return signature, ('no_stable_found' if count==0 else 'monostable' if count==1 else 'bistable' if count==2 else 'multistable')


def run(values,ctx):
    base,depths,axes,v=parse_grid(values)
    x,y=[np.linspace(a.low,a.high,a.resolution) for a in axes]
    nx,ny=len(x),len(y); shape=(len(depths),ny,nx); n=int(np.prod(shape))
    from app.core.worker_tuning import effective_workers
    batch_size=2 if v["n_layers"]>1 else BATCH
    workers=effective_workers(v['workers'],(n+batch_size-1)//batch_size)
    grid={'points':257 if v['accuracy']=='Fast' else 513,'mode':v['accuracy'].lower()}
    folder=Path(ctx.folder); folder.mkdir(parents=True,exist_ok=True)
    ids=np.lib.format.open_memmap(folder/'signature_codes.npy',mode='w+',dtype='int32',shape=shape); ids[:]=-1
    counts=np.lib.format.open_memmap(folder/'stable_counts.npy',mode='w+',dtype='int16',shape=shape); counts[:]=-1
    marginal_counts=np.lib.format.open_memmap(folder/'marginal_counts.npy',mode='w+',dtype='int16',shape=shape); marginal_counts[:]=-1
    classes=np.lib.format.open_memmap(folder/'stability_class.npy',mode='w+',dtype='int8',shape=shape); classes[:]=-1
    delta=np.lib.format.open_memmap(folder/'delta_S.npy',mode='w+',dtype='float64',shape=shape); delta[:]=np.nan
    labels=[]; codes={}; tally=Counter(); per_depth=[Counter() for h in depths]
    classcodes={'error':0,'marginal':1,'no_stable_found':2,'monostable':3,'bistable':4,'multistable':5}
    done=0; started=time.monotonic(); last_flush=started
    params=dict(asdict(base),n_layers=v["n_layers"],K_z=v["K_z"])
    np.savez(folder/'grid_axes.npz',x=x,y=y,depths=depths)
    def batches():
        for start in range(0,n,batch_size):
            batch=[]
            for i in range(start,min(n,start+batch_size)):
                h,j,k=np.unravel_index(i,shape)
                batch.append((i,{**params,'H':float(depths[h]),axes[0].name:float(x[k]),axes[1].name:float(y[j])}))
            yield batch
    def checkpoint():
        ctx.checkpoint(90*done/n,f'Equilibria {done:,}/{n:,} · {workers} workers')
    def persist():
        for a in (ids,counts,marginal_counts,classes,delta): a.flush()
        (folder/'grid_labels.json').write_text(json.dumps({'signatures':labels,'class_codes':classcodes,'axis_order':['depth','y','x']},ensure_ascii=False,indent=2),encoding='utf-8')
    try:
        with (folder/'equilibrium_grid.csv').open('w',newline='',encoding='utf-8') as stream:
            writer=csv.writer(stream); writer.writerow(['H',axes[0].name,axes[1].name,'x_index','y_index','signature','stability_class','stable_count','marginal_count','delta_S','error'])
            def record(results):
                nonlocal done,last_flush
                for i,p,status,b,d,count,margin,states,error in results:
                    h,j,k=np.unravel_index(i,shape)
                    sig,kind=classify_result(status,count,margin,states)
                    if sig not in codes: codes[sig]=len(labels); labels.append(sig)
                    ids[h,j,k]=codes[sig]; counts[h,j,k]=-1 if kind=='error' else count
                    marginal_counts[h,j,k]=-1 if kind=='error' else margin; classes[h,j,k]=classcodes[kind]
                    if d is not None: delta[h,j,k]=d
                    writer.writerow([depths[h],x[k],y[j],k,j,sig,kind,'' if kind=='error' else count,'' if kind=='error' else margin,d,error])
                    tally[kind]+=1; per_depth[h][kind]+=1; done+=1
                if time.monotonic()-last_flush>=2:
                    stream.flush(); persist(); last_flush=time.monotonic()
                checkpoint()
            if workers==1:
                for batch in batches(): checkpoint(); record(batch_evaluate(batch,grid))
            else: run_parallel(batches(),grid,workers,record,checkpoint)
    finally: persist()
    if done!=n: raise RuntimeError(f'Incomplete grid: {done}/{n}')
    summary=dict(n_layers=v["n_layers"],K_z=v["K_z"],method='Independent shared equilibrium solver',grid_points=n,shape=list(shape),axes=[asdict(a) for a in axes],depths=list(depths),root_grid_points=grid['points'],solver_mode=grid['mode'],workers_used=workers,compute_seconds=time.monotonic()-started,counts=dict(tally),per_depth=[dict(H=h,counts=dict(c)) for h,c in zip(depths,per_depth)],limitations='Finite root search; monostability means one detected strictly stable equilibrium with no marginal roots. No periodic attractors or basin probabilities. Marginal cells are unresolved, even if multiple stable roots were found; strict stable counts remain exported. No stable equilibrium found is not proof of no attractor.')
    (folder/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    ctx.checkpoint(90,'Plotting equilibrium grid',force=True)
    plot_grid(folder,axes,depths,x,y,ids,labels,classes,classcodes)
    ctx.checkpoint(100,'Equilibrium grid completed',force=True)


def plot_grid(folder,axes,depths,x,y,ids,labels,classes,classcodes):
    # Reuse the exact current continuation palette assignment and panel layout.
    from scripts.continuation_plots import BASE_COLORS,OTHER_COLORS,depth_axes,finish_axes,save
    from matplotlib.colors import ListedColormap,BoundaryNorm
    from matplotlib.patches import Patch
    order=sorted(labels)
    palette={s:BASE_COLORS.get(s,OTHER_COLORS[i%len(OTHER_COLORS)]) for i,s in enumerate(order)}
    display={'?':'Unresolved / solver error','∅':'No stable equilibrium found'}
    datasets=[{'H':h} for h in depths]
    def draw(arr,colors,names,filename,note):
        fig,panels=depth_axes(len(depths))
        cmap=ListedColormap(colors); norm=BoundaryNorm(np.arange(len(colors)+1)-.5,len(colors))
        for ax,z in zip(panels.flat,arr):
            ax.pcolormesh(x,y,z,shading='nearest',cmap=cmap,norm=norm,rasterized=True)
        finish_axes(panels,datasets,axes)
        present=set(np.unique(arr).tolist())
        handles=[Patch(facecolor=c,label=name) for i,(c,name) in enumerate(zip(colors,names)) if i in present]
        if handles: fig.legend(handles=handles,loc='center left',bbox_to_anchor=(.77,.55),frameon=False,fontsize=8)
        fig.text(.77,.12,note,fontsize=7,va='top')
        save(fig,folder/'figures',filename)
    draw(ids,[palette[s] for s in labels],[display.get(s,s) for s in labels],'stable_states_2D_color','+ : alternative stable equilibria\nGrid cells: independent solves\nNo continuation or cycles')
    draw(classes,['#aaaaaa','#eeeeee','#f7f7f7','#73a985','#cabd9b','#8062a5'],['Solver error','Marginal / unresolved','No stable equilibrium found','Monostable','Bistable','3+ stable equilibria'],'stability_count_2D','Detected stable equilibria\nNo periodic attractor search')


def main(): return run_cli(run)
