"""Scan relative basin volumes at independent fixed parameter values.

Reuse the validated fixed-point basin runner, including manifold audits and
fallbacks. Do not plot or interpolate individual 3D geometries during the scan.
"""
from __future__ import annotations
import csv
import json
import math
import time
from dataclasses import asdict, replace
from pathlib import Path
import numpy as np
from app.core.control import run_cli, StopRequested
from model.basin_scan_config import parse_scan, job_schema
from model.shared_eqn import seagrass_biomass
from scripts.basin_runner import run as run_basin

COLORS = {'0':'#777777','M':'#df8531','S':'#258c58','P':'#418cc8',
          'MS':'#9e9d41','MP':'#ac476e','SP':'#228b86','MSP':'#8055b5',
          'Periodic':'#c03985','Unresolved':'#b9b9b9'}
ORDER = tuple(COLORS)


def save_json(path, data):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False), encoding='utf-8')
    tmp.replace(path)


def save_csv(path, rows, fields):
    tmp = path.with_suffix('.tmp')
    with tmp.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction='ignore')
        writer.writeheader(); writer.writerows(rows)
    tmp.replace(path)


class PointContext:
    """Forward pause/stop and progress to the parent job, not a nested worker."""
    def __init__(self, parent, folder, index, total, label):
        self.parent, self.folder = parent, folder
        self.index, self.total, self.label = index, total, label
        self.high = 0.
        folder.mkdir(parents=True, exist_ok=True)

    def checkpoint(self, progress, phase='', force=False):
        # A fallback may restart its local progress; never reverse the parent bar.
        self.high = max(self.high, min(100., max(0., float(progress))))
        self.parent.checkpoint(1+89*(self.index+self.high/100)/self.total,
                               f'{self.label} · {phase}', force=force)


def common_ceiling(params, requested):
    if requested > 0:
        return float(requested)
    # S self-shading gives its largest equilibrium at M=P=0. Use a common
    # finite sampling ceiling, not a moving domain tied to the surviving state.
    s = [seagrass_biomass(0.,0.,p) for p in params]
    return 1.25*max([1., *[v for v in s if math.isfinite(v)]])


def category(row):
    if row['kind']=='cycle': return 'Periodic'
    if row['kind']=='unresolved': return 'Unresolved'
    return row['attractor'].split()[0]


def read_fractions(summary):
    """Aggregate multiple equilibria of one community; raw targets kept on disk."""
    rows = summary['fractions']; result = {c:0. for c in ORDER}
    for r in rows:
        c = category(r)
        if c not in result: raise ValueError(f'Unexpected attractor category {c}')
        f = float(r['fraction'])
        if not math.isfinite(f) or not 0 <= f <= 1+1e-10: raise ValueError('Invalid basin fraction')
        result[c] += f
    if not math.isclose(sum(result.values()),1.,abs_tol=1e-8):
        raise ValueError('Basin fractions do not sum to one')
    return result


def plot(folder, axis, depths, records, upper_s):
    from scripts.continuation_plots import plt, save
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D
    from matplotlib.ticker import PercentFormatter
    from model.parameter_metadata import parameter_schema
    unit=parameter_schema()[axis.name]['unit']
    x=np.linspace(axis.low,axis.high,axis.resolution+1)
    rows,cols=(2,2) if len(depths)==4 else (1,len(depths))
    categories=[c for c in ORDER if any(r.get(c,0)>0 for r in records if r['status']=='completed')]
    methods=[('manifold','D'),('adaptive','o'),('uniform','s')]
    handles=[Patch(color=COLORS[c],label=c) for c in categories]
    handles += [Line2D([],[],marker=m,ls='',color='#444444',label=l.title(),markersize=5)
                for l,m in methods if any(r['method']==l for r in records)]
    for stacked,name in [(True,'basin_volume_scan'),(False,'basin_volume_points')]:
        fig,axs=plt.subplots(rows,cols,figsize=(6.4*cols,4.2*rows),squeeze=False,sharex=True,sharey=True)
        for H,ax in zip(depths,axs.flat):
            data=[r for r in records if r['H']==H and r['status']=='completed']
            # Keep the complete expected grid; NaNs break lines and areas at failures/missing nodes.
            lookup={int(np.argmin(abs(x-r['x']))):r for r in data}
            valid=np.array([i in lookup for i in range(len(x))])
            bottom=np.where(valid,0.,np.nan)
            for c in categories:
                y=np.array([float(lookup[i][c]) if i in lookup else np.nan for i in range(len(x))])
                if stacked:
                    ax.fill_between(x,bottom,bottom+y,where=valid,color=COLORS[c],linewidth=0)
                    # Display isolated computed nodes even when no adjacent value exists.
                    isolated=valid & ~np.r_[False,valid[:-1]] & ~np.r_[valid[1:],False]
                    ax.vlines(x[isolated],bottom[isolated],(bottom+y)[isolated],color=COLORS[c],lw=3)
                    bottom=bottom+y
                else:
                    ax.plot(x,y,color=COLORS[c],lw=1.8)
                    for method,marker in methods:
                        ds=[r for r in data if r['method']==method]
                        if ds:ax.scatter([r['x'] for r in ds],[r[c] for r in ds],color=COLORS[c],marker=marker,s=17,zorder=3)
            if stacked:
                for method,marker in methods:
                    xp=[r['x'] for r in data if r['method']==method]
                    ax.scatter(xp,[-.045]*len(xp),marker=marker,s=16,c='#444444',clip_on=False,zorder=5)
            ax.set(title=f'H = {H:g} m',xlabel=f'{axis.name} [{unit}]',ylabel='Relative basin volume',
                   ylim=(-.075 if stacked else -.035,1.035),xlim=(x[0],x[-1]))
            ax.yaxis.set_major_formatter(PercentFormatter(1));ax.set_yticks(np.linspace(0,1,6));ax.grid(axis='y',alpha=.18);ax.set_axisbelow(True)
        for ax in axs.flat[len(depths):]:ax.set_visible(False)
        if handles:fig.legend(handles=handles,loc='lower center',ncol=min(6,len(handles)),frameon=False,fontsize=9)
        fig.suptitle(f'Relative basin volume across {axis.name} · common S₀ ceiling {upper_s:.3g} mmol N/m²')
        fig.text(.5,.90,'Linear visual guides between adjacent calculated nodes; gaps denote missing or failed points.',ha='center',fontsize=8)
        fig.tight_layout(rect=(0,.12,1,.89));save(fig,folder,name)


def replot(folder):
    """Render an existing scan without repeating any basin calculation."""
    folder=Path(folder)
    config=json.loads((folder/'config.json').read_text(encoding='utf-8'))
    _,depths,axis=parse_scan(config['parameters'])
    with (folder/'basin_scan.csv').open(encoding='utf-8',newline='') as f:
        records=list(csv.DictReader(f))
    for r in records:
        for k in ('H','x','S_max',*ORDER):
            if r.get(k,'')!='':r[k]=float(r[k])
    if not records:raise ValueError('No basin scan records')
    plot(folder/'figures',axis,depths,records,records[0]['S_max'])


def run(values,ctx):
    """Use one lazily started executor for independent fixed-parameter points."""
    from concurrent.futures import ProcessPoolExecutor
    from contextlib import nullcontext
    from app.core.worker_tuning import effective_workers
    v={k:s['default'] for k,s in job_schema().items()}; v.update(values)
    capacity=max(int(v['basin_samples']),int(v.get('basin_manifold_audit',64)))
    workers=effective_workers(v.get('basin_workers',4),capacity)
    pool=ProcessPoolExecutor(max_workers=workers) if workers>1 else nullcontext(None)
    with pool as executor:
        return _run_scan(v,ctx,executor)


def _run_scan(values,ctx,executor):
    from concurrent.futures.process import BrokenProcessPool
    started=time.monotonic()
    v={k:s['default'] for k,s in job_schema().items()};v.update(values)
    base,depths,axis=parse_scan(v)
    xs=np.linspace(axis.low,axis.high,axis.resolution+1)
    jobs=[(H,float(x),replace(base,H=H,**{axis.name:float(x)})) for H in depths for x in xs]
    upper_s=common_ceiling([p for _,_,p in jobs],float(v['basin_S_max']))
    records=[]; details=[]; fields=['H','x','status','method','seconds','S_max','cycle_discovery','reason',*ORDER]
    ctx.checkpoint(0,'Preparing basin-volume scan',force=True)
    warm_cycles=(); previous_depth=None
    for i,(H,x,p) in enumerate(jobs):
        if H!=previous_depth: warm_cycles=()
        previous_depth=H
        folder=ctx.folder/'points'/f'H{H:g}'/f'{i%len(xs):04d}'
        point=PointContext(ctx,folder,i,len(jobs),f'H={H:g} m · {axis.name}={x:.6g} ({i+1}/{len(jobs)})')
        pv={**v,**asdict(p),'basin_S_max':upper_s}
        save_json(folder/'parameters.json',pv)
        t=time.monotonic(); point.checkpoint(0,'Starting',force=True)
        record=dict(H=H,x=x,status='failed',method='',S_max=upper_s,cycle_discovery='',reason='')
        try:
            run_basin(pv,point,make_plots=False,executor=executor,warm_cycles=warm_cycles)
            target_data=json.loads((folder/'basin_targets.json').read_text(encoding='utf-8'))
            warm_cycles=tuple(t['cycle_seed'] for t in target_data['targets'] if t.get('kind')=='cycle' and 'cycle_seed' in t)
            summary=json.loads((folder/'summary.json').read_text(encoding='utf-8'))
            fractions=read_fractions(summary)
            record.update(status='completed',method=summary['sampling_mode'],cycle_discovery=summary.get('cycle_discovery',''),**fractions)
            record['reason']=summary.get('manifold_attempt',{}).get('reason','')
            if not record['cycle_discovery']:
                target_data=json.loads((folder/'basin_targets.json').read_text(encoding='utf-8'))
                record['cycle_discovery']=target_data.get('cycle_discovery',{}).get('status','')
            for row in summary['fractions']:
                details.append(dict(H=H,x=x,scan_method=record['method'],**row))
        except (StopRequested,BrokenProcessPool):
            raise
        except (ValueError,RuntimeError,ArithmeticError,np.linalg.LinAlgError) as exc:
            warm_cycles=()
            record['reason']=str(exc); print(f'{point.label}: {exc}',flush=True)
        record['seconds']=time.monotonic()-t
        records.append(record)
        save_csv(ctx.folder/'basin_scan.csv',records,fields)
        if details:save_csv(ctx.folder/'basin_scan_attractors.csv',details,list(dict.fromkeys(k for r in details for k in r)))
        save_json(ctx.folder/'basin_scan_progress.json',dict(completed=len(records),total=len(jobs),last=record))
    completed=sum(r['status']=='completed' for r in records)
    if not completed:raise RuntimeError('All basin scan points failed; see basin_scan.csv and point diagnostics.')
    ctx.checkpoint(92,'Plotting basin-volume scan',force=True)
    plot(ctx.folder/'figures',axis,depths,records,upper_s)
    save_json(ctx.folder/'summary.json',dict(seconds=time.monotonic()-started,parameter=axis.name,depths=list(depths),
        interval_count=axis.resolution,points=len(jobs),completed=completed,failed=len(jobs)-completed,S_max=upper_s,
        methods={m:sum(r['method']==m for r in records) for m in ('manifold','adaptive','uniform')},
        sampling_domain='Uniform in feasible M, S, HP; common S ceiling, N_wc-dependent triangle.',
        limitations='Independent fixed-parameter calculations, not manifold continuation. Fractions aggregated by community; periodic and unresolved separate. Manifold results conditional; audit intervals and refinement differences retained in per-point outputs, no common error measure. Plot uses linear visual interpolation between adjacent completed grid nodes; no additional calculations and no interpolation across failed points.'))
    ctx.checkpoint(100,'Completed basin-volume scan',force=True)


def main():
    return run_cli(run)
