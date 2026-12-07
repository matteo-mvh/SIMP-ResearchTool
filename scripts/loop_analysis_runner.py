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
from model.loop_analysis import LOOPS, ORDERS, DON_LOOPS, analyse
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


def export(folder,paths,H,axis=None):
    fields=['H','N_wc','branch','community','stability','M','S','P','P_area','N','residual','dominant_mode']
    modes = next((len(r['eig']) for path in paths for r in path), 3)
    loops = len(DON_LOOPS) if modes == 4 else len(LOOPS)
    if axis is not None:
        fields += ['point','x_parameter','x']
    if modes == 4:
        fields += ['D','D_area']
    fields += [f'L{j+1}' for j in range(loops)]
    for i in range(modes):
        fields += [f'eig{i+1}_real',f'eig{i+1}_imag']
        for j in range(loops):fields += [f'mu{i+1}_L{j+1}_real',f'mu{i+1}_L{j+1}_imag']
    with (folder/f'loop_analysis_H{H:g}.csv').open('w',newline='',encoding='utf-8') as fp:
        w=csv.DictWriter(fp,fieldnames=fields);w.writeheader()
        for path in paths:
            for index,r in enumerate(path):
                M,S,P=r['y'][:3]; row=dict(H=H,N_wc=r.get('N_wc',r['x']),branch=r['branch'],community=r['community'],stability=r['stability'],M=M,S=S,P=P,P_area=P*H,N=r['N'],residual=r['residual'],dominant_mode=r['lead']+1)
                if axis is not None:
                    row.update(point=index, x_parameter=axis.name, x=r['x'])
                if modes == 4:
                    row.update(D=r['y'][3], D_area=H*r['y'][3])
                row.update({f'L{j+1}':v for j,v in enumerate(r['gains'])})
                for i,z in enumerate(r['eig']):
                    row.update({f'eig{i+1}_real':z.real,f'eig{i+1}_imag':z.imag})
                    for j,m in enumerate(r['mu'][i]):
                        row.update({f'mu{i+1}_L{j+1}_real':m.real,f'mu{i+1}_L{j+1}_imag':m.imag})
                w.writerow(row)


def plot(folder,paths,H,lo,hi,community='All',individual=False):
    from scripts.loop_analysis_plots import plot as plot_states
    return plot_states(folder,paths,H,lo,hi,community)


def continuation_diagnostics(data, base, axis, folder, checkpoint, *, render=True):
    """Evaluate the full ODE Jacobian on the accepted points in arclength order."""
    from model.shared_eqn import jacobian
    from scripts.loop_analysis_plots import plot_state, state_segments
    depth = data['H']
    paths = []
    undefined = 0
    for branch, path in enumerate(data['paths'], 1):
        previous = None
        rows = []
        for index, row in enumerate(path):
            if index % 128 == 0:
                checkpoint(f'LEEA at H={depth:g} m, branch {branch}, point {index+1}')
            p = replace(base, H=depth, **{axis.name: row['x']})
            state = np.array([row[k] for k in ('MSPD' if p.tau_D else 'MSP')])
            gains, eig, mu = analyse(jacobian(state, p), previous)
            lead = int(np.lexsort((-eig.imag, -eig.real))[0])
            rows.append(dict(row, branch=branch, y=state, N_wc=p.N_wc, gains=gains,
                             eig=eig, mu=mu, lead=lead))
            undefined += int(np.sum(~np.isfinite(mu).all(axis=1)))
            previous = eig
        paths.append(rows)
    export(folder, paths, depth, axis)
    groups = state_segments(paths) if render else {}
    for (face, stability), segments in sorted(groups.items()):
        checkpoint(f'Plotting LEEA at H={depth:g} m, {face} {stability}')
        plot_state(folder, segments, depth, axis.low, axis.high, face, stability, axis)
    names = DON_LOOPS if base.tau_D else LOOPS
    return dict(points=sum(map(len,paths)), figures=len(groups), undefined_modes=undefined,
                loops={f'L{i}': name for i,name in enumerate(names,1)})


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
            plot(folder,paths,H,lo,hi,v['community'])
            counts.append(dict(H=H,points=n,roots=sum(map(len,paths)),sampled_segments=len(paths),undefined_modes=sum(int(np.sum(~np.isfinite(r['mu']).all(axis=1))) for path in paths for r in path)))
    finally:
        if pool:pool.shutdown(wait=True,cancel_futures=True)
    (folder/'summary.json').write_text(json.dumps(dict(method='Shared reduced scalar equilibrium search; analytical six-loop LEEA',parameters=asdict(p),settings=v,workers_used=workers,depths=counts,limitations='Finite nitrogen and scalar root sampling; no continuation, exact fold location, or orbit stability. Branch matching is heuristic. Loop gains have length-dependent units; influence uses simple eigenvalues only. All three complex modes and influences exported; leading real influence plotted. Mixed three-state only.'),indent=2),encoding='utf-8')
    ctx.checkpoint(100,'Structural loop analysis completed',force=True)


def main():
    mp.freeze_support();return run_cli(run)
