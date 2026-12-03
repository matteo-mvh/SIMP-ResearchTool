"""Integrate the established SIMP RHS; export only areal biomass/resources."""
from dataclasses import replace
import json
import time
import numpy as np
from model.timeseries_config import parse_job
from app.core.control import run_cli


def _write_output(path, writer, *, optional=False):
    """Atomic output with bounded retries for transient Windows file locks.

    Debug snapshots are best-effort; essential results still raise on failure.
    Use a unique temporary sibling and close it before writing (Windows).
    """
    import os
    import tempfile
    import sys
    from pathlib import Path
    path = Path(path)
    tmp = None
    try:
        fd, name = tempfile.mkstemp(prefix=path.name+'.', suffix='.debugtmp', dir=path.parent)
        tmp = Path(name)
        os.close(fd)
        writer(tmp)
        for attempt in range(7):
            try:
                os.replace(tmp, path)
                return True
            except PermissionError:
                if attempt == 6:
                    raise
                time.sleep(min(.05*2**attempt, .8))
    except OSError as exc:
        if not optional:
            raise
        print(f'WARNING: Debug snapshot not updated: {path.name}: {exc}', file=sys.stderr, flush=True)
        return False
    finally:
        if tmp is not None:
            try:
                tmp.unlink(missing_ok=True)
            except OSError as exc:
                print(f'WARNING: Temporary snapshot cleanup deferred: {tmp.name}: {exc}', file=sys.stderr, flush=True)


def _remove_partial(path):
    try:
        path.unlink(missing_ok=True)
    except OSError as exc:
        import sys
        print(f'WARNING: Partial snapshot cleanup deferred: {path.name}: {exc}', file=sys.stderr, flush=True)


def integrate(p, initial, duration, samples, checkpoint=lambda fraction:None, *, report=None):
    """Positive biomass coordinates, exact invariant zero-species faces."""
    from scripts.log_integration import decode, integrate_segment, physical
    initial=np.asarray(initial,dtype=float)
    if p.tau_D and initial.size == 3:
        initial = np.r_[initial,0.]
    scale = np.array([1.,1.,p.H,p.H] if p.tau_D else [1.,1.,p.H])
    state=initial/scale
    if not physical(state,p): raise ValueError('Initial state is outside the physical domain')
    active=state>0
    times=np.linspace(0,duration,samples)
    if p.tau_D:
        active[3] = True
        z = np.r_[np.log(state[:3][active[:3]]), state[3]]
    else:
        z = np.log(state[active])
    last=0; chunks=[state[:,None]]; attempts=[]
    min_log=np.full(len(active),np.nan);min_log[active]=z
    def snapshot(status):
        y=np.concatenate(chunks,axis=1)
        area=np.vstack((y[0],y[1],y[2]*p.H,p.N_wc-y[0]-y[2]*p.H))
        if p.tau_D:
            area[3] -= y[3]*p.H
            area = np.vstack((area,y[3]*p.H))
        diag=dict(status=status,coordinates='log biomass; zero species invariant',
                  last_valid_day=float(times[last]),last_state_area=area[:,-1].tolist(),
                  minimum_log_biomass=[float(x) if np.isfinite(x) else None for x in min_log[:3]],
                  retry_count=sum(max(0,len(a['attempts'])-1) for a in attempts),segments=attempts)
        if report is not None:report(times[:last+1],area,diag)
        return area
    snapshot('running')
    for end in np.unique(np.linspace(1,samples-1,min(100,samples-1),dtype=int)):
        checkpoint(last/(samples-1))
        if active.any():
            sol,records=integrate_segment(p,z,(times[last],times[end]),active=active,
                                         audit_times=times[last:end+1],max_step=20.)
            attempts.append(dict(start=float(times[last]),end=float(times[end]),attempts=records))
            if sol is None:
                snapshot('failed')
                raise RuntimeError(f'Log integration failed after day {times[last]:g}: {records[-1]["message"]}')
            z=sol.y[:,-1]
            min_log[active]=np.minimum(min_log[active],np.min(sol.y,axis=1))
            chunks.append(decode(sol.sol(times[last+1:end+1]),active))
        else:
            chunks.append(np.zeros((3,end-last)))
        last=end
        # Retain partial trajectories during the run, not just after completion.
        if len(attempts)%10==0 or last==samples-1:snapshot('running')
    return times,snapshot('completed')


def run(values,ctx):
    ctx.checkpoint(0,'Preparing time integration',force=True)
    from scripts.continuation_plots import plt,save,VARIABLE_COLORS
    p,depths,groups,initial,v=parse_job(values)
    from model.scenario_config import parse_scenario
    from scripts.scenario_runner import run_scenario
    from scripts.timeseries_fluxes import export_fluxes
    actions=parse_scenario(v)
    layered = v['n_layers']>1
    if layered:
        from model.backend import LayerSettings
        from scripts.layered_timeseries import integrate_layered, export_layered
        settings=LayerSettings(v['n_layers'],v['K_z'])
    started=time.monotonic();datasets=[];event_summaries={}
    for i,h in enumerate(depths):
        partial=ctx.folder/f'timeseries_partial_H{h:g}.csv'
        diagnostic=ctx.folder/f'timeseries_diagnostics_H{h:g}.json'
        def report(t,y,info):
            _write_output(partial,lambda tmp:np.savetxt(tmp,np.column_stack((t,y.T)),delimiter=',',
                          header='time_days,M_area,S_area,P_area,N_area'+(',D_area' if p.tau_D else ''),comments=''),optional=True)
            _write_output(diagnostic,lambda tmp:tmp.write_text(json.dumps(info,indent=2,allow_nan=False),
                          encoding='utf-8'),optional=True)
        ph=replace(p,H=h)
        progress=lambda f:ctx.checkpoint(85*(i+f)/len(depths),f'Integrating depth {h:g} m')
        if actions:
            t,y,parameters,history,events=run_scenario(ph,initial,float(v['duration']),int(v['samples']),actions,progress,report)
            _write_output(ctx.folder/f'scenario_events_H{h:g}.json',lambda tmp:tmp.write_text(json.dumps(events,indent=2,allow_nan=False),encoding='utf-8'))
            event_summaries[str(h)]=dict(completed=sum(e['status']=='completed' for e in events),not_completed=sum(e['status']!='completed' for e in events))
        elif layered:
            t,y,profiles,states,info=integrate_layered(ph,initial,float(v['duration']),int(v['samples']),settings.n_layers,settings.K_z,progress,report=report)
            events=[]
        else:
            t,y=integrate(ph,initial,float(v['duration']),int(v['samples']),progress,report=report)
            parameters=[ph]*len(t);history=None;events=[]
        datasets.append((h,t,y,events))
        _write_output(ctx.folder/f'timeseries_H{h:g}.csv',lambda tmp:np.savetxt(tmp,np.column_stack((t,y.T)),delimiter=',',
                      header='time_days,M_area,S_area,P_area,N_area'+(',D_area' if p.tau_D else ''),comments=''))
        _remove_partial(partial)
        ctx.checkpoint(85*(i+1)/len(depths),f'Flux diagnostics at {h:g} m',force=True)
        if layered:
            export_layered(ctx.folder,h,t,profiles,states,ph,settings)
        else:
            export_fluxes(ctx.folder,h,t,y,parameters,history,events)
    for index,group in enumerate(groups):
        ctx.checkpoint(85+14*index/len(groups),f'Plotting {group}',force=True)
        rows=2 if len(depths)==4 else 1;cols=2 if len(depths)>1 else 1
        fig,axes=plt.subplots(rows,cols,figsize=(6*cols,4*rows),squeeze=False,sharex=True,sharey=True)
        for ax,(h,t,y,events) in zip(axes.flat,datasets):
            for key in group:
                if key=='D':
                    series=y[4] if len(y)==5 else np.zeros_like(t)
                    color='#876644'
                else:
                    series=y['MSPN'.index(key)]
                    color=VARIABLE_COLORS[key if key in 'MS' else key+'_area']
                ax.plot(t,series,label=key,color=color)
            for e in events:
                if 'start_day' not in e:continue
                ax.axvline(e['start_day'],color='.4',ls='--',lw=.8)
                if e.get('end_day',e['start_day'])>e['start_day']:ax.axvspan(e['start_day'],e['end_day'],color='.5',alpha=.09)
            ax.set(title=f'H = {h:g} m',xlabel='Time (days)',ylabel='Areal amount (mmol N/m²)')
            ax.grid(alpha=.2);ax.legend(frameon=False)
        fig.tight_layout();save(fig,ctx.folder/'figures',f'timeseries_{index+1:02d}_{group}')
    _write_output(ctx.folder/'summary.json',lambda tmp:tmp.write_text(json.dumps({'seconds':time.monotonic()-started,
        'depths':depths,'plot_groups':groups,'scenario_enabled':bool(actions),'scenario_summary':event_summaries,'equation_source':'model/layered.py' if layered else 'model/shared_eqn.py','n_layers':v['n_layers'],'K_z':v['K_z'],'units':'mmol N/m²'},indent=2),encoding='utf-8'))
    ctx.checkpoint(100,'Completed time series',force=True)


def main():
    return run_cli(run)
