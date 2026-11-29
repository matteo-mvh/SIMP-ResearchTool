"""Integrate the established SIMP RHS; export only areal biomass/resources."""
from dataclasses import replace
import json
import time
import numpy as np
from model.timeseries_config import parse_job
from app.core.control import load_args, StopRequested


def integrate(p, initial, duration, samples, checkpoint=lambda fraction:None, *, report=None):
    """Positive biomass coordinates, exact invariant zero-species faces."""
    from scripts.log_integration import decode, integrate_segment, physical
    initial=np.asarray(initial,dtype=float)
    state=initial/np.array([1.,1.,p.H])
    if not physical(state,p): raise ValueError('Initial state is outside the physical domain')
    active=state>0
    times=np.linspace(0,duration,samples)
    z=np.log(state[active]); last=0; chunks=[state[:,None]]; attempts=[]
    min_log=np.full(3,np.nan);min_log[active]=z
    def snapshot(status):
        y=np.concatenate(chunks,axis=1)
        area=np.vstack((y[0],y[1],y[2]*p.H,p.N_wc-y[0]-y[2]*p.H))
        diag=dict(status=status,coordinates='log biomass; zero species invariant',
                  last_valid_day=float(times[last]),last_state_area=area[:,-1].tolist(),
                  minimum_log_biomass=[float(x) if np.isfinite(x) else None for x in min_log],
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
    started=time.monotonic();datasets=[];event_summaries={}
    for i,h in enumerate(depths):
        partial=ctx.folder/f'timeseries_partial_H{h:g}.csv'
        diagnostic=ctx.folder/f'timeseries_diagnostics_H{h:g}.json'
        def report(t,y,info):
            tmp=partial.with_suffix('.tmp')
            np.savetxt(tmp,np.column_stack((t,y.T)),delimiter=',',
                       header='time_days,M_area,S_area,P_area,N_area',comments='')
            tmp.replace(partial)
            tmp=diagnostic.with_suffix('.tmp')
            tmp.write_text(json.dumps(info,indent=2,allow_nan=False),encoding='utf-8');tmp.replace(diagnostic)
        ph=replace(p,H=h)
        progress=lambda f:ctx.checkpoint(85*(i+f)/len(depths),f'Integrating depth {h:g} m')
        if actions:
            t,y,parameters,history,events=run_scenario(ph,initial,float(v['duration']),int(v['samples']),actions,progress,report)
            (ctx.folder/f'scenario_events_H{h:g}.json').write_text(json.dumps(events,indent=2,allow_nan=False),encoding='utf-8')
            event_summaries[str(h)]=dict(completed=sum(e['status']=='completed' for e in events),not_completed=sum(e['status']!='completed' for e in events))
        else:
            t,y=integrate(ph,initial,float(v['duration']),int(v['samples']),progress,report=report)
            parameters=[ph]*len(t);history=None;events=[]
        datasets.append((h,t,y,events))
        np.savetxt(ctx.folder/f'timeseries_H{h:g}.csv',np.column_stack((t,y.T)),delimiter=',',
                   header='time_days,M_area,S_area,P_area,N_area',comments='')
        partial.unlink(missing_ok=True)
        ctx.checkpoint(85*(i+1)/len(depths),f'Flux diagnostics at {h:g} m',force=True)
        export_fluxes(ctx.folder,h,t,y,parameters,history,events)
    for index,group in enumerate(groups):
        ctx.checkpoint(85+14*index/len(groups),f'Plotting {group}',force=True)
        rows=2 if len(depths)==4 else 1;cols=2 if len(depths)>1 else 1
        fig,axes=plt.subplots(rows,cols,figsize=(6*cols,4*rows),squeeze=False,sharex=True,sharey=True)
        for ax,(h,t,y,events) in zip(axes.flat,datasets):
            for key in group:
                ax.plot(t,y['MSPN'.index(key)],label=key,color=VARIABLE_COLORS[key if key in 'MS' else key+'_area'])
            for e in events:
                if 'start_day' not in e:continue
                ax.axvline(e['start_day'],color='.4',ls='--',lw=.8)
                if e.get('end_day',e['start_day'])>e['start_day']:ax.axvspan(e['start_day'],e['end_day'],color='.5',alpha=.09)
            ax.set(title=f'H = {h:g} m',xlabel='Time (days)',ylabel='Areal amount (mmol N/m²)')
            ax.grid(alpha=.2);ax.legend(frameon=False)
        fig.tight_layout();save(fig,ctx.folder/'figures',f'timeseries_{index+1:02d}_{group}')
    (ctx.folder/'summary.json').write_text(json.dumps({'seconds':time.monotonic()-started,
        'depths':depths,'plot_groups':groups,'scenario_enabled':bool(actions),'scenario_summary':event_summaries,'equation_source':'model/shared_eqn.py','units':'mmol N/m²'},indent=2))
    ctx.checkpoint(100,'Completed time series',force=True)


def main():
    values,ctx,_=load_args()
    try:run(values,ctx)
    except StopRequested:return 130
    return 0
