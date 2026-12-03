"""Sequential interventions. Ramps are explicitly discretized, never silently clipped."""
from dataclasses import replace, asdict
import numpy as np
from model.shared_eqn import solve_equilibria, rhs
from model.scenario_config import target_value
from scripts.log_integration import decode, physical, integrate_segment


def run_scenario(p, initial, duration, samples, actions, checkpoint=lambda f:None, report=None):
    if p.tau_D and len(initial)==3:
        initial = [*initial,0.]
    scale=np.array([1.,1.,p.H,p.H] if p.tau_D else [1.,1.,p.H]); state=np.asarray(initial,float)/scale
    if not physical(state,p):raise ValueError('Initial state outside physical domain')
    active=state>0
    z=np.log(state[:3][active[:3]])
    if p.tau_D:
        active[3]=True
        z=np.r_[z,state[3]]
    t=0.;grid=np.linspace(0,duration,samples);idx=1
    times=[];states=[];params=[];events=[];attempts=[];timeline=[];history=[];min_log=np.full(len(scale),np.inf);min_log[active]=z
    def store(day,y,par,side='sample'):
        times.append(float(day));states.append(np.r_[y[:3]*scale[:3],par.N_wc-y[0]-par.H*(y[2]+(y[3] if par.tau_D else 0.)),y[3:]*par.H]);params.append(par);history.append(side)
    def snapshot(status):
        y=np.asarray(states).T
        info=dict(status=status,last_valid_day=float(t),last_state_area=y[:,-1].tolist(),scenario_events=events,
                  minimum_log_biomass=[float(v) if np.isfinite(v) else None for v in min_log[:3]],
                  retry_count=sum(max(0,len(a['attempts'])-1) for a in attempts),segments=attempts)
        if report:report(np.asarray(times),y,info)
        return np.asarray(times),y,params,history,events
    def advance(end, *, audit=None):
        nonlocal t,z,idx,state
        if end<=t:return
        checkpoint(t/duration)
        start=t
        j=np.searchsorted(grid,end,side='right');sample=grid[idx:j];idx=j
        if active.any():
            sol,records=integrate_segment(p,z,(t,end),active=active,audit_times=sample,max_step=20.)
            attempts.append(dict(start=t,end=end,attempts=records))
            if sol is None:raise RuntimeError(f'Log integration failed after day {t:g}: {records[-1]["message"]}')
            min_log[active]=np.minimum(min_log[active],np.min(sol.y,axis=1))
            z=sol.y[:,-1];state=decode(z,active)
            ys=decode(sol.sol(sample),active) if len(sample) else np.empty((3,0))
            if audit is not None:audit(decode(sol.sol(np.linspace(start,end,6)),active))
        else:
            ys=np.zeros((3,len(sample)));state=np.zeros(3)
            if audit is not None:audit(np.zeros((3,6)))
        for day,y in zip(sample,ys.T):store(day,y,p)
        t=end
        if len(attempts)%10==0 or t>=duration:
            if not times or times[-1]!=t:store(t,state,p)
            snapshot('running')
    def advance_to(end):
        while t<end:advance(min(end,t+100.))
    def current(target):return float(state['MSP'.index(target)]*scale['MSP'.index(target)]) if target in 'MSP' else float(getattr(p,target))
    def apply(target,delta,fate,*,absolute_target=None):
        nonlocal p,state,z,active
        old=current(target)
        if target in 'MSP':
            k='MSP'.index(target);new=max(0.,old+delta) if absolute_target is None else absolute_target
            actual=new-old
            # Preserve log coordinates of all untouched species, even underflowed ones.
            logs=np.full(len(scale),-np.inf);logs[active]=z
            if new>0:logs[k]=np.log(new/scale[k])
            elif delta!=0 or absolute_target is not None:logs[k]=-np.inf
            newactive=np.isfinite(logs);newz=logs[newactive];newstate=decode(newz,newactive)
            newp=replace(p,N_wc=p.N_wc+actual) if fate=='export' and target in 'MP' and actual<0 else p
            if not physical(newstate,newp):raise ValueError('Intervention would exceed available water-column nitrogen; no automatic clipping')
            p,state,z,active=newp,newstate,newz,newactive
            min_log[active]=np.minimum(min_log[active],z)
            return actual
        new=old+delta if absolute_target is None else absolute_target
        if target=='tau_D' and bool(new)!=bool(p.tau_D):
            raise ValueError('Switching between three- and four-state models during a scenario requires separate runs.')
        newp=replace(p,**{target:new})
        if not physical(state,newp):raise ValueError('Nutrient reduction would make dissolved N negative; reduce the requested change or use a longer ramp')
        p=newp;return new-old
    store(0,state,p);snapshot('running')
    try:
        for number,a in enumerate(actions,1):
            if t>=duration and not (a['trigger']=='time' and a['day']==t):
                events.append(dict(action=number,name=a['name'],status='not_triggered',reason='simulation ended'));continue
            if a['trigger']=='time':
                if a['day']<t-1e-9:
                    events.append(dict(action=number,name=a['name'],status='not_triggered',reason='scheduled day passed while waiting for earlier action'));continue
                advance_to(min(duration,a['day']))
            else:
                # Compare with independently calculated, locally stable equilibria.
                eq=[np.asarray(e.biomass)*scale for e in solve_equilibria(p) if e.stability.classification=='stable']
                dwell=0.;last=None
                while t<duration and dwell<250.:
                    end=min(duration,t+25.);dt=end-t;matches=[]
                    def audit(ys):
                        yy=ys*scale[:,None]
                        speed=np.max(np.abs(np.array([rhs(0.,y,p)*scale for y in ys.T])),axis=0)
                        for i,q in enumerate(eq):
                            norm=np.maximum(np.abs(q),1.)
                            if np.max(np.abs(yy-q[:,None])/norm[:,None])<=2e-4 and np.max(speed/norm)<=1e-6:matches.append(i)
                    advance(end,audit=audit)
                    if len(matches)==1:
                        dwell=dwell+dt if last==matches[0] else dt;last=matches[0]
                    else:dwell=0.;last=None
                if dwell<250.:
                    events.append(dict(action=number,name=a['name'],status='not_triggered',reason='no stable equilibrium confirmed before duration'));continue
            start=t;old=current(a['target']);target=target_value(old,a);planned=target-old
            event=dict(action=number,**a,status='running',start_day=t,initial_value=old,target_value=target,planned_change=planned,applied_change=0.,N_wc_before=p.N_wc)
            events.append(event)
            store(t,state,p,'before_action')
            if a['shape']=='instant':
                event['applied_change']=apply(a['target'],planned,a['fate'],absolute_target=target)
                store(t,state,p,'after_action')
            else:
                # Prescribed cumulative intervention amount; ecology runs between increments.
                # At least 100 increments, normally <=1 day; cap 2000 to bound overhead.
                n=min(2000,max(100,int(np.ceil(a['ramp_days']))));prev=0.
                for j in range(1,n+1):
                    end=start+a['ramp_days']*j/n
                    actual_end=min(duration,end);advance_to(actual_end)
                    f=(actual_end-start)/a['ramp_days'];f=min(1.,max(0.,f));f=f if a['shape']=='linear' else f*f*(3-2*f)
                    store(t,state,p,'before_increment')
                    event['applied_change']+=apply(a['target'],planned*(f-prev),a['fate']);prev=f
                    store(t,state,p,'after_increment')
                    if t>=duration:break
                event['ramp_steps']=j;event['ramp_step_days']=a['ramp_days']/n
            complete=a['shape']=='instant' or t>=start+a['ramp_days']-1e-8
            shortfall=planned-event['applied_change']
            event.update(status='completed' if complete and abs(shortfall)<=1e-8*max(1.,abs(planned)) else 'partial',
                         end_day=t,final_value=current(a['target']),N_wc_after=p.N_wc,unapplied_change=shortfall)
            if complete and event['status']=='partial':event['reason']='Requested amount not fully applied (available biomass exhausted)'
            snapshot('running')
        advance_to(duration)
        if times[-1]!=duration:store(duration,state,p)
        return snapshot('completed')
    except Exception:
        if events and events[-1]['status']=='running':events[-1]['status']='failed';events[-1]['end_day']=t
        if times[-1]!=t:store(t,state,p)
        snapshot('failed');raise
