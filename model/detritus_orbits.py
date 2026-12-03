"""Small trajectory-based orbit screen for positive detritus turnover."""
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
from model.shared_eqn import per_capita, rhs, jacobian
from scripts.log_integration import decode, integrate_segment


def trajectory(p, state, days):
    active = np.r_[state[:3]>0,True]
    initial = np.r_[np.log(state[:3][active[:3]]),state[3]]
    sol, notes = integrate_segment(p,initial,(0.,days),active=active)
    if sol is None:
        raise ArithmeticError(notes[-1]['message'])
    return lambda t:decode(sol.sol(t),active)


def check_return(p, sample, days, period_hint):
    """Check repeated returns, full-state closure and transverse stability."""
    t = np.linspace(max(0.,days-6*period_hint),days,481)
    states = sample(t)
    scale = np.maximum(1.,states.max(axis=1))
    species = int(np.argmax(np.ptp(states[:3],axis=1)/scale[:3]))
    component = states[species]
    if np.ptp(component) < 1e-4*scale[species]:
        return None
    peaks = np.flatnonzero((component[1:-1]>component[:-2]) &
                           (component[1:-1]>component[2:]))+1
    if len(peaks)<4:
        return None
    def slope(day):
        return per_capita(sample(day),p)[species]
    times = []
    for i in peaks[-4:]:
        if slope(t[i-1])*slope(t[i+1])>0:
            return None
        times.append(brentq(slope,t[i-1],t[i+1]))
    periods = np.diff(times)
    if np.ptp(periods)>2e-4*periods[-1]:
        return None
    returns = sample(np.array(times))
    if np.max(np.ptp(returns,axis=1)/scale)>2e-5:
        return None
    a,b=times[-2:]
    def variation(day, flat):
        return (jacobian(sample(day),p) @ flat.reshape(4,4)).ravel()
    sol=solve_ivp(variation,(a,b),np.eye(4).ravel(),method='LSODA',rtol=1e-9,atol=1e-11)
    if not sol.success:
        return None
    eig=np.linalg.eigvals(sol.y[:,-1].reshape(4,4))
    trivial=np.argmin(abs(eig-1))
    if abs(eig[trivial]-1)>2e-4 or max(abs(np.delete(eig,trivial)))>=1-2e-4:
        return None
    path=sample(np.linspace(a,b,129)).T
    return dict(period=float(b-a), state=path[0].tolist(), path=path.tolist(),
                floquet=[[float(z.real),float(z.imag)] for z in eig])


def find_cycles(p, equilibria):
    """One deterministic perturbation per unstable resident complex pair."""
    found=[]
    for e in equilibria:
        state=np.array(e.biomass)
        ids=np.flatnonzero(state>0)
        if len(ids)<2:
            continue
        ev, vectors=np.linalg.eig(jacobian(state,p)[np.ix_(ids,ids)])
        for k,z in enumerate(ev):
            if z.real<=0 or z.imag<=1e-7:
                continue
            period=2*np.pi/z.imag
            days=min(20000.,max(25*period,8/z.real))
            if days<6*period:
                continue
            perturb=vectors[:,k].real/np.maximum(state[ids],1e-12)
            initial=state.copy()
            initial[ids]*=np.exp(.05*perturb/max(abs(perturb)))
            if initial[0]+p.H*(initial[2]+initial[3])>=p.N_wc:
                initial[ids]=state[ids]*.98
            sample=trajectory(p,initial,days)
            orbit=check_return(p,sample,days,period)
            if orbit is None:
                # Weakly unstable foci can take thousands of days to approach
                # their cycle. Resume once without rerunning the transient.
                sample=trajectory(p,sample(days),days)
                orbit=check_return(p,sample,days,period)
            if orbit:
                found.append(dict(orbit,community=e.community))
    return found

def scan_cycles(data, base, axes, options, report, folder):
    from dataclasses import replace
    from itertools import product
    from model.shared_eqn import solve_equilibria
    from scripts.continuation_runner import write_csv,write_json
    from scripts.continuation_fluxes import cycle_flux_statistics
    dim=len(axes)
    count=int(options['discovery_points'] if dim==1 else options['cycle_grid'])
    grid=list(product(np.linspace(0,1,count),repeat=dim))
    if dim==2 and options.get('cycle_strategy')=='off':
        grid=[]
    locations=[]
    cycles=[]
    for i,coords in enumerate(grid):
        report(f'Detritus orbit screen {i+1}/{len(grid)}')
        par=replace(base,**{ax.name:ax.physical(v) for ax,v in zip(axes,coords)})
        eq=solve_equilibria(par)
        stable='+'.join(e.community for e in eq if e.stability.classification=='stable')
        point=dict(zip('uv',coords))
        point.update(zip('xy',[ax.physical(v) for ax,v in zip(axes,coords)]))
        point.update(stable_equilibria=stable)
        try:
            found=find_cycles(par,eq)
            status='verified_periodic' if found else 'cycle_not_confirmed'
        except (ArithmeticError,ValueError,np.linalg.LinAlgError) as error:
            status='integration_unresolved'
            point['error']=str(error)
            found=[]
        location=dict(point,status=status,stable_cycle_found=bool(found),stable_equilibrium_count=sum(
            e.stability.classification=='stable' for e in eq))
        location['attractor_class']=('coexistence' if stable else 'stable_cycle_no_stable_equilibrium_found') if found else (
            'stable_equilibrium_cycle_not_confirmed' if stable else 'unresolved')
        locations.append(location)
        for orbit in found:
            path=np.array(orbit.pop('path')).T
            row=dict(point,**orbit,status=status,stable_cycle_found=True,stability='stable',
                     coexistence_eq_and_cycle=bool(stable),flux_statistics=cycle_flux_statistics(path,par))
            amounts=[path[0],path[1],par.H*path[2],par.H*path[3],par.N_wc-path[0]-par.H*(path[2]+path[3])]
            for name,values in zip(('M','S','P_area','D_area','N_area'),amounts):
                row.update({name+'_min':float(min(values)),name+'_max':float(max(values)),
                            name+'_mean':float(np.mean((values[1:]+values[:-1])/2))})
            cycles.append(row)
            if 'period' not in location:
                location.update(row)
    data['stable_orbits']=data['oscillations']=cycles
    payload=dict(status='completed' if grid else 'disabled',method='resident mode perturbation and full-state returns',
                 locations=locations,coverage=dict(checked_locations=len(grid)),branches=[],hopf=[],attempts=[])
    if dim==1:
        payload['sampling_coordinates']=[float(u) for (u,) in grid]
    data['periodic_analysis']=payload
    write_csv(folder/f'stable_orbit_scan_H{base.H:g}.csv',locations)
    write_json(folder/f'periodic_H{base.H:g}.json',dict(payload,cycles=cycles))


def basin_targets(p, eq, enabled):
    from scripts.phase_space import COLORS
    targets=[]
    for e in eq:
        n=1+sum(t.get('community')==e.community for t in targets)
        y=np.array(e.biomass)
        targets.append(dict(id=e.community+(f' {n}' if n>1 else ''),community=e.community,
                            kind='equilibrium',color=COLORS[e.community],stable=e.stability.classification,
                            state=(y[:3]*[1,1,p.H]).tolist(),full_state=y.tolist()))
    for i,orbit in enumerate(find_cycles(p,eq) if enabled else ()):
        path=np.array(orbit['path'])
        targets.append(dict(id=f'Verified cycle {i+1}',kind='cycle',stable='stable',color='#c03985',
                            full_path=path.tolist(),path=(path[:,:3]*[1,1,p.H]).tolist(),period=orbit['period']))
    return targets,dict(status='resident mode screen' if enabled else 'disabled')


def classify_basin(p, targets, days, state):
    sample=trajectory(p,np.r_[state,0.],days)
    end=sample(days)
    matches=[]
    for i,target in enumerate(targets):
        if target['stable']!='stable':
            continue
        if target['kind']=='equilibrium':
            y=np.array(target['full_state'])
            scale=np.maximum(1.,y)
            tail=sample(np.linspace(.95*days,days,9))
            if np.max(abs(tail-y[:,None])/scale[:,None])<2e-4 and max(abs(rhs(days,end,p))/scale)<1e-6:
                matches.append(i)
        elif days>=6*target['period']:
            orbit=check_return(p,sample,days,target['period'])
            if orbit and abs(orbit['period']/target['period']-1)<.002:
                old=np.array(target['full_path'])
                new=np.array(orbit['path'])
                scale=np.maximum(1.,old.max(axis=0))
                if np.max(abs(old-new)/scale)<.01:
                    matches.append(i)
    return dict(label=matches[0] if len(matches)==1 else -1,days=days,
                reason='matched attractor' if len(matches)==1 else 'unresolved at horizon',
                last_state_area=(end*[1,1,p.H,p.H]).tolist(),backend='four_state_lsoda')
