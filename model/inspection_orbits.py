"""Bounded, dimension-independent periodic-attractor discovery for inspection.

Uses the actual backend dynamics and full conservative Jacobian. Searches are
heuristic: a negative result never excludes periodic or other attractors.
"""
from dataclasses import dataclass
from types import SimpleNamespace
from time import monotonic
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
from scipy.signal import find_peaks
from scipy.sparse import csc_matrix, eye, kron


@dataclass
class Orbit:
    community: str
    period: float
    states: np.ndarray  # samples by state, endpoint included
    multipliers: np.ndarray
    closure: float


@dataclass
class SearchResult:
    orbits: list
    attempts: int
    candidates: int
    unresolved: int
    status: str
    seconds: float


class SearchStopped(Exception):
    pass


def _guard(cancel, deadline):
    if cancel is not None and cancel.is_set(): raise SearchStopped('cancelled')
    if monotonic() >= deadline: raise SearchStopped('time budget reached')


def _scale(b, y):
    p=b.p
    return np.maximum(np.abs(y),np.r_[max(1.,p.N_wc),max(1.,p.N_wc),np.full(b.n-2,max(1.,p.N_wc/p.H))]*.02)


def _active(b, face):
    active=np.ones(b.n,dtype=bool)
    active[0]='M' in face; active[1]='S' in face
    if hasattr(b,'P'): active[b.P]='P' in face
    else: active[2]='P' in face
    return np.flatnonzero(active)


def _integrate(b, y, duration, cancel, deadline, *, dense=True, rtol=2e-8, scale=None):
    scale=_scale(b,y) if scale is None else scale
    def rhs(t,z):
        _guard(cancel,deadline)
        return b.rhs(t,z*scale)/scale
    def jac(t,z):
        _guard(cancel,deadline)
        return b.jacobian(z*scale)*scale[None,:]/scale[:,None]
    # LSODA avoids explicit diffusion stability restrictions. No clipping,
    # artificial extinction threshold or equilibrium-only gradient constraints.
    sol=solve_ivp(rhs,(0.,duration),np.asarray(y)/scale,method='LSODA',jac=jac,
                  rtol=rtol,atol=rtol*.015,dense_output=dense)
    if not sol.success: raise ArithmeticError(sol.message)
    return sol,scale


def _layered_log_integrate(b, y, duration, cancel, deadline, *, rtol=2e-8, scale=None, restart=None):
    """Use exactly the time-series log field; carry log coordinates across chunks."""
    from scripts.layered_timeseries import coordinates
    if restart is None:
        z,decode,field,jac=coordinates(b,np.asarray(y,float))
    else:
        z,decode,field,jac=restart
    scale=_scale(b,y) if scale is None else scale
    def fun(t,q):
        _guard(cancel,deadline)
        return field(t,q)
    def derivative(t,q):
        _guard(cancel,deadline)
        return jac(t,q)
    for method in ('LSODA','BDF'):
        try:
            sol=solve_ivp(fun,(0.,duration),z,method=method,jac=derivative,
                          rtol=rtol,atol=rtol*.015,dense_output=True)
            if not sol.success: raise ArithmeticError(sol.message)
            states=decode(sol.y)
            if not _physical(b,states.T): raise ArithmeticError('Nonphysical trajectory')
            def dense(t):
                values=decode(sol.sol(t))
                return values/scale.reshape((-1,)+(1,)*(values.ndim-1))
            wrapped=SimpleNamespace(sol=dense,y=states/scale[:,None])
            return wrapped,scale,(sol.y[:,-1].copy(),decode,field,jac)
        except (ArithmeticError,ValueError,FloatingPointError,np.linalg.LinAlgError,RuntimeError) as exc:
            error=exc
    raise ArithmeticError(str(error))


def _physical(b, states, tol=1e-6):
    return all(b.physical(y,tol=tol*max(1.,b.p.N_wc)) for y in np.atleast_2d(states))


def _return_candidate(b, sol, scale, duration, hint):
    # Inspect only the current chunk, with adaptive sampling density. Peaks are
    # refined using the actual ODE slope, not a local per-capita growth proxy.
    count=int(np.clip(np.ceil(duration/max(hint,1e-6)*64)+1,513,4097))
    times=np.linspace(0.,duration,count); z=sol.sol(times).T
    tail=z[len(z)//4:]; amplitude=np.ptp(tail,axis=0)
    norm=np.maximum(1.,np.max(np.abs(tail),axis=0))
    for component in np.argsort(amplitude/norm)[::-1][:3]:
        if amplitude[component]/norm[component]<2e-4: continue
        peaks,_=find_peaks(z[:,component],prominence=amplitude[component]*.04)
        peaks=peaks[peaks>=len(z)//4]
        if len(peaks)<4: continue
        def slope(t): return b.rhs(t,sol.sol(t)*scale)[component]
        events=[]
        for k in peaks[-13:]:
            lo,hi=times[k-1],times[k+1]
            if slope(lo)>0 and slope(hi)<0:
                events.append(brentq(slope,lo,hi,xtol=1e-10))
        # Multi-peak cycles can require several returns to the same section.
        for stride in (1,2,3):
            if len(events)<1+3*stride: continue
            t=np.array(events[::-stride][:4][::-1]); periods=np.diff(t)
            if np.ptp(periods)>3e-4*periods[-1]: continue
            returns=sol.sol(t).T
            if np.max(np.ptp(returns,axis=0)/norm)>2e-5: continue
            return returns[-2]*scale,float(periods[-1])
    return None


def cycle_spectrum(b,y,period,cancel=None,deadline=float('inf')):
    """Independent tight closure integration and full Floquet spectrum.

    Tangent equations are integrated in scaled coordinates. Larger systems use
    a sparse block Jacobian (one block per tangent column), not a dense n²×n²
    numerical Jacobian. All invasion directions are included.
    """
    _guard(cancel,deadline)
    if not np.isfinite(period) or period<=0: return None
    y=np.asarray(y,dtype=float); n=len(y); scale=_scale(b,y)
    if hasattr(b,'L'):
        sol,_,_=_layered_log_integrate(b,y,period,cancel,deadline,rtol=2e-10,scale=scale)
    else:
        sol,_=_integrate(b,y,period,cancel,deadline,rtol=2e-10,scale=scale)
    states=sol.sol(np.linspace(0.,period,193)).T*scale
    norm=np.maximum(scale,np.max(np.abs(states),axis=0))
    closure=float(np.max(np.abs(states[-1]-states[0])/norm))
    amplitude=float(np.max(np.ptp(states,axis=0)/norm))
    if closure>2e-5 or amplitude<2e-4 or not _physical(b,states): return None
    def J(t): return b.jacobian(sol.sol(t)*scale)*scale[None,:]/scale[:,None]
    from model.shared_eqn import Parameters
    keep=np.ones(n,dtype=bool); blocks=[]
    if isinstance(b.p,Parameters):
        # The linearized flow is block triangular on an invariant face.
        # Only diagonal blocks contribute multipliers; retain *all* blocks.
        for i in (0,1):
            if y[i]==0 or (i==1 and (y[0]==0 or b.p.g_M==0)):
                keep[i]=False; blocks.append(np.array([i]))
        phy=np.arange(n)[b.P] if hasattr(b,'L') else np.array([2])
        if not y[phy].any():
            keep[phy]=False; blocks.append(phy)
    if keep.any(): blocks.append(np.flatnonzero(keep))
    eigenvalues=[]
    for ids in blocks:
        size=len(ids)
        def local(t):
            _guard(cancel,deadline)
            return J(t)[np.ix_(ids,ids)]
        if size==1:
            # Scalar transverse multiplier exp(integral lambda dt). Logarithmic
            # integration also handles very strongly damped invasion modes.
            growth=solve_ivp(lambda t,v:local(t)[0],(0.,period),[0.],rtol=2e-8,atol=2e-10)
            if not growth.success: return None
            eigenvalues.append(np.exp(growth.y[0,-1]))
            continue
        def tangent(t,v):
            return (local(t)@v.reshape(size,size,order='F')).ravel(order='F')
        method='LSODA' if size<=6 else 'BDF'
        if size<=6:
            def tangent_jac(t,v): return np.kron(np.eye(size),local(t))
        else:
            identity=eye(size,format='csc')
            def tangent_jac(t,v): return kron(identity,csc_matrix(local(t)),format='csc')
        variation=solve_ivp(tangent,(0.,period),np.eye(size).ravel(order='F'),method=method,
                            jac=tangent_jac,rtol=2e-8,atol=2e-10)
        if not variation.success: return None
        eigenvalues.extend(np.linalg.eigvals(variation.y[:,-1].reshape(size,size,order='F')))
    eig=np.asarray(eigenvalues,complex)
    phase=int(np.argmin(abs(eig-1.)))
    if abs(eig[phase]-1.)>4e-4: return None
    return states,eig,closure


def verify_cycle(b,y,period,cancel=None,deadline=float('inf')):
    """Return the sampled cycle only when all non-phase multipliers are attracting."""
    checked=cycle_spectrum(b,y,period,cancel,deadline)
    if checked is None: return None
    states,eig,closure=checked
    phase=int(np.argmin(abs(eig-1.)))
    if np.max(abs(np.delete(eig,phase)),initial=0.)>=1.-2e-4: return None
    return states,eig,closure


def _face(b, y):
    t=b.totals(y)
    return ''.join(c for c,k in (('M','M'),('S','S'),('P','P_area')) if t[k]>1e-7) or '0'


def _seed(b,face,weights):
    p=b.p; m,s,phy=weights
    M=p.N_wc*m if 'M' in face else 0.; S=max(1.,p.K_G_S)*s if 'S' in face else 0.
    P=p.N_wc*phy/p.H if 'P' in face else 0.
    if hasattr(b,'P'):
        return b.pack(M,S,np.full(b.L,P),np.zeros(b.L),np.full(b.L,(p.N_wc-M)/p.H-P))
    return np.r_[M,S,P,0.] if p.tau_D else np.r_[M,S,P]


def candidates(b,equilibria,broad=False):
    """Prioritise resident unstable complex modes; bounded exploratory seeds."""
    seeds=[]; exploratory=[]
    for e in equilibria:
        face=e.community; y=np.asarray(e.biomass,float); ids=_active(b,face)
        if face=='0' or len(ids)<2: continue
        J=b.jacobian(y)[np.ix_(ids,ids)]
        vals,vecs=np.linalg.eig(J)
        modes=sorted((k for k,v in enumerate(vals) if v.imag>1e-7),key=lambda k:-vals[k].real)
        if not modes: continue
        k=modes[0]; v=vals[k]; hint=float(np.clip(2*np.pi/v.imag,1.,4000.))
        if v.real>1e-9:
            base=_scale(b,y); direction=vecs[:,k].real
            if np.linalg.norm(direction/base[ids])<1e-12: direction=vecs[:,k].imag
            direction=direction/max(1e-30,np.max(abs(direction)/base[ids]))
            for sign in (1.,-1.):
                for factor in (.05,.015,.003,.0003):
                    trial=y.copy(); trial[ids]+=sign*factor*direction
                    if b.physical(trial,tol=0.) and np.all(trial[ids]>=0.):
                        seeds.append((float(v.real),trial,hint,face)); break
                else:
                    continue
                if not broad: break
        elif broad:
            exploratory.append((0.,_seed(b,face,(.25,1.3,.25)),hint,face))
    seeds.sort(key=lambda z:-z[0])
    # A small off-equilibrium MSP probe also checks beyond local unstable foci.
    # Additional deterministic face probes are optional; no exhaustive claim.
    if b.p.N_wc>0 and b.p.I_0>0:
        faces=('MSP','MP','SP','P','MS','M') if broad else ('MSP',)
        for face in faces:
            if face!='MSP' and not any(e.community==face for e in equilibria): continue
            local=[s[2] for s in seeds+exploratory if s[3]==face]
            exploratory.append((0.,_seed(b,face,(.18,.65,.45)),local[0] if local else 100.,face))
            if broad: exploratory.append((0.,_seed(b,face,(.65,2.,.06)),local[0] if local else 100.,face))
    from model.shared_eqn import Parameters, get_orbit_exclusion
    proposals=seeds+exploratory
    if isinstance(b.p,Parameters):
        # A seed can approach a cycle on any subface. Discard it only when
        # every possible limiting face has a sufficient exclusion.
        decisions={}
        def possible(face):
            if face not in decisions:
                subfaces=(f for f in ('M','S','P','MS','MP','SP','MSP') if set(f)<=set(face))
                decisions[face]=any(get_orbit_exclusion(b,f) is None for f in subfaces)
            return decisions[face]
        proposals=[q for q in proposals if possible(q[3])]
    return proposals[:(20 if broad else 8)]


def _near_stable(b,y,equilibria):
    for e in equilibria:
        if e.stability.classification!='stable': continue
        q=np.asarray(e.biomass); scale=_scale(b,q)
        if np.max(abs(y-q)/scale)<2e-5 and np.max(abs(b.rhs(0.,y))/scale)<2e-7: return True
    return False


def _same(a,b,backend):
    if abs(a.period-b.period)>0.005*max(a.period,b.period): return False
    if a.community!=b.community: return False
    scale=np.maximum(_scale(backend,a.states[0]),np.max(abs(a.states),axis=0))
    return np.min(np.max(abs(a.states-b.states[0])/scale,axis=1))<.035 and np.max(abs(np.mean(a.states,0)-np.mean(b.states,0))/scale)<.015


def search_orbits(backend,equilibria,*,broad=False,cancel=None,progress=None,wall_seconds=None):
    start=monotonic(); deadline=start+(wall_seconds if wall_seconds is not None else (90. if broad else 25.))
    found=[]; attempts=unresolved=0; status='search completed'; seeds=candidates(backend,equilibria,broad)
    for _,initial,hint,face in seeds:
        try:
            _guard(cancel,deadline); attempts+=1
            if progress: progress(f'Checking {face} seed {attempts}/{len(seeds)} · {len(found)} verified')
            y=initial; elapsed=0.; finished=False; restart=None
            cap=20000. if broad else 8000.
            # Continue until the actual simulated-day cap, rather than a fixed
            # number of short chunks (short period hints used to end too early).
            k=0
            while elapsed<cap:
                duration=min(cap-elapsed,max(40.,12*hint)*(1.5**min(k,6)))
                k+=1
                if duration<=0: break
                if hasattr(backend,'L'):
                    sol,scale,restart=_layered_log_integrate(backend,y,duration,cancel,deadline,restart=restart)
                else:
                    sol,scale=_integrate(backend,y,duration,cancel,deadline)
                elapsed+=duration; y=sol.y[:,-1]*scale
                if not _physical(backend,y): break
                if _near_stable(backend,y,equilibria): finished=True; break
                proposal=_return_candidate(backend,sol,scale,duration,hint)
                if proposal:
                    checked=verify_cycle(backend,*proposal,cancel=cancel,deadline=deadline)
                    if checked:
                        states,eig,closure=checked
                        orbit=Orbit(_face(backend,states.mean(0)),proposal[1],states,eig,closure)
                        if not any(_same(o,orbit,backend) for o in found): found.append(orbit)
                        finished=True; break
                    hint=proposal[1]
            if not finished: unresolved+=1
        except SearchStopped as exc:
            status=str(exc); unresolved+=1; break
        except (ArithmeticError,ValueError,np.linalg.LinAlgError,FloatingPointError,RuntimeError):
            unresolved+=1
    return SearchResult(found,attempts,len(seeds),unresolved,status,monotonic()-start)
