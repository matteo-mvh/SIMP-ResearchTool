"""Numerical discovery, event seeding and geometry shared by continuation engines."""
from collections import OrderedDict
from dataclasses import replace
import numpy as np
from scipy.optimize import linear_sum_assignment, least_squares, brentq
from model.shared_eqn import (detritus_source, per_capita, rhs, resources, jacobian,
                              classify_stability, solve_equilibria, get_eigenvalues)

_geometry = OrderedDict()

def parameters_at(base, axes, coordinates):
    return replace(base, **{axis.name: float(axis.physical(t)) for axis, t in zip(axes, coordinates)})


def point_record(base, axes, coordinates, state, face, *, equilibrium=None, event=None):
    if not np.all(np.isfinite(state)) or not np.all(np.isfinite(coordinates)):
        raise ValueError('Nonfinite continuation point')
    p = parameters_at(base, axes, coordinates)
    present = [i for i, c in enumerate('MSP') if c in face]
    if present and min(state[present]) < 1e-8:
        raise ValueError('Resident biomass reached a presence boundary')
    _, N = resources(state, p)
    growth = per_capita(state, p)
    residual = float(np.max(np.abs(rhs(0.,state,p))))
    if N < -1e-8 or residual > 1e-7 or (present and max(abs(growth[present])) > 1e-8):
        raise ValueError('Point failed physical-domain/stationarity checks')
    matrix=jacobian(state,p) if event is not None and event[0]!='invasion' else None
    stability = equilibrium.stability if equilibrium is not None else classify_stability(state,p,matrix=matrix)
    record = dict(community=face, H=p.H, M=float(state[0]), S=float(state[1]),
                  P=float(state[2]), N=float(N), P_area=float(state[2]*p.H), N_area=float(N*p.H),
                  stability=stability.classification, max_real=stability.spectral_abscissa,
                  residual=residual)
    if p.tau_D:
        if state[3]<-1e-9: raise ValueError('Negative detritus')
        record.update(D=float(state[3]), D_area=float(state[3]*p.H))
    for i, (axis, t) in enumerate(zip(axes, coordinates)):
        record['xy'[i]] = float(axis.physical(t)); record['uv'[i]] = float(t)
    for i, eigenvalue in enumerate(stability.eigenvalues, 1):
        record[f'eig{i}_real'], record[f'eig{i}_imag'] = eigenvalue.real, eigenvalue.imag
    for i,c in enumerate('MSP'):
        record['invasion_'+c] = float(growth[i]) if c not in face else None
    if event is not None and not validate_event(record,base,axes,*event,matrix=matrix):
        raise ValueError('Unverified event residual')
    return record


def discover(base, axes, coordinates, *, grid_points=257):
    p = parameters_at(base, axes, coordinates)
    return [point_record(base, axes, coordinates, np.array(e.biomass), e.community, equilibrium=e)
            for e in solve_equilibria(p,grid_points=grid_points)]


def discovery_coordinates(count):
    """Uniform coverage plus edge-clustered samples for thin boundary branches."""
    t=np.linspace(0,1,count)
    return np.unique(np.round(np.r_[t,(1-np.cos(np.pi*t))/2],14))


def state_of(row):
    return np.array([row[c] for c in ('MSPD' if 'D' in row else 'MSP')])


def match_roots(before, after):
    pairs = []
    for face in sorted({r['community'] for r in before+after}):
        aa = [r for r in before if r['community'] == face]
        bb = [r for r in after if r['community'] == face]
        if not aa or not bb: continue
        distance = np.max(abs(np.log1p([state_of(a) for a in aa])[:,None,:]
                             -np.log1p([state_of(b) for b in bb])[None,:,:]), axis=2)
        ii, jj = linear_sum_assignment(distance)
        pairs.extend((aa[i], bb[j]) for i,j in zip(ii,jj)
                     if len(aa)==len(bb)==1 or distance[i,j] < 1.)
    return pairs


def _coverage_vector(row, dimensions):
    return np.array([*(row['uv'[i]] for i in range(dimensions)),
                     *(np.log1p(state_of(row))/5)],float)


def _segments(path, dimensions):
    key=(id(path),dimensions,len(path))
    item=_geometry.get(key)
    if item is not None and item[0] is path:
        _geometry.move_to_end(key);return item[1:]
    points=np.array([_coverage_vector(r,dimensions) for r in path])
    start,delta=points[:-1],np.diff(points,axis=0)
    denom=np.maximum(np.einsum('ij,ij->i',delta,delta),1e-30)
    _geometry[key]=(path,points,start,delta,denom)
    if len(_geometry)>128:_geometry.popitem(last=False)
    return points,start,delta,denom


def covered(row, paths, axes, tolerance=.008, *, interior=False):
    """Parameter/log-biomass distance; do not suppress retries near open ends."""
    target=_coverage_vector(row,len(axes))
    for path in paths:
        if len(path)<2 or path[0]['community']!=row['community']:continue
        points,start,delta,denom=_segments(path,len(axes))
        if interior and any(np.linalg.norm(target-end)<4*tolerance for end in (points[0],points[-1])):
            continue
        offset=target-start
        fraction=np.clip(np.einsum('ij,ij->i',offset,delta)/denom,0,1)
        error=offset-fraction[:,None]*delta
        if np.min(np.einsum('ij,ij->i',error,error))<tolerance*tolerance:return True
    return False


def event_covered(guess, curves, axes):
    same=[c for c in curves if c and all(c[0][k]==guess[k] for k in ('kind','invader','community'))]
    return covered(guess,same,axes,tolerance=.0002,interior=True)


def adaptive_cap(arm, nominal, factor):
    """Conservative curvature predictor in normalized parameter/state space.

    No increase before two nearly aligned secants. Near boundaries, sharp
    turns, small resident biomass or uncertain curvature use the original cap.
    This is a predictor, not a certified interpolation-error bound.
    """
    if factor<=1 or len(arm)<4:return nominal
    pts=np.array([_coverage_vector(r,2) for r in arm[-4:]])
    d=np.diff(pts,axis=0);length=np.linalg.norm(d,axis=1)
    if min(length)<1e-10:return nominal
    uv=pts[-1,:2]
    if min(*uv,*(1-uv))<factor*nominal:return nominal
    if any(arm[-1][c]<1e-4 for c in arm[-1]['community'] if c in 'MSP'):return nominal
    tang=d/length[:,None];turn=np.linalg.norm(np.diff(tang,axis=0),axis=1)
    curvature=max(turn/(.5*(length[:-1]+length[1:])))
    # Estimated sagitta of a chord, with a conservative target in normalized space.
    cap=np.sqrt(8*2e-5/max(curvature,1e-15))
    return float(np.clip(cap,nominal,nominal*factor))


def resident_matrix(y,p,face):
    ids=[i for i,c in enumerate('MSP') if c in face]
    if p.tau_D and ('M' in face or 'P' in face): ids.append(3)
    return ids,jacobian(y,p)[np.ix_(ids,ids)]


def event_test(y,p,face,kind,invader,*,matrix=None):
    F=per_capita(y,p)
    if kind=='invasion':return float(F['MSP'.index(invader)])
    ids=[i for i,c in enumerate('MSP') if c in face]
    if p.tau_D and ('M' in face or 'P' in face): ids.append(3)
    A=jacobian(y,p)[np.ix_(ids,ids)] if matrix is None else matrix[np.ix_(ids,ids)]
    if kind=='fold':
        # Remove the biomass factor: a species approaching zero is not a
        # resident saddle-node merely because det(J) approaches zero.
        D=A.copy()
        for row,i in enumerate(ids):
            if i<3:
                D[row,row]-=F[i]
                D[row]/=y[i]
        return float(np.linalg.det(D/np.maximum(np.linalg.norm(D,axis=1),1e-4)[:,None]))
    # Continuous Hopf test, including intervals whose endpoint eigenvalues
    # are real. A 3D pair is imaginary when a1*a2=a3 and a2>0.
    scale=max(.01,float(np.max(np.abs(A))))
    coeff=np.poly(A/scale)
    if len(ids)==4:
        _,a,b,c,d=coeff
        return float(a*b*c-c*c-a*a*d)
    return float(coeff[1] if len(ids)==2 else coeff[1]*coeff[2]-coeff[3])


def event_value(row,base,axes,kind,invader=''):
    if kind=='invasion' and row.get('invasion_'+invader) is not None:return row['invasion_'+invader]
    p=parameters_at(base,axes,[row['uv'[i]] for i in range(len(axes))])
    return event_test(state_of(row),p,row['community'],kind,invader)


def validate_event(row,base,axes,kind,invader,*,matrix=None):
    p=parameters_at(base,axes,[row['uv'[i]] for i in range(len(axes))])
    y=state_of(row)
    if kind=='invasion':return abs(row['invasion_'+invader])<1e-7 if row.get('invasion_'+invader) is not None else abs(event_test(y,p,row['community'],kind,invader))<1e-7
    if matrix is None:matrix=jacobian(y,p)
    eig=get_eigenvalues(p,y,resident_only=True,matrix=matrix)
    if kind=='hopf':
        return (sum(abs(v.real)<1e-7 and abs(v.imag)>1e-6 for v in eig)==2
                and sum(abs(v)<1e-7 for v in eig)==0)
    return (sum(abs(v)<1e-7 for v in eig)==1 and
            abs(event_test(y,p,row['community'],kind,invader,matrix=matrix))<1e-5)


def precondition_event(base,axes,seed,kind,invader,solved_axis,bounds=None):
    """Find a nearby augmented-system guess; no SciPy curve is exported.

    The resident equations and event equation are solved together at fixed
    transverse control. Bounds prevent a remote Newton solution being used
    as the event inside a discovery bracket.
    """
    coords=np.array([seed['uv'[i]] for i in range(len(axes))],float)
    ids=[i for i,c in enumerate('MSP') if c in seed['community']]
    lo,hi=(0.,1.) if bounds is None else bounds
    lo=max(0.,lo-1e-9);hi=min(1.,hi+1e-9)
    if hi<=lo:raise ValueError('Empty event bracket')
    def unpack(z):
        y=np.zeros(3);y[ids]=np.exp(z[:-1]);t=coords.copy();t[solved_axis]=z[-1]
        par=parameters_at(base,axes,t)
        if par.tau_D:
            y=np.r_[y,par.tau_D*detritus_source(*y,par)]
        return y,t,par
    def fun(z):
        y,t,p=unpack(z)
        _,N=resources(y,p)
        # Negative dissolved N is not physical. Keep trial residuals finite
        # near the Monod poles instead of permitting false singular roots.
        if N<0:
            # Evaluate at a feasible trial with the same relative M/P share.
            yy=y.copy();inventory=y[0]+p.H*(y[2]+(y[3] if p.tau_D else 0.))
            if inventory>0:yy[[0,2,3] if p.tau_D else [0,2]]*=p.N_wc/inventory
            F=per_capita(yy,p)[ids]
            return np.r_[F/.1+min(100.,-N),1.+min(100.,-N)]
        try:
            val=event_test(y,p,seed['community'],kind,invader)
            return np.r_[per_capita(y,p)[ids]/.1,val*(10. if kind=='invasion' else 1.)]
        except (ValueError,ArithmeticError,np.linalg.LinAlgError):return np.full(len(ids)+1,1e3)
    z=np.r_[np.maximum(np.log(np.maximum(state_of(seed)[ids],1e-8)),-18.42),np.clip(coords[solved_axis],lo,hi)]
    if not ids and kind=='invasion':
        fa,fb=fun([lo])[-1],fun([hi])[-1]
        if fa*fb>0:raise ValueError('No empty-state invasion crossing in bracket')
        z=np.array([brentq(lambda t:fun([t])[-1],lo,hi,xtol=1e-13)])
    else:
        result=least_squares(fun,z,bounds=(np.r_[np.full(len(ids),-18.42),lo],
                             np.r_[np.full(len(ids),max(30.,float(np.max(z[:-1]))+5.)),hi]),
                             x_scale='jac',max_nfev=160,ftol=1e-12,xtol=1e-12,gtol=1e-12)
        z=result.x
    y,t,p=unpack(z)
    if np.max(np.abs(fun(z)))>2e-7:raise ValueError('Numerical event preconditioner did not converge')
    row=point_record(base,axes,t,y,seed['community'],event=(kind,invader))
    return dict(row,kind=kind,invader=invader,solved_axis=solved_axis)


def event_candidates(before,after,base,axes,solved_axis):
    candidates=[];values={}
    def value(row,kind,invader=''):
        key=(id(row),kind,invader)
        if key not in values:values[key]=event_value(row,base,axes,kind,invader)
        return values[key]
    matched=match_roots(before,after)
    for a,b in matched:
        face=a['community']
        kinds=[('invasion',c) for c in 'MSP' if c not in face]
        # Scalar/competitive planar faces cannot support nonconstant cycles.
        resident_size = sum(c in face for c in 'MSP') + int(bool(base.tau_D) and face not in ('0','S'))
        if resident_size >= 2:kinds.append(('hopf',''))
        if face != '0':kinds.append(('fold',''))
        for kind,invader in kinds:
            va,vb=value(a,kind,invader),value(b,kind,invader)
            if not np.isfinite(va+vb) or va*vb>0 or abs(va)+abs(vb)<1e-12:continue
            for seed in sorted((a,b),key=lambda r:abs(value(r,kind,invader))):
                candidates.append((seed,kind,invader,solved_axis))
    # Saddle-node candidates require a pair of unmatched resident equilibria
    # on the same face, not just one species entering/leaving at zero biomass.
    for face in {r['community'] for r in before+after if r['community'] != '0'}:
        aa=[r for r in before if r['community']==face]
        bb=[r for r in after if r['community']==face]
        if abs(len(aa)-len(bb))<2:continue
        side=0 if len(aa)>len(bb) else 1
        excess=[r for r in (aa if side==0 else bb) if not any(r is pair[side] for pair in matched)]
        for seed in sorted(excess,key=lambda r:abs(value(r,'fold'))):
            candidates.append((seed,'fold','',solved_axis))
    # Prioritize stability-relevant events; inexpensive preconditioning will
    # reject false fold/Hopf candidates before native compilation.
    return sorted(candidates,key=lambda c:(c[1]!='invasion',c[1]=='fold',
                        abs(value(c[0],c[1],c[2]))))


def same_event(a,b,axes,tolerance=1e-5):
    return (all(a[k]==b[k] for k in ('kind','community','invader')) and
            np.linalg.norm([a['uv'[i]]-b['uv'[i]] for i in range(len(axes))])<tolerance and
            np.max(np.abs(np.log1p(state_of(a))-np.log1p(state_of(b))))<1e-4)


def adaptive_samples(lookup,coordinates,axis,held=None,rounds=5,budget=48):
    """Bisect changes of community multiplicity or stability on a transect."""
    def uv(t):return (t,) if held is None else (t,held) if axis==0 else (held,t)
    points={float(t):lookup(uv(float(t))) for t in coordinates}
    def fingerprint(rows):return sorted((r['community'],r['stability']) for r in rows)
    remaining=budget
    for _ in range(rounds):
        ts=sorted(points)
        intervals=[(a,b) for a,b in zip(ts[:-1],ts[1:]) if b-a>2e-6 and
                   fingerprint(points[a])!=fingerprint(points[b])]
        if not intervals or remaining<=0:break
        for a,b in sorted(intervals,key=lambda ab:ab[1]-ab[0],reverse=True)[:remaining]:
            t=(a+b)/2;points[t]=lookup(uv(t));remaining-=1
    return [points[t] for t in sorted(points)]

