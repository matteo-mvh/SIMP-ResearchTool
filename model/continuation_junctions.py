"""Conservative, equation-validated presence-limit geometry repair."""
import numpy as np


def _uv(row):
    return np.array([row['u'],row['v']],float)


def _feature(row):
    keys='MSPD' if 'D' in row else 'MSP'
    return np.r_[_uv(row), np.log1p(np.maximum(0., [row[k] for k in keys]))/5.]


def _nearest_segment(row, curve):
    """Match both parameter coordinates and resident biomass; not just x/y."""
    target=_feature(row)
    pts=np.array([_feature(r) for r in curve])
    d=np.diff(pts,axis=0); start=pts[:-1]
    t=np.clip(np.sum((target-start)*d,axis=1)/np.maximum(np.sum(d*d,axis=1),1e-30),0.,1.)
    error=target-start-t[:,None]*d
    distance=np.linalg.norm(error,axis=1)
    j=int(np.argmin(distance))
    return float(distance[j]),j,float(t[j]),float(np.linalg.norm(error[j,:2]))


def repair_presence_junctions(curves, base, axes, join_tol, correct=None):
    """Return geometry-only curve copies, never alter original continuation rows.

    At a fold ending with a vanishing resident, correct the corresponding
    lower-face invasion event at a fixed control. Only insert a validated
    point into an existing nearby matching invasion curve. A point close
    to an unrelated curve is not evidence of a junction. Larger gaps,
    unvalidated points and degenerate cases remain unresolved.
    """
    if correct is None:
        from model.reduced_continuation_2d import correct_event as correct
    output=[list(c) for c in curves]; notes=[]
    for ci,curve in enumerate(curves):
        if len(curve)<2 or curve[0].get('kind')!='fold':continue
        for end in (curve[0],curve[-1]):
            uv=_uv(end)
            if min(*uv,*(1-uv))<=join_tol:continue
            face=end['community']
            tiny=[c for c in face if c in 'MSP' and 0<=end[c]<=1e-6]
            if len(tiny)!=1:continue
            lost=tiny[0]; lower=face.replace(lost,'') or '0'
            candidates=[j for j,c in enumerate(output) if len(c)>1 and
                        (c[0].get('community'),c[0].get('kind'),c[0].get('invader'))==(lower,'invasion',lost)]
            if not candidates:continue
            seed=dict(end,community=lower,kind='invasion',invader=lost)
            seed[lost]=0.
            # A correction on the lower face should stay extremely close to
            # the limiting fold state. Allow both fixed-control charts.
            accepted=False; errors=[]
            for axis in (0,1):
                try:
                    r=correct(base,axes,dict(seed,solved_axis=axis),'invasion',lost,axis)
                    if (r['community'],r['kind'],r['invader'])!=(lower,'invasion',lost):
                        raise ValueError('Wrong event family')
                    if not np.all(np.isfinite(_feature(r))) or np.linalg.norm(_uv(r)-uv)>join_tol/4:
                        raise ValueError('Corrected junction too far from limiting fold')
                    if np.linalg.norm(_feature(r)[2:]-_feature(seed)[2:])>1e-5:
                        raise ValueError('Corrected resident state differs from limiting fold')
                    # The normal continuation corrector already validates the
                    # full dynamic Jacobian/event and physical stationarity.
                    matches=[]
                    for j in candidates:
                        d,k,t,xy=_nearest_segment(r,output[j]);matches.append((d,j,k,t,xy))
                    d,j,k,t,xy=min(matches)
                    if d>2e-3 or xy>min(25*join_tol,5e-4):
                        raise ValueError('No matching nearby invasion segment')
                    # Inserting an equation-verified point improves the chord
                    # approximation rather than relaxing the global join rule.
                    if min(np.linalg.norm(_uv(r)-_uv(output[j][q])) for q in (k,k+1))>1e-10:
                        output[j].insert(k+1,dict(r))
                    notes.append(dict(action='validated_presence_junction',family=(face,'fold',''),
                        target_family=(lower,'invasion',lost),u=float(uv[0]),v=float(uv[1]),
                        correction_distance=float(np.linalg.norm(_uv(r)-uv)),chord_distance=xy,
                        resident_distance=d,solved_axis=axis))
                    accepted=True;break
                except (ValueError,ArithmeticError,RuntimeError,np.linalg.LinAlgError) as exc:
                    errors.append(str(exc)[:160])
            if not accepted:
                notes.append(dict(action='presence_junction_unverified',family=(face,'fold',''),
                    u=float(uv[0]),v=float(uv[1]),reasons=errors))
    return output,notes

def insert_verified_point(row, curves, join_tol):
    """Refine a genuine event chord with a corrected native point."""
    family=tuple(row[k] for k in ('community','kind','invader'))
    matches=[]
    for i,c in enumerate(curves):
        if len(c)<2 or tuple(c[0][k] for k in ('community','kind','invader'))!=family:continue
        d,j,t,xy=_nearest_segment(row,c)
        if d<=2e-3 and xy<=min(25*join_tol,5e-4) and .001<t<.999:
            matches.append((d,i,j,t,xy))
    if not matches:return False
    d,i,j,t,xy=min(matches); c=curves[i]
    if min(np.linalg.norm(_feature(row)-_feature(c[k])) for k in (j,j+1))<1e-8:return False
    length=np.linalg.norm(_feature(c[j+1])-_feature(c[j]))
    if d>max(1e-7,.15*length):return False
    c.insert(j+1,dict(row))
    return True


def refine_chords_at_witness(uv, curves, base, axes, join_tol, correct=None):
    """Correct a local event section at a conflicting witness's held coordinate."""
    if correct is None:
        from model.reduced_continuation_2d import correct_event as correct
    uv=np.asarray(uv,float); candidates=[]; notes=[]
    for i,c in enumerate(curves):
        if len(c)<2:continue
        pts=np.array([_uv(r) for r in c]); a=pts[:-1];delta=np.diff(pts,axis=0)
        t=np.clip(np.sum((uv-a)*delta,axis=1)/np.maximum(np.sum(delta*delta,axis=1),1e-30),0.,1.)
        dist=np.linalg.norm(uv-a-t[:,None]*delta,axis=1);j=int(np.argmin(dist))
        if dist[j]>min(25*join_tol,5e-4) or np.linalg.norm(delta[j])<1e-10:continue
        candidates.append((float(dist[j]),i,j))
    for _,i,j in sorted(candidates)[:2]:
        c=curves[i];a,b=c[j],c[j+1];delta=_uv(b)-_uv(a)
        held=int(np.argmax(abs(delta)));axis=1-held
        if abs(delta[held])<1e-10:continue
        t=(uv[held]-_uv(a)[held])/delta[held]
        if not .001<t<.999:continue
        seed=dict(a,solved_axis=axis)
        for k in ('u','v','M','S','P','D'):
            if k in a and k in b:seed[k]=float(a[k]+t*(b[k]-a[k]))
        try:
            r=correct(base,axes,seed,seed['kind'],seed['invader'],axis)
            if abs(_uv(r)[held]-uv[held])>1e-8:continue
            if np.linalg.norm(_uv(r)-_uv(seed))>min(25*join_tol,5e-4):continue
            if tuple(r[k] for k in ('community','kind','invader'))!=tuple(seed[k] for k in ('community','kind','invader')):continue
            if insert_verified_point(r,curves,join_tol):
                notes.append(dict(reason='Verified local event chord refinement',community=r['community'],
                                  kind=r['kind'],invader=r['invader'],u=r['u'],v=r['v'],
                                  witness_u=float(uv[0]),witness_v=float(uv[1])))
                break
        except (RuntimeError,ValueError,ArithmeticError,np.linalg.LinAlgError) as exc:
            notes.append(dict(reason='Local chord correction failed',u=float(uv[0]),v=float(uv[1]),detail=str(exc)[:160]))
    return notes
