"""Invasion and persistence from the authoritative SIMP backend only."""
import numpy as np
from model.backend import get_backend
from model.shared_eqn import Parameters, get_invasion_face_eigenvalues


def recovery_metrics(backend,roots,min_seagrass=1e-6,tol=1e-8,certified=False):
    """Invasion tests all detected attracting S-free resident equilibria.

    Remove ONLY the S coordinate from the full Jacobian; all M/P invasion
    modes and all water-column coordinates must remain. Mixed signs across
    residents are context-dependent, not a single Boolean result.
    """
    rates=[]; residents=[]; marginal_resident=False; marginal_s=False; stable_s=[]
    for e in roots:
        y=np.asarray(e.biomass,dtype=float)
        if 'S' in e.community:
            if e.stability.classification=='stable' and y[1]>=min_seagrass:stable_s.append(float(y[1]))
            if e.stability.classification=='nonhyperbolic' and y[1]>=min_seagrass:marginal_s=True
            continue
        j=np.asarray(backend.jacobian(y))
        face=float(np.max(get_invasion_face_eigenvalues(backend,y,matrix=j).real))
        if abs(face)<=tol:marginal_resident=True
        if face>=-tol:continue
        rate=float(backend.invasion(y,e.community)[1]);rates.append(rate);residents.append(e.community)
    cert=getattr(roots,'certification',None)
    incomplete=certified and not (cert and cert.get('complete',False))
    invasion=None
    if rates and not marginal_resident and not incomplete:
        if min(rates)>tol:invasion=1
        elif max(rates)<-tol:invasion=0
    # A positive detection is meaningful even if the remaining root search
    # was incomplete. A negative is finite-search evidence, not proof.
    persistence=1 if stable_s else None if incomplete or marginal_s or not any(e.stability.classification=='stable' for e in roots) else 0
    return dict(invasion=invasion,persistence=persistence,lambda_min=min(rates) if rates else None,lambda_max=max(rates) if rates else None,
                resident_count=len(rates),residents='+'.join(residents),mixed_residents=bool(rates and min(rates)<-tol and max(rates)>tol),
                marginal_resident=marginal_resident,max_S=max(stable_s) if stable_s else None,certification_incomplete=incomplete)


def evaluate(values,mode,min_seagrass,*,seed_sink=None):
    try:
        p=Parameters.from_mapping(values,allow_extra=True); b=get_backend(p,values.get('n_layers',1),values.get('K_z',1e-4))
        roots=b.solve_equilibria(grid_points=257 if mode=='Fast' else 513,search_mode=mode.lower())
        if seed_sink is not None:
            seed_sink.extend((e.community,tuple(e.biomass)) for e in roots if 'S' not in e.community or e.stability.classification=='stable')
        return recovery_metrics(b,roots,min_seagrass,certified=mode=='Certified')
    except (ValueError,ArithmeticError,RuntimeError,np.linalg.LinAlgError) as e:
        return dict(invasion=None,persistence=None,error=str(e))
