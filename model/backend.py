"""Inspection/analysis-facing backend API; no dispatch inside mixed RHS."""
from model import shared_eqn as eq
from dataclasses import dataclass
import math


@dataclass(frozen=True)
class LayerSettings:
    n_layers: int = 1
    K_z: float = 1e-4  # m²/s

    def __post_init__(self):
        n = float(self.n_layers)
        if not math.isfinite(n) or n != int(n) or not 1 <= n <= 40:
            raise ValueError('Number of layers must be an integer in 1–40')
        object.__setattr__(self, 'n_layers', int(n))
        if not math.isfinite(self.K_z) or self.K_z <= 0:
            raise ValueError('K_z must be finite and positive')



class MixedBackend:
    def __init__(self,p):
        self.p=p
        self.n=4 if p.tau_D else 3
        self.state_names=tuple('MSPD' if p.tau_D else 'MSP')

    def solve_equilibria(self,**kwargs):
        mode=kwargs.get('search_mode')
        if mode is None:return eq.solve_equilibria(self.p,**kwargs)
        mode=eq.equilibrium_search_mode(mode)
        kwargs['search_mode']='thorough' if mode=='certified' else mode
        roots=eq.solve_equilibria(self.p,**kwargs)
        certificate=None
        if mode=='certified':
            from model.layered import LayeredBackend
            from model.equilibrium_certificate import audit_surface
            certificate=audit_surface(LayeredBackend(self.p,LayerSettings()),roots)
        return eq.EquilibriumSearchResult(roots,certification=certificate,mode=mode)
    def rhs(self,t,y): return eq.rhs(t,y,self.p)
    def jacobian(self,y): return eq.jacobian(y,self.p)
    def invasion(self,y,community):
        r=eq.per_capita(y,self.p)
        return tuple(None if c in community else float(r[i]) for i,c in enumerate('MSP'))
    def totals(self,y):
        _,N=eq.resources(y,self.p)
        return dict(M=y[0],S=y[1],P_area=y[2]*self.p.H,D_area=(y[3]*self.p.H if self.p.tau_D else 0.),N_area=N*self.p.H)
    def physical(self,y,tol=1e-8):
        import numpy as np
        return bool(np.all(np.isfinite(y)) and min(y)>=-tol and eq.resources(y,self.p)[1]>=-tol)


def get_backend(p,n_layers=1,K_z=1e-4):
    # The existing default is a direct wrapper, without loading layered SciPy machinery.
    settings=LayerSettings(n_layers,K_z)
    if settings.n_layers==1: return MixedBackend(p)
    from model.layered import LayeredBackend
    return LayeredBackend(p,settings)
