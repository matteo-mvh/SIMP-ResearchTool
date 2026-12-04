"""Equilibria with full recycling through optically inactive organic nitrogen.

D is volumetric and excluded from attenuation, but included in N_wc.
All eight resident communities are searched; only MSP needs a nested solve.
"""
import numpy as np
from scipy.optimize import brentq
from model.shared_eqn import (
    Equilibrium, classify_stability, detritus_source, grazing, grazing_P_derivative,
    per_capita, phyto_loss, phyto_capacity, production_rate, rhs, scalar_roots,
    seagrass_biomass_grid,
)


def _bracket(f, lo, hi):
    """Monotone increasing scalar/vector solve, with continuous endpoint extension."""
    if np.ndim(lo) == np.ndim(hi) == 0:
        lo, hi = float(lo), float(hi)
        if hi <= lo or f(lo) >= 0.: return lo
        if f(hi) <= 0.: return hi
        return brentq(f, lo, hi, xtol=1e-14, rtol=4*np.finfo(float).eps)
    lo, hi = np.broadcast_arrays(np.asarray(lo, float), np.asarray(hi, float))
    # Grid evaluations remain vectorized, including non-monotone branch splits.
    for _ in range(52):
        mid = (lo+hi)/2
        right = f(mid) >= 0.
        hi, lo = np.where(right,mid,hi), np.where(right,lo,mid)
        if np.all(hi-lo <= 8*np.finfo(float).eps*np.maximum(1.,hi)): break
    return (lo+hi)/2


def _phyto_only(p):
    """Upper feasible phytoplankton biomass for every P-resident equilibrium."""
    top = p.N_wc/p.H
    linear = 1+p.tau_D*phyto_loss(0.,p)
    quadratic = p.tau_D*grazing_P_derivative(p)
    limit = 2*top/(linear+np.sqrt(linear**2+4*quadratic*top))
    def growth(P):
        N = max(0.,top-P*(1+p.tau_D*phyto_loss(P,p)))
        return phyto_capacity(P,p,np.exp)*N/(p.K_N_P+N)-phyto_loss(P,p)
    if limit <= 0. or growth(0.) <= 0.: return None
    return brentq(growth,0.,limit,xtol=1e-14,rtol=4*np.finfo(float).eps)


def _phyto_resources(P, P0, p):
    loss = phyto_loss(P,p)
    cap = phyto_capacity(P,p,np.exp)
    N = p.K_N_P*loss/(cap-loss)
    # The P-only endpoint is known exactly in inventory coordinates.
    R = np.where(P == P0,0.,p.N_wc-p.H*(P+N+p.tau_D*P*loss))
    return N,np.maximum(R,0.)


def _macro_growth(M,P,N,p):
    I = p.I_0*np.exp(-p.H*(p.kw+p.k_P*P)-p.k_M*M/2)
    return production_rate(p.mu_M,I,p.K_I_M,N,p.K_N_M)


def reconstruct_msp(P, P0, M0, p, branch=0, split=False):
    """At fixed P, reconstruct M from remaining inventory and M production.

    At every positive M equilibrium production equals mortality + grazing.
    F(M)=M*(1+tau*A*L(M)) is increasing when k_M*M/2 <= 1.
    Outside that regime F can have two turning points; split into its three
    monotone intervals. Clamped extensions are validated in the original ODE.
    """
    N,R = _phyto_resources(P,P0,p)
    upper = np.minimum(M0,R/(1+p.tau_D*p.m_M))
    A = p.mu_M*N/(p.K_N_M+N)
    I0 = p.I_0*np.exp(-p.H*(p.kw+p.k_P*P))
    def light(M):
        I = I0*np.exp(-p.k_M*M/2)
        return I/(p.K_I_M+I)
    def mass(M): return M*(1+p.tau_D*A*light(M))-R
    zero = np.zeros_like(upper)
    lo,hi = zero,upper
    if split:
        def slope(M):
            L=light(M)
            return 1+p.tau_D*A*L*(1-p.k_M*M/2*(1-L))
        # F'' changes sign at x*(1-2L)=2 (x=k_M*M/2), at most once.
        # Before this point F' decreases; afterwards it increases.
        minimum = _bracket(lambda M: p.k_M*M/2*(1-2*light(M))-2,zero,upper)
        turns = slope(minimum)<0.
        first = np.where(turns,_bracket(lambda M:-slope(M),zero,minimum),minimum)
        last = np.where(turns,_bracket(slope,minimum,upper),minimum)
        lo,hi = ((zero,first),(first,last),(last,upper))[branch]
        if branch==1: return _bracket(lambda M:-mass(M),lo,hi),N
    return _bracket(mass,lo,hi),N


def equilibria_with_detritus(p, grid_points, refinement_levels, growth_tol,
                             ode_tol, biomass_tol, eigenvalue_tol):
    if grid_points<3 or refinement_levels<0:
        raise ValueError('Require grid_points >= 3 and refinement_levels >= 0')
    results=[]
    def accept(label,M,S,P):
        D=p.tau_D*detritus_source(M,S,P,p)
        state=np.array([M,S,P,D],dtype=float)
        present=np.array([c in label for c in 'MSP'])
        if (not np.all(np.isfinite(state)) or np.any(state<0) or
            np.any(state[:3][present]<=biomass_tol) or np.any(state[:3][~present]!=0.)):
            return
        N=(p.N_wc-M)/p.H-P-D
        if N < -biomass_tol: return
        residual=float(np.max(np.abs(rhs(0.,state,p))))
        growth=float(np.max(np.abs(per_capita(state,p)[present]),initial=0.))
        if residual>ode_tol or growth>growth_tol: return
        if any(np.allclose(state,e.biomass,atol=biomass_tol,rtol=1e-8) for e in results): return
        results.append(Equilibrium(label,tuple(state),float(N),
            classify_stability(state,p,eigenvalue_tol=eigenvalue_tol),residual,growth))

    def without_phyto(M,with_S):
        S=seagrass_biomass_grid(M,0.,p) if with_S else np.zeros_like(M)
        loss=p.m_M+grazing(S,p)
        N=np.maximum(0.,(p.N_wc-M*(1+p.tau_D*loss))/p.H)
        return S,_macro_growth(M,0.,N,p)-loss

    def roots(f,hi):
        if hi<=0.: return []
        return scalar_roots(f,0.,hi,grid_points=grid_points,refinement_levels=refinement_levels,
                            x_tol=1e-13,grid_evaluator=f)

    accept('0',0.,0.,0.)
    accept('S',0.,seagrass_biomass_grid(0.,0.,p),0.)
    upper=p.N_wc/(1+p.tau_D*p.m_M)
    M0=None
    if upper>0. and without_phyto(0.,False)[1]>0.:
        M0=brentq(lambda M:without_phyto(M,False)[1],0.,upper,xtol=1e-14,
                  rtol=4*np.finfo(float).eps)
        accept('M',M0,0.,0.)
    P0=_phyto_only(p)
    if P0 is not None:
        accept('P',0.,0.,P0)
        accept('SP',0.,seagrass_biomass_grid(0.,P0,p),P0)
    if M0 is None: return results
    for M in ([M0] if p.g_M==0 else roots(lambda M:without_phyto(M,True)[1],M0)):
        accept('MS',M,without_phyto(M,True)[0],0.)
    if P0 is None: return results

    # Cluster outer samples at both presence boundaries. This is especially
    # helpful near P0 where N(P) can become steep at large nitrogen inventories.
    def P_at(z): return P0*(.5-.5*np.cos(np.pi*z))
    def mp(z):
        P=P_at(z); N,R=_phyto_resources(P,P0,p)
        M=R/(1+p.tau_D*p.m_M)
        return M,P,_macro_growth(M,P,N,p)-p.m_M
    for z in roots(lambda z:mp(z)[2],1.):
        M,P,_=mp(z);accept('MP',M,0.,P)

    if p.g_M==0:
        for e in tuple(results):
            if e.community=='MP':
                M,_,P,_=e.biomass
                accept('MSP',M,seagrass_biomass_grid(M,P,p),P)
        return results

    # Without M self-shading its production at P balance is known before M.
    if p.k_M==0:
        def explicit(z):
            P=P_at(z); N,R=_phyto_resources(P,P0,p)
            G=_macro_growth(0.,P,N,p)
            M=R/(1+p.tau_D*G); S=seagrass_biomass_grid(M,P,p)
            return M,S,P,G-p.m_M-grazing(S,p)
        for z in roots(lambda z:explicit(z)[3],1.):
            M,S,P,_=explicit(z); accept('MSP',M,S,P)
        return results

    split=p.k_M*M0/2>1.
    for branch in range(3 if split else 1):
        def msp(z):
            P=P_at(z); M,N=reconstruct_msp(P,P0,M0,p,branch,split)
            S=seagrass_biomass_grid(M,P,p)
            return M,S,P,_macro_growth(M,P,N,p)-p.m_M-grazing(S,p)
        for z in roots(lambda z:msp(z)[3],1.):
            M,S,P,_=msp(z);accept('MSP',M,S,P)
    return results
