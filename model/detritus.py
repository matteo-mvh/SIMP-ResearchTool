"""Scalar equilibrium search with full recycling and suspended detritus."""
import numpy as np
from scipy.optimize import brentq

from model.shared_eqn import (
    Equilibrium, classify_stability, detritus_source, grazing, grazing_P_derivative, per_capita,
    phyto_loss, production_rate, rhs, scalar_roots, seagrass_biomass_grid,
)


def reconstruct(M, with_phyto, p):
    """Solve for Q=P+D at fixed M. Grid bisections operate on whole arrays."""
    top = (p.N_wc - M) / p.H
    light_m = p.I_0 * np.exp(-p.kw*p.H - p.k_M*M/2)
    light_p = p.I_0 * np.exp(-p.kw*p.H/2)
    linear = 1 + p.tau_D*phyto_loss(0., p)
    quadratic = p.tau_D*grazing_P_derivative(p)

    def evaluate(q):
        transmission = np.exp(-p.H*p.k_P*q/2)
        n = top-q
        growth_m = production_rate(p.mu_M, light_m*transmission**2, p.K_I_M, n, p.K_N_M)
        x = q - p.tau_D*M*growth_m/p.H
        if not with_phyto:
            return -x, np.zeros_like(q), growth_m
        # The stable quadratic formula also covers purely linear grazing.
        x_pos = np.maximum(0., x)
        P = 2*x_pos/(linear + np.sqrt(linear**2 + 4*quadratic*x_pos))
        growth_p = production_rate(p.mu_P, light_p*transmission, p.K_I_P, n, p.K_N_P)
        # Both arguments decrease with q. Outside the positive P domain,
        # continue along P=0 so an extinction boundary never breaks a bracket.
        return np.maximum(-x, growth_p-phyto_loss(P,p)), P, growth_m

    if np.ndim(M):
        lo, hi = np.zeros_like(M), top.copy()
        for _ in range(52):
            mid = (lo+hi)/2
            above = evaluate(mid)[0] > 0
            lo, hi = np.where(above, mid, lo), np.where(above, hi, mid)
        q = (lo+hi)/2
    else:
        q = brentq(lambda value: evaluate(value)[0], 0., top, xtol=1e-14)
    _, P, growth_m = evaluate(q)
    return q, P, growth_m


def equilibria_with_detritus(p, grid_points, refinement_levels, growth_tol,
                             ode_tol, biomass_tol, eigenvalue_tol):
    results = []

    def accept(label, M, S, P):
        D = p.tau_D*detritus_source(M,S,P,p)
        state = np.array([M,S,P,D], dtype=float)
        active = np.array([c in label for c in 'MSP'])
        if np.any(state < 0) or np.any(state[:3][active] <= biomass_tol):
            return
        nitrogen = (p.N_wc-M)/p.H-P-D
        residual = float(np.max(np.abs(rhs(0., state, p))))
        growth = float(np.max(np.abs(per_capita(state,p)[active]), initial=0.))
        if nitrogen < -biomass_tol or residual > ode_tol or growth > growth_tol:
            return
        results.append(Equilibrium(label, tuple(state), nitrogen,
                       classify_stability(state,p,eigenvalue_tol=eigenvalue_tol), residual, growth))

    for with_phyto in (False, True):
        q, P, _ = reconstruct(0., with_phyto, p)
        suffix = 'P' if with_phyto else ''
        accept(suffix or '0', 0., 0., P)
        accept('S'+suffix, 0., seagrass_biomass_grid(0.,q,p), P)
        if p.N_wc == 0:
            continue
        grid_m = np.linspace(0.,p.N_wc,(grid_points-1)*2**refinement_levels+1)
        grid_q, _, grid_growth = reconstruct(grid_m, with_phyto, p)
        for with_seagrass in (False, True):
            def macro_residual(M, q, growth):
                S = seagrass_biomass_grid(M,q,p) if with_seagrass else 0.
                return growth - p.m_M - grazing(S,p)

            def residual(M):
                q, _, growth = reconstruct(M,with_phyto,p)
                return macro_residual(M,q,growth)

            values = macro_residual(grid_m, grid_q, grid_growth)
            roots = scalar_roots(residual,0.,p.N_wc,grid_points=grid_points,
                                 refinement_levels=refinement_levels,
                                 grid_evaluator=lambda _: values)
            for M in roots:
                q, P, _ = reconstruct(M,with_phyto,p)
                S = seagrass_biomass_grid(M,q,p) if with_seagrass else 0.
                accept('M'+('S' if with_seagrass else '')+suffix, M,S,P)
    return results
