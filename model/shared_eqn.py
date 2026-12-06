"""SIMP equations and reduced equilibria (thesis 3.8-3.14, Appendix A.3).

State order is (M, S, P) at tau_D=0 and (M, S, P, D) otherwise; time is days. M and S are mmol N/m²,
P, D (recyclable organic N), and dissolved N are mmol N/m³; N_wc is an areal inventory.
Organic N returns to dissolved N at 1/tau_D and has independent attenuation k_D (default zero).
No GUI, filesystem, random state, or plotting dependencies live here.
"""
from __future__ import annotations

from dataclasses import dataclass, fields
from collections.abc import Mapping, Callable
import math
import numpy as np
from scipy.optimize import brentq, minimize_scalar


@dataclass(frozen=True)
class Parameters:
    # Table 3.4; environmental reference values from section 3.4.
    mu_M: float = 0.174
    mu_S: float = 0.060
    mu_P: float = 1.0
    K_I_M: float = 41.0
    K_I_S: float = 37.0
    K_I_P: float = 30.0
    K_N_M: float = 1.0
    K_N_P: float = 0.5
    k_P: float = 0.034
    k_M: float = 0.002
    k_S: float = 0.012
    m_M: float = 0.010
    m_S: float = 0.020
    m_P: float = 0.050
    g_P: float = 0.40
    g_M: float = 0.05
    K_G_S: float = 75.0
    gamma: int = 1
    beta: int = 2
    m_SM: float = 3e-5
    N_wc: float = 20.0
    H: float = 4.0
    I_0: float = 384.0
    kw: float = 0.30
    alpha_G: float = 0.0  # fraction of grazing that is quadratic
    P_ref: float = 5.0   # mmol N/m³; provisional comparison biomass

    tau_D: float = 0.0  # organic N remineralisation time (days); zero is instantaneous recycling

    k_D: float = 0.0  # detrital light attenuation (m²/mmol N)

    def __post_init__(self):
        """Validate finite parameter values, positive denominators and supported grazing switches."""
        for f in fields(self):
            value = getattr(self, f.name)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f'{f.name} must be finite and nonnegative')
        for name in ('H', 'K_I_M', 'K_I_S', 'K_I_P', 'K_N_M', 'K_N_P', 'K_G_S', 'P_ref'):
            if getattr(self, name) <= 0:
                raise ValueError(f'{name} must be positive')
        if self.alpha_G > 1:
            raise ValueError('alpha_G must be between 0 and 1')
        if (self.gamma, self.beta) not in ((0, 1), (1, 1), (1, 2)):
            raise ValueError('Grazing (gamma, beta) must be (0,1), (1,1), or (1,2)')

    @classmethod
    def from_mapping(cls, values: Mapping, *, allow_extra=False):
        """Read a script's effective parameters; extras require explicit opt-in."""
        names = {f.name for f in fields(cls)}
        unknown = set(values) - names
        if unknown and not allow_extra:
            raise ValueError(f'Unknown model parameters: {sorted(unknown)}')
        return cls(**{k: v for k, v in values.items() if k in names})


def _state(y):
    """Validate a finite mixed three-producer vector and return a NumPy view."""
    y = np.asarray(y, dtype=float)
    if y.shape != (3,) or not np.all(np.isfinite(y)):
        raise ValueError('State must contain three finite values in (M, S, P) order')
    return y


def water_column_attenuation(P,p):
    """Return mixed background plus phytoplankton optical depth over the full column."""
    return p.H*(p.kw+p.k_P*P)


def attenuation_components(M,S,P,p):
    """Component optical depths for diagnostics, in M,S,P order."""
    water = np.array([1.,1.,.5])[:,None]*np.full_like(P,p.kw*p.H)
    phyto = np.array([1.,1.,.5])[:,None]*(p.k_P*P*p.H)
    macro = np.array([.5,1.,0.])[:,None]*(p.k_M*M)
    seagrass = np.array([0.,1.,0.])[:,None]*(p.k_S*S)
    return water,phyto,macro,seagrass


def resource_expressions(M, S, P, p, exp, D=0.):
    """Single algebraic resource definition for NumPy and pyoomph expressions."""
    attenuation = water_column_attenuation(P,p) + p.H*p.k_D*D
    return (p.I_0*exp(-attenuation-p.k_M*M/2),
            p.I_0*exp(-attenuation-p.k_M*M-p.k_S*S),
            p.I_0*exp(-attenuation/2)), nutrient_inventory(M,P,p)


def detritus_resource_expressions(M, S, P, D, p, exp):
    """Return light with separate detrital optical depth and DIN after organic storage."""
    light, N = resource_expressions(M, S, P, p, exp, D)
    return light, N-D


def grazing_P(P, p):
    """Per-capita P grazing, with constant and density-dependent components.

    No branching on alpha_G: compatible with symbolic continuation parameters.
    Multiplication by P gives the grazing flux; losses recycle directly at tau_D=0, otherwise through D.
    """
    return p.g_P * (1 - p.alpha_G + p.alpha_G * P / p.P_ref)


def grazing_P_derivative(p):
    """Return the constant slope of per-capita P grazing against P concentration."""
    return p.g_P * p.alpha_G / p.P_ref


def nutrient_inventory(M, P, p):
    """Return volumetric N+D after subtracting areal macroalgae and volumetric phytoplankton."""
    return (p.N_wc-M)/p.H-P


def phyto_loss(P, p):
    """Return total per-capita P mortality and grazing at the supplied P concentration."""
    return p.m_P + grazing_P(P, p)


def macroalgal_interference(M,p):
    """Return per-capita seagrass mortality caused by areal macroalgal biomass."""
    return p.m_SM*M


def seagrass_loss(M, p):
    """Return combined background and macroalgae-induced seagrass losses per day."""
    return p.m_S + macroalgal_interference(M,p)


def light_factor(I, K):
    """Return the dimensionless light saturation I/(K+I)."""
    return I/(K+I)


def nutrient_factor(N, K):
    """Return the dimensionless DIN saturation N/(K+N)."""
    return N/(K+N)


def light_limited_rate(mu,I,KI):
    """Return maximum production scaled by the local light response, per day."""
    return mu*I/(KI+I)


def production_rate(mu, I, KI, N, KN):
    # Left-to-right order retained for baseline reproducibility.
    """Return nutrient- and light-limited gross production per unit producer biomass per day."""
    return light_limited_rate(mu,I,KI)*N/(KN+N)


def production_expressions(I, N, p):
    """Return gross per-capita production for M, S and P at their respective irradiances."""
    IM, IS, IP = I
    return (production_rate(p.mu_M, IM, p.K_I_M, N, p.K_N_M),
            light_limited_rate(p.mu_S,IS,p.K_I_S),
            production_rate(p.mu_P, IP, p.K_I_P, N, p.K_N_P))


def background_losses(p):
    """Return the three background per-capita mortality rates in M, S, P order."""
    return p.m_M, p.m_S, p.m_P


def interaction_losses(M, S, P, p):
    """Return S-dependent M grazing, M-induced S mortality and P grazing per day."""
    return grazing(S, p), macroalgal_interference(M,p), grazing_P(P, p)


def growth_expressions(M, S, P, p, exp):
    """Authoritative per-capita equations for NumPy, Numba and PyOOMPH."""
    I, N = resource_expressions(M, S, P, p, exp)
    a,b,c = production_expressions(I,N,p)
    ma,mb,mc = background_losses(p)
    ga,gb,gc = interaction_losses(M,S,P,p)
    return a-ma-ga, b-mb-gb, c-mc-gc


def growth_upper_bounds(p, exp):
    # All growth factors decrease with biomass; interaction losses increase.
    """Return mixed-box per-capita growth in the empty column as upper bounds for physical states."""
    return growth_expressions(0.,0.,0.,p,exp)


def _detritus_state(y):
    """Validate a mixed state with an active organic pool and return four finite coordinates."""
    y = np.asarray(y, dtype=float)
    if y.shape != (4,) or not np.isfinite(y).all():
        raise ValueError("Positive tau_D requires a finite (M, S, P, D) state")
    return y


def resources(y, p: Parameters):
    """Return ((I_M, I_S, I_P), N), without clipping the equations."""
    if p.tau_D:
        M, S, P, D = _detritus_state(y)
        light, N = detritus_resource_expressions(M, S, P, D, p, np.exp)
    else:
        light, N = resource_expressions(*_state(y), p, np.exp)
    return np.asarray(light), N


def grazing(S, p: Parameters):
    """Return per-capita M grazing as a function of S, gamma and beta."""
    x = S / p.K_G_S
    return p.g_M * (1+p.gamma) * x**p.beta / (2*(1+p.gamma*x**p.beta))


def grazing_derivative(S, p: Parameters):
    """Return the derivative of per-capita M grazing with respect to S."""
    x = S / p.K_G_S
    return (p.g_M*(1+p.gamma)*p.beta*x**(p.beta-1) / (2*p.K_G_S*(1+p.gamma*x**p.beta)**2))


def per_capita(y, p: Parameters):
    """Return mixed net growth rates of M, S and P, including active D in resources."""
    if p.tau_D:
        M, S, P, D = _detritus_state(y)
        return np.asarray(detritus_growth(M,S,P,D,p,np.exp))
    return np.asarray(growth_expressions(*_state(y), p, np.exp), dtype=float)


def detritus_growth(M,S,P,D,p,exp):
    """Return the three mixed per-capita rates using D-dependent DIN and light."""
    light,N = detritus_resource_expressions(M,S,P,D,p,exp)
    production = production_expressions(light,N,p)
    interactions = interaction_losses(M,S,P,p)
    return tuple(a-b-c for a,b,c in zip(production,background_losses(p),interactions))


def detritus_source(M,S,P,p):
    """Return the volumetric recycling flux from M and P losses into the organic pool."""
    return (p.m_M+grazing(S,p))*M/p.H + phyto_loss(P,p)*P


def rhs(t, y, p: Parameters):
    """ODE callback compatible with solve_ivp(..., args=(p,))."""
    if p.tau_D:
        M, S, P, D = _detritus_state(y)
        source = detritus_source(M,S,P,p)
        return np.r_[np.asarray([M,S,P])*per_capita(y,p), source-D/p.tau_D]
    y = _state(y)
    return y * np.asarray(growth_expressions(*y, p, np.exp), dtype=float)


def growth_derivative(M, S, P, p, exp, D=0.):
    """Analytical D F in M,S,P at fixed organic N; D defaults to zero."""
    light, N = detritus_resource_expressions(M,S,P,D,p,exp)
    I = np.array(light)
    K = np.array([p.K_I_M, p.K_I_S, p.K_I_P])
    L = I/(K+I)
    dL = K*I/(K+I)**2
    dlogI = np.array([[-p.k_M/2, 0., -p.H*p.k_P],
                     [-p.k_M, -p.k_S, -p.H*p.k_P],
                     [0., 0., -p.H*p.k_P/2]])
    dN = np.array([-1/p.H, 0., -1.])
    DF = np.empty((3, 3))
    for i, mu, kn in ((0, p.mu_M, p.K_N_M), (2, p.mu_P, p.K_N_P)):
        DF[i] = mu * (N/(kn+N)*dL[i]*dlogI[i] + L[i]*kn/(kn+N)**2*dN)
    DF[2, 2] -= grazing_P_derivative(p)
    DF[0, 1] -= grazing_derivative(S, p)
    DF[1] = p.mu_S*dL[1]*dlogI[1] - np.array([p.m_SM, 0., 0.])
    return DF


def jacobian(y, p: Parameters):
    """Full biomass Jacobian, including absent-species invasion rates."""
    if p.tau_D:
        M, S, P, D = _detritus_state(y)
        df = growth_derivative(M, S, P, p, np.exp, D)
        J = np.empty((4,4))
        J[:3,:3] = np.diag(per_capita(y,p)) + np.array([M,S,P])[:,None]*df
        # Independent DIN depletion and optical effects of organic N.
        I, N = detritus_resource_expressions(M,S,P,D,p,np.exp)
        J[:3,3] = (-M*light_limited_rate(p.mu_M,I[0],p.K_I_M)*p.K_N_M/(p.K_N_M+N)**2,
                   0.,
                   -P*light_limited_rate(p.mu_P,I[2],p.K_I_P)*p.K_N_P/(p.K_N_P+N)**2)
        if p.k_D:
            ki=np.array([p.K_I_M,p.K_I_S,p.K_I_P])
            irradiance=np.asarray(I)
            weight=np.array([M*p.mu_M*nutrient_factor(N,p.K_N_M),S*p.mu_S,
                             .5*P*p.mu_P*nutrient_factor(N,p.K_N_P)])
            J[:3,3] -= p.H*p.k_D*weight*ki*irradiance/(ki+irradiance)**2
        J[3] = ((p.m_M+grazing(S,p))/p.H, M*grazing_derivative(S,p)/p.H,
                phyto_loss(P,p)+P*grazing_P_derivative(p), -1/p.tau_D)
        return J
    y = _state(y)
    DF = growth_derivative(*y,p,np.exp)
    return np.diag(per_capita(y, p)) + y[:, None]*DF


@dataclass(frozen=True)
class Stability:
    classification: str
    eigenvalues: tuple[complex, ...]
    spectral_abscissa: float
    near_zero: bool


def classify_stability(y, p: Parameters, *, eigenvalue_tol=1e-8, matrix=None):
    """Classify the full dynamical spectrum by its largest real part."""
    eig = get_eigenvalues(p,y,matrix=matrix)
    return _stability(eig,eigenvalue_tol)


def _stability(eig,eigenvalue_tol):
    """Classify a supplied nonempty spectrum using a symmetric real-part tolerance."""
    if not math.isfinite(eigenvalue_tol) or eigenvalue_tol <= 0:
        raise ValueError('eigenvalue_tol must be finite and positive')
    largest = float(np.max(eig.real))
    label = ('unstable' if largest > eigenvalue_tol else
             'stable' if largest < -eigenvalue_tol else 'nonhyperbolic')
    return Stability(label, tuple(complex(v) for v in eig), largest,
                     bool(np.any(np.abs(eig.real) <= eigenvalue_tol)))


def seagrass_required_light(loss, p):
    """Invert the S light response for the irradiance required to balance a given loss."""
    return p.K_I_S*loss/(p.mu_S-loss)


def seagrass_from_light(M,P,required,p,log):
    """Return signed S biomass from required canopy light before detrital shading."""
    return (log(p.I_0/required) - water_column_attenuation(P,p) - p.k_M*M)/p.k_S


def seagrass_biomass(M, P, p: Parameters):
    """A.33; NaN denotes undefined elimination, not zero biomass."""
    loss = seagrass_loss(M,p)
    if p.I_0 <= 0 or p.k_S <= 0 or not 0 < loss < p.mu_S:
        return math.nan
    return seagrass_from_light(M,P,seagrass_required_light(loss,p),p,math.log)


def seagrass_biomass_grid(M,P,p):
    """Evaluate the unshaded S inversion across trial points; zero extends infeasible values."""
    if p.I_0<=0 or p.k_S<=0:
        return np.zeros_like(M)
    loss=seagrass_loss(M,p)
    valid=(loss>0)&(loss<p.mu_S)
    with np.errstate(divide='ignore',invalid='ignore'):
        raw=seagrass_from_light(M,P,seagrass_required_light(loss,p),p,np.log)
    return np.where(valid&np.isfinite(raw),np.maximum(raw,0.),0.)


def phyto_capacity(P,p,exp):
    # P light is independent of M and S; reuse the resource equation.
    """Return mixed gross P production at its current light and saturating DIN, with D shading omitted."""
    light=resource_expressions(0.,0.,P,p,exp)[0][2]
    return light_limited_rate(p.mu_P,light,p.K_I_P)


def phyto_required_nitrogen(loss, capacity, p):
    """Invert the P Monod factor when gross capacity exceeds its per-capita loss."""
    return p.K_N_P*loss/(capacity-loss)


def macroalgae_from_nitrogen(P,N,p):
    """Return remaining areal M from the mixed inventory at supplied P and N (or N+D)."""
    return p.N_wc-p.H*(P+N)


def macroalgae_from_phyto(P, p: Parameters):
    """A.32, eliminating dissolved N from F_P=0."""
    capacity=phyto_capacity(P,p,math.exp)
    loss=phyto_loss(P,p)
    if capacity-loss<=0:
        return math.nan
    return macroalgae_from_nitrogen(P,phyto_required_nitrogen(loss,capacity,p),p)


def macroalgae_from_phyto_grid(P,p):
    """Vectorize the instantaneous-recycling M(P) inversion across the admissible P interval."""
    capacity=phyto_capacity(P,p,np.exp)
    loss=phyto_loss(P,p)
    with np.errstate(divide='ignore',invalid='ignore'):
        return np.maximum(0.,macroalgae_from_nitrogen(P,phyto_required_nitrogen(loss,capacity,p),p))


def scalar_roots(function: Callable[[float], float], lower, upper, *,
                 grid_points=257, refinement_levels=2, residual_tol=1e-10,
                 x_tol=1e-11, dedup_tol=1e-7, grid_evaluator=None):
    """Find sign-changing roots and resolve extrema before bracketing.

    Unlike minimizing |F| around every crossing, optimizing signed extrema
    does not produce a second approximate copy of an already bracketed root.
    A finite grid still cannot guarantee detection of arbitrary root pairs.
    """
    if grid_points < 3 or refinement_levels < 0:
        raise ValueError('Require grid_points >= 3 and refinement_levels >= 0')
    if not all(math.isfinite(v) and v > 0 for v in (residual_tol,x_tol,dedup_tol)):
        raise ValueError('Root tolerances must be finite and positive')
    if not (math.isfinite(lower) and math.isfinite(upper)) or upper < lower:
        raise ValueError('Invalid root interval')
    if upper == lower:return []
    xs=np.linspace(lower,upper,(grid_points-1)*2**refinement_levels+1)
    fs=(np.array([function(float(x)) for x in xs]) if grid_evaluator is None
        else np.asarray(grid_evaluator(xs),dtype=float))
    if fs.shape!=xs.shape:raise ValueError('Grid evaluator returned wrong shape')
    extrema=[]
    left,mid,right=fs[:-2],fs[1:-1],fs[2:]
    minima=(mid<left)&(mid<right);maxima=(mid>left)&(mid>right)
    valid=np.isfinite(left)&np.isfinite(mid)&np.isfinite(right)
    for i in np.flatnonzero(valid&(minima|maxima))+1:
        sign=1 if minima[i-1] else -1
        if sign:
            opt=minimize_scalar(lambda x:sign*function(x),bounds=(xs[i-1],xs[i+1]),
                                method='bounded',options={'xatol':x_tol})
            if opt.success and math.isfinite(opt.fun):extrema.append((float(opt.x),sign*float(opt.fun)))
    nodes=sorted(list(zip(xs,fs))+extrema)
    roots=[]
    def add(x):
        """Validate and deduplicate a scalar candidate before adding it to the root list."""
        x=float(x)
        if math.isfinite(function(x)) and abs(function(x))<=residual_tol:
            if not any(abs(x-r)<=max(dedup_tol,16*np.spacing(max(abs(x),abs(r)))) for r in roots):
                roots.append(x)
    for (a,fa),(b,fb) in zip(nodes[:-1],nodes[1:]):
        if not (math.isfinite(fa) and math.isfinite(fb)):continue
        if fa==0:add(a)
        if fb==0:add(b)
        if a<b and fa*fb<0:
            try:add(brentq(function,a,b,xtol=x_tol,rtol=4*np.finfo(float).eps))
            except ValueError:pass
    # Tangencies are admitted only to near machine accuracy, and only if
    # a nearby sign-changing root has not already established the crossing.
    for x,f in (nodes[0],nodes[-1]):
        if abs(f)<=2e-13:add(x)
    for x,f in extrema:
        if abs(f)<=min(residual_tol,2e-13):
            i=np.searchsorted(xs,x)
            if not any(xs[max(0,i-2)]<=r<=xs[min(len(xs)-1,i+1)] for r in roots):add(x)
    return sorted(roots)


@dataclass(frozen=True)
class Equilibrium:
    community: str
    biomass: tuple[float, ...]
    nitrogen: float
    stability: Stability
    residual_norm: float
    per_capita_residual: float
    feasible: bool = True


def solve_equilibria(p: Parameters | None = None, *, grid_points=257,
                     refinement_levels=2, growth_tol=1e-8, ode_tol=1e-8,
                     biomass_tol=1e-8, eigenvalue_tol=1e-8, search_mode=None):
    """Find and validate all eight classes using the five A.34 residuals.

    Zero mortality/self-shading degeneracies can generate continua instead of
    isolated roots; these are rejected explicitly by this reduced solver.
    """
    p = Parameters() if p is None else p
    for v in (growth_tol, ode_tol, biomass_tol, eigenvalue_tol):
        if not math.isfinite(v) or v <= 0:
            raise ValueError('Solver tolerances must be finite and positive')
    if p.k_S <= 0 or p.m_S <= 0 or p.m_M <= 0 or phyto_loss(0, p) <= 0:
        raise ValueError('Reduced solver requires k_S, m_S, m_M and m_P+g_P*(1-alpha_G) > 0')
    if search_mode is not None:search_mode=equilibrium_search_mode(search_mode)
    if search_mode=='certified':
        from model.backend import MixedBackend
        return MixedBackend(p).solve_equilibria(grid_points=grid_points,refinement_levels=refinement_levels,growth_tol=growth_tol,ode_tol=ode_tol,biomass_tol=biomass_tol,eigenvalue_tol=eigenvalue_tol,search_mode='certified')
    if p.tau_D and p.k_D:
        # A single finite volume has exactly the mixed equations and zero diffusion.
        from model.backend import LayerSettings
        from model.layered import LayeredBackend
        return LayeredBackend(p,LayerSettings()).solve_equilibria(grid_points,refinement_levels,
            growth_tol,ode_tol,biomass_tol,eigenvalue_tol,search_mode=search_mode)
    if p.tau_D:
        from model.detritus import equilibria_with_detritus
        return equilibria_with_detritus(p, grid_points, refinement_levels, growth_tol,
                                        ode_tol, biomass_tol, eigenvalue_tol)
    equilibria = []
    def accept(label, y):
        """Validate feasibility, resident balance and the original ODE, then store a distinct equilibrium."""
        y = np.asarray(y, dtype=float)
        present = np.array([c in label for c in 'MSP'])
        if not np.all(np.isfinite(y)) or np.any(y < 0):
            return
        if np.any(y[present] <= biomass_tol) or np.any(y[~present] != 0):
            return
        N = nutrient_inventory(y[0],y[2],p)
        if N < -biomass_tol:
            return
        F = per_capita(y, p)
        residual = float(np.max(np.abs(y*F)))
        growth = float(np.max(np.abs(F[present]))) if np.any(present) else 0.0
        if residual > ode_tol or growth > growth_tol:
            return
        if any(np.allclose(y,e.biomass,atol=biomass_tol,rtol=1e-8) for e in equilibria):
            return
        equilibria.append(Equilibrium(label, tuple(float(v) for v in y), float(N),
            classify_stability(y, p, eigenvalue_tol=eigenvalue_tol), residual, growth))
    accept('0', (0, 0, 0))
    accept('S', (0, seagrass_biomass(0, 0, p), 0))
    # The M and P monoculture per-capita rates are strictly decreasing
    # over their feasible inventory intervals (positive losses assumed).
    # Direct bracketing also resolves roots arbitrarily close to extinction.
    def mono(i, upper):
        """Bracket a positive mixed monoculture on its nitrogen-inventory interval."""
        if upper<=0:return None
        def f(x):
            """Evaluate the focal monoculture per-capita rate at a trial biomass."""
            y=np.zeros(3);y[i]=x
            return per_capita(y,p)[i]
        if f(0)<=0 or f(upper)>=0:return None
        return brentq(f,0,upper,xtol=1e-12,rtol=4*np.finfo(float).eps)
    P0=mono(2,p.N_wc/p.H)
    M0=mono(0,p.N_wc)
    if M0 is not None:accept('M',(M0,0,0))
    if P0 is not None:
        accept('P',(0,0,P0))
        accept('SP',(0,seagrass_biomass(0,P0,p),P0))

    # Resident seagrass is eliminated analytically. For discovery only,
    # extend the residual continuously with S=0 outside its positive domain.
    # All reconstructed roots are checked against the ORIGINAL equations and
    # strict positive resident biomass, so the extension cannot add states.
    def search_S(M,P):
        """Extend eliminated seagrass continuously by zero outside its feasible positive branch."""
        S=seagrass_biomass(M,P,p)
        return max(S,0.) if math.isfinite(S) else 0.
    def search(label,lo,hi,reconstruct):
        """Find and validate roots on one mixed coexistence face."""
        if hi<=lo:return
        def residual(x):
            """Return the remaining scalar macroalgal balance at a trial branch coordinate."""
            M,S,P=reconstruct(x)
            return per_capita((M,search_S(M,P) if 'S' in label else 0.,P),p)[0]
        def grid_residual(xs):
            # Same equations and domain extension as residual(), evaluated
            # for the entire search grid in one NumPy operation. Brent and
            # extrema correction still use the scalar residual above.
            """Evaluate the scalar discovery residual over an entire NumPy grid."""
            if label=='MS':
                M=xs;P=np.zeros_like(xs)
            else:
                P=xs
                M=macroalgae_from_phyto_grid(P,p)
                M=np.where(P==P0,0.,M)
            S=seagrass_biomass_grid(M,P,p) if 'S' in label else np.zeros_like(xs)
            return growth_expressions(M,S,P,p,np.exp)[0]
        for x in scalar_roots(residual,lo,hi,grid_points=grid_points,
                              refinement_levels=refinement_levels,grid_evaluator=grid_residual):
            M,S,P=reconstruct(x)
            accept(label,(M,seagrass_biomass(M,P,p) if 'S' in label else 0.,P))
    # With S present, M cannot exceed its ungrazed monoculture value.
    if M0 is not None and p.g_M==0:
        accept('MS',(M0,seagrass_biomass(M0,0.,p),0.))
    elif M0 is not None:
        search('MS',0.,M0,lambda M:(M,0.,0.))
    if P0 is not None and M0 is not None:
        # F_P=0 uniquely gives M(P); M decreases from M(0) to 0 at P0.
        # At P0, cancellation may leave a tiny negative M: use the exact
        # endpoint and do not introduce NaN into the last root bracket.
        def reconstruct(P):
            """Recover nonnegative M from P balance, handling the P-only endpoint explicitly."""
            M=0. if P==P0 else macroalgae_from_phyto(P,p)
            if not math.isfinite(M):
                raise ArithmeticError('Ill-conditioned phytoplankton elimination')
            return max(0.,M),0.,P
        search('MP',0.,P0,reconstruct)
        if p.g_M:
            search('MSP',0.,P0,reconstruct)
        else:
            for e in tuple(equilibria):
                if e.community=='MP':
                    M,_,P=e.biomass
                    accept('MSP',(M,seagrass_biomass(M,P,p),P))
    return equilibria


# Analysis outputs. A prepared backend can be reused throughout a parameter sweep.
def get_model(parameters=None):
    """Prepare a mixed or layered model from Parameters or a flat parameter mapping.

    Pass n_layers and K_z (m²/s) in the mapping. A previously prepared backend
    is returned directly, allowing repeated calls to reuse its diffusion operators.
    """
    from model.backend import MixedBackend, get_backend
    if isinstance(parameters, (Parameters, type(None))):
        return MixedBackend(parameters or Parameters())
    if isinstance(parameters, Mapping):
        values = dict(parameters)
        layers = values.pop('n_layers', 1)
        diffusivity = values.pop('K_z', 1e-4)
        return get_backend(Parameters.from_mapping(values), layers, diffusivity)
    from model.layered import LayeredBackend
    if isinstance(parameters, (MixedBackend, LayeredBackend)):
        return parameters
    raise TypeError('Expected Parameters, a parameter mapping, or a SIMP backend')


@dataclass(frozen=True)
class StateVectors:
    """Areal (M,S,P,D,N), physical (M,S,P layers,D layers,N layers), and ODE coordinates."""
    areal: np.ndarray
    layered: np.ndarray
    state: np.ndarray


def get_state_vectors(parameters, state):
    """Return all three representations; physical profiles include bottom DIN and zero inactive D."""
    b = get_model(parameters)
    y = np.asarray(state, dtype=float)
    if y.shape != (b.n,) or not np.isfinite(y).all():
        raise ValueError(f'Expected {b.n} finite independent state entries')
    if hasattr(b, 'L'):
        M,S,P,D,N = b.unpack(y)
        h = b.h
    else:
        M,S = y[:2]
        P = y[2:3]
        D = y[3:4] if b.p.tau_D else np.zeros(1)
        N = nutrient_inventory(M,P,b.p)-D
        h = b.p.H
    return StateVectors(np.array([M,S,h*P.sum(),h*D.sum(),h*N.sum()]), np.r_[M,S,P,D,N], y.copy())


@dataclass(frozen=True)
class EquilibriumOutput:
    """An accepted equilibrium and its inventories, profile, native state and stability."""
    community: str
    vectors: StateVectors
    stability: Stability
    residual_norm: float
    per_capita_residual: float

    @property
    def biomass(self):
        """Independent state for compatibility with the existing orbit search."""
        return self.vectors.state


def get_equilibria(parameters=None, **options):
    """Discover isolated feasible roots. Return one EquilibriumOutput per root, including unstable roots.

    Repeated community names denote distinct roots. grid_points and refinement_levels
    control discovery. The layered search also takes search_mode ('fast', 'thorough', 'legacy').
    """
    b = get_model(parameters)
    return tuple(EquilibriumOutput(e.community,get_state_vectors(b,e.biomass),e.stability,
                                   e.residual_norm,e.per_capita_residual)
                 for e in b.solve_equilibria(**options))


def _community(b, y):
    """Identify exact resident groups; a partly populated P profile is resident."""
    P = y[b.P] if hasattr(b, 'L') else y[2]
    return ''.join(c for c,active in zip('MSP',(y[0]!=0,y[1]!=0,np.any(P!=0))) if active) or '0'


def _spectrum(matrix):
    """Return every eigenvalue of a square block, including multiplicity."""
    n = len(matrix)
    if n < 2:
        return np.diag(matrix).astype(complex)
    return np.linalg.eigvals(matrix).astype(complex)


def get_eigenvalues(parameters=None, state=None, *, resident_only=False, matrix=None, **search_options):
    """Return the full fixed-inventory spectrum (per day) at one native state.

    Without a state, return a tuple of spectra in get_equilibria order. With
    resident_only=True, omit absent producer directions and retain dynamic pools.
    A supplied matrix reuses a full ODE Jacobian already available to the caller.
    Eigenvalue order carries no meaning. An arbitrary state's spectrum is instantaneous.
    """
    if matrix is not None:
        J=np.asarray(matrix)
        if state is None or J.shape!=(len(state),len(state)) or not np.isfinite(J).all() or search_options:
            raise ValueError('Supply a finite square dynamical matrix matching the state')
        if not resident_only:
            return _spectrum(J)
        b=get_model(parameters)
        if b.n!=len(state): raise ValueError('Resident projection requires matching layer settings')
        y=np.asarray(state)
        keep=np.ones(b.n,dtype=bool); keep[:2]=y[:2]!=0
        phy=b.P if hasattr(b,'L') else slice(2,3)
        keep[phy]=np.any(y[phy]!=0)
        return _spectrum(J[np.ix_(keep,keep)])
    b = get_model(parameters)
    if state is None:
        roots = get_equilibria(b, **search_options)
        if resident_only:
            return tuple(get_eigenvalues(b,e.vectors.state,resident_only=True) for e in roots)
        return tuple(np.asarray(e.stability.eigenvalues) for e in roots)
    if search_options:
        raise TypeError('Search options apply only when discovering equilibria')
    y = np.asarray(state, dtype=float)
    if y.shape != (b.n,) or not np.isfinite(y).all():
        raise ValueError(f'Expected {b.n} finite independent state entries')
    p = b.p
    face = _community(b,y)
    layers = hasattr(b,'L')
    pf = b.P if layers else slice(2,3)
    keep = np.ones(b.n,dtype=bool)
    modes = []
    # With neither N-consuming producer present, D and DIN perturbations
    # diffuse independently up to triangular forcing; the mean DIN is constrained.
    if 'M' not in face and 'P' not in face:
        if layers:
            M,S,P,D,N = b.unpack(y)
            GM,GS,GP = b.rates(M,S,P,N,D=D)
            local = GP-phyto_loss(0.,p)
            diffusion = -4*b.a*np.sin(np.arange(b.L)*np.pi/(2*b.L))**2
            modes.extend(diffusion[1:])
            if p.tau_D:
                modes.extend(diffusion-1/p.tau_D)
            if not resident_only:
                from scipy.linalg import eigvalsh_tridiagonal
                modes.extend(eigvalsh_tridiagonal(b.A.diagonal()+local,b.A.diagonal(1)))
                modes.append(GM-p.m_M-grazing(S,p))
            IS = b.light(M,S,P,D)[2]
        else:
            S = y[1]
            light,N = resources(y,p)
            IS = light[1]
            if p.tau_D:
                modes.append(-1/p.tau_D)
            if not resident_only:
                GM,_,GP = production_expressions(light,N,p)
                modes.extend((GM-p.m_M-grazing(S,p),GP-phyto_loss(0.,p)))
        if 'S' in face or not resident_only:
            modes.append(light_limited_rate(p.mu_S,IS,p.K_I_S)-p.m_S
                         -S*p.mu_S*p.k_S*p.K_I_S*IS/(p.K_I_S+IS)**2)
        return np.asarray(modes,dtype=complex)

    if not layers and not p.tau_D and len(face)==1:
        # A monoculture has three scalar blocks. Only the resident per-capita
        # derivative in its own coordinate enters the dynamic diagonal.
        light,N=resources(y,p)
        rates=np.asarray(production_expressions(light,N,p))-background_losses(p)-np.asarray(interaction_losses(*y,p))
        i='MSP'.index(face)
        ki=(p.K_I_M,p.K_I_S,p.K_I_P)[i]
        kn=(p.K_N_M,1.,p.K_N_P)[i]
        L=light_factor(light[i],ki)
        dlog=(-p.k_M/2,-p.k_S,-p.H*p.k_P/2)[i]
        mu=(p.mu_M,p.mu_S,p.mu_P)[i]
        slope=mu*L*(1-L)*dlog*(1. if i==1 else nutrient_factor(N,kn))
        if i!=1:
            slope-=mu*L*kn/(kn+N)**2*(1/p.H if i==0 else 1.)
        if i==2: slope-=grazing_P_derivative(p)
        rates[i]+=y[i]*slope
        return np.asarray(rates[i:i+1] if resident_only else rates,dtype=complex)

    J = b.jacobian(y)
    if layers and 'M' not in face:
        # On M=0, W_i=N_i+P_i+D_i follows pure diffusion. With fixed
        # inventory, W has L-1 modes; S is downstream of the plankton.
        idx=np.arange(b.P.start,b.D.stop)
        block=J[np.ix_(idx,idx)].copy()
        coupling=J[idx,b.N]
        block[:,:b.L-1]-=coupling
        if p.tau_D: block[:,b.L:2*b.L-1]-=coupling
        modes.extend(_spectrum(block))
        modes.extend(-4*b.a*np.sin(np.arange(1,b.L)*np.pi/(2*b.L))**2)
        if not resident_only: modes.append(J[0,0])
        if 'S' in face or not resident_only: modes.append(J[1,1])
        return np.asarray(modes,dtype=complex)
    if face=='MSP' and p.g_M:
        return _spectrum(J)
    for i,c in enumerate('MS'):
        # If M is absent, S cannot feed back on resident producers or D.
        # With g_M=0 this triangular structure also holds when M is present.
        downstream = c=='S' and ('M' not in face or p.g_M==0)
        if c not in face or downstream:
            keep[i] = False
            if c in face or not resident_only:
                modes.append(J[i,i])
    if 'P' not in face:
        keep[pf] = False
        if not resident_only:
            if layers:
                from scipy.linalg import eigvalsh_tridiagonal
                block = J[pf,pf]
                modes.extend(eigvalsh_tridiagonal(block.diagonal(),block.diagonal(1)))
            else:
                modes.append(J[2,2])
    modes.extend(_spectrum(J[np.ix_(keep,keep)]))
    return np.asarray(modes,dtype=complex)


def get_invasion_rates(parameters, state):
    """Return missing-species growth rates (per day), keyed by M, S, P; use at a resident equilibrium.

    For layered P the rate is the largest eigenvalue of its rare-population diffusion
    and growth operator. For a time-varying resident use transverse Floquet multipliers.
    """
    b = get_model(parameters)
    y = get_state_vectors(b,state).state
    return {c:float(v) for c,v in zip('MSP', b.invasion(y,_community(b,y))) if v is not None}



# Direct invasion events. Keep the public interface backend-independent.
S_INVASION_INDEPENDENT = frozenset(('g_M', 'K_G_S', 'gamma', 'beta', 'k_S'))


def get_invasion_face_eigenvalues(parameters, state, *, invader='S', matrix=None):
    """Fixed-inventory spectrum excluding only the absent invader's directions.

    Other missing producers and all dynamic pools must remain. Unlike
    get_eigenvalues(resident_only=True), this tests attraction on the entire
    invader-free face. A supplied Jacobian avoids recomputing it.
    """
    if invader not in ('M','S','P'):
        raise ValueError('Unknown invader')
    y = np.asarray(state, dtype=float)
    if matrix is None or invader=='P':
        b = get_model(parameters)
        y = get_state_vectors(b,y).state
    J = np.asarray(b.jacobian(y) if matrix is None else matrix)
    if J.shape!=(len(y),len(y)) or not np.isfinite(J).all():
        raise ValueError('Expected a finite fixed-inventory Jacobian')
    coordinate = (b.P if hasattr(b,'L') else slice(2,3)) if invader=='P' else 'MS'.index(invader)
    if np.any(y[coordinate]!=0):
        raise ValueError('Choose an absent producer')
    keep = np.ones(len(y),dtype=bool)
    keep[coordinate] = False
    return _spectrum(J[np.ix_(keep,keep)])


def _invasion_parameter_model(b, parameter, value):
    """Change one continuous parameter while preserving the original backend."""
    from dataclasses import asdict
    values = asdict(b.p)
    if hasattr(b,'L'):
        values.update(n_layers=b.L,K_z=b.settings.K_z)
    values[parameter] = float(value)
    return get_model(values)


def _mixed_seagrass_nitrogen_events(b, upper, grid_points):
    """Find neutral S events in biomass coordinates, not on a nutrient grid.

    At S=0, D=tau*(m_M*M/H+P*loss_P(P)). Thus the optical budget is
    separable into an M term and a linear/quadratic P term even with shading
    DON. M/P monocultures have explicit or monotone scalar inversions; MP
    uses the existing scalar root finder for equality of required DIN.
    Return None for a degenerate optical chart requiring the general solver.
    """
    p = b.p
    if upper<=0 or p.I_0<=0 or not 0<p.m_S<p.mu_S:
        return []
    a = p.k_M+p.k_D*p.tau_D*p.m_M
    c = p.k_P+p.k_D*p.tau_D*phyto_loss(0.,p)
    q = p.k_D*p.tau_D*grazing_P_derivative(p)
    if c==0 and q==0:
        return None
    if a==0 and p.m_SM==0:
        return None
    def budget(M):
        loss=seagrass_loss(M,p)
        if loss>=p.mu_S:return -math.inf
        return math.log(p.I_0/seagrass_required_light(loss,p))-p.H*p.kw-a*M
    B=budget(0.)
    if B<0:return []
    if B==0:return None  # Neutral empty face can meet a branch endpoint.
    def P_at(M):
        z=budget(M)/p.H
        if not math.isfinite(z) or z < -1e-10:return math.nan
        z=max(0.,z)
        if q>0:return 2*z/(c+math.sqrt(c*c+4*q*z)) if z>0 else 0.
        return z/c
    def pools(M,P):
        D=p.tau_D*detritus_source(M,0.,P,p)
        I,_=resource_expressions(M,0.,P,p,math.exp,D)
        cm=light_limited_rate(p.mu_M,I[0],p.K_I_M)
        cp=light_limited_rate(p.mu_P,I[2],p.K_I_P)
        return D,cm,cp,phyto_loss(P,p)
    def required_M(cm):
        # Reuse the same Monod inversion as P with the M half-saturation.
        return phyto_required_nitrogen(p.m_M,cm,p)*p.K_N_M/p.K_N_P
    out=[]
    def add(face,M,P):
        if not np.isfinite([M,P]).all() or M<0 or P<0:return
        D,cm,cp,lp=pools(M,P)
        if 'M' in face:
            if M<=0 or cm<=p.m_M:return
            N=required_M(cm)
        else:
            if P<=0 or cp<=lp:return
            N=phyto_required_nitrogen(lp,cp,p)
        if 'P' in face and (P<=0 or cp<=lp or abs(cp*nutrient_factor(N,p.K_N_P)-lp)>1e-8):return
        total=M+p.H*(P+D+N)
        if not math.isfinite(total) or total>upper*(1+1e-10):return
        y=np.r_[M,0.,P,D] if p.tau_D else np.r_[M,0.,P]
        out.append((total,face,y))
    add('P',0.,P_at(0.))
    hi=float(upper)
    if p.m_SM>0:hi=min(hi,(p.mu_S-p.m_S)/p.m_SM)
    # The M-only optical residual is monotone. Use a growth residual at
    # the upper endpoint rather than a logarithmic singularity.
    def m_neutral(M):
        D=p.tau_D*detritus_source(M,0.,0.,p)
        I,_=resource_expressions(M,0.,0.,p,math.exp,D)
        return light_limited_rate(p.mu_S,I[1],p.K_I_S)-seagrass_loss(M,p)
    if m_neutral(hi)<=0:
        hi=brentq(m_neutral,0.,hi,xtol=1e-12)
        add('M',hi,0.)
    if hi>0:
        def residual(M):
            P=P_at(M)
            if not math.isfinite(P):return math.nan
            _,cm,cp,lp=pools(M,P)
            # Cross-multiply Monod inversions to avoid poles. The original
            # producer balances and positive capacities are checked afterwards.
            return p.K_N_M*p.m_M*(cp-lp)-p.K_N_P*lp*(cm-p.m_M)
        # Detect a degenerate continuum instead of returning hundreds of roots.
        trial=np.array([residual(x) for x in np.linspace(0.,hi,5)])
        if np.isfinite(trial).all() and np.max(np.abs(trial))<2e-13:return None
        for M in scalar_roots(residual,0.,hi,grid_points=grid_points,refinement_levels=0):
            if 0<M<hi:add('MP',M,P_at(M))
    return out


def get_invasion_thresholds(parameters=None, parameter='N_wc', bounds=None, *,
                            invader='S', seeds=(), grid_points=129, search_mode='fast'):
    """Find feasible branch-specific neutral invasion events in bounds.

    Accepts Parameters, a flat parameter mapping, or a prepared mixed/layered
    backend, just like get_eigenvalues(). Bounds constrain the event solve,
    not a nutrient sweep. For mixed S/N_wc, use direct biomass-space
    reduction (including DON). S/m_SM is analytically invertible on every
    backend. Other cases use the shared augmented equilibrium/event residual
    from optional (parameter, community, native state) seeds or endpoint roots.

    Return dictionaries with value, community, state, rate, face_max, method.
    A negative face_max indicates an attracting invader-free resident. These
    are candidates, not an exhaustive certificate or an aggregate invasion
    classification: stability changes, other residents, tangencies, and
    degenerate branches need additional checks. Empty results do not prove
    absence. The finite scalar root search may miss close MP events.
    """
    from scipy.optimize import least_squares
    b=get_model(parameters)
    if invader not in ('M','S','P'):raise ValueError('Unknown invader')
    if bounds is None or len(bounds)!=2:raise ValueError('Supply (lower, upper) parameter bounds')
    lo,hi=map(float,bounds)
    if not np.isfinite([lo,hi]).all() or not 0<=lo<hi:raise ValueError('Invalid threshold bounds')
    if int(grid_points)!=grid_points or grid_points<3:raise ValueError('Require at least three root discovery points')
    if parameter not in (*b.p.__dataclass_fields__,'K_z') or parameter in ('gamma','beta'):
        raise ValueError('Choose a continuous model parameter')
    left,right=(_invasion_parameter_model(b,parameter,x) for x in (lo,hi))
    if parameter=='K_z' and not hasattr(b,'L'):return ()
    if invader=='S' and parameter in S_INVASION_INDEPENDENT:return ()
    mode=equilibrium_search_mode(search_mode)
    results=[]
    def accept(x,face,y,method):
        try:
            if not lo<=x<=hi:return
            model=_invasion_parameter_model(b,parameter,x)
            y=np.asarray(y,dtype=float)
            if _community(model,y)!=face or invader in face or not model.physical(y):return
            if np.max(np.abs(model.rhs(0.,y)))>1e-7:return
            coords=get_branch_coordinates(model,face,y,explicit_macro=False)
            r,yr=get_branch_residual(model,face,coords,explicit_macro=False)
            if (r.size and np.max(np.abs(r))>1e-8) or not np.allclose(y,yr,rtol=1e-7,atol=1e-8):return
            rate=get_invasion_rates(model,y)[invader]
            if abs(rate)>1e-8:return
            eig=get_invasion_face_eigenvalues(model,y,invader=invader)
            if any(z['community']==face and abs(z['value']-x)<=1e-8*max(1.,abs(x))
                   and np.allclose(z['state'],y,rtol=1e-6,atol=1e-7) for z in results):return
            results.append(dict(value=float(x),community=face,state=y.copy(),rate=float(rate),
                face_max=float(np.max(eig.real)) if eig.size else -math.inf,method=method))
        except (ValueError,ArithmeticError,RuntimeError,np.linalg.LinAlgError,KeyError):return
    if invader=='S' and parameter=='N_wc' and not hasattr(b,'L'):
        candidates=_mixed_seagrass_nitrogen_events(b,hi,int(grid_points))
        if candidates is not None:
            for x,face,y in candidates:accept(x,face,y,'mixed_reduction')
            return tuple(sorted(results,key=lambda z:z['value']))
    hints=list(seeds)
    if not hints:
        endpoints=(left,) if invader=='S' and parameter=='m_SM' else (left,right)
        for model in endpoints:
            x=model.settings.K_z if parameter=='K_z' else getattr(model.p,parameter)
            for e in model.solve_equilibria(grid_points=max(65,int(grid_points)),search_mode=mode):
                if invader not in e.community:hints.append((x,e.community,e.biomass))
    if invader=='S' and parameter=='m_SM':
        for x,face,y in hints:
            if 'S' in face or y[0]<=0:continue
            model=_invasion_parameter_model(b,parameter,x)
            rate=get_invasion_rates(model,y)['S']
            accept(x+rate/y[0],face,y,'interference_inversion')
        return tuple(sorted(results,key=lambda z:z['value']))
    # A local event solve is not an exhaustive branch search. The explicit-M
    # chart stays valid across switches in analytic elimination and DON.
    for x,face,y in hints:
        if invader in face or not lo<=x<=hi:continue
        try:
            model=_invasion_parameter_model(b,parameter,x)
            coords=get_branch_coordinates(model,face,y,explicit_macro=False)
            scale=np.maximum(1.,np.abs(coords))
            start=np.r_[(x-lo)/(hi-lo),coords/scale]
            def fun(z):
                try:
                    model=_invasion_parameter_model(b,parameter,lo+(hi-lo)*z[0])
                    r=get_event_residual(model,face,z[1:]*scale,'invasion:'+invader,explicit_macro=False)
                    if np.isfinite(r).all():return r
                except (ValueError,ArithmeticError,RuntimeError,np.linalg.LinAlgError,KeyError):pass
                return np.full(len(z),1e3)
            fit=least_squares(fun,start,bounds=(np.r_[0.,np.full(len(coords),1e-13)],
                np.r_[1.,np.full(len(coords),np.inf)]),xtol=1e-11,ftol=1e-11,gtol=1e-11,max_nfev=100)
            if np.max(np.abs(fun(fit.x)))>1e-8:continue
            x=lo+(hi-lo)*fit.x[0]
            model=_invasion_parameter_model(b,parameter,x)
            _,y=get_branch_residual(model,face,fit.x[1:]*scale,explicit_macro=False)
            accept(x,face,y,'branch_event')
        except (ValueError,ArithmeticError,RuntimeError,np.linalg.LinAlgError,KeyError):continue
    return tuple(sorted(results,key=lambda z:z['value']))



# Event-guided persistence analysis. Uses exactly the existing backend equations.
def get_persistence_thresholds(parameters, parameter, bounds, *, seeds,
                               min_seagrass=1e-6, grid_points=65):
    """Local candidate events on positive-S branches, not a completeness proof.

    Parameters accept the same forms as get_model/get_eigenvalues. Seeds are
    (focal value, community, native state) from equilibrium discovery. Solve
    the reduced resident balance plus a full-spectrum stability or minimum-S
    event. Full spectrum includes missing-species invasion modes, fold and
    Hopf modes. The caller must validate aggregate persistence on both sides.
    No independent equations or layer-specific residuals are duplicated.
    """
    from scipy.optimize import least_squares
    b=get_model(parameters); lo,hi=map(float,bounds)
    if not np.isfinite([lo,hi,min_seagrass]).all() or not 0<=lo<hi or min_seagrass<0:
        raise ValueError('Invalid event interval or minimum S')
    if parameter not in (*b.p.__dataclass_fields__,'K_z') or parameter in ('gamma','beta'):
        raise ValueError('Choose a continuous model parameter')
    if parameter=='K_z' and not hasattr(b,'L'):return ()
    _invasion_parameter_model(b,parameter,lo);_invasion_parameter_model(b,parameter,hi)
    results=[]
    # Prefer stable seeds near the transition; callers supply only nearby roots.
    for x,face,y in seeds:
        if 'S' not in face or not lo<=x<=hi:continue
        try:
            model=_invasion_parameter_model(b,parameter,x)
            coords=get_branch_coordinates(model,face,y,explicit_macro=False)
            scale=np.maximum(1.,np.abs(coords)); start=np.r_[(x-lo)/(hi-lo),coords/scale]
            # Keep residuals comparable (growth rates, not large biomass units).
            sscale=max(1.,abs(float(y[1])),float(min_seagrass))
            for event in ('stability','minimum_S'):
                def fun(z,return_state=False):
                    try:
                        model=_invasion_parameter_model(b,parameter,lo+(hi-lo)*z[0])
                        r,state=get_branch_residual(model,face,z[1:]*scale,explicit_macro=False)
                        if _community(model,state)!=face or state[1]<0 or not model.physical(state):
                            raise ValueError('Infeasible branch')
                        if event=='stability':
                            val=float(np.max(get_eigenvalues(model,state).real))
                        else:val=(state[1]-min_seagrass)/sscale
                        out=np.r_[r,val]
                        if np.isfinite(out).all():return (out,state) if return_state else out
                    except (ValueError,ArithmeticError,RuntimeError,np.linalg.LinAlgError,KeyError):pass
                    return (np.full(len(z),1e3),None) if return_state else np.full(len(z),1e3)
                fit=least_squares(fun,start,bounds=(np.r_[0.,np.full(len(coords),1e-13)],
                    np.r_[1.,np.full(len(coords),np.inf)]),xtol=1e-10,ftol=1e-10,gtol=1e-10,max_nfev=65)
                residual,state=fun(fit.x,True)
                if state is None or np.max(np.abs(residual))>1e-8:continue
                value=lo+(hi-lo)*fit.x[0]; model=_invasion_parameter_model(b,parameter,value)
                if not model.physical(state) or np.max(np.abs(model.rhs(0.,state)))>1e-7:continue
                eig=get_eigenvalues(model,state); spectral=float(np.max(eig.real))
                if event=='stability' and (abs(spectral)>1e-8 or state[1]<min_seagrass-1e-8):continue
                if event=='minimum_S' and (abs(state[1]-min_seagrass)>1e-7 or spectral>1e-8):continue
                if any(z['community']==face and z['event']==event and abs(z['value']-value)<=1e-8*max(1.,abs(value)) for z in results):continue
                results.append(dict(value=float(value),community=face,state=state.copy(),event=event,spectral_max=spectral))
        except (ValueError,ArithmeticError,RuntimeError,np.linalg.LinAlgError,KeyError):continue
    return tuple(sorted(results,key=lambda z:z['value']))


def get_persistence(parameters, state=None, *, eigenvalue_tol=1e-8, ode_tol=1e-8):
    """Return local resident stability, missing-species rates and full equilibrium stability.

    Omit state for one record per discovered equilibrium; otherwise supply a feasible
    stationary state. A positive invader grows from rarity.
    Local stability on a face and resistance to invasion answer different questions.
    """
    b = get_model(parameters)
    if state is None:
        return tuple(get_persistence(b,e.vectors.state,eigenvalue_tol=eigenvalue_tol,ode_tol=ode_tol)
                     for e in get_equilibria(b))
    y = get_state_vectors(b,state).state
    if not np.isfinite(ode_tol) or ode_tol<=0 or not b.physical(y) or np.max(abs(b.rhs(0.,y)))>ode_tol:
        raise ValueError('Persistence requires a feasible equilibrium within a positive ode_tol')
    resident = get_eigenvalues(b,y,resident_only=True)
    return dict(community=_community(b,y),resident=_stability(resident,eigenvalue_tol) if len(resident) else None,
                invasion=get_invasion_rates(b,y),full=classify_stability(y,b,eigenvalue_tol=eigenvalue_tol))


def get_branch_coordinates(parameters, community, state, *, explicit_macro=True):
    """Extract native-unit continuation coordinates for a named face from an ODE state.

    Order is resident M followed by P layer(s), omitting M when its mixed-box
    P-balance inversion is explicit. S, organic N and all DIN are reconstructed.
    """
    b = get_model(parameters)
    y = get_state_vectors(b,state).state
    if community not in ('0','M','S','P','MS','MP','SP','MSP'):
        raise ValueError('Unknown resident community')
    eliminate = explicit_macro and _eliminate_macro(b,community)
    P = y[b.P] if hasattr(b,'L') else y[2:3]
    return np.r_[y[:1] if 'M' in community and not eliminate else [], P if 'P' in community else []]


def _eliminate_macro(b, face):
    """Test whether P balance and inventory give a single explicit mixed M(P)."""
    return (not hasattr(b,'L') and 'M' in face and 'P' in face and
            (b.p.tau_D==0 or (b.p.k_D==0 and ('S' not in face or b.p.g_M==0 or b.p.k_M==0))))


def get_branch_residual(parameters, community, coordinates, *, explicit_macro=True):
    """Return (square resident residual in per-day units, reconstructed independent state).

    Set explicit_macro=False to keep M as a coordinate while crossing a change
    of algebraic chart (for example k_D=0). For fixed community use F(x,parameter)=0 for a curve in one parameter, or
    add an event condition in two parameters. Use the same coordinate chart
    across a continuation step. Invalid light inversions or zero resident P are rejected.
    """
    b = get_model(parameters)
    p = b.p
    if community not in ('0','M','S','P','MS','MP','SP','MSP'):
        raise ValueError('Unknown resident community')
    layers = hasattr(b,'L')
    L = b.L if layers else 1
    eliminate = explicit_macro and _eliminate_macro(b,community)
    use_M = 'M' in community and not eliminate
    use_P = 'P' in community
    x = np.asarray(coordinates,dtype=float)
    if x.shape != (int(use_M)+L*use_P,) or not np.isfinite(x).all():
        raise ValueError('Incorrect or nonfinite continuation coordinates for this face')
    M = x[0] if use_M else 0.
    P = x[-L:] if use_P else np.zeros(L)
    if use_P and np.min(P)<=0:
        raise ValueError('Positive P coordinates required on a resident P branch')
    if eliminate:
        cap = phyto_capacity(P[0],p,np.exp)
        loss = phyto_loss(P[0],p)
        if cap<=loss:
            raise ValueError('P balance requires attainable net production')
        required = phyto_required_nitrogen(loss,cap,p)
        R = macroalgae_from_nitrogen(P[0],required+p.tau_D*P[0]*loss,p)
        lm = p.m_M
        if p.tau_D and 'S' in community and p.g_M and p.k_M==0:
            IM = resource_expressions(0.,0.,P[0],p,np.exp)[0][0]
            lm = production_rate(p.mu_M,IM,p.K_I_M,required,p.K_N_M)
        M = R/(1+p.tau_D*lm)
    S = seagrass_biomass(M,P.mean(),p) if 'S' in community else 0.
    if 'S' in community and p.tau_D and p.k_D and np.isfinite(S):
        S = shaded_seagrass(S,M,np.mean(P*phyto_loss(P,p)),p)
        if S<=0:
            raise ValueError('No positive shaded S on this branch')
    if not np.isfinite(S):
        raise ValueError('S light balance has no finite biomass on this chart')
    if layers:
        source = P*phyto_loss(P,p)
        source[-1] += M*(p.m_M+grazing(S,p))/b.h
        D = b.green@source if p.tau_D else np.zeros(L)
        N = (p.N_wc-M)/p.H-P-D
        y = b.pack(M,S,P,D,N)
        GM,_,GP = b.rates(M,S,P,N,D=D)
        fp = GP-phyto_loss(P,p)+(b.A@P)/P if use_P else []
    else:
        D = p.tau_D*detritus_source(M,S,P[0],p)
        if eliminate and p.tau_D:
            D = p.tau_D*(M*lm/p.H+P[0]*loss)
        y = np.r_[M,S,P,D] if p.tau_D else np.r_[M,S,P]
        light,N = resources(y,p)
        GM,_,GP = production_expressions(light,N,p)
        fp = [GP-phyto_loss(P[0],p)] if use_P and not eliminate else []
    fm = [GM-p.m_M-grazing(S,p)] if 'M' in community else []
    return np.r_[fm,fp], y


def shaded_seagrass(unshaded, M, mean_P_loss, p):
    """Solve S + c G_M(S) = u for nonnegative S, scalar or broadcast arrays.

    Inputs are the S light inversion before detrital shading, areal M, and
    depth-mean volumetric phytoplankton loss flux. Zero extends an infeasible
    positive-S branch for numerical discovery. With linear grazing inversion is explicit.
    """
    factor = p.k_D*p.tau_D/p.k_S
    upper = np.maximum(0.,unshaded-factor*(p.H*mean_P_loss+M*p.m_M))
    c = factor*M
    if p.g_M==0 or p.gamma==0:
        return upper/(1+c*grazing_derivative(0.,p))
    # Monotone balance. The physical root lies in [0,u]; a bracket also
    # works for the sigmoidal grazing law near its inflection point.
    if np.ndim(upper)==0:
        if upper==0 or c==0: return upper
        return brentq(lambda S:S+c*grazing(S,p)-upper,0.,upper,xtol=1e-13)
    lo,hi=np.zeros_like(upper),upper.copy()
    for _ in range(52):
        mid=(lo+hi)/2
        right=mid+c*grazing(mid,p)>=upper
        lo,hi=np.where(right,lo,mid),np.where(right,mid,hi)
    return (lo+hi)/2


def get_event_residual(parameters, community, coordinates, event, *, target=0j, explicit_macro=True):
    """Append one neutral condition to the equilibrium equations for two-parameter continuation.

    event is 'invasion:M' (or S/P), 'fold', or 'hopf'. For spectral events target
    selects the nearest resident real mode or upper-half-plane mode. Update it along
    a curve. A zero is a candidate; simplicity and crossing still require verification.
    """
    b = get_model(parameters)
    r,y = get_branch_residual(b,community,coordinates,explicit_macro=explicit_macro)
    if _community(b,y)!=community or not b.physical(y):
        raise ValueError('Event evaluation requires the specified resident face')
    if event.startswith('invasion:'):
        c = event.partition(':')[2]
        rates = get_invasion_rates(b,y)
        if c not in rates:
            raise ValueError('Choose an absent producer for an invasion event')
        value = rates[c]
    elif event in ('hopf','fold'):
        eig = get_eigenvalues(b,y,resident_only=True)
        candidates = eig[eig.imag>1e-8] if event=='hopf' else eig[abs(eig.imag)<=1e-10]
        if not len(candidates):
            raise ValueError('No matching resident eigenmode on this local chart')
        value = candidates[np.argmin(abs(candidates-target))].real
    else:
        raise ValueError('Unknown event')
    return np.r_[r,value]


def get_orbit_exclusion(parameters, community='MSP', *, margin=1e-10):
    """Return a sufficient reason excluding a nonconstant cycle on this exact face, or None.

    Planar exclusions apply to the mixed box. Bounds use the full accessible
    inventory; layered P uses an upper comparison diffusion-growth operator.
    None signifies an open question, irrespective of how many equilibria were found.
    """
    b = get_model(parameters)
    p = b.p
    if community not in ('0','M','S','P','MS','MP','SP','MSP'):
        raise ValueError('Unknown resident community')
    if not np.isfinite(margin) or margin<0:
        raise ValueError('margin must be finite and nonnegative')
    if community in ('0','S'):
        return 'Organic N decays, DIN mixes, and seagrass alone is scalar.'
    if p.N_wc==0:
        return 'Zero inventory excludes resident macroalgae and phytoplankton.'
    if hasattr(b,'L'):
        from scipy.linalg import eigvalsh_tridiagonal
        # A periodic local DIN need not obey the equilibrium uniform-total identity.
        C = p.N_wc/b.h
        I,IM,IS = b.light(0.,0.,np.zeros(b.L))
        upper = [production_rate(p.mu_M,IM,p.K_I_M,C,p.K_N_M)-p.m_M,
                 light_limited_rate(p.mu_S,IS,p.K_I_S)-p.m_S]
        if 'P' in community:
            u = production_rate(p.mu_P,I,p.K_I_P,C,p.K_N_P)-phyto_loss(0.,p)
            upper.append(eigvalsh_tridiagonal(b.A.diagonal()+u,b.A.diagonal(1),
                         select='i',select_range=(b.L-1,b.L-1))[0])
    else:
        upper = growth_upper_bounds(p,np.exp)
    for c,rate in zip('MSP',upper):
        if c in community and rate < -margin:
            return f'{c} has a strictly negative upper growth bound.'
    if hasattr(b,'L'):
        return None
    if community in ('M','P','SP'):
        return 'A scalar producer or its producer–detritus plane excludes a periodic driver.'
    if not p.tau_D:
        if community!='MSP':
            return 'The mixed two-producer face is competitive or triangular.'
        if p.g_M==0 or (p.k_M==p.k_P==p.m_SM==0):
            return 'Seagrass coupling is one-way; the mixed M–P plane excludes a periodic driver.'
    return None


def get_floquet_multipliers(parameters, state, period):
    """Return all fixed-inventory multipliers of a supplied nonstationary periodic solution.

    Reintegrate and check physical states, relative closure, nonzero amplitude and
    a unit phase multiplier. Unstable cycles are accepted. Raises ValueError for
    unresolved candidates. period is in days; state uses independent ODE coordinates.
    """
    from model.inspection_orbits import cycle_spectrum
    b = get_model(parameters)
    y = get_state_vectors(b,state).state
    result = cycle_spectrum(b,y,period)
    if result is None:
        raise ValueError('Cycle unresolved: check period, amplitude, closure and phase multiplier')
    return result[1]


def get_orbits(parameters=None, *, broad=False, wall_seconds=None, equilibria=None):
    """Search for attracting cycles and return the existing SearchResult with diagnostics.

    Reuse get_equilibria records when available. Results include native-state
    samples, periods in days, closure errors and full Floquet multipliers.
    Discovery is finite and can miss cycles coexisting with stable equilibria.
    """
    from model.inspection_orbits import search_orbits
    b = get_model(parameters)
    roots = get_equilibria(b) if equilibria is None else equilibria
    return search_orbits(b,roots,broad=broad,wall_seconds=wall_seconds)

def get_rhs(parameters, state, t=0.):
    """Return all native time derivatives, including mixing and dynamic organic N.

    For repeated integration prepare b=get_model(parameters) and pass b.rhs
    directly to solve_ivp so the light and diffusion setup is reused.
    """
    return get_model(parameters).rhs(t,state)


def get_jacobian(parameters, state):
    """Return the full analytical ODE Jacobian in independent fixed-inventory coordinates."""
    return get_model(parameters).jacobian(state)


def get_light_budget(parameters, state):
    """Return optical depths by source and irradiance at M, S and each P midpoint.

    Arrays follow the receiver labels. The detritus contribution is independently
    available even when it is zero. total is dimensionless optical depth and
    irradiance has the same units as I_0.
    """
    b=get_model(parameters)
    p=b.p
    v=get_state_vectors(b,state)
    L=getattr(b,'L',1)
    M,S=v.areal[:2]
    P,D,_=v.layered[2:].reshape(3,L)
    h=p.H/L
    def column(local):
        """Integrate layer optical depths to the bed and each layer midpoint."""
        return np.r_[local.sum(),local.sum(),np.cumsum(local)-local/2]
    terms=dict(background=column(np.full(L,h*p.kw)),phytoplankton=column(h*p.k_P*P),
               detritus=column(h*p.k_D*D),macroalgae=np.r_[p.k_M*M/2,p.k_M*M,np.zeros(L)],
               seagrass=np.r_[0.,p.k_S*S,np.zeros(L)])
    total=sum(terms.values())
    return dict(receivers=('M','S',*(f'P{i+1}' for i in range(L))),**terms,
                total=total,irradiance=p.I_0*np.exp(-total))

# Surface-coordinate equilibrium reduction (no change to the dynamical RHS).
SURFACE_SOLVER_VERSION = 'surface-shooting-v1'


def equilibrium_search_mode(value):
    """Normalize current UI choices and old saved job settings."""
    modes={'standard':'fast','fast':'fast','high':'thorough','thorough':'thorough',
           'certified':'certified','legacy':'legacy'}
    try: return modes[str(value).lower()]
    except KeyError: raise ValueError(f'Unknown equilibrium search mode: {value}') from None


def surface_profile(p,L,h,a,M,P1,D1=0.,*,normalized=False,with_P=True):
    """Top-to-bottom shooting, including no-flux surface and midpoint light.

    Return P,D,N, bottom P flux balance, and bottom D balance BEFORE benthic
    recycling. The normalized P recurrence remains meaningful at P1=0.
    No clipping of physical equations; an invalid shot is rejected.
    """
    C=(p.N_wc-M)/p.H; P=[]; D=[]; N=[]; optical=0.
    u0=u=1. if with_P else 0.; d0=d=D1 if p.tau_D else 0.
    for i in range(L):
        x=P1*u; n=C-x-d
        if not np.isfinite([x,d,n,u]).all() or min(x,d,n)<-1e-12*max(1.,C):
            raise ValueError('Nonphysical shooting trajectory')
        n=max(0.,n)  # roundoff only at the physical boundary
        opt=h*(p.kw+p.k_P*x+p.k_D*d)
        I=p.I_0*np.exp(-optical-opt/2); optical+=opt
        loss=phyto_loss(x,p); r=production_rate(p.mu_P,I,p.K_I_P,n,p.K_N_P)-loss
        P.append(x); D.append(d); N.append(n)
        fp=a*(u0-u)+u*r
        fd=a*(d0-d)+x*loss-d/p.tau_D if p.tau_D else 0.
        if i<L-1:
            u0,u=u,u-fp/a
            if p.tau_D: d0,d=d,d-fd/a
    return np.array(P),np.array(D),np.array(N),float(fp if normalized else P1*fp),float(fd)


def surface_residual(backend, M, P1, D1=0., *, with_M=True, with_S=False, with_P=True):
    """Exact low-dimensional shooting residual and reconstructed profile.

    P-free faces use no P balance. D balance contains the benthic loss source
    only in the bottom layer. S is eliminated from the actual column light.
    """
    b=backend; p=b.p
    P,D,N,fp,fd=surface_profile(p,b.L,b.h,b.a,M,P1,D1,normalized=True,with_P=with_P)
    if not with_P: P=np.zeros(b.L)
    _,IM,_=b.light(M,0.,P,D)
    loss=seagrass_loss(M,p); S=0.
    if with_S and 0<loss<p.mu_S and p.I_0>0:
        raw=(np.log(p.I_0*(p.mu_S-loss)/(p.K_I_S*loss))-b.h*np.sum(p.kw+p.k_P*P+p.k_D*D)-p.k_M*M)/p.k_S
        S=max(0.,float(raw))
    LM=p.m_M+grazing(S,p)
    fm=production_rate(p.mu_M,IM,p.K_I_M,N[-1],p.K_N_M)-LM
    residual=[]
    if with_P: residual.append(fp)
    if p.tau_D: residual.append(fd+M*LM/b.h)
    if with_M: residual.append(fm)
    return np.array(residual),P,D,N,S


def unique_phyto_profile(backend,M,*,hint=None):
    """No-DON positive P profile at fixed M; scalar shooting first.

    The ordered-light Wronskian argument gives at most one positive profile.
    A finite-volume solve is used if forward shooting is ill-conditioned.
    Returns zero only when the empty-profile invasion operator is nonpositive.
    """
    from scipy.linalg import eigvalsh_tridiagonal
    from scipy.optimize import least_squares
    b=backend; p=b.p; L=b.L; C=(p.N_wc-M)/p.H
    if p.tau_D: raise ValueError('Uniqueness argument requires no DON')
    if C<=0: return np.zeros(L)
    I,_,_=b.light(0.,0.,np.zeros(L)); r=production_rate(p.mu_P,I,p.K_I_P,C,p.K_N_P)-phyto_loss(0.,p)
    invasion=float(eigvalsh_tridiagonal(b.A.diagonal()+r,np.full(L-1,b.a),select='i',select_range=(L-1,L-1))[0])
    if invasion<=0: return np.zeros(L)
    def shot(x,return_profile=False):
        u0=u=1.; opt=0.; profile=[]
        for i in range(L):
            y=x*u
            if u<=0: return -1. if not return_profile else None
            if y>C: return 1. if not return_profile else None
            optical=b.h*(p.kw+p.k_P*y); I=p.I_0*np.exp(-opt-optical/2); opt+=optical
            r=production_rate(p.mu_P,I,p.K_I_P,C-y,p.K_N_P)-phyto_loss(y,p)
            profile.append(y); f=b.a*(u0-u)+u*r
            if i<L-1: u0,u=u,u-f/b.a
            if not np.isfinite(u): return None if return_profile else (1. if u>0 else -1.)
        return np.array(profile) if return_profile else -f
    def valid(P):
        if P is None or min(P)<=0 or max(P)>C: return False
        _,_,GP=b.rates(M,0.,P,C-P)
        return np.max(np.abs(GP-phyto_loss(P,p)+(b.A@P)/P))<=2e-9 and np.max(np.abs(P*(GP-phyto_loss(P,p))+b.A@P))<=2e-9
    try:
        x=brentq(shot,0.,C,xtol=max(5e-324,1e-14*C),rtol=4*np.finfo(float).eps)
        P=shot(x,True)
        if valid(P): return P
    except (ValueError,ArithmeticError): pass
    # Stable boundary-value fallback, with analytic profile Jacobian.
    floor=max(1e-14, C*1e-14); ceil=C*(1-1e-14)
    if floor>=ceil: raise RuntimeError('Positive P branch too close to extinction')
    starts=[]
    if hint is not None: starts.append(np.asarray(hint))
    starts.extend(C*f*np.exp(-b.depth/p.H) for f in (.1,.5,.9,.01))
    for q in starts:
        x=np.log(np.clip(q,floor*1.01,ceil*.999999))
        fit=least_squares(lambda z:b.profile_residual(z,False,False)[:L] if M==0 else _fixed_m_profile(b,M,z),x,
            jac=(lambda z:b.profile_residual(z,False,False,True)[:L]) if M==0 else (lambda z:b.profile_residual(np.r_[z,M/p.N_wc],True,False,True)[:L,:L]),
            bounds=(np.log(floor),np.log(ceil)),xtol=1e-12,ftol=1e-12,gtol=1e-12,max_nfev=120)
        P=np.exp(fit.x)
        if valid(P): return P
    raise RuntimeError('Positive fixed-M P profile unresolved; use full-profile fallback')


def _fixed_m_profile(b,M,z):
    P=np.exp(z); N=(b.p.N_wc-M)/b.p.H-P
    _,_,GP=b.rates(M,0.,P,N)
    return GP-phyto_loss(P,b.p)+(b.A@P)/P


def surface_candidates(b,mode='fast'):
    """Find P-resident candidates. Return (candidates, fallback_required).

    No-DON: nested scalar search over M; DON: dimension <=3 with surface
    coordinates. Candidate acceptance always belongs to the original backend.
    """
    from scipy.linalg import eigvalsh_tridiagonal
    from scipy.optimize import least_squares
    p=b.p; C=p.N_wc/p.H; out=[]; unresolved=False
    if C<=0: return out,False
    I,_,_=b.light(0.,0.,np.zeros(b.L)); r=production_rate(p.mu_P,I,p.K_I_P,C,p.K_N_P)-phyto_loss(0.,p)
    if eigvalsh_tridiagonal(b.A.diagonal()+r,np.full(b.L-1,b.a),select='i',select_range=(b.L-1,b.L-1))[0]<=0:return out,False
    if not p.tau_D:
        cache={}
        def profile(M):
            M=float(M)
            if M not in cache:
                hint=cache[min(cache,key=lambda q:abs(q-M))] if cache else None
                cache[M]=unique_phyto_profile(b,M,hint=hint)
            return cache[M]
        try:
            P=profile(0.)
            if np.min(P)>0:
                out.extend([('P',0.,P,False),('SP',0.,P,True)])
                I,_,_=b.light(0.,0.,np.zeros(b.L))
                def inv(M):
                    r=production_rate(p.mu_P,I,p.K_I_P,(p.N_wc-M)/p.H,p.K_N_P)-phyto_loss(0.,p)
                    return float(eigvalsh_tridiagonal(b.A.diagonal()+r,np.full(b.L-1,b.a),select='i',select_range=(b.L-1,b.L-1))[0])
                upper=brentq(inv,0.,p.N_wc,xtol=1e-12)
                cache[upper]=np.zeros(b.L)  # exact extinction endpoint of the positive branch
                for with_S in (False,True):
                    def f(M):
                        P=profile(M); S,D,N=b.reconstruct(M,P,with_S)
                        GM,_,_=b.rates(M,S,P,N,D=D)
                        return float(GM-p.m_M-grazing(S,p))
                    for M in scalar_roots(f,0.,upper,grid_points=33 if mode=='fast' else 129,refinement_levels=1,residual_tol=2e-10):
                        P=profile(M)
                        if M>0 and min(P)>0: out.append(('MSP' if with_S else 'MP',M,P,with_S))
        except (ValueError,RuntimeError,ArithmeticError,np.linalg.LinAlgError): unresolved=True
        return out,unresolved
    # DON: P1 and D1, plus M on M-resident faces. Bounds use inventory.
    # Ill-conditioned single shooting cannot replace the established profile
    # solver; keep it as an independent audit for DON until benchmarked.
    from dataclasses import replace
    try:proposals=solve_equilibria(replace(p,k_D=0.),grid_points=65,refinement_levels=0)
    except (ValueError,ArithmeticError,RuntimeError,np.linalg.LinAlgError):proposals=[]
    for with_M in (False,True):
        for with_S in ((False,True) if with_M else (False,)):
            dim=2+int(with_M); label=('M' if with_M else '')+('S' if with_S else '')+'P'
            def unpack(x): return (p.N_wc*x[0],C*x[1],C*x[2]) if with_M else (0.,C*x[0],C*x[1])
            def fun(x):
                try:
                    r,*_=surface_residual(b,*unpack(x),with_M=with_M,with_S=with_S)
                    return r/np.r_[1.,max(1.,C),[1.] if with_M else []]
                except (ValueError,ArithmeticError): return np.full(dim,1e3)
            starts=[([m,q,d] if with_M else [q,d]) for m in ((.1,.5,.8) if with_M else (0.,)) for q,d in ((.02,.1),(.1,.2),(.35,.25),(.05,.6))]
            # Uniform mixed-box equilibria provide feasible surface guesses.
            # Use nonshading mixed proposals even for k_D>0; the actual shooting
            # residual always evaluates the true k_D and benthic recycling.
            for e in proposals:
                if e.community==label:
                    M,S,P,D=e.biomass
                    starts.insert(0,[M/p.N_wc,P/C,D/C] if with_M else [P/C,D/C])
            for x in starts:
                try:
                    fit=least_squares(fun,x,bounds=(np.full(dim,1e-12),np.ones(dim)),max_nfev=60 if mode=='fast' else 150,ftol=1e-11,xtol=1e-11,gtol=1e-11)
                    if np.max(abs(fun(fit.x)))>1e-9: continue
                    M,P1,D1=unpack(fit.x); _,P,D,N,S=surface_residual(b,M,P1,D1,with_M=with_M,with_S=with_S)
                    out.append((label,M,P,with_S))
                    if not with_M: out.append(('SP',M,P,True))
                except (ValueError,ArithmeticError,np.linalg.LinAlgError): continue
    return out,True

class EquilibriumSearchResult(list):
    """List-compatible equilibria with per-call, thread-safe coverage metadata."""
    def __init__(self,items=(),*,certification=None,mode='fast'):
        super().__init__(items);self.certification=certification;self.mode=mode
