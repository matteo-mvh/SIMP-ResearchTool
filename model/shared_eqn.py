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
        if (self.gamma, self.beta) not in ((0, 1), (1, 1), (1, 2)):
            raise ValueError('Grazing (gamma, beta) must be (0,1), (1,1), or (1,2)')

    @classmethod
    def from_mapping(cls, values: Mapping, *, allow_extra=False):
        """Read a script's effective parameters; extras require explicit opt-in."""
        names = {f.name for f in fields(cls)}
        # Older saved seeds may contain the retired grazing switch.
        unknown = set(values) - names - {"alpha_G"}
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
    """Per-capita P grazing, proportional to phytoplankton concentration.

    Multiplication by P gives the grazing flux; losses recycle directly at tau_D=0, otherwise through D.
    """
    return p.g_P * P / p.P_ref


def grazing_P_derivative(p):
    """Return the constant slope of per-capita P grazing against P concentration."""
    return p.g_P / p.P_ref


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
                     biomass_tol=1e-8, eigenvalue_tol=1e-8, search_mode=None, resident_faces_only=False):
    """Find and validate all eight classes using the five A.34 residuals.

    Zero mortality/self-shading degeneracies can generate continua instead of
    isolated roots; these are rejected explicitly by this reduced solver.
    """
    p = Parameters() if p is None else p
    for v in (growth_tol, ode_tol, biomass_tol, eigenvalue_tol):
        if not math.isfinite(v) or v <= 0:
            raise ValueError('Solver tolerances must be finite and positive')
    if p.k_S <= 0 or p.m_S <= 0 or p.m_M <= 0 or p.m_P <= 0:
        raise ValueError('Reduced solver requires k_S, m_S, m_M and m_P > 0')
    if search_mode is not None:search_mode=equilibrium_search_mode(search_mode)
    if p.tau_D and p.k_D:
        return _mixed_shaded_equilibria(p,grid_points,refinement_levels,growth_tol,
            ode_tol,biomass_tol,eigenvalue_tol,search_mode=search_mode)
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
        if not resident_faces_only:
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
    """Prepare the mixed SIMP model; old one-box metadata is tolerated."""
    from model.backend import MixedBackend, get_backend
    if isinstance(parameters, (Parameters,type(None))):return MixedBackend(parameters or Parameters())
    if isinstance(parameters,Mapping):
        values=dict(parameters); layers=values.pop('n_layers',1); kz=values.pop('K_z',1e-4)
        return get_backend(Parameters.from_mapping(values),layers,kz)
    if isinstance(parameters,MixedBackend):return parameters
    raise TypeError('Expected Parameters, a parameter mapping or a mixed SIMP backend')


@dataclass(frozen=True)
class StateVectors:
    """Areal (M,S,P,D,N), physical (M,S,P,D,N), and ODE coordinates."""
    areal: np.ndarray
    layered: np.ndarray
    state: np.ndarray


def get_state_vectors(parameters,state):
    """Areal inventories, one-box physical values, and native ODE state."""
    b=get_model(parameters); y=np.asarray(state,float); p=b.p
    if y.shape!=(b.n,) or not np.isfinite(y).all():raise ValueError(f'Expected {b.n} finite state entries')
    M,S,P=y[:3];D=y[3] if p.tau_D else 0.;N=nutrient_inventory(M,P,p)-D
    # Keep the old .layered field as a compatibility alias for one-box data.
    return StateVectors(np.array([M,S,p.H*P,p.H*D,p.H*N]),np.array([M,S,P,D,N]),y.copy())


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
    control finite discovery. Mixed search modes are fast, thorough and legacy.
    """
    b = get_model(parameters)
    return tuple(EquilibriumOutput(e.community,get_state_vectors(b,e.biomass),e.stability,
                                   e.residual_norm,e.per_capita_residual)
                 for e in b.solve_equilibria(**options))


def _community(b,y):
    return ''.join(c for c,v in zip('MSP',y[:3]) if v!=0) or '0'


def _spectrum(matrix):
    """Return every eigenvalue of a square block, including multiplicity."""
    n = len(matrix)
    if n < 2:
        return np.diag(matrix).astype(complex)
    return np.linalg.eigvals(matrix).astype(complex)


def get_eigenvalues(parameters=None,state=None,*,resident_only=False,matrix=None,**search_options):
    """Full fixed-inventory mixed ODE spectrum, or exact resident block."""
    if state is None:
        if matrix is not None:raise ValueError('A matrix requires a state')
        b=get_model(parameters); roots=get_equilibria(b,**search_options)
        if resident_only:return tuple(get_eigenvalues(b,e.biomass,resident_only=True) for e in roots)
        return tuple(np.asarray(e.stability.eigenvalues) for e in roots)
    if search_options:raise TypeError('Search options apply only to equilibrium discovery')
    y=np.asarray(state,float)
    if matrix is None:
        b=get_model(parameters); J=b.jacobian(y)
    else:
        J=np.asarray(matrix)
    if y.ndim!=1 or len(y) not in (3,4) or J.shape!=(len(y),len(y)) or not np.isfinite(J).all():raise ValueError('Invalid mixed state/Jacobian')
    if resident_only:
        keep=np.r_[y[:3]!=0,np.ones(len(y)-3,dtype=bool)]
        J=J[np.ix_(keep,keep)]
    return _spectrum(J)


def get_invasion_rates(parameters,state):
    """Exact absent-species per-capita rates in the mixed box."""
    b=get_model(parameters);y=get_state_vectors(b,state).state
    return {c:float(v) for c,v in zip('MSP',b.invasion(y,_community(b,y))) if v is not None}



# Direct invasion events. Keep the public interface backend-independent.
S_INVASION_INDEPENDENT = frozenset(('g_M', 'K_G_S', 'gamma', 'beta', 'k_S'))


def get_invasion_face_eigenvalues(parameters,state,*,invader='S',matrix=None):
    """Spectrum excluding only the requested absent invader direction."""
    if invader not in 'MSP' or len(invader)!=1:raise ValueError('Unknown invader')
    b=get_model(parameters);y=get_state_vectors(b,state).state; i='MSP'.index(invader)
    if y[i]!=0:raise ValueError('Choose an absent producer')
    J=np.asarray(b.jacobian(y) if matrix is None else matrix)
    if J.shape!=(len(y),len(y)) or not np.isfinite(J).all():raise ValueError('Invalid Jacobian')
    keep=np.arange(len(y))!=i;return _spectrum(J[np.ix_(keep,keep)])


def _invasion_parameter_model(b,parameter,value):
    from dataclasses import replace
    if parameter not in b.p.__dataclass_fields__:raise ValueError('Choose an active mixed-model parameter')
    return get_model(replace(b.p,**{parameter:float(value)}))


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
    c = p.k_P+p.k_D*p.tau_D*p.m_P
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

    Accepts Parameters, a flat parameter mapping, or a prepared mixed
    backend, just like get_eigenvalues(). Bounds constrain the event solve,
    not a nutrient sweep. For mixed S/N_wc, use direct biomass-space
    reduction (including DON). S/m_SM is analytically invertible on the mixed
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
    if parameter not in b.p.__dataclass_fields__ or parameter in ('gamma','beta'):
        raise ValueError('Choose a continuous model parameter')
    left,right=(_invasion_parameter_model(b,parameter,x) for x in (lo,hi))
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
    if invader=='S' and parameter=='N_wc':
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
    No independent equations are duplicated.
    """
    from scipy.optimize import least_squares
    b=get_model(parameters); lo,hi=map(float,bounds)
    if not np.isfinite([lo,hi,min_seagrass]).all() or not 0<=lo<hi or min_seagrass<0:
        raise ValueError('Invalid event interval or minimum S')
    if parameter not in b.p.__dataclass_fields__ or parameter in ('gamma','beta'):
        raise ValueError('Choose a continuous model parameter')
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


def get_branch_coordinates(parameters,community,state,*,explicit_macro=True):
    """Native reduced coordinates: M when required, then P when resident."""
    b=get_model(parameters);y=get_state_vectors(b,state).state
    if community not in ('0','M','S','P','MS','MP','SP','MSP'):raise ValueError('Unknown resident community')
    eliminate=explicit_macro and _eliminate_macro(b,community)
    return np.r_[y[:1] if 'M' in community and not eliminate else [],y[2:3] if 'P' in community else []]


def _eliminate_macro(b,face):
    p=b.p
    return ('M' in face and 'P' in face and (p.tau_D==0 or
        (p.k_D==0 and ('S' not in face or p.g_M==0 or p.k_M==0))))


def get_branch_residual(parameters,community,coordinates,*,explicit_macro=True):
    """Square mixed resident residual, reconstructing S, D and N algebraically.

    M is also eliminated when the P balance has an explicit inversion. Keep
    explicit_macro=False when an axis changes the valid elimination chart.
    """
    p=get_model(parameters).p
    if community not in ('0','M','S','P','MS','MP','SP','MSP'):raise ValueError('Unknown resident community')
    eliminate=explicit_macro and _eliminate_macro(get_model(p),community)
    use_M='M' in community and not eliminate;use_P='P' in community
    x=np.asarray(coordinates,float)
    if x.shape!=(int(use_M)+int(use_P),) or not np.isfinite(x).all():raise ValueError('Invalid reduced coordinates')
    M=float(x[0]) if use_M else 0.;P=float(x[-1]) if use_P else 0.
    if use_P and P<=0:raise ValueError('Positive P coordinate required')
    if eliminate:
        cap=phyto_capacity(P,p,np.exp);loss=phyto_loss(P,p)
        if cap<=loss:raise ValueError('P balance requires attainable net production')
        N=phyto_required_nitrogen(loss,cap,p)
        R=macroalgae_from_nitrogen(P,N+p.tau_D*P*loss,p);lm=p.m_M
        if p.tau_D and 'S' in community and p.g_M and p.k_M==0:
            IM=resource_expressions(0.,0.,P,p,np.exp)[0][0]
            lm=production_rate(p.mu_M,IM,p.K_I_M,N,p.K_N_M)
        M=R/(1+p.tau_D*lm)
    y=_mixed_reconstruct(M,P,community,p,strict=True)
    if eliminate and p.tau_D:y[3]=p.tau_D*(M*lm/p.H+P*loss)
    light,N=resources(y,p);GM,_,GP=production_expressions(light,N,p)
    return np.r_[[GM-p.m_M-grazing(y[1],p)] if 'M' in community else [],
                 [GP-phyto_loss(P,p)] if use_P and not eliminate else []],y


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


def get_orbit_exclusion(parameters,community='MSP',*,margin=1e-10):
    """Sufficient exclusions on exact mixed faces; None means unresolved."""
    p=get_model(parameters).p
    if community not in ('0','M','S','P','MS','MP','SP','MSP'):raise ValueError('Unknown resident community')
    if not np.isfinite(margin) or margin<0:raise ValueError('Invalid margin')
    if community in ('0','S'):return 'Organic N decays and seagrass alone is scalar.'
    if p.N_wc==0:return 'Zero inventory excludes M and P.'
    for c,rate in zip('MSP',growth_upper_bounds(p,np.exp)):
        if c in community and rate < -margin:return f'{c} has a strictly negative upper growth bound.'
    if community in ('M','P','SP'):return 'Scalar producer or producer–detritus plane excludes a periodic driver.'
    if not p.tau_D:
        if community!='MSP':return 'Mixed two-producer face is competitive or triangular.'
        if p.g_M==0 or (p.k_M==p.k_P==p.m_SM==0):return 'One-way S coupling; mixed M–P plane excludes a periodic driver.'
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
    """Return all native time derivatives, including dynamic organic N.

    For repeated integration prepare b=get_model(parameters) and pass b.rhs
    directly to solve_ivp so the light and diffusion setup is reused.
    """
    return get_model(parameters).rhs(t,state)


def get_jacobian(parameters, state):
    """Return the full analytical ODE Jacobian in independent fixed-inventory coordinates."""
    return get_model(parameters).jacobian(state)


def get_light_budget(parameters,state):
    """Mixed optical budget in M, S and midpoint P order."""
    b=get_model(parameters);p=b.p;y=get_state_vectors(b,state).state
    M,S,P=y[:3];D=y[3] if p.tau_D else 0.;w=np.array([1.,1.,.5])
    terms=dict(background=w*p.H*p.kw,phytoplankton=w*p.H*p.k_P*P,
        detritus=w*p.H*p.k_D*D,macroalgae=np.array([p.k_M*M/2,p.k_M*M,0.]),
        seagrass=np.array([0.,p.k_S*S,0.]))
    total=sum(terms.values());return dict(receivers=('M','S','P1'),**terms,total=total,irradiance=p.I_0*np.exp(-total))

# Mixed equilibrium search options.


def equilibrium_search_mode(value):
    """Legacy names retain their meaning; removed certification cannot be silently downgraded."""
    modes={'standard':'fast','fast':'fast','high':'thorough','thorough':'thorough','legacy':'legacy'}
    if str(value).lower()=='certified':raise ValueError('Layer-based certification was archived; select Fast or Thorough')
    try:return modes[str(value).lower()]
    except KeyError:raise ValueError(f'Unknown equilibrium search mode: {value}') from None











class EquilibriumSearchResult(list):
    """List-compatible equilibria with per-call, thread-safe coverage metadata."""
    def __init__(self,items=(),*,certification=None,mode='fast'):
        super().__init__(items);self.certification=certification;self.mode=mode


def _mixed_reconstruct(M,P,face,p,*,strict):
    """Reconstruct eliminated pools from existing light and recycling formulas."""
    S=seagrass_biomass(M,P,p) if 'S' in face else 0.
    if not np.isfinite(S):
        if strict:raise ValueError('S light balance has no finite biomass')
        S=0.
    if 'S' in face and p.tau_D and p.k_D:
        S=shaded_seagrass(S,M,P*phyto_loss(P,p),p)
        if strict and S<=0:raise ValueError('No positive shaded S on this branch')
    if not strict:S=max(0.,S)
    D=p.tau_D*detritus_source(M,S,P,p)
    return np.array([M,S,P,D] if p.tau_D else [M,S,P],float)


def _mixed_shaded_equilibria(p,grid_points,refinement_levels,growth_tol,ode_tol,biomass_tol,eigenvalue_tol,search_mode=None):
    """Mixed-only finite search for optically active DON. 1D faces use scalar
    roots; MP uses nested monotone P balance; MSP uses a reduced 2D multistart.
    No diffusion/profile solver, no certification, no altered ecological RHS.
    """
    from dataclasses import replace
    from scipy.optimize import least_squares
    out=[]
    def evaluate(M,P,face):
        y=_mixed_reconstruct(M,P,face,p,strict=False)
        I,N=resources(y,p)
        # Continuous discovery extension only; accepted roots use original RHS.
        growth=np.asarray(production_expressions(I,max(0.,N),p))-background_losses(p)-np.asarray(interaction_losses(M,y[1],P,p))
        return y,growth
    def accept(face,y):
        y=np.asarray(y,float);present=np.array([c in face for c in 'MSP'])
        if (not np.isfinite(y).all() or np.min(y)<0 or np.any(y[:3][present]<=biomass_tol) or np.any(y[:3][~present]!=0)):return
        _,N=resources(y,p)
        if N < -biomass_tol:return
        growth=_arc_norm(per_capita(y,p)[present]);resid=_arc_norm(rhs(0.,y,p))
        if growth>growth_tol or resid>ode_tol:return
        if any(np.allclose(y,e.biomass,rtol=1e-8,atol=biomass_tol) for e in out):return
        out.append(Equilibrium(face,tuple(y),float(N),classify_stability(y,p,eigenvalue_tol=eigenvalue_tol),resid,growth))
    accept('0',_mixed_reconstruct(0.,0.,'0',p,strict=False));accept('S',_mixed_reconstruct(0.,0.,'S',p,strict=False))
    if p.N_wc<=0:return out
    Mmax=p.N_wc/(1+p.tau_D*p.m_M);Pmax=p.N_wc/p.H
    def mono(face,i,upper):
        def f(x):return evaluate(x if i==0 else 0.,x if i==2 else 0.,face)[1][i]
        if f(0)<=0 or f(upper)>=0:return None
        return brentq(f,0.,upper,xtol=1e-13,rtol=4*np.finfo(float).eps)
    m0=mono('M',0,Mmax);p0=mono('P',2,Pmax)
    if m0 is not None:accept('M',evaluate(m0,0.,'M')[0])
    if p0 is not None:
        accept('P',evaluate(0.,p0,'P')[0]);accept('SP',evaluate(0.,p0,'SP')[0])
    if m0 is not None:
        for M in scalar_roots(lambda m:evaluate(m,0.,'MS')[1][0],0.,m0,grid_points=grid_points,refinement_levels=refinement_levels):
            accept('MS',evaluate(M,0.,'MS')[0])
    if m0 is None or p0 is None:return out
    # On MP, D is monotone in P at fixed M; P balance has at most one root.
    def P_at(M):
        def f(P):return evaluate(M,P,'MP')[1][2]
        return brentq(f,0.,p0,xtol=1e-13) if f(0)>0 and f(p0)<0 else p0 if M==0 else 0.
    def p_inv(M):return evaluate(M,0.,'MP')[1][2]
    high=brentq(p_inv,0.,Mmax,xtol=1e-13) if p_inv(Mmax)<0 else Mmax
    def fm(M):return evaluate(M,P_at(M),'MP')[1][0]
    for M in scalar_roots(fm,0.,high,grid_points=grid_points,refinement_levels=refinement_levels):
        P=P_at(M);accept('MP',evaluate(M,P,'MP')[0])
    if p.g_M==0:
        for e in tuple(out):
            if e.community=='MP':accept('MSP',evaluate(e.biomass[0],e.biomass[2],'MSP')[0])
        return out
    # S-dependent recycling can destroy the P monotonicity on MSP. Do not
    # assume it. Search two normalized coordinates with no layering.
    def unpack(z):return float(z[0]*m0),float(z[1]*p0)
    def f(z):return evaluate(*unpack(z),'MSP')[1][[0,2]]
    n=9 if search_mode=='thorough' else 5
    starts=[(m,q) for m in np.linspace(.001,.999,n) for q in np.linspace(.001,.999,n)]
    for e in solve_equilibria(replace(p,k_D=0.),grid_points=min(grid_points,129),refinement_levels=0):
        if e.community=='MSP':starts.insert(0,(np.clip(e.biomass[0]/m0,1e-10,1.),np.clip(e.biomass[2]/p0,1e-10,1.)))
    for z in starts:
        try:
            fit=least_squares(f,z,bounds=(np.full(2,1e-12),np.ones(2)),xtol=1e-12,ftol=1e-12,gtol=1e-12,max_nfev=100)
            if _arc_norm(f(fit.x))<=growth_tol:
                accept('MSP',evaluate(*unpack(fit.x),'MSP')[0])
        except (ValueError,ArithmeticError,RuntimeError,np.linalg.LinAlgError):continue
    return sorted(out,key=lambda e:(len(e.community),e.community,e.biomass))

# ===== SIMP mixed-only reduced pseudo-arclength continuation =====
# The installer appends this section to model/shared_eqn.py. No ecological
# equations are independently implemented here.


def _arc_norm(x):
    return float(np.max(np.abs(x), initial=0.))


def _arc_diff(fun, z, f=None, *, analytic=True):
    """Small scaled residual Jacobian; one-sided differences at chart edges."""
    z=np.asarray(z,float); f=fun(z) if f is None else f
    J=np.empty((len(f),len(z))); known=0
    chart=getattr(fun,'__self__',None)
    if analytic and chart is not None and hasattr(chart,'analytical_columns'):
        try:
            cols=chart.analytical_columns(z)
            if cols.shape[0]!=len(f) or not np.isfinite(cols).all():raise ValueError('Invalid analytical derivative')
            known=cols.shape[1]; J[:,:known]=cols
        except (ValueError,ArithmeticError,RuntimeError,np.linalg.LinAlgError):known=0
    for i in range(known,len(z)):
        h=2e-6*max(1.,abs(z[i])); d=np.zeros_like(z); d[i]=h
        for _ in range(8):
            a=b=None
            try:a=fun(z+d)
            except (ValueError,ArithmeticError,RuntimeError):pass
            try:b=fun(z-d)
            except (ValueError,ArithmeticError,RuntimeError):pass
            if a is not None and b is not None: J[:,i]=(a-b)/(2*h);break
            if a is not None:J[:,i]=(a-f)/h;break
            if b is not None:J[:,i]=(f-b)/h;break
            h*=.25;d[i]=h
        else:raise ValueError('Cannot differentiate reduced chart')
    return J


def _arc_tangent(fun,z,previous=None):
    J=_arc_diff(fun,z)
    if len(J)==0:t=np.ones(1)
    else:
        _,s,v=np.linalg.svd(J,full_matrices=True)
        if s[-1]<=1e-11*max(1.,s[0]):raise ValueError('Singular reduced chart; possible degenerate branch')
        t=v[-1]
    if previous is not None and np.dot(t,previous)<0:t=-t
    elif previous is None and t[-1]<0:t=-t
    return t/np.linalg.norm(t)


def _arc_correct(fun, start, normal, anchor, *, tol=2e-11, iterations=12):
    """Newton on F(z)=0 plus one affine pseudo-arclength section."""
    z=np.array(start,float,copy=True)
    def augmented(x):return np.r_[fun(x),np.dot(normal,x-anchor)]
    for i in range(iterations+1):
        f=augmented(z)
        if _arc_norm(f)<=tol:return z,i
        if i==iterations:break
        J=np.vstack((_arc_diff(fun,z,f[:-1]),normal))
        dz=np.linalg.solve(J,-f)
        for k in range(12):
            trial=z+dz*2.**(-k)
            try:
                ft=augmented(trial)
                if _arc_norm(ft)<_arc_norm(f):z=trial;break
            except (ValueError,ArithmeticError,RuntimeError):pass
        else:raise ValueError('Newton line search stalled')
    raise ValueError('Pseudo-arclength corrector did not converge')


class _MixedArcChart:
    """One fixed algebraic chart per community and parameter interval."""
    def __init__(self, base, axis, face, explicit, scale):
        from dataclasses import replace
        self.base,self.axis,self.face,self.explicit=base,axis,face,explicit
        self.scale=np.asarray(scale,float); self.replace=replace
        self.present=np.array([c in face for c in 'MSP'])
    def params(self,u):
        return self.replace(self.base,**{self.axis.name:float(self.axis.physical(u))})
    def coordinate(self,u,y):
        p=self.params(u)
        return np.r_[get_branch_coordinates(p,self.face,y,explicit_macro=self.explicit)/self.scale,u]
    def evaluate(self,z):
        p=self.params(z[-1]); x=z[:-1]*self.scale
        r,y=get_branch_residual(p,self.face,x,explicit_macro=self.explicit)
        if not np.isfinite(r).all() or not np.isfinite(y).all():raise ValueError('Nonfinite reduced residual')
        # Avoid poles/unphysical extensions during Newton. A small negative
        # resident biomass can occur in unshaded signed charts near extinction;
        # it is never accepted as an output point.
        _,n=resources(y,p)
        if n < -1e-9 or np.min(y[:3]) < -1e-6*max(1.,p.N_wc,1/p.k_S):
            raise ValueError('Outside physical chart')
        if self.present[1] and p.tau_D and p.k_D and y[1]<=0:
            raise ValueError('Shaded seagrass branch ended')
        return r,y,p
    def fun(self,z):return self.evaluate(z)[0]
    def analytical_columns(self,z):
        """Differentiate exact eliminations by a Schur complement of shared J.

        Free M/P columns are analytical. For N_wc the parameter column is also
        analytical; other parameter columns use a local finite difference.
        An irregular chart falls back to reduced residual differences.
        """
        r,y,p=self.evaluate(z)
        eliminate=self.explicit and _eliminate_macro(get_model(p),self.face)
        # In this special off-shell chart D uses production instead of loss;
        # its implicit constraint is not the original D dynamic residual.
        if eliminate and p.tau_D and 'S' in self.face and p.g_M and p.k_M==0:
            raise ValueError('Use numerical derivative for modified D chart')
        ids=[i for i,c in enumerate('MSP') if c in self.face]
        if any(abs(y[i])<1e-9 for i in ids):raise ValueError('Presence boundary')
        J=jacobian(y,p).copy(); rates=per_capita(y,p)
        for i in ids:
            J[i,i]-=rates[i];J[i]/=y[i]
        free=([0] if 'M' in self.face and not eliminate else [])+([2] if 'P' in self.face else [])
        keep=([0] if 'M' in self.face else [])+([2] if 'P' in self.face and not eliminate else [])
        eliminated=([1] if 'S' in self.face else [])+([3] if p.tau_D else [])+([0] if eliminate else [])
        constraints=([1] if 'S' in self.face else [])+([3] if p.tau_D else [])+([2] if eliminate else [])
        A=J[np.ix_(keep,free)]
        if eliminated:
            B=J[np.ix_(keep,eliminated)];C=J[np.ix_(constraints,eliminated)]
            A=A-B@np.linalg.solve(C,J[np.ix_(constraints,free)])
        A=A*self.scale[None,:]
        if self.axis.name!='N_wc':return A
        light,N=resources(y,p); q=np.zeros(len(y))
        for i,mu,ki,kn in ((0,p.mu_M,p.K_I_M,p.K_N_M),(2,p.mu_P,p.K_I_P,p.K_N_P)):
            if i in ids:q[i]=light_limited_rate(mu,light[i],ki)*kn/(p.H*(kn+N)**2)
        b=q[keep]
        if eliminated:b=b-B@np.linalg.solve(C,q[constraints])
        return np.column_stack((A,b*(self.axis.high-self.axis.low)))
    def record(self,z):
        r,y,p=self.evaluate(z)
        if not -1e-10<=z[-1]<=1+1e-10:raise ValueError('Parameter outside requested range')
        return _arc_record(p,self.axis,float(np.clip(z[-1],0,1)),self.face,y)


def _arc_record(p,axis,u,face,y):
    """Existing CSV convention, checked with the original RHS and full spectrum."""
    y=np.asarray(y,float); present=np.array([c in face for c in 'MSP'])
    _,N=resources(y,p); rates=per_capita(y,p)
    residual=_arc_norm(rhs(0.,y,p)); growth=_arc_norm(rates[present])
    if (not np.isfinite(y).all() or np.min(y)<-1e-10 or N < -1e-9 or
        np.any(y[:3][present]<=1e-8) or np.any(y[:3][~present]!=0) or
        residual>1e-7 or growth>1e-8):raise ValueError('Failed physical/stationarity check')
    stability=classify_stability(y,p,matrix=jacobian(y,p))
    row=dict(community=face,H=float(p.H),M=float(y[0]),S=float(y[1]),P=float(y[2]),
             N=float(N),P_area=float(y[2]*p.H),N_area=float(N*p.H),
             x=float(axis.physical(u)),u=float(u),stability=stability.classification,
             max_real=stability.spectral_abscissa,residual=residual)
    if p.tau_D:row.update(D=float(y[3]),D_area=float(y[3]*p.H))
    for i,v in enumerate(stability.eigenvalues,1):row.update({f'eig{i}_real':float(v.real),f'eig{i}_imag':float(v.imag)})
    for i,c in enumerate('MSP'):row['invasion_'+c]=None if present[i] else float(rates[i])
    return row


def _arc_state(row):return np.array([row[c] for c in ('MSPD' if 'D' in row else 'MSP')],float)


def _arc_geometry(row):return np.r_[row['u'],np.log1p(np.maximum(0.,_arc_state(row)))/5]


def _arc_covered(row,paths,tol=0.0015,*,cache=None):
    """Polyline distance in parameter/log-biomass space, not parameter alone."""
    z=_arc_geometry(row)
    for path in paths:
        if not path or path[0]['community']!=row['community']:continue
        # Completed paths are immutable throughout the discovery pass.
        ident=id(path)
        if cache is not None and ident in cache:
            a,d=cache[ident]
        else:
            a=np.array([_arc_geometry(r) for r in path]); d=np.diff(a,axis=0)
            if cache is not None:cache[ident]=(a,d)
        if np.min(np.linalg.norm(a-z,axis=1))<tol:return True
        if len(d):
            t=np.clip(np.sum((z-a[:-1])*d,axis=1)/np.maximum(np.sum(d*d,axis=1),1e-30),0,1)
            if np.min(np.linalg.norm(a[:-1]+t[:,None]*d-z,axis=1))<tol:return True
    return False


def _arc_trace(chart,seed,max_steps,checkpoint,*,bounded_extension=False):
    z0=chart.coordinate(seed['u'],_arc_state(seed)); f0=chart.fun(z0)
    if _arc_norm(f0)>1e-8:raise ValueError('Seed not on selected reduced chart')
    cap = min(.05, 1 / max(8, int(chart.axis.resolution)))
    path, notes = _trace_arc(chart.fun, chart.record, z0, seed, 1, cap, max_steps,
                             checkpoint, f'Reduced {chart.face} branch', bounded_extension=bounded_extension)
    for note in notes:
        note.update(community=chart.face, reduced_dimension=len(chart.scale),
                    explicit_macro=chart.explicit)
    return path, notes


def _first_arc_boundary(z, trial, n_controls):
    """First box face crossed by the secant, including outward starts on edges."""
    crossings = []
    for i in range(len(z) - n_controls, len(z)):
        if trial[i] < 0 or trial[i] > 1:
            edge = float(np.clip(trial[i], 0, 1))
            if trial[i] != z[i]:
                crossings.append(((edge-z[i])/(trial[i]-z[i]), i, edge))
    return min(crossings) if crossings else None


def _trace_arc(fun, record, z0, seed, n_controls, cap, max_steps, checkpoint, label,
               step_cap=None, *, bounded_extension=False):
    """Trace both arms with the same Newton corrector in one or two controls."""
    tangent = _arc_tangent(fun, z0)
    floor = 1e-9
    arms, notes = [], []
    for sign in (-1, 1):
        z, t = z0.copy(), sign*tangent
        ds, path, reason = cap/2, [seed], 'step_limit'
        # Pelagic Control bounded continuation v1
        # Never restart completed branches. Only an advancing arm may use one
        # extra half-budget, retaining its current corrector state and tangent.
        hard_limit = min(20000, max_steps + max(1, max_steps//2)) if bounded_extension else max_steps
        window = min(128, max(8, max_steps//4))
        anchor_z = z.copy()
        recent_motion = 0.
        slow_windows = 0
        extended = False
        for step in range(hard_limit):
            if bounded_extension and step and step % window == 0:
                recent_motion = float(np.linalg.norm(z-anchor_z))
                anchor_z = z.copy()
                slow_windows = slow_windows+1 if recent_motion < max(1e-8, cap*.01) else 0
                if slow_windows >= 2:
                    reason = 'stagnation'
                    break
            if bounded_extension and step == max_steps:
                motion = max(recent_motion, float(np.linalg.norm(z-anchor_z)))
                if motion < max(1e-7, cap*.1):
                    reason = 'step_limit'
                    break
                extended = True
                checkpoint(f'{label} - extending unfinished arm to {hard_limit} steps')
            if step % 16 == 0:
                checkpoint(f'{label} - step {step+1}/{hard_limit}' if bounded_extension else f'{label} - step {step+1}')
            prediction = z + ds*t
            try:
                trial = prediction
                crossing = _first_arc_boundary(z, trial, n_controls)
                if crossing is None:
                    trial, iterations = _arc_correct(fun, prediction, t, prediction)
                    crossing = _first_arc_boundary(z, trial, n_controls)
                if crossing is not None:
                    fraction, index, edge = crossing
                    if abs(z[index]-edge) < 1e-12:
                        reason = 'range_boundary'
                        break
                    anchor = z + fraction*(trial-z)
                    anchor[index] = edge
                    normal = np.zeros_like(z)
                    normal[index] = 1.
                    trial, iterations = _arc_correct(fun, anchor, normal, anchor)
                displacement = np.linalg.norm(trial-z)
                if displacement > 2.5*ds+1e-9:
                    raise ValueError('Excessive corrector displacement')
                row = record(trial)
                next_t = _arc_tangent(fun, trial, t)
                alignment = np.dot(next_t, t)
                if alignment < .6 and ds > floor*4:
                    raise ValueError('High curvature')
                if displacement < 1e-12:
                    reason = 'no_progress'
                    break
            except (ValueError, ArithmeticError, RuntimeError, np.linalg.LinAlgError) as exc:
                ds *= .5
                if ds < floor:
                    reason = 'chart_or_presence_boundary: ' + str(exc)[:140]
                    break
                continue
            path.append(row)
            z, t = trial, next_t
            if crossing is not None:
                reason = 'range_boundary'
                break
            if (len(path) > 12 and np.linalg.norm(z-z0) < ds*.7
                    and np.dot(t, sign*tangent) > .8):
                path.append(seed)
                reason = 'closed_loop'
                break
            limit = step_cap(path) if step_cap else cap
            ds = min(limit, ds*(1.4 if iterations <= 3 and alignment > .98
                                else .8 if iterations >= 7 or alignment < .85 else 1.))
        arms.append(path)
        note = dict(direction=sign, reason=reason, points=len(path))
        if bounded_extension:
            note.update(attempted_steps=step+1, base_step_budget=max_steps,
                        hard_step_budget=hard_limit, extended=extended)
        notes.append(note)
        if reason == 'closed_loop':
            return path, notes
    return list(reversed(arms[0])) + arms[1][1:], notes


def _arc_event_values(p,face,y):
    """Continuous event functions, from original dynamic Jacobian.

    The normalized resident determinant removes the vanishing population
    factor at transcritical boundaries. Hurwitz determinants detect neutral
    conjugate pairs even if the remaining eigenvalue is unstable.
    """
    rates=per_capita(y,p); J=jacobian(y,p)
    out={('invasion',c):float(rates[i]) for i,c in enumerate('MSP') if c not in face}
    ids=[i for i,c in enumerate('MSP') if c in face]
    if p.tau_D:ids.append(3)
    if not ids:return out
    A=J[np.ix_(ids,ids)]; D=A.copy()
    for k,i in enumerate(ids):
        if i<3:D[k,k]-=rates[i];D[k]/=y[i]
    out['fold','']=float(np.linalg.det(D/np.maximum(np.linalg.norm(D,axis=1),1e-4)[:,None]))
    c=np.poly(A/max(.01,float(np.max(np.abs(A)))))
    if len(ids)==2:out['hopf','']=float(c[1])
    if len(ids)==3:out['hopf','']=float(c[1]*c[2]-c[3])
    if len(ids)==4:
        _,a,b,c1,d=c;out['hopf','']=float(a*b*c1-c1*c1-a*a*d)
    return out


def _arc_event_valid(p,face,y,kind,invader):
    if kind=='invasion':return abs(per_capita(y,p)['MSP'.index(invader)])<=1e-7
    e=get_eigenvalues(p,y,resident_only=True,matrix=jacobian(y,p))
    if kind=='fold':return sum(abs(e)<1e-7)==1 and sum(abs(e.real)<1e-7)==1
    return sum((abs(e.real)<1e-7)&(abs(e.imag)>1e-6))==2 and sum(abs(e.real)<1e-7)==2


def locate_events_1d(base,axes,samples,solved_axis,checkpoint=lambda _:None,*,branch_trace=True,**_):
    """Correct sign-changing candidates on actual local arclength sections."""
    if len(axes)!=1 or solved_axis!=0:raise ValueError('Reduced event locator is 1D only')
    axis=axes[0]; events=[]; notes=[]
    from dataclasses import replace
    for aa,bb in zip(samples[:-1],samples[1:]):
        if not aa or not bb:continue
        a,b=aa[0],bb[0]; face=a['community']
        if face!=b['community']:continue
        pa=replace(base,**{axis.name:axis.physical(a['u'])});pb=replace(base,**{axis.name:axis.physical(b['u'])})
        ya,yb=_arc_state(a),_arc_state(b)
        va,vb=_arc_event_values(pa,face,ya),_arc_event_values(pb,face,yb)
        for kind,invader in sorted(va.keys()&vb.keys()):
            f,g=va[kind,invader],vb[kind,invader]
            if not np.isfinite(f+g) or f*g>0 or abs(f)+abs(g)<1e-12:continue
            # Explicit-M chart works across elimination switches and is small.
            scale=np.maximum(1.,np.maximum(abs(get_branch_coordinates(pa,face,ya,explicit_macro=False)),abs(get_branch_coordinates(pb,face,yb,explicit_macro=False))))
            chart=_MixedArcChart(base,axis,face,False,scale)
            za=chart.coordinate(a['u'],ya);zb=chart.coordinate(b['u'],yb)
            delta=zb-za; length=np.linalg.norm(delta)
            if length<1e-12:continue
            t=delta/length
            def section(s):
                anchor=za+s*delta
                z,_=_arc_correct(chart.fun,anchor,t,anchor,tol=5e-12)
                r,y,p=chart.evaluate(z)
                return _arc_event_values(p,face,y)[kind,invader],z,y,p
            try:
                checkpoint(f'Reduced {kind} correction · {face}')
                q=brentq(lambda s:section(s)[0],0.,1.,xtol=1e-11)
                _,z,y,p=section(q); row=chart.record(z)
                if not _arc_event_valid(p,face,y,kind,invader):raise ValueError('Neutral spectrum did not validate')
                row.update(kind=kind,invader=invader,solved_axis=0,source='reduced_arclength',
                           event_status='neutral_candidate')
                if not any(e['kind']==kind and e['invader']==invader and e['community']==face and
                           np.linalg.norm(_arc_geometry(e)-_arc_geometry(row))<1e-6 for e in events):events.append(row)
            except (ValueError,ArithmeticError,RuntimeError,np.linalg.LinAlgError) as exc:
                notes.append(dict(community=face,kind=kind,invader=invader,reason=str(exc)[:180],x=a['x']))
    return events,notes


def continue_1d(base,axis,discovery_points=17,max_steps=1200,checkpoint=lambda _:None,branch_workers=1,*,resident_faces_only=False,bounded_extension=False):
    """Reduced, mixed-only continuation, compatible with the existing 1D runner.

    A finite global discovery pass seeds stable AND unstable branches. Subsequent
    points are predictor/corrector steps, not complete equilibrium searches.
    branch_workers is accepted for API compatibility; tracing is currently serial.
    """
    from dataclasses import replace
    import time
    if not isinstance(base,Parameters):base=get_model(base).p
    if axis.name not in base.__dataclass_fields__ or axis.name in ('gamma','beta'):
        raise ValueError('Choose a continuous mixed-model parameter')
    if not 0<=axis.low<axis.high or axis.resolution<8 or discovery_points<3 or max_steps<1:
        raise ValueError('Invalid continuation settings')
    left,right=[replace(base,**{axis.name:float(axis.physical(u))}) for u in (0.,1.)]
    if bool(left.tau_D)!=bool(right.tau_D):raise ValueError('tau_D=0 changes ODE dimension; run separately')
    begin=time.perf_counter(); scan=[]; diagnostics=[]
    t=np.linspace(0,1,int(discovery_points)); us=np.unique(np.round(np.r_[t,(1-np.cos(np.pi*t))/2],14))
    for i,u in enumerate(us):
        checkpoint(f'Equilibrium overview {i+1}/{len(us)}')
        p=replace(base,**{axis.name:float(axis.physical(u))})
        for e in solve_equilibria(p,grid_points=257,refinement_levels=1,resident_faces_only=resident_faces_only):
            if resident_faces_only and e.community == 'MSP':
                continue
            scan.append(_arc_record(p,axis,u,e.community,e.biomass))
    discovery_seconds=time.perf_counter()-begin
    paths=[[r for r in scan if r['community']=='0']]
    seeds=sorted((r for r in scan if r['community']!='0'),key=lambda r:(abs(r['u']-.5),r['community']))
    # Use one chart throughout a trace. If a scanned parameter can switch the
    # explicit macro elimination, retain M as a coordinate over the whole run.
    scales={}
    coverage_cache={} if bounded_extension else None
    for i,seed in enumerate(seeds):
        checkpoint(f'Checking start {i+1}/{len(seeds)}')
        if _arc_covered(seed,paths,cache=coverage_cache):continue
        face=seed['community']; p=replace(base,**{axis.name:axis.physical(seed['u'])})
        explicit=all(_eliminate_macro(get_model(q),face) for q in (left,p,right))
        if axis.name in ('tau_D','k_D','k_M','g_M'):explicit=False if not all(_eliminate_macro(get_model(q),face) for q in (left,p,right)) else explicit
        # Keeping M as a coordinate resolves the MP arm near M=0 without
        # cancellation in the inverted phytoplankton balance.
        if resident_faces_only and face == 'MP':
            explicit = False
        for chart_mode in dict.fromkeys((explicit,False)):
            coords=get_branch_coordinates(p,face,_arc_state(seed),explicit_macro=chart_mode)
            key=(face,chart_mode)
            if key not in scales:
                other=[get_branch_coordinates(replace(base,**{axis.name:axis.physical(r['u'])}),face,_arc_state(r),explicit_macro=chart_mode) for r in seeds if r['community']==face]
                scales[key]=np.maximum(1.,np.median(np.abs(other),axis=0))
            scale=np.maximum(scales[key],abs(coords))
            if resident_faces_only and face == 'MP':
                scale = np.maximum(scale, [base.N_wc, base.N_wc/base.H])
            chart=_MixedArcChart(base,axis,face,chart_mode,scale)
            try:
                path,notes=_arc_trace(chart,seed,max_steps,checkpoint,bounded_extension=bounded_extension);diagnostics.extend(notes)
                if len(path)>1:paths.append(path);break
            except (ValueError,ArithmeticError,RuntimeError,np.linalg.LinAlgError) as exc:
                diagnostics.append(dict(community=face,x=seed['x'],reason=str(exc)[:180]))
        else:diagnostics.append(dict(community=face,x=seed['x'],reason='untraced_discovery_root'))
    for row in seeds:
        if not _arc_covered(row,paths,cache=coverage_cache):diagnostics.append(dict(community=row['community'],x=row['x'],reason='uncovered_discovery_root'))
    return dict(H=base.H,paths=paths,scan=scan,diagnostics=diagnostics,
                engine='reduced_pseudo_arclength_v1',discovery_seconds=discovery_seconds,
                tracing_seconds=time.perf_counter()-begin-discovery_seconds)

