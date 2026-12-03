"""Read-only resource diagnostics built on the SIMP shared equations.

All concentrations are volumetric; optical depths are dimensionless.
No solver or scientific model equations are modified by this module.
"""
from dataclasses import dataclass
import math
import numpy as np
from model.shared_eqn import (
    resources, attenuation_components, light_factor, nutrient_factor,
    production_expressions, per_capita, grazing_P,
)


@dataclass(frozen=True)
class NutrientRequirement:
    species: str
    capacity: float
    loss: float
    half_saturation: float
    nstar: float | None
    status: str
    net_growth: float
    nutrient_fraction: float

    def growth(self, nitrogen):
        """Intrinsic net nutrient-response at fixed species parameters only."""
        return self.capacity * nutrient_factor(nitrogen, self.half_saturation) - self.loss


def break_even(capacity, loss, half_saturation):
    """Intrinsic N*: solve capacity*N/(K+N) = loss exactly."""
    if capacity == 0 and loss == 0:
        return None, 'indeterminate (zero production and loss)'
    if capacity <= loss:
        return math.inf, 'no finite threshold (growth ceiling insufficient)'
    return half_saturation * loss / (capacity - loss), 'finite'


def nutrient_diagnostics(y, p):
    """Parameter-only nutrient competition between macroalgae and phytoplankton.

    N* is intentionally intrinsic here: it depends only on species parameters,
    not on the selected equilibrium, stability class, or current shading state.
    The chosen equilibrium only contributes the currently available dissolved N.
    """
    nitrogen = float(resources(y, p)[1])
    rows = []
    for species, mu, kn, loss in (
        ('M', float(p.mu_M), float(p.K_N_M), float(p.m_M)),
        ('P', float(p.mu_P), float(p.K_N_P), float(p.m_P + grazing_P(0.0, p))),
    ):
        threshold, status = break_even(mu, loss, kn)
        rows.append(NutrientRequirement(
            species=species,
            capacity=mu,
            loss=loss,
            half_saturation=kn,
            nstar=threshold,
            status=status,
            net_growth=float(mu * nutrient_factor(nitrogen, kn) - loss),
            nutrient_fraction=float(nutrient_factor(nitrogen, kn)),
        ))
    return nitrogen, tuple(rows)


@dataclass(frozen=True)
class LightStage:
    label: str
    irradiance: float
    # Lost downwelling irradiance attributed to the four optical terms.
    losses: tuple[float, ...]


def light_diagnostics(y, p):
    """Decompose effective light levels using the shared optical-depth terms."""
    M, S, P = map(float, y[:3])
    light, nitrogen = resources(y, p)
    components = np.column_stack([np.asarray(a).reshape(3, -1)[:, 0]
                                  for a in attenuation_components(M, S, np.array([P]), p)])
    water, phyto, macro, seagrass = components[1]
    detrital=p.H*p.k_P*y[3] if p.tau_D else 0.
    if p.tau_D:
        components=np.column_stack((components,detrital*np.array([1.,1.,.5])))
    stages = [LightStage('Surface', float(p.I_0), (0.,)*components.shape[1])]
    for label, terms in (
        ('Half water column (P)', (water/2, phyto/2, 0., 0.)),
        ('Full water column', (water/2, phyto/2, 0., 0.)),
        ('Half macroalgal canopy (M)', (0., 0., macro/2, 0.)),
        ('Full macroalgal canopy', (0., 0., macro/2, 0.)),
        ('Seagrass canopy (S)', (0., 0., 0., seagrass)),
    ):
        if p.tau_D:
            terms=(*terms,detrital/2 if label in ("Half water column (P)","Full water column") else 0.)
        incoming = stages[-1].irradiance
        tau = math.fsum(terms)
        outgoing = incoming * math.exp(-tau)
        lost = incoming * -math.expm1(-tau)
        parts = tuple(lost*t/tau if tau > 0 else 0. for t in terms)
        stages.append(LightStage(label, outgoing, parts))
    if not np.allclose([stages[3].irradiance, stages[5].irradiance, stages[1].irradiance],
                       light, rtol=1e-10, atol=1e-12):
        raise ValueError('Light diagnostic does not match shared resource equations')
    ki = np.array([p.K_I_M, p.K_I_S, p.K_I_P])
    fractions = light_factor(light, ki)
    reference = light_factor(light[1], ki)
    production = production_expressions(light, nitrogen, p)
    return dict(light=light, nitrogen=float(nitrogen), optical_depths=components,
                stages=tuple(stages), fractions=fractions, reference_fractions=reference,
                production=production, net_growth=per_capita(y, p))
