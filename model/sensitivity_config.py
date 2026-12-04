"""Thesis-based LHS ranges (26 November 2026, Table 3.4 and section 3.3.5)."""
import json
import math
import os
from dataclasses import asdict
from model.shared_eqn import Parameters, phyto_loss
from model.parameter_metadata import parameter_schema


# Biological sensitivity ranges from Table 3.4, plus environmental controls.
# H is available as a separate scenario dimension, but fixed initially.
THESIS_RANGES = {
    'N_wc': (1.0, 2000.0),
    'H': (0.5, 10.0),
    'kw': (0.1, 1.0),
    'mu_M': (0.17, 0.55),
    'mu_S': (0.04, 0.13),
    'mu_P': (0.7, 1.3),
    'K_I_M': (10.0, 50.0),
    'K_I_S': (30.0, 100.0),
    'K_I_P': (30.0, 120.0),
    'K_N_M': (0.5, 1.5),
    'K_N_P': (0.4, 2.0),
    'k_M': (0.001, 0.006),
    'k_S': (0.003, 0.038),
    'k_P': (0.020, 0.050),
    'm_M': (0.005, 0.020),
    'm_S': (0.010, 0.040),
    'm_P': (0.010, 0.100),
    'g_P': (0.0, 0.80),
    'g_M': (0.0, 0.10),
    'K_G_S': (20.0, 300.0),
    'gamma': (0, 1),
    'beta': (1, 2),
    'm_SM': (0.0, 1e-4),
}
GRAZING_PAIRS = ((0, 1), (1, 1), (1, 2))


def default_ranges():
    """Return a fresh dictionary; depth is fixed unless explicitly included."""
    from model.user_defaults import range_override
    return {key: list(range_override(key) or bounds) for key, bounds in THESIS_RANGES.items()
            if key != 'H'}


def suggested_range(key):
    """Prefill optional ranges without treating non-thesis values as evidence."""
    if key == 'K_z': return (1e-6, 1e-3)
    from model.user_defaults import range_override
    override = range_override(key)
    if key == 'tau_D' and override is None: return (1., 30.)  # exploratory, not a calibrated range
    if override is not None: return override
    if key in THESIS_RANGES:
        return THESIS_RANGES[key]
    if key == 'alpha_G':
        return (0, 1)  # mathematical domain, not a thesis uncertainty range
    if key == 'P_ref':
        return (2, 10)  # existing exploratory suggestion; not a thesis range
    value = getattr(Parameters(), key)
    return (value, value)  # e.g. fixed I_0; edit both bounds to vary it


def grazing_pairs(ranges, base=None):
    """Valid combinations within the requested structural bounds.

    If both switches vary, sample the admissible pairs as a single category.
    If only one varies, all its requested values must be valid at the fixed
    value of the other switch; do not silently narrow a one-switch range.
    """
    base = Parameters() if base is None else base
    bounds = {}
    for key, domain in (('gamma', (0, 1)), ('beta', (1, 2))):
        lo, hi = ranges.get(key, (getattr(base, key), getattr(base, key)))
        if lo != int(lo) or hi != int(hi) or not domain[0] <= lo <= hi <= domain[1]:
            raise ValueError(f'{key}: use integer values in {domain}')
        bounds[key] = (lo, hi)
    a, b = bounds['gamma'], bounds['beta']
    pairs = tuple((g, e) for g, e in GRAZING_PAIRS
                  if a[0] <= g <= a[1] and b[0] <= e <= b[1])
    if not pairs:
        raise ValueError('No supported grazing pair in the requested ranges')
    requested = (int(a[1]-a[0])+1) * (int(b[1]-b[0])+1)
    if not {'gamma', 'beta'} <= ranges.keys() and len(pairs) != requested:
        raise ValueError('Grazing range includes unsupported pair (0,2); '
                         'vary both switches jointly or change the fixed switch')
    return pairs


def job_schema():
    schema = parameter_schema()
    schema.update({
        'n_layers': dict(type='integer',default=1,min=1,max=40,description='Water layers (1 = well-mixed)'),
        'K_z': dict(type='float',default=1e-4,min=1e-12,description='Vertical diffusivity; logarithmic LHS when varied (m²/s)',unit='m²/s',category='Water column'),
        'ranges': dict(type='string', default=json.dumps(default_ranges()),
                       description='Included parameter ranges (thesis Table 3.4)'),
        'sample_count': dict(type='integer', default=1000, min=2, max=10000000,
                             description='LHS parameter sets'),
        'random_seed': dict(type='integer', default=42, min=0,
                            description='Random seed (reproducible sampling)'),
        'workers': dict(type='integer', default=max(1, min(8, (os.cpu_count() or 2)-1)),
                        min=1, max=os.cpu_count() or 1, description='Parallel CPU workers'),
        'accuracy': dict(type='choice', default='Fast', options=['Fast', 'Thorough', 'Certified'],
                         description='Equilibrium solver mode'),
    })
    return schema


def parse_job(values):
    v = {k: m['default'] for k, m in job_schema().items()}
    v.update(values)
    from model.shared_eqn import equilibrium_search_mode
    v['accuracy']=equilibrium_search_mode(v['accuracy']).title()
    if v['accuracy'] not in ('Fast','Thorough','Certified'):raise ValueError('Invalid solver mode')
    p = Parameters.from_mapping(v, allow_extra=True)
    ranges = json.loads(v['ranges'])
    if not isinstance(ranges, dict):
        raise ValueError('Ranges must be a parameter mapping')
    from model.backend import LayerSettings
    layer = LayerSettings(float(v['n_layers']),float(v['K_z']))
    v.update(n_layers=layer.n_layers,K_z=layer.K_z)
    if layer.n_layers==1 and 'K_z' in ranges:
        raise ValueError('Vary K_z only when using more than one water layer')
    base = asdict(p)
    for k, bounds in ranges.items():
        if (k not in base and k != 'K_z') or not isinstance(bounds, (list, tuple)) or len(bounds) != 2:
            raise ValueError(f'Invalid range: {k}')
        lo, hi = map(float, bounds)
        if not all(math.isfinite(x) for x in (lo, hi)) or not 0 <= lo < hi:
            raise ValueError(f'{k}: require 0 ≤ minimum < maximum')
        # Grazing switches must be validated jointly, not one endpoint at a time.
        if k == 'K_z':
            if lo <= 0: raise ValueError('K_z range must be strictly positive for log sampling')
        elif k not in ('gamma', 'beta'):
            for endpoint in (lo, hi):
                Parameters(**{**base, k: endpoint})
        if k in ('k_S', 'm_S', 'm_M') and lo <= 0:
            raise ValueError(f'{k}: reduced solver requires a positive minimum')
        ranges[k] = [lo, hi]
    pairs = grazing_pairs(ranges, p)
    # Use an admissible structural pair in the combined lower-bound check.
    lower = {**base, **{k: b[0] for k, b in ranges.items() if k != 'K_z'},
             'gamma': pairs[0][0], 'beta': pairs[0][1]}
    worst_loss = Parameters(**{**lower,
        'alpha_G': ranges.get('alpha_G', [p.alpha_G, p.alpha_G])[1]})
    if min(lower['k_S'], lower['m_S'], lower['m_M'], phyto_loss(0, worst_loss)) <= 0:
        raise ValueError('Reduced solver requires positive k_S, m_S, m_M and m_P + g_P*(1-alpha_G)')
    if not 2 <= int(v['sample_count']) <= 10000000:
        raise ValueError('Choose 2–10,000,000 samples')
    if not 1 <= int(v['workers']) <= (os.cpu_count() or 1):
        raise ValueError('Invalid worker count')
    return p, ranges, v
