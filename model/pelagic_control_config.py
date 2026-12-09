"""Shared, GUI-independent validation for Pelagic Control jobs."""
from dataclasses import asdict, replace
import math
from model.shared_eqn import Parameters
from model.continuation_config import Axis
from model.parameter_metadata import parameter_schema


def job_schema():
    schema = parameter_schema()
    schema['tau_D'] = dict(schema['tau_D'], default=0., max=0.)
    return schema


def parse_job(values):
    base = Parameters.from_mapping(values, allow_extra=True)
    if base.tau_D != 0 or int(values.get('n_layers', 1)) != 1:
        raise ValueError('Pelagic Control requires a mixed water column and tau_D = 0.')
    axis = Axis('g_P', float(values.get('g_P_min', 0)),
                float(values.get('g_P_max', .6)), int(values.get('resolution', 200)))
    discovery = int(values.get('discovery_points', 31))
    max_steps = int(values.get('max_steps', 1200))
    if not (math.isfinite(axis.low) and math.isfinite(axis.high) and 0 <= axis.low < axis.high):
        raise ValueError('Require 0 <= minimum phytoplankton grazing < maximum.')
    if not (8 <= axis.resolution <= 2000 and 3 <= discovery <= 200 and 20 <= max_steps <= 20000):
        raise ValueError('Invalid continuation resolution or budget.')
    key = str(values.get('comparison_parameter', 'None')).strip()
    if key.lower() in ('', 'none'):
        key, scenarios = 'None', [base]
    else:
        if key not in asdict(base) or key in ('g_P', 'tau_D'):
            raise ValueError('Choose a comparison parameter other than g_P or tau_D.')
        raw = values.get('comparison_values', '')
        tokens = raw if isinstance(raw, (list, tuple)) else str(raw).replace(';', ',').split(',')
        numbers = [float(t) for t in tokens if str(t).strip()]
        if not numbers or not all(math.isfinite(n) for n in numbers) or len(set(numbers)) != len(numbers):
            raise ValueError('Enter distinct finite comparison values, separated by commas.')
        if key in ('gamma', 'beta') and any(n != int(n) for n in numbers):
            raise ValueError('Grazing switches require integer values.')
        scenarios = [replace(base, **{key: int(n) if key in ('gamma', 'beta') else n}) for n in numbers]
    workers = int(values.get('depth_workers', values.get('workers', 1)))
    if workers < 1:
        raise ValueError('Workers must be positive.')
    return base, axis, discovery, max_steps, key, scenarios, workers
