"""User-selected job defaults; scientific Parameters() remains the reference."""
from dataclasses import asdict
import json
import math
import os
import tempfile
from app.core.paths import STATE
from model.shared_eqn import Parameters

PATH = STATE / 'parameter_defaults.json'
DISCRETE = {'gamma': (0, 1), 'beta': (1, 2)}
POSITIVE = {'H', 'K_I_M', 'K_I_S', 'K_I_P', 'K_N_M', 'K_N_P', 'K_G_S', 'P_ref'}


def reference_values():
    return asdict(Parameters())


def reference_range(key):
    from model.sensitivity_config import THESIS_RANGES
    if key in THESIS_RANGES:
        return tuple(THESIS_RANGES[key])
    if key == 'P_ref': return (2, 10)
    value = reference_values()[key]
    return (value, value)


def number(key, value):
    if isinstance(value, bool): raise ValueError(f'{key}: expected a number')
    try: n = float(value)
    except (ValueError, TypeError): raise ValueError(f'{key}: expected a number') from None
    if not math.isfinite(n) or n < 0: raise ValueError(f'{key}: use a finite nonnegative number')
    if key in POSITIVE and n <= 0: raise ValueError(f'{key}: must be positive')
    if key in DISCRETE:
        if n not in DISCRETE[key]: raise ValueError(f'{key}: use {DISCRETE[key]}')
        return int(n)
    return n


def validate_settings(data):
    if not isinstance(data, dict) or data.get('version', 1) != 1:
        raise ValueError('Unsupported parameter settings format')
    refs = reference_values()
    values, ranges = data.get('values', {}), data.get('ranges', {})
    if not isinstance(values, dict) or not isinstance(ranges, dict):
        raise ValueError('Parameter values and ranges must be dictionaries')
    values = {k: v for k, v in values.items() if k != "alpha_G"}
    ranges = {k: v for k, v in ranges.items() if k != "alpha_G"}
    unknown = (set(values) | set(ranges)) - refs.keys()
    if unknown: raise ValueError(f'Unknown parameters: {sorted(unknown)}')
    values = {k: number(k, v) for k, v in values.items()}
    Parameters(**{**refs, **values})  # also validates the coupled grazing switches
    clean = {}
    for key, bounds in ranges.items():
        if not isinstance(bounds, (list, tuple)) or len(bounds) != 2:
            raise ValueError(f'{key}: provide two bounds')
        lo, hi = (number(key, v) for v in bounds)
        if lo > hi: raise ValueError(f'{key}: minimum exceeds maximum')
        clean[key] = [lo, hi]
    return {'version': 1, 'values': values, 'ranges': clean}


def load_settings():
    try:
        raw = json.loads(PATH.read_text(encoding='utf-8'))
    except FileNotFoundError:
        return {'version': 1, 'values': {}, 'ranges': {}}
    return validate_settings(raw)


def save_settings(data):
    clean = validate_settings(data)
    PATH.parent.mkdir(parents=True, exist_ok=True)
    fd, temp = tempfile.mkstemp(prefix='.parameter_defaults-', suffix='.json', dir=PATH.parent)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as f:
            json.dump(clean, f, indent=2, allow_nan=False)
            f.write('\n'); f.flush(); os.fsync(f.fileno())
        os.replace(temp, PATH)
    finally:
        if os.path.exists(temp): os.unlink(temp)
    return clean


def default_values():
    return {**reference_values(), **load_settings()['values']}


def range_override(key):
    bounds = load_settings()['ranges'].get(key)
    return tuple(bounds) if bounds is not None else None


def suggested_bounds(key):
    return range_override(key) or reference_range(key)


def apply_schema(schema):
    """Overlay only explicitly configured defaults; never change hard bounds."""
    data = load_settings()
    result = {k: dict(v) for k, v in schema.items()}
    for k, value in data['values'].items():
        if k in result: result[k]['default'] = value
    if 'depths' in result and 'H' in data['values']:
        result['depths']['default'] = str(data['values']['H'])
    for prefix in ('x', 'y'):
        key = result.get(prefix + '_parameter', {}).get('default')
        bounds = data['ranges'].get(key)
        if bounds is not None and bounds[0] < bounds[1]:
            for suffix, value in zip(('_min', '_max'), bounds):
                if prefix + suffix in result: result[prefix + suffix]['default'] = value
    return result
