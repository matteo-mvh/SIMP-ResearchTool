"""Machine-local timings and worker recommendations for independent SIMP tasks."""
import json
import math
import os
import platform
from pathlib import Path
from tempfile import NamedTemporaryFile

from app.core.paths import STATE


def cpu_limit():
    return (getattr(os, 'process_cpu_count', os.cpu_count)() or 1)


def profile_path():
    return STATE / f'worker-timings-{platform.node()}-{cpu_limit()}.json'


def load_profile():
    try:
        p = json.loads(profile_path().read_text(encoding='utf-8'))
        rows = p['timings']
        if (p['version'] == 1 and rows and rows[0]['workers'] == 1
                and math.isfinite(p['trajectory_seconds']) and p['trajectory_seconds'] > 0
                and all(isinstance(r['workers'], int) and 1 <= r['workers'] <= cpu_limit()
                        and math.isfinite(r['rate']) and r['rate'] > 0
                        and math.isfinite(r['startup']) and r['startup'] >= 0 for r in rows)):
            return p
    except (OSError, ValueError, KeyError, TypeError, IndexError):
        pass
    return None


def save_profile(profile):
    path = profile_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile('w', dir=path.parent, delete=False, encoding='utf-8') as f:
        json.dump(profile, f, allow_nan=False)
    try:
        os.replace(f.name, path)
    finally:
        Path(f.name).unlink(missing_ok=True)


def choose(profile, tasks, serial_seconds, allowed):
    """Charge for pool startup and the last partially occupied wave of tasks."""
    baseline = profile['timings'][0]['rate']
    estimates = {}
    for row in profile['timings']:
        w = row['workers']
        if w <= tasks and w in allowed:
            imbalance = math.ceil(tasks / w) * w / tasks
            estimates[w] = row['startup'] + serial_seconds * baseline / row['rate'] * imbalance
    fastest = min(estimates.values())
    return min(w for w, t in estimates.items() if t <= 1.05 * fastest)


def recommend(profile, analysis, v, allowed):
    def integer(key):
        return max(1, int(v[key]))

    rate = profile['timings'][0]['rate']
    if analysis in ('sensitivity', 'equilibrium_grid'):
        grid = analysis == 'equilibrium_grid'
        points = (integer('x_resolution') * integer('y_resolution') * integer('depth_count')
                  if grid else integer('sample_count'))
        tasks = math.ceil(points / (32 if grid else 16))
        seconds = points * (2 if v['accuracy'] in ('Thorough', 'High') else 1) / rate
    elif analysis == 'equation_sensitivity':
        from model.equation_sensitivity_config import parse_job
        *_, tasks = parse_job(v)
        seconds = tasks * integer('root_grid_points') / (257 * rate)
    elif analysis in ('continuation_1d', 'continuation_2d'):
        tasks = integer('depth_count') if analysis == 'continuation_2d' else 1
        if tasks == 1 and v.get('cycle_strategy', 'stable') == 'stable':
            # Two generic seeds plus opposite perturbations of an MSP equilibrium.
            tasks = 4
        seconds = math.inf
    elif analysis in ('basin', 'basin_scan', 'phase_space'):
        if analysis == 'phase_space':
            n = integer('grid')
            tasks = n * n * (n + 1) // 2
        else:
            tasks = integer('basin_samples')
        # A scan starts a fresh pool at each point, as does each viewer frame.
        seconds = tasks * profile['trajectory_seconds']
    else:
        return 1
    if math.isinf(seconds):
        rows = [r for r in profile['timings'] if r['workers'] <= tasks and r['workers'] in allowed]
        rates = {r['workers']: r['rate'] * tasks / (math.ceil(tasks / r['workers']) * r['workers']) for r in rows}
        return min(w for w, speed in rates.items() if speed * 1.05 >= max(rates.values()))
    return choose(profile, tasks, seconds, allowed)


def bind_defaults(analysis, controls, schema):
    """Adjust a new form as its size changes until the worker field is edited."""
    profile = load_profile()
    key = next((k for k in ('workers', 'basin_workers', 'depth_workers') if k in controls), None)
    if not profile or not key:
        return
    field = controls[key]
    meta = schema[key]
    allowed = (set(map(int, meta['options'])) if 'options' in meta else
               range(1, int(meta.get('max', cpu_limit())) + 1))
    manual = False
    updating = False

    def edited(*_):
        nonlocal manual
        if not updating:
            manual = True

    def refresh(*_):
        nonlocal updating
        if manual:
            return
        try:
            values = {k: var.get() for k, var in controls.items()}
            count = recommend(profile, analysis, values, allowed)
        except (ValueError, KeyError, ArithmeticError):
            return  # A partially typed setting may be invalid.
        updating = True
        try:
            if str(field.get()) != str(count):
                field.set(str(count))
        finally:
            updating = False

    field.trace_add('write', edited)
    for k, var in controls.items():
        if k != key:
            var.trace_add('write', refresh)
    refresh()
