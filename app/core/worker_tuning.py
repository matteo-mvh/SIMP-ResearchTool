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
        trajectory = p.get('trajectory_timings', [])
        if trajectory and (trajectory[0]['workers'] != 1 or any(not isinstance(r['workers'], int) or not 1 <= r['workers'] <= cpu_limit() or not math.isfinite(r['rate']) or r['rate'] <= 0 or not math.isfinite(r['startup']) or r['startup'] < 0 for r in trajectory)):
            return None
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


def choose(profile, tasks, serial_seconds, allowed, workload='equilibrium'):
    """Charge pool startup; use measured workload-specific throughput when available."""
    rows = eligible_rows(profile, tasks, allowed, workload)
    if not rows:
        return 1
    baseline = (profile.get('trajectory_timings') or profile['timings'])[0]['rate'] if workload == 'trajectory' else profile['timings'][0]['rate']
    estimates = {r['workers']: r['startup'] + serial_seconds * baseline / r['rate'] *
                 (math.ceil(tasks / r['workers']) * r['workers'] / tasks) for r in rows}
    fastest = min(estimates.values())
    return min(w for w, t in estimates.items() if t <= 1.05 * fastest)


def recommend(profile, analysis, v, allowed):
    def integer(key, default=None):
        return max(1, int(v[key] if default is None else v.get(key, default)))
    allowed = set(allowed) & set(range(1, cpu_limit()+1))
    if not allowed: return 1
    rate = profile['timings'][0]['rate']
    workload = 'equilibrium'
    if analysis in ('sensitivity', 'equilibrium_grid'):
        grid = analysis == 'equilibrium_grid'
        points = (integer('x_resolution') * integer('y_resolution') * integer('depth_count')
                  if grid else integer('sample_count'))
        tasks = math.ceil(points / (32 if grid else 16))
        seconds = points * (2 if v['accuracy'] in ('Thorough', 'High') else 1) / rate
    elif analysis == 'pelagic_control':
        key=str(v.get('comparison_parameter','None')).lower()
        tasks=1 if key in ('','none') else max(1,len([x for x in str(v.get('comparison_values','')).replace(';',',').split(',') if x.strip()]))
        seconds=tasks*max(8,integer('resolution',200))/rate
    elif analysis == 'loop_analysis':
        tasks = integer('x_resolution') * integer('depth_count')
        seconds = tasks * (2 if v['accuracy']=='Thorough' else 1) / rate
    elif analysis == 'equation_sensitivity':
        from model.equation_sensitivity_config import parse_job
        *_, tasks = parse_job(v)
        seconds = tasks * integer('root_grid_points') / (257 * rate)
    elif analysis in ('continuation_1d', 'continuation_2d'):
        # Scalar throughput is only a proxy for native correction/compilation.
        # More discovery starts and 2D event families expose more independent work.
        panels = integer('depth_count')
        starts = min(6, max(2, integer('discovery_points', 17) // 4))
        tasks = panels * starts
        rows = eligible_rows(profile, tasks, allowed)
        if not rows: return 1
        rates = {r['workers']: r['rate'] * tasks / (math.ceil(tasks / r['workers']) * r['workers']) for r in rows}
        return min(w for w, speed in rates.items() if speed * 1.05 >= max(rates.values()))
    elif analysis in ('basin', 'basin_scan', 'phase_space'):
        workload = 'trajectory'
        if analysis == 'phase_space':
            n = integer('grid'); tasks = n*n*(n+1)//2
        else:
            tasks = integer('basin_samples')
            # Adaptive sampling can expose fewer trajectories than the nominal count.
            if v.get('basin_sampling_mode') in ('adaptive', 'hybrid'):
                tasks = min(tasks, max(16, integer('basin_boundary_budget', 128)))
        seconds = tasks * profile['trajectory_seconds']
    else:
        return 1
    return choose(profile, tasks, seconds, allowed, workload)


def bind_defaults(analysis, controls, schema):
    """Adjust a new form as its size changes until the worker field is edited."""
    profile = load_profile()
    key = next((k for k in ('workers', 'basin_workers', 'depth_workers') if k in controls), None)
    if not key:
        return
    if not profile:
        meta = schema[key]
        cap = effective_workers(controls[key].get())
        if 'options' in meta:
            cap = max((int(x) for x in meta['options'] if int(x) <= cap), default=1)
        controls[key].set(str(cap))
        return
    field = controls[key]
    meta = schema[key]
    allowed = (set(map(int, meta['options'])) if 'options' in meta else
               range(1, int(meta.get('max', cpu_limit())) + 1))
    allowed = set(allowed) & set(range(1, cpu_limit()+1))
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



def effective_workers(requested, tasks=None):
    """Keep saved requests intact; cap actual concurrency to the current machine/work."""
    return max(1, min(int(requested), cpu_limit(), 61 if os.name == 'nt' else cpu_limit(),
                      max(1, int(tasks)) if tasks is not None else cpu_limit()))


def continuation_allocation(budget, depths):
    """Compute slots, not orchestration processes. Never nest full-sized pools."""
    budget = effective_workers(budget)
    panels = min(max(1, int(depths)), budget)
    return panels, max(1, budget // panels)


def select_start_wave(items, width, signature, is_covered):
    """Select distinct independent families and leave other starts for retry."""
    wave, rest, families, skipped = [], [], set(), 0
    for item in items:
        if is_covered(item):
            skipped += 1
            continue
        key = signature(item)
        if len(wave) < width and key not in families:
            wave.append(item); families.add(key)
        else:
            rest.append(item)
    return wave, rest, skipped


def eligible_rows(profile, tasks, allowed, workload='equilibrium'):
    allowed = set(allowed)
    rows = profile.get('trajectory_timings') if workload == 'trajectory' else None
    rows = rows or profile['timings']
    return [r for r in rows if r['workers'] in allowed and r['workers'] <= min(tasks, cpu_limit())]
