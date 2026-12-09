"""Trace mixed-model invasion, fold and Hopf loci in two normalized controls."""
from contextlib import nullcontext
import multiprocessing as mp
import numpy as np

from model.continuation_discovery import (
    adaptive_cap, adaptive_samples, covered, discover, discovery_coordinates,
    event_candidates, event_test, parameters_at, precondition_event, same_event, state_of,
)
from model.shared_eqn import (
    _arc_correct, _arc_event_valid, _arc_record, _trace_arc,
    get_branch_coordinates, get_branch_residual,
)

NUMERICAL_ERRORS = (ValueError, ArithmeticError, RuntimeError, np.linalg.LinAlgError)


class EventChart:
    """Keep M and P, when resident, so the chart also spans inversion switches."""

    def __init__(self, base, axes, seed):
        self.base, self.axes = base, axes
        self.face, self.kind, self.invader = (seed[k] for k in ('community', 'kind', 'invader'))
        uv = [seed['u'], seed['v']]
        p = parameters_at(base, axes, uv)
        coordinates = get_branch_coordinates(p, self.face, state_of(seed), explicit_macro=False)
        self.scale = np.maximum(1., abs(coordinates))
        self.start = np.r_[coordinates / self.scale, uv]
        self.solved_axis = seed['solved_axis']

    def evaluate(self, z):
        p = parameters_at(self.base, self.axes, z[-2:])
        residual, y = get_branch_residual(p, self.face, z[:-2]*self.scale, explicit_macro=False)
        value = event_test(y, p, self.face, self.kind, self.invader)
        result = np.r_[residual, value]
        if not np.isfinite(result).all():
            raise ValueError('Nonfinite equilibrium or event residual')
        return result, y, p

    def fun(self, z):
        return self.evaluate(z)[0]

    def record(self, z):
        if min(z[-2:]) < -1e-10 or max(z[-2:]) > 1+1e-10:
            raise ValueError('Event outside the parameter rectangle')
        u, v = np.clip(z[-2:], 0, 1)
        _, y, p = self.evaluate(z)
        row = _arc_record(p, self.axes[0], u, self.face, y)
        if not _arc_event_valid(p, self.face, y, self.kind, self.invader):
            raise ValueError('Full dynamic Jacobian did not validate the event')
        return dict(row, v=float(v), y=float(self.axes[1].physical(v)), kind=self.kind,
                    invader=self.invader, solved_axis=self.solved_axis,
                    source='reduced_arclength', event_status='neutral_candidate')


def correct_event(base, axes, seed, kind, invader, solved_axis, bounds=None, *, prepared=False):
    if prepared:
        guess = seed
    else:
        try:
            guess = precondition_event(base, axes, seed, kind, invader, solved_axis, bounds)
        except NUMERICAL_ERRORS:
            # A narrow fold can defeat log-biomass least squares even with
            # both nearby equilibrium sheets sampled. Newton on the reduced
            # balances still has a regular augmented system at a simple fold.
            guess = dict(seed, kind=kind, invader=invader, solved_axis=solved_axis)
    chart = EventChart(base, axes, guess)
    normal = np.zeros_like(chart.start)
    normal[-2 + (1-solved_axis)] = 1.
    z, _ = _arc_correct(chart.fun, chart.start, normal, chart.start)
    if bounds and not bounds[0]-1e-8 <= z[-2+solved_axis] <= bounds[1]+1e-8:
        raise ValueError('Corrected event left its discovery bracket')
    return chart.record(z)


def trace_event(base, axes, seed, max_steps, checkpoint, step_factor=1., *, max_step_scale=1.):
    chart = EventChart(base, axes, seed)
    cap = min(.05, 1/max(a.resolution for a in axes))*max_step_scale
    family = {k: seed[k] for k in ('community', 'kind', 'invader')}
    path, notes = _trace_arc(chart.fun, chart.record, chart.start, seed, 2, cap, max_steps,
                             checkpoint, f"Reduced 2D {chart.kind} {chart.face}",
                             lambda arm: adaptive_cap(arm, cap, step_factor))
    return path, [dict(note, **family) for note in notes]


def event_covered(seed, curves, axes):
    same = [c for c in curves if all(c[0][k] == seed[k] for k in ('community','kind','invader'))]
    return covered(seed, same, axes, tolerance=.0002, interior=True)


def locate_events(base, axes, samples, solved_axis, checkpoint, max_attempts=None, *, on_prepared):
    events, notes, prepared = [], [], []
    attempts = 0
    for before, after in zip(samples, samples[1:]):
        if not before or not after:
            continue
        key = 'uv'[solved_axis]
        bounds = sorted([before[0][key], after[0][key]])
        for seed, kind, invader, axis in event_candidates(before, after, base, axes, solved_axis):
            if max_attempts is not None and attempts >= max_attempts:
                notes.append(dict(reason='Local event correction budget exhausted', attempts=attempts))
                return events, notes
            attempts += 1
            checkpoint(f'Reduced {kind} correction - {seed["community"]}')
            try:
                guess = correct_event(base, axes, seed, kind, invader, axis, bounds)
                if any(same_event(guess, other, axes) for other in prepared):
                    continue
                prepared.append(guess)
                event = on_prepared(guess, bounds)
                if event is not None:
                    events.append(event)
            except NUMERICAL_ERRORS as exc:
                notes.append(dict(community=seed['community'], kind=kind, invader=invader,
                                  solved_axis=axis, bounds=bounds, reason=str(exc)[:200]))
    return events, notes


def _trace_start(base, axes, item, max_steps, factor, checkpoint=None):
    seed, bounds = item
    try:
        event = correct_event(base, axes, seed, seed['kind'], seed['invader'],
                              seed['solved_axis'], bounds, prepared=True)
        path, notes = trace_event(base, axes, event, max_steps, checkpoint or (lambda _: None), factor)
        return event, path, notes
    except NUMERICAL_ERRORS as exc:
        return None, [], [dict(community=seed['community'], kind=seed['kind'], invader=seed['invader'],
                               u=seed['u'], v=seed['v'], reason=str(exc)[:200])]


def continue_2d(base, axes, discovery_points=17, transects=5, max_steps=1200,
                checkpoint=lambda _: None, discovery_refinement=5, branch_workers=1, step_factor=1.):
    from app.core.worker_tuning import select_start_wave
    cache, starts, curves, events, notes = {}, [], [], [], []

    def lookup(uv):
        key = tuple(round(float(c), 14) for c in uv)
        if key not in cache:
            cache[key] = discover(base, axes, key)
        return cache[key]

    def collect(seed, bounds):
        starts.append((seed, bounds))

    for i in (0, 1):
        held_values = discovery_coordinates(transects)
        axis = axes[1-i]
        if axis.name == 'N_wc' and axis.high-axis.low > 500:
            held_values = np.unique(np.r_[held_values, .025, .05, .075])
        for held in held_values:
            checkpoint(f'2D equilibrium overview - axis {i+1} - slice {held:.3f}')
            samples = adaptive_samples(lookup, discovery_coordinates(discovery_points), i, held,
                                       rounds=discovery_refinement)
            _, failed = locate_events(base, axes, samples, i, checkpoint, on_prepared=collect)
            notes.extend(failed)

    starts.sort(key=lambda item: abs(item[0]['u']-.5)+abs(item[0]['v']-.5))
    width = max(1, min(int(branch_workers), len(starts)))
    pool_context = mp.get_context('spawn').Pool(width) if width > 1 else nullcontext(None)
    with pool_context as pool:
        while starts:
            wave, starts, _ = select_start_wave(
                starts, width, lambda item: tuple(item[0][k] for k in ('kind','community','invader')),
                lambda item: event_covered(item[0], curves, axes))
            if pool:
                pending = pool.starmap_async(_trace_start, [(base, axes, item, max_steps, step_factor) for item in wave])
                while not pending.ready():
                    checkpoint('Tracing reduced 2D event curves')
                    pending.wait(.25)
                results = pending.get()
            else:
                results = [_trace_start(base, axes, item, max_steps, step_factor, checkpoint) for item in wave]
            for event, path, diagnostics in results:
                notes.extend(diagnostics)
                if len(path) >= 2:
                    curves.append(path)
                    events.append(event)
    return dict(H=base.H, curves=curves, events=events, diagnostics=notes,
                scan=[row for roots in cache.values() for row in roots])
