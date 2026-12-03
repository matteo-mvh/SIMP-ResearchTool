"""Independent basin discovery pilots; all accepted cycles use the shared verifier."""
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
import math
from types import SimpleNamespace
import numpy as np
from scipy.optimize import brentq
from scipy.spatial import cKDTree


def pilot_recurrence(sol, p):
    """Find the last four P maxima in an accepted dense LSODA segment."""
    from model.shared_eqn import growth_expressions
    from scripts.continuation_runner import recurrence_guess
    from scripts.phase_space import growth
    times = np.asarray(sol.t)
    if len(times) < 8: return None
    # The shared per-capita P rate is the derivative of log(P).
    rates = np.asarray(growth_expressions(*np.exp(sol.y), p, np.exp)[2])
    crossings = np.flatnonzero((rates[:-1] > 0) & (rates[1:] <= 0))
    if len(crossings) < 4: return None
    peaks = []
    for i in crossings[-6:]:
        try: peaks.append(brentq(lambda t: growth(sol.sol(t), p)[2], times[i], times[i+1]))
        except ValueError: continue
    if len(peaks) < 4: return None
    peaks = np.asarray(peaks[-4:])
    diagnostic = {}
    guess = recurrence_guess(SimpleNamespace(t_events=[peaks], y_events=[sol.sol(peaks).T],
                                             sol=sol.sol), diagnostic)
    if guess is not None:
        guess['log_state'] = np.asarray(guess['log_state']).tolist()
    return guess


def _pilot_task(task):
    from scripts.phase_space import init_worker, classify_seed
    p, targets, days, state = task
    init_worker(p, targets, days)
    return classify_seed((tuple(state), 0, 0), keep_path=False, discover_cycles=True)


def pilot_rows(p, targets, days, states, workers, checkpoint, executor=None):
    """One task per independent start, reusing an existing sweep executor."""
    tasks = [(p, targets, days, s) for s in states]
    if workers <= 1:
        for i, task in enumerate(tasks):
            checkpoint(f'Cycle pilot {i+1}/{len(tasks)}')
            yield i, _pilot_task(task)
        return
    own = executor is None
    pool = ProcessPoolExecutor(max_workers=workers) if own else executor
    pending = {}; i = done = 0
    try:
        while i < len(tasks) or pending:
            checkpoint(f'Cycle pilot {done}/{len(tasks)} · {len(pending)} active')
            while i < len(tasks) and len(pending) < workers:
                pending[pool.submit(_pilot_task, tasks[i])] = i; i += 1
            ready, _ = wait(pending, timeout=.25, return_when=FIRST_COMPLETED)
            for f in ready:
                index = pending.pop(f); done += 1
                yield index, f.result()
    finally:
        for f in pending: f.cancel()
        if own: pool.shutdown(wait=True, cancel_futures=True)
        elif pending: wait(pending)


def same_geometry(path, period, target):
    """Conservative phase-independent deduplication of verified cycles."""
    other = np.asarray(target['path'], float)
    if abs(math.log(period/float(target['period']))) > .002: return False
    def resample(points):
        a = np.log(np.asarray(points, float))
        arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(a, axis=0), axis=1))]
        arc, ids = np.unique(arc, return_index=True)
        t = np.linspace(0., arc[-1], 2049)
        return np.column_stack([np.interp(t, arc, a[ids,j]) for j in range(3)])
    a, b = resample(path), resample(other)
    # Compare both directions after uniform arc-length resampling.
    return max(cKDTree(a).query(b)[0].max(), cKDTree(b).query(a)[0].max()) <= .005


def accept_cycle(p, targets, found, source):
    """Register only independently verified, strictly positive MSP cycles."""
    from scripts.phase_space import orbit_samples, make_targets
    if not found: return False
    row, seed = found['row'], found['seed']
    if row.get('community') != 'MSP' or row.get('stability') != 'stable': return False
    period = float(seed['period'])
    path = found.get('samples_area')
    if path is None: path = orbit_samples(p, seed)
    if path is None: return False
    path = np.asarray(path, float)
    if (path.ndim != 2 or path.shape[1] != 3 or len(path) < 4 or
        not np.all(np.isfinite(path)) or np.min(path) <= 0 or
        not math.isfinite(period) or period <= 0): return False
    cycles = [t for t in targets if t['kind'] == 'cycle']
    if any(same_geometry(path, period, t) for t in cycles): return False
    target = make_targets(p, [], path, period)[0]
    if cycles: target['id'] += f' {len(cycles)+1}'
    target.update(path=path.tolist(), period=period, cycle_seed=dict(log_state=list(map(float,seed['log_state'])),
                    period=period), discovery_source=source)
    targets.append(target)
    return True


def verify_candidate(p, guess, checkpoint, attempts, source):
    """Try direct recurrence verification first; correct only if necessary."""
    from scripts.continuation_runner import correct_cycle, verify_cycle
    diagnostic = dict(kind=source)
    def heartbeat(info): checkpoint(f'{source} · {info.get("active_ivp", {}).get("stage", "verification")}')
    found = None
    try:
        if guess.get('converged'):
            found = verify_cycle(p, dict(guess, method='poincare_return'), diagnostic, heartbeat)
        if found is None:
            corrected = correct_cycle(p, guess, diagnostic, heartbeat)
            if corrected is not None: found = verify_cycle(p, corrected, diagnostic, heartbeat)
        diagnostic['reason'] = ('verified_stable_cycle' if found else
            diagnostic.get('verification_reason') or diagnostic.get('correction_reason') or 'not_confirmed')
    except (ValueError, RuntimeError, ArithmeticError, np.linalg.LinAlgError) as exc:
        diagnostic['reason'] = str(exc)
    attempts.append(diagnostic)
    return found


def discover_cycles(p, eq, enabled, checkpoint, *, states=(), days=20000., workers=1,
                    executor=None, warm_cycles=()):
    """Discover targets before independent basin-volume estimation."""
    from scripts.phase_space import make_targets
    from scripts.continuation_runner import search_location
    try:
        from model.periodic_math import orbit_exclusion
    except ImportError:
        from model.periodic_orbits import orbit_exclusion
    targets = make_targets(p, eq, None, None)
    attempts = []; pilots = []
    exclusion = orbit_exclusion(p)
    msp = any(e.community == 'MSP' and np.all(np.isfinite(e.biomass)) and min(e.biomass)>0 for e in eq)
    status = 'disabled'
    if enabled and exclusion: status = 'analytically_excluded_MSP'
    elif enabled and not msp: status = 'not_searched_no_msp'
    elif enabled:
        status = 'not_confirmed'
        # Never accept a previous point's cycle without correction and verification.
        for seed in warm_cycles:
            found = verify_candidate(p, seed, checkpoint, attempts, 'sweep_warm_start')
            accept_cycle(p, targets, found, 'sweep_warm_start')
        if not any(t['kind']=='cycle' for t in targets):
            try:
                found = search_location(p, 0., eq, next(iter(warm_cycles), None), checkpoint, attempts.append)
                accept_cycle(p, targets, found, 'initial_search')
            except (ValueError, RuntimeError, ArithmeticError, np.linalg.LinAlgError) as exc:
                attempts.append(dict(kind='initial_search', reason=str(exc)))
                status = 'search_failed'
        # Freeze the initial target list for every independent pilot. Only the
        # parent changes targets; worker completion order cannot alter the pilot.
        frozen = list(targets)
        guesses = []
        for i, row in pilot_rows(p, frozen, days, states, workers, checkpoint, executor):
            guess = row.get('cycle_candidate')
            pilots.append(dict(index=i, days=row['days'], reason=row['reason'], candidate=guess is not None,
                               candidate_period=guess['period'] if guess else None))
            if guess is not None: guesses.append((i, guess))
        # Correct the best returns first. Skip numerically identical converged
        # returns only after one has independently verified; otherwise try them.
        confirmed = []
        for i, guess in sorted(guesses, key=lambda a: (a[1]['recurrence'], a[0])):
            if guess['converged'] and any(abs(math.log(guess['period']/g['period'])) <= 1e-6 and
                    np.max(np.abs(np.asarray(guess['log_state'])-g['log_state'])) <= 1e-6
                    for g in confirmed):
                attempts.append(dict(kind=f'pilot_{i}', reason='duplicate_verified_return'))
                continue
            found = verify_candidate(p, guess, checkpoint, attempts, f'pilot_{i}')
            accepted = accept_cycle(p, targets, found, f'pilot_{i}')
            if accepted and guess['converged']: confirmed.append(guess)
        if any(t['kind']=='cycle' for t in targets): status = 'verified'
    return targets, dict(status=status, exclusion=exclusion, msp_equilibrium_found=msp,
        attempts=attempts, pilot_count=len(pilots), pilots=sorted(pilots,key=lambda r:r['index']),
        verified_cycles=sum(t['kind']=='cycle' for t in targets),
        limitations='Finite MSP discovery; absence of a detected cycle is inconclusive.')
