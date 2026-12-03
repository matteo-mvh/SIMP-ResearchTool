"""Bounded 2D stable-attractor discovery, using the existing 1D verified solver.

Equilibrium curves remain native PyOOMPH curves. These are pointwise attracting
cycle samples, not continued periodic branches or certified periodic regions.
"""
from itertools import product
from pathlib import Path
import time
import numpy as np


def key(uv):
    return tuple(round(float(t), 10) for t in uv)


def inside(uv):
    return all(np.isfinite(t) and 0 <= t <= 1 for t in uv)


def initial_locations(data, axes, grid, budget):
    """Keep the complete coarse grid; prioritize additional native Hopf seeds."""
    coarse = [key(uv) for uv in product(np.linspace(0, 1, grid), repeat=2)]
    extra = []
    # Sample both sides of a Hopf curve, in normalized parameter space.
    delta = max(.002, min(.025, 2 / max(a.resolution for a in axes)))
    for curve in data.get('curves', []):
        if not curve or curve[0].get('kind') != 'hopf' or curve[0].get('community') != 'MSP':
            continue
        for i in np.unique(np.linspace(0, len(curve)-1, min(5, len(curve)), dtype=int)):
            row = curve[i]
            a, b = curve[max(0, i-1)], curve[min(len(curve)-1, i+1)]
            tangent = np.array([b[k]-a[k] for k in 'uv'])
            norm = np.linalg.norm(tangent)
            if norm > 1e-12:
                normal = np.array([-tangent[1], tangent[0]]) / norm
            else:
                normal = np.eye(2)[int(row.get('solved_axis', 0))]
            uv = np.array([row[k] for k in 'uv'])
            for sign in (-1, 1):
                point = uv + sign*delta*normal
                if inside(point): extra.append(key(point))
    for event in data.get('events', []):
        if event.get('kind') == 'hopf' and event.get('community') == 'MSP':
            uv = np.array([event[k] for k in 'uv'])
            for sign in (-1, 1):
                point = uv + sign*delta*np.eye(2)[int(event.get('solved_axis', 0))]
                if inside(point): extra.append(key(point))
    # Represent equilibrium regions, including small disconnected regions.
    # Prioritize regions with MSP roots and unresolved equilibrium geometry.
    regions = sorted(data.get('regions', []), key=lambda r: (
        not ('MSP' in str(r.get('label')) or r.get('label') == '?'),
        -r['polygon'].area))
    for region in regions:
        pt = region['polygon'].representative_point()
        if inside((pt.x, pt.y)): extra.append(key((pt.x, pt.y)))
    extra = [uv for uv in dict.fromkeys(extra) if uv not in set(coarse)]
    # Reserve roughly a third of the remaining budget for adaptive refinement.
    extra_limit = max(0, int((budget-len(coarse))*2/3))
    return extra[:extra_limit] + coarse, extra[extra_limit:]


def refinement_locations(results, grid, round_index):
    """Refine near observed cycles or oscillatory eigenvalue evidence only."""
    step = 1 / (grid-1) / 2**(round_index+1)
    ordered = sorted(results, key=lambda r: (
        not r['stable_cycle_found'], not r['oscillatory_instability'],
        not r['weak_oscillatory_damping']))
    candidates = []
    for row in ordered:
        if row['analytical_exclusion'] or not (row['stable_cycle_found'] or
                row['oscillatory_instability'] or row['weak_oscillatory_damping']):
            continue
        u, v = row['uv']
        for du, dv in ((step,0),(-step,0),(0,step),(0,-step)):
            uv = (u+du, v+dv)
            if inside(uv): candidates.append(key(uv))
    return list(dict.fromkeys(candidates))


def build_hopf_index(data):
    from scipy.spatial import cKDTree
    events = list(data.get('events', []))
    for curve in data.get('curves', []):
        if curve and curve[0].get('kind') == 'hopf': events.extend(curve)
    events = [e for e in events if e.get('community')=='MSP' and e.get('kind')=='hopf'
              and e.get('classification_status')=='verified' and e.get('classification')=='hopf_supercritical'
              and np.all(np.isfinite([e.get('u',np.nan),e.get('v',np.nan)]))]
    return events, cKDTree([[e['u'],e['v']] for e in events]) if events else None


def hopf_guesses(data, axes, uv, p, equilibria, *, hopf_index=None):
    """Adapt the 1D local normal form using the actual local eigenvalue alpha.

    No single-axis unfolding derivative is applied to a 2D displacement.
    Guesses only: the existing 1D independent verification remains mandatory.
    """
    from model.shared_eqn import jacobian
    from scripts.bifurcation_classification import critical_eigenvectors
    from scripts.continuation_runner import physical_trajectory, MIN_PERIOD, MAX_PERIOD
    candidates = [e for e in equilibria if e.community == 'MSP']
    if not candidates: return []
    events, tree = hopf_index if hopf_index is not None else build_hopf_index(data)
    if tree is None: return []
    _, ids = tree.query(uv, k=min(3,len(events)))
    guesses = []
    for index in np.atleast_1d(ids):
        event = events[int(index)]
        if np.linalg.norm(np.asarray([event[k] for k in 'uv'])-uv) > max(.005, 3/max(a.resolution for a in axes)):
            continue
        try:
            yh = np.asarray([event[c] for c in 'MSP'], float)
            scale = np.maximum(abs(yh), 1.)
            omega = float(event['omega']); l1 = float(event['first_lyapunov_coefficient'])
            if omega <= 0 or l1 >= 0 or int(event.get('noncritical_unstable_directions',0)) != 0: continue
            eq = min(candidates, key=lambda e: np.linalg.norm((np.asarray(e.biomass)-yh)/scale))
            y = np.asarray(eq.biomass, float)
            if np.max(abs(y-yh)/scale) > .5 or np.min(y) <= 0: continue
            pair = [z for z in eq.stability.eigenvalues if z.imag > 1e-8]
            if not pair: continue
            critical = min(pair, key=lambda z: abs(z.imag-omega))
            if critical.real <= 0: continue
            period = float(2*np.pi/critical.imag)
            if not MIN_PERIOD <= period <= MAX_PERIOD: continue
            A = jacobian(y,p)*scale[None,:]/scale[:,None]
            q,_ = critical_eigenvectors(A,critical)
            r = np.sqrt(-critical.real/(omega*l1))
            if np.max(2*r*scale*abs(q)/np.maximum(y,1e-8)) > .55: continue
            for phase in (0.,np.pi/2):
                state = y + 2*r*scale*np.real(q*np.exp(1j*phase))
                if np.min(state)>0 and physical_trajectory(state[:,None],p):
                    guesses.append(dict(log_state=np.log(state),period=period))
        except (KeyError, ValueError, TypeError, ArithmeticError, np.linalg.LinAlgError):
            continue
        if guesses: break
    return guesses


def clean(value):
    """Keep diagnostics JSON-safe, without turning non-finite data into zeros."""
    if isinstance(value, np.ndarray): return clean(value.tolist())
    if isinstance(value, np.generic): return clean(value.item())
    if isinstance(value, float) and not np.isfinite(value): return None
    if isinstance(value, dict): return {str(k):clean(v) for k,v in value.items()}
    if isinstance(value, (tuple,list)): return [clean(v) for v in value]
    return value


def oscillation_priority(equilibria):
    """Largest Re(lambda)/Im(lambda) on positive MSP roots; no pair is low priority."""
    ratios = [float(z.real/z.imag) for e in equilibria if e.community == 'MSP'
              for z in e.stability.eigenvalues if z.imag > 1e-8 and np.isfinite(z)]
    return max(ratios, default=None)


def _search_2d_task(task):
    """One independent location per process; never create a nested seed pool."""
    from scripts.continuation_runner import search_location
    p, uv, roots, warm, guesses = task
    attempts = []; started = time.monotonic()
    found = search_location(p, uv[0], roots, warm, checkpoint=lambda _: None,
                            record_attempt=attempts.append, hopf_guesses=guesses)
    return found, attempts, time.monotonic()-started


def analyze_stable_attractors_2d(data, base, axes, options, checkpoint, folder, seed_pool=None):
    """Screen cheaply, prioritize MSP evidence, dispatch locations as workers finish."""
    from model.shared_eqn import solve_equilibria
    from scripts.continuation_runner import parameters_at, write_json, write_csv
    try:  # Also works before the solver-coherence update.
        from model.periodic_math import orbit_exclusion, msp_roots
    except ImportError:
        from model.periodic_orbits import orbit_exclusion
        def msp_roots(roots):
            return [e for e in roots if e.community == 'MSP' and
                    np.all(np.isfinite(e.biomass)) and min(e.biomass) > 0.]

    grid, budget, rounds = (int(options[k]) for k in ('cycle_grid','cycle_budget','cycle_refinement'))
    folder = Path(folder); folder.mkdir(parents=True, exist_ok=True)
    suffix = f'H{base.H:g}'
    queue, deferred = initial_locations(data, axes, grid, budget)
    scheduled = set(queue); deferred = set(deferred)-scheduled
    checked = set(); results = []; attempts = []; bank = []
    started = time.monotonic(); last_save = 0.
    pool, width = seed_pool if seed_pool else (None, 1)
    width = max(1, int(width)) if pool is not None else 1
    hopf_index = build_hopf_index(data) if 'build_hopf_index' in globals() else None
    radius = max(.15, 3/max(a.resolution for a in axes))
    direct_radius = min(.025, 2/max(a.resolution for a in axes))
    payload = dict(method='Adaptive ODE integration and shooting',
        algorithm='2D prioritized rolling MSP Poincare search', analysis_mode='stable', status='running',
        settings=dict(grid=grid, location_budget=budget, refinement_rounds=rounds,
                      location_workers=width, priority='MSP Re(lambda)/Im(lambda), then nearby verified cycles',
                      msp_seed_policy='Require a detected positive MSP equilibrium; missing roots unresolved.'),
        locations=results, attempts=attempts, branches=[], hopf=[], coverage={},
        limitations=('Pointwise verified attracting MSP cycles only. No global absence claim, '
                     'no unstable periodic branches, no certified periodic-region boundaries. '
                     'Search order and warm starts can vary with worker completion order.'))
    data['periodic_analysis'] = payload; data['stable_orbits'] = []; data['oscillations'] = []

    def save():
        nonlocal last_save
        stable = sorted((r for r in results if r['stable_cycle_found']), key=lambda r: tuple(r['uv']))
        data['stable_orbits'] = stable; data['oscillations'] = stable
        unresolved = [r['uv'] for r in results if not r['stable_cycle_found'] and not r['analytical_exclusion']]
        payload['coverage'].update(scheduled_locations=len(scheduled), checked_locations=len(checked),
            completed_locations=len(checked), verified_periodic_locations=len(stable),
            analytical_exclusions=sum(bool(r['analytical_exclusion']) for r in results),
            msp_skipped_locations=sum(r['status']=='not_searched_no_msp' for r in results),
            search_attempts=len(attempts), native_attempts=0,
            shooting_attempts=sum(a['kind'].startswith('poincare_shooting_') for a in attempts),
            elapsed_seconds=time.monotonic()-started, unvisited_locations=sorted(scheduled-checked),
            deferred_candidate_locations=sorted(deferred-checked-scheduled),
            incomplete_locations=unresolved, pending_branches=[], incomplete_arms=[],
            limit_reached=bool(scheduled-checked or (len(checked)>=budget and deferred-checked)))
        write_json(folder/f'periodic_{suffix}.json', clean(payload))
        write_csv(folder/f'stable_orbit_scan_{suffix}.csv', clean(sorted(results,key=lambda r: tuple(r['uv']))))
        write_csv(folder/f'periodic_branches_{suffix}.csv', clean(stable))
        last_save = time.monotonic()

    def screen(uv, stage):
        t = time.monotonic(); p = parameters_at(base, axes, uv)
        exclusion = orbit_exclusion(p) or ''; error = ''
        try: roots = solve_equilibria(p)
        except (ValueError,RuntimeError,ArithmeticError,np.linalg.LinAlgError) as exc:
            roots=[]; error=str(exc)
        msp = msp_roots(roots); stable = [e for e in roots if e.stability.classification=='stable']
        q = oscillation_priority(msp)
        eigenvalues = [z for e in msp for z in e.stability.eigenvalues if z.imag>1e-8]
        row = dict(H=float(base.H), u=uv[0], v=uv[1], uv=list(uv),
            x=float(axes[0].physical(uv[0])), y=float(axes[1].physical(uv[1])),
            stable_equilibria='+'.join(sorted({e.community for e in stable})),
            stable_equilibrium_count=len(stable), equilibrium_search_error=error,
            oscillation_priority=q, oscillatory_instability=any(z.real>1e-8 for z in eigenvalues),
            weak_oscillatory_damping=any(z.real>=-.1*z.imag for z in eigenvalues),
            analytical_exclusion=exclusion, msp_equilibrium_found=bool(msp), sampling_stage=stage,
            screening_seconds=time.monotonic()-t)
        return p, roots, row

    def finish(row, found=None, records=(), seconds=0., parent=None):
        uv = tuple(row['uv']); stable = bool(row['stable_equilibrium_count']); error = row['equilibrium_search_error']
        attempts.extend(clean(dict(a, uv=list(uv))) for a in records)
        row.update(stable_cycle_found=found is not None, coexistence_eq_and_cycle=bool(found and stable),
            status='verified_periodic' if found else 'analytically_excluded' if row['analytical_exclusion'] else
                'not_searched_no_msp' if not row['msp_equilibrium_found'] else 'cycle_not_confirmed',
            seconds=row['screening_seconds']+seconds,
            attractor_class='coexistence' if found and stable else
                'stable_cycle_equilibria_unresolved' if found and error else
                'stable_cycle_no_stable_equilibrium_found' if found else
                'stable_equilibrium_cycle_not_confirmed' if stable else 'unresolved')
        if found:
            row.update(found['row']); row.pop('cycle_parent_u',None)
            if row.get('cycle_search_method') in ('reuse','poincare_shooting_reuse'):
                row['cycle_parent_uv'] = parent
            bank.append(dict(uv=uv, seed=found['seed']))
        results.append(row); checked.add(uv)
        if found or time.monotonic()-last_save>=5.: save()

    def nearest(uv):
        if not bank: return np.inf, None
        b = min(bank, key=lambda b: np.linalg.norm(np.asarray(b['uv'])-uv))
        return float(np.linalg.norm(np.asarray(b['uv'])-uv)), b

    def rank(item):
        row=item[2]; distance,_=nearest(row['uv']); q=row['oscillation_priority']
        # Prefer propagation from a verified cycle, then positive/weak complex modes.
        # No eigenvalue evidence is a ranking choice, never an exclusion.
        return (distance>radius, distance if distance<=radius else 0.,
                q is None, -(q if q is not None else 0.), tuple(row['uv']))

    def dispatch(item):
        p, roots, row = item; uv=tuple(row['uv']); distance,b=nearest(uv)
        warm = dict(b['seed'], direct_shooting=distance<=direct_radius) if distance<=radius else None
        parent = b['uv'] if warm is not None else None
        kwargs = {'hopf_index':hopf_index} if hopf_index is not None else {}
        guesses=hopf_guesses(data, axes, uv, p, roots, **kwargs)
        return (p,uv,roots,warm,guesses),parent

    def run_stage(locations, stage):
        waiting=[]; active={}
        for i, uv in enumerate(locations,1):
            checkpoint(f'Periodic {stage} screening {i}/{len(locations)}')
            item=screen(uv,stage); row=item[2]
            if row['analytical_exclusion'] or not row['msp_equilibrium_found']: finish(row)
            else: waiting.append(item)
        while waiting or active:
            # Keep at most one in-flight location per worker. No fixed chunks.
            while waiting and len(active)<width:
                i=min(range(len(waiting)),key=lambda i:rank(waiting[i]))
                item=waiting.pop(i); task,parent=dispatch(item); row=item[2]; uv=tuple(row['uv'])
                if pool is None:
                    checkpoint(f'Periodic stable scan {len(checked)+1}/{len(scheduled)} · {stage} · {uv}')
                    # Preserve live callbacks and cancellation in serial execution.
                    from scripts.continuation_runner import search_location
                    records=[]; t=time.monotonic()
                    def record(a): records.append(a)
                    def live(a):
                        payload['active_attempt']=clean(dict(a,uv=list(uv)))
                        if time.monotonic()-last_save>=5.: save()
                    found=search_location(task[0],uv[0],task[2],task[3],checkpoint=checkpoint,
                                          record_attempt=record,hopf_guesses=task[4],live=live)
                    payload.pop('active_attempt',None); finish(row,found,records,time.monotonic()-t,parent)
                else:
                    active[uv]=(pool.apply_async(_search_2d_task,(task,)),row,parent,time.monotonic())
            if active:
                payload['active_attempt']=dict(kind='parallel_locations', active_locations=[
                    dict(uv=list(uv),seconds=time.monotonic()-job[3]) for uv,job in active.items()])
                checkpoint(f'Periodic stable scan {len(checked)}/{len(scheduled)} · {len(active)} active · {len(waiting)} queued')
                if time.monotonic()-last_save>=5.: save()
                ready=[uv for uv,job in active.items() if job[0].ready()]
                for uv in ready:
                    future,row,parent,_=active.pop(uv)
                    # Unexpected worker failures propagate, rather than inventing a negative result.
                    found,records,seconds=future.get(); finish(row,found,records,seconds,parent)
                if not ready: time.sleep(.05)
        payload.pop('active_attempt',None); save()

    save()
    try:
        run_stage(queue,'coarse')
        for ri in range(rounds):
            candidates=[uv for uv in refinement_locations(results,grid,ri) if uv not in scheduled]
            scheduled.update(candidates)
            selected=candidates[:max(0,budget-len(checked))]
            run_stage(selected,'refinement')
            if not candidates or len(checked)>=budget: break
        remaining=sorted(deferred-checked-scheduled)[:max(0,budget-len(checked))]
        scheduled.update(remaining); run_stage(remaining,'refinement')
        payload['status']='completed_with_unresolved_searches' if (
            any(not r['stable_cycle_found'] and not r['analytical_exclusion'] for r in results)
            or scheduled-checked or deferred-checked) else 'completed_sampled_search'
    except BaseException:
        payload['status']='interrupted'; raise
    finally:
        payload.pop('active_attempt',None); save()
    return results
