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


def hopf_guesses(data, axes, uv, p, equilibria):
    """Adapt the 1D local normal form using the actual local eigenvalue alpha.

    No single-axis unfolding derivative is applied to a 2D displacement.
    Guesses only: the existing 1D independent verification remains mandatory.
    """
    from model.shared_eqn import jacobian
    from scripts.bifurcation_classification import critical_eigenvectors
    from scripts.continuation_runner import physical_trajectory, MIN_PERIOD, MAX_PERIOD
    candidates = [e for e in equilibria if e.community == 'MSP']
    if not candidates: return []
    events = list(data.get('events', []))
    for curve in data.get('curves', []):
        if curve and curve[0].get('kind') == 'hopf': events.extend(curve)
    events = [e for e in events if e.get('community') == 'MSP' and
              e.get('kind') == 'hopf' and e.get('classification_status') == 'verified' and
              e.get('classification') == 'hopf_supercritical']
    events.sort(key=lambda e: np.linalg.norm(np.asarray([e[k] for k in 'uv'])-uv))
    guesses = []
    for event in events[:3]:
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


def analyze_stable_attractors_2d(data, base, axes, options, checkpoint, folder, seed_pool=None):
    from model.shared_eqn import solve_equilibria
    from model.periodic_orbits import orbit_exclusion
    from scripts.continuation_runner import (parameters_at, search_location,
        write_json, write_csv)
    grid = int(options['cycle_grid']); budget = int(options['cycle_budget'])
    rounds = int(options['cycle_refinement'])
    folder = Path(folder); folder.mkdir(parents=True,exist_ok=True)
    suffix = f'H{base.H:g}'
    queue, deferred = initial_locations(data, axes, grid, budget)
    scheduled = set(queue); deferred = set(deferred)-scheduled
    checked = set(); results = []; attempts = []; bank = []
    started = time.monotonic(); last_save = 0.
    payload = dict(method='Adaptive ODE integration and shooting',
        algorithm='2D bounded Poincare return-first discovery',
        analysis_mode='stable', status='running',
        settings=dict(grid=grid, location_budget=budget, refinement_rounds=rounds),
        locations=results, attempts=attempts, branches=[], hopf=[], coverage={},
        limitations=('Pointwise verified attracting MSP cycles only. No global absence claim, '
                     'no unstable periodic branches, no certified periodic-region boundaries.'))
    data['periodic_analysis'] = payload; data['stable_orbits'] = []; data['oscillations'] = []

    def save():
        nonlocal last_save
        stable = [r for r in results if r['stable_cycle_found']]
        data['stable_orbits'] = stable; data['oscillations'] = stable
        unresolved = [r['uv'] for r in results if not r['stable_cycle_found'] and not r['analytical_exclusion']]
        payload['coverage'].update(scheduled_locations=len(scheduled),checked_locations=len(checked),
            completed_locations=len(checked), verified_periodic_locations=len(stable),
            analytical_exclusions=sum(bool(r['analytical_exclusion']) for r in results),
            search_attempts=len(attempts),native_attempts=0,
            shooting_attempts=sum(a['kind'].startswith('poincare_shooting_') for a in attempts),
            elapsed_seconds=time.monotonic()-started,
            unvisited_locations=sorted(scheduled-checked),
            deferred_candidate_locations=sorted(deferred-checked-scheduled),
            incomplete_locations=unresolved, pending_branches=[], incomplete_arms=[],
            limit_reached=bool(scheduled-checked or (len(checked)>=budget and deferred-checked)))
        write_json(folder/f'periodic_{suffix}.json',clean(payload))
        write_csv(folder/f'stable_orbit_scan_{suffix}.csv',clean(results))
        # Do not invent branch IDs: these are independent verified locations.
        write_csv(folder/f'periodic_branches_{suffix}.csv',clean(stable))
        last_save = time.monotonic()

    def evaluate(uv, stage):
        prefix = f'Periodic stable scan {len(checked)+1}/{max(len(scheduled),1)} · {stage}'
        checkpoint(prefix)
        location_started=time.monotonic(); p=parameters_at(base,axes,uv)
        exclusion=orbit_exclusion(p) or ''; error=''
        try: equilibria=solve_equilibria(p)
        except (ValueError,RuntimeError,ArithmeticError,np.linalg.LinAlgError) as exc:
            equilibria=[]; error=str(exc)
        stable_eq=[e for e in equilibria if e.stability.classification=='stable']
        eigenvalues=[z for e in equilibria if e.community=='MSP' for z in e.stability.eigenvalues if z.imag>1e-8]
        unstable=any(z.real>1e-8 for z in eigenvalues)
        weak=any(z.real>=-.1*z.imag for z in eigenvalues)
        found=None; parent=None
        if not exclusion:
            warm=None
            if bank:
                nearest=min(bank,key=lambda b:np.linalg.norm(np.asarray(b['uv'])-uv))
                if np.linalg.norm(np.asarray(nearest['uv'])-uv)<=max(.15,3/max(a.resolution for a in axes)):
                    warm=dict(nearest['seed']); parent=nearest['uv']
            def record(attempt):
                item=clean(dict(attempt,uv=list(uv)))
                attempts.append(item); payload.pop('active_attempt',None)
            def live(attempt):
                payload['active_attempt']=clean(dict(attempt,uv=list(uv)))
                if time.monotonic()-last_save>=10: save()
            found=search_location(p,uv[0],equilibria,warm,
                checkpoint=lambda msg:checkpoint(prefix+' · '+msg),record_attempt=record,
                hopf_guesses=hopf_guesses(data,axes,uv,p,equilibria),live=live, seed_pool=seed_pool)
        row=dict(H=float(base.H),u=uv[0],v=uv[1],uv=list(uv),
            x=float(axes[0].physical(uv[0])),y=float(axes[1].physical(uv[1])),
            stable_equilibria='+'.join(sorted({e.community for e in stable_eq})),
            stable_equilibrium_count=len(stable_eq),equilibrium_search_error=error,
            oscillatory_instability=unstable,weak_oscillatory_damping=weak,
            analytical_exclusion=exclusion,stable_cycle_found=found is not None,
            coexistence_eq_and_cycle=bool(found and stable_eq),sampling_stage=stage,
            status='verified_periodic' if found else 'analytically_excluded' if exclusion else 'cycle_not_confirmed',
            seconds=time.monotonic()-location_started)
        row['attractor_class']=('coexistence' if found and stable_eq else
            'stable_cycle_equilibria_unresolved' if found and error else
            'stable_cycle_no_stable_equilibrium_found' if found else
            'stable_equilibrium_cycle_not_confirmed' if stable_eq else 'unresolved')
        if found:
            row.update(found['row']); row.pop('cycle_parent_u',None)
            if row.get('cycle_search_method')=='reuse': row['cycle_parent_uv']=parent
            bank.append(dict(uv=uv,seed=found['seed']))
        results.append(row); checked.add(uv); payload.pop('active_attempt',None)
        save(); checkpoint(prefix+' complete')

    save()
    try:
        for uv in queue: evaluate(uv,'coarse')
        for ri in range(rounds):
            candidates=[uv for uv in refinement_locations(results,grid,ri) if uv not in scheduled]
            # Keep candidate ranking from the evidence-based generator.
            scheduled.update(candidates)
            for uv in candidates[:max(0,budget-len(checked))]: evaluate(uv,'refinement')
            if not candidates or len(checked)>=budget: break
        # Any spare budget can cover previously deferred region/Hopf samples.
        remaining=sorted(deferred-checked-scheduled)[:max(0,budget-len(checked))]
        scheduled.update(remaining)
        for uv in remaining: evaluate(uv,'refinement')
        payload['status']='completed_with_unresolved_searches' if (
            any(not r['stable_cycle_found'] and not r['analytical_exclusion'] for r in results)
            or scheduled-checked or deferred-checked) else 'completed_sampled_search'
    except BaseException:
        payload['status']='interrupted'; raise
    finally: save()
    return results
