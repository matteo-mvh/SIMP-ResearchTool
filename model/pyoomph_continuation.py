"""Native pyoomph continuation driven by the shared SIMP equations.

The scalar solver discovers starts only. Branches and codimension-one event
curves are corrected and traced by pyoomph; no home-grown arclength solver.
Resident log-biomasses retain invariant faces and positivity. Full stability
always includes transverse invasion modes from shared_eqn.jacobian.
"""
from contextlib import contextmanager, ExitStack
from model.continuation_discovery import (
    parameters_at, point_record, discover, discovery_coordinates,
    state_of, match_roots, _coverage_vector, _segments,
    covered, event_covered, adaptive_cap, resident_matrix,
    event_test, event_value, validate_event, precondition_event,
    event_candidates, same_event, adaptive_samples, _geometry,
)
from time import perf_counter
from dataclasses import asdict, replace
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import numpy as np
from scipy.optimize import linear_sum_assignment, least_squares, brentq
from pyoomph import Problem, ODEEquations, InitialCondition
from pyoomph.expressions import exp, partial_t, var_and_test
from model.shared_eqn import (Parameters, growth_expressions, detritus_growth, detritus_source, per_capita, rhs,
                              resources, jacobian, classify_stability, solve_equilibria, get_eigenvalues)
from model.native_compiler import QuietTCCCompiler


class ResidentEquations(ODEEquations):
    def __init__(self, owner):
        super().__init__()
        self.owner = owner

    def define_fields(self):
        names = list(self.owner.active)
        if self.owner.kind == 'invasion': names.append('event_control')
        self.define_ode_variable(*names)

    def define_residuals(self):
        p = self.owner
        fields = {c: var_and_test(c) for c in p.active}
        control, test = var_and_test('event_control') if p.kind == 'invasion' else (None, None)
        parameters = p.symbolic_parameters(control)
        state = [exp(fields[c][0]) if c in fields else 0 for c in 'MSP']
        if p.base.tau_D:
            D = fields['D'][0] if 'D' in fields else 0
            growth = detritus_growth(*state,D,parameters,exp)
        else:
            growth = growth_expressions(*state, parameters, exp)
        for c in p.active:
            u, v = fields[c]
            residual = (detritus_source(*state,parameters)-u/parameters.tau_D
                        if c=='D' else growth['MSP'.index(c)])
            self.add_residual((residual if p.kind == 'invasion' else partial_t(u)-residual)*v)
        if p.kind == 'invasion':
            self.add_residual(growth['MSP'.index(p.invader)]*test)


class NativeProblem(Problem):
    def __init__(self, base, axes, coordinates, state, face, kind='', invader='', solved_axis=0):
        super().__init__()
        self.base, self.axes = base, axes
        self.ignore_command_line = True
        self.active = tuple(c for c in 'MSP' if c in face)
        if base.tau_D and ('M' in face or 'P' in face):
            self.active += ('D',)
        self.face, self.kind, self.invader, self.solved_axis = face, kind, invader, solved_axis
        self.controls = [self.define_global_parameter(**{f'control_{i}': float(t)})
                         for i, t in enumerate(coordinates)]
        self.initial_state = tuple(state)
        self.initial_coordinates = tuple(coordinates)
        # Controls are normalized to [0,1]; keep log biomass and the
        # algebraic invasion control on comparable scales.
        self.set_scaling(**{c: 5. for c in self.active},
                         **({'event_control': 1.} if kind=='invasion' else {}))
        self.set_eigensolver('scipy')
        self.set_c_compiler(QuietTCCCompiler())
        self.set_arclength_inner_product('ndof')
        self.warn_about_unused_global_parameters = False
        self.write_states = False
        self.logfile_name = None
        self.quiet()

    def symbolic_parameters(self, event_control=None):
        values = asdict(self.base)
        for i, axis in enumerate(self.axes):
            t = event_control if i == self.solved_axis and event_control is not None else self.controls[i]+0
            values[axis.name] = axis.physical(t)
        return SimpleNamespace(**values)

    def define_problem(self):
        initial = {c: self.initial_state[3] if c=='D' else float(np.log(max(self.initial_state['MSP'.index(c)], 1e-12))) for c in self.active}
        if self.kind == 'invasion': initial['event_control'] = self.initial_coordinates[self.solved_axis]
        self.add_equations((ResidentEquations(self)+InitialCondition(**initial)) @ 'ecosystem')

    def vector(self):
        ode = self.get_ode('ecosystem')
        state = np.array([np.exp(float(ode.get_value(c, as_float=True))) if c in self.active else 0.
                          for c in 'MSP'])
        if self.base.tau_D:
            state=np.r_[state, float(ode.get_value('D',as_float=True)) if 'D' in self.active else 0.]
        coordinates = np.array([float(c.value) for c in self.controls])
        if self.kind == 'invasion':
            coordinates[self.solved_axis] = float(ode.get_value('event_control', as_float=True))
        return state, coordinates

    def reset_seed(self, coordinates, state):
        """Reset a compiled problem before a completely independent solve."""
        if self.kind in ('fold', 'hopf'):
            self.deactivate_bifurcation_tracking()
        self.reset_arc_length_parameters()
        for control, value in zip(self.controls, coordinates):
            control.value = float(value)
        values = {c: state[3] if c=='D' else float(np.log(max(state['MSP'.index(c)], 1e-12))) for c in self.active}
        if self.kind == 'invasion': values['event_control'] = float(coordinates[self.solved_axis])
        self.get_ode('ecosystem').set_value(**values)
        self.invalidate_eigendata()
        self.correct(initialise=False)

    def correct(self, initialise=True):
        if initialise and self.kind in ('fold', 'hopf'):
            self.setup_for_stability_analysis(analytic_hessian=True)
        if initialise: self.initialise()
        if self.kind in ('fold', 'hopf'):
            eig, vectors = self.solve_eigenproblem(len(self.active))
            if self.kind == 'hopf':
                options = [i for i, v in enumerate(eig) if v.imag > 1e-6]
                if not options: raise ValueError('No resident complex pair at Hopf seed')
                index = min(options, key=lambda i: abs(eig[i].real))
                self.activate_bifurcation_tracking(self.controls[self.solved_axis], 'hopf',
                    eigenvector=vectors[index], omega=float(eig[index].imag))
            else:
                index = int(np.argmin(abs(eig)))
                self.activate_bifurcation_tracking(self.controls[self.solved_axis], 'fold',
                                                   eigenvector=vectors[index].real)
        self.solve(newton_solver_tolerance=1e-11)

# A single-entry cache per depth/process: never retain multiple native Problems.
# Reuse is opt-in until tested with the user's Windows pyoomph build.
_session = None


class NativeSession:
    def __init__(self, reuse=False, step_factor=1.):
        self.reuse, self.step_factor = reuse, step_factor
        self.stack = ExitStack(); self.key = self.problem = None
        self.stats = dict(native_initialisations=0, native_reuses=0, reuse_failures=0,
                          native_setup_seconds=0., native_total_seconds=0.,
                          prepared_seeds=0, covered_seeds=0, native_corrections=0,
                          adaptive_steps=0, adaptive_fallbacks=0)
    def clear(self):
        self.key = self.problem = None
        self.stack.close(); self.stack = ExitStack()

@contextmanager
def native_session(reuse=False, step_factor=1.):
    global _session
    if _session is not None: raise RuntimeError('Nested native sessions are not supported')
    _session = NativeSession(reuse,step_factor)
    try: yield _session.stats
    finally:
        try: _session.clear()
        finally: _session=None; _geometry.clear()

@contextmanager
def native_problem(base, axes, coordinates, state, face, kind='', invader='', solved_axis=0):
    session=_session
    # base and axes are immutable; all constants baked into generated C are
    # included in the key, including H and the selected control chart.
    key=(base,tuple(axes),face,kind,invader,solved_axis)
    started=perf_counter()
    if session is None or not session.reuse:
        with TemporaryDirectory(prefix='simp_native_') as folder:
            with NativeProblem(base,axes,coordinates,state,face,kind,invader,solved_axis) as problem:
                problem.set_output_directory(folder)
                if session: session.stats['native_initialisations']+=1
                problem.correct()
                if session: session.stats['native_setup_seconds']+=perf_counter()-started
                try: yield problem
                finally:
                    if session: session.stats['native_total_seconds']+=perf_counter()-started
        return
    try:
        if session.key==key:
            try:
                session.problem.reset_seed(coordinates,state)
                session.stats['native_reuses']+=1
            except Exception:
                # A failed reset must never contaminate the next solve.
                session.stats['reuse_failures']+=1
                session.clear()
                session.reuse=False
        if session.problem is None or session.key!=key:
            session.clear()
            folder=session.stack.enter_context(TemporaryDirectory(prefix='simp_native_'))
            problem=session.stack.enter_context(NativeProblem(base,axes,coordinates,state,face,kind,invader,solved_axis))
            problem.set_output_directory(folder)
            session.stats['native_initialisations']+=1
            problem.correct()
            session.problem,session.key=problem,key
        session.stats['native_setup_seconds']+=perf_counter()-started
        yield session.problem
    except BaseException:
        session.clear()
        raise
    finally:
        session.stats['native_total_seconds']+=perf_counter()-started
        if not session.reuse:session.clear()


def trace_branch(base,axis,seed,max_steps,checkpoint):
    from model.shared_eqn import _MixedArcChart, _arc_trace, _arc_state, get_branch_coordinates
    from dataclasses import replace
    p=replace(base,**{axis.name:axis.physical(seed['u'])})
    x=get_branch_coordinates(p,seed['community'],_arc_state(seed),explicit_macro=False)
    return _arc_trace(_MixedArcChart(base,axis,seed['community'],False,np.maximum(1.,abs(x))),seed,max_steps,checkpoint)


def continue_1d(*args,**kwargs):
    """Compatibility entry point; active 1D engine lives in shared_eqn."""
    from model.shared_eqn import continue_1d as reduced
    return reduced(*args,**kwargs)


def correct_event(base,axes,seed,kind,invader,solved_axis,bounds=None,*,prepared=False):
    # First prepare a well-conditioned seed; pyoomph remains the final
    # corrector and the sole producer of accepted continuation curves.
    guess=seed if prepared else precondition_event(base,axes,seed,kind,invader,solved_axis,bounds)
    coords=[guess['uv'[i]] for i in range(len(axes))]
    if _session:_session.stats['native_corrections']+=1
    with native_problem(base,axes,coords,state_of(guess),guess['community'],kind,invader,solved_axis) as p:
        y,t=p.vector()
        if np.any(t < -1e-7) or np.any(t > 1+1e-7):raise ValueError('Corrector left parameter domain')
        t=np.clip(t,0,1)
        row=point_record(base,axes,t,y,guess['community'],event=(kind,invader))
        if bounds is not None and not bounds[0]-1e-7<=t[solved_axis]<=bounds[1]+1e-7:
            raise ValueError('Native corrector left discovery bracket')
        return dict(row,kind=kind,invader=invader,solved_axis=solved_axis)


def locate_events(base,axes,samples,solved_axis,checkpoint,max_attempts=None,*,branch_trace=False,on_prepared=None):
    events,notes=[],[];attempts=0
    for before,after in zip(samples[:-1],samples[1:]):
        if not before or not after:continue
        bounds=sorted((before[0]['uv'[solved_axis]],after[0]['uv'[solved_axis]]))
        for seed,kind,invader,axis in event_candidates(before,after,base,axes,solved_axis):
            if max_attempts is not None and attempts>=max_attempts:
                notes.append(dict(reason='Local event correction budget exhausted',attempts=attempts));return events,notes
            attempts+=1
            event_bounds=bounds
            # On a traced 1D branch the fold can lie just outside the
            # parameter interval between points on either side of a turn.
            if branch_trace and kind=='fold':
                step=1/axes[axis].resolution
                event_bounds=(max(0.,bounds[0]-step),min(1.,bounds[1]+step))
            try:
                # Precondition first; only one native correction per distinct
                # seed, even when neighboring brackets share the same event.
                guess=precondition_event(base,axes,seed,kind,invader,axis,event_bounds)
                if any(same_event(guess,e,axes) for e in events):continue
                if _session:_session.stats['prepared_seeds']+=1
                if on_prepared is not None:
                    event=on_prepared(guess,event_bounds)
                    if event is None:continue
                else:
                    checkpoint(f'Native {kind} correction · {seed["community"]}')
                    event=correct_event(base,axes,guess,kind,invader,axis,event_bounds,prepared=True)
                if not any(same_event(event,e,axes) for e in events):events.append(event)
            except (RuntimeError,ValueError,ArithmeticError,np.linalg.LinAlgError) as exc:
                notes.append(dict(kind=kind,community=seed['community'],invader=invader,solved_axis=axis,
                    seed_coordinates=[seed['uv'[i]] for i in range(len(axes))],
                    seed_biomass=list(map(float,state_of(seed))),reason=str(exc).splitlines()[0][:240]))
    return events,notes


def join_arms(arms,dimensions):
    """Do not drop the successful arm's seed if the other arm failed."""
    a,b=arms
    if not a:return b
    if not b:return list(reversed(a))
    return list(reversed(a))+b[1:]


def _trace_event(base, axes, seed, max_steps, checkpoint, step_factor):
    arms, notes = [], []
    solved_axis=seed['solved_axis'];moving=1-solved_axis
    kind,invader=seed['kind'],seed['invader']
    for sign in (-1,1):
        arm=[];reason='step_limit';boundary_guess=None
        try:
            with native_problem(base,axes,[seed['u'],seed['v']],state_of(seed),seed['community'],
                                kind,invader,solved_axis) as p:
                y,t=p.vector();start=point_record(base,axes,t,y,seed['community'],event=(kind,invader))
                arm.append(dict(start,kind=kind,invader=invader))
                ds=sign/(4*max(a.resolution for a in axes))
                for step in range(max_steps):
                    checkpoint(f'Native 2D {kind} · {seed["community"]} · step {step+1}')
                    nominal=1/max(a.resolution for a in axes)
                    cap=adaptive_cap(arm,nominal,step_factor)
                    enlarged=abs(ds)>nominal and cap>nominal
                    if _session and enlarged:_session.stats['adaptive_steps']+=1
                    ds=p.arclength_continuation(p.controls[moving],ds,
                        max_ds=cap,min_ds=1e-8,newton_solver_tolerance=1e-11)
                    y,t=p.vector()
                    if np.any(t<0) or np.any(t>1):
                        previous=arm[-1];uv0=np.array([previous['u'],previous['v']])
                        crossings=[]
                        for i in (0,1):
                            if t[i]<0 or t[i]>1:
                                edge=float(np.clip(t[i],0,1));f=(edge-uv0[i])/(t[i]-uv0[i])
                                crossings.append((f,i,edge))
                        f,i,edge=min(crossings)
                        # Keep the solved control paired with its known biomass;
                        # changing both coordinates while retaining the old state
                        # can destabilize the augmented Newton initial condition.
                        guess=dict(previous)
                        guess['uv'[i]]=edge
                        boundary_guess=(guess,1-i)
                        break
                    row=point_record(base,axes,t,y,seed['community'],event=(kind,invader))
                    arm.append(dict(row,kind=kind,invader=invader,_adaptive_trial=enlarged))
                    if len(arm)>30 and np.linalg.norm(np.r_[t-[seed['u'],seed['v']],
                            (np.log1p(y)-np.log1p(state_of(seed)))/5])<1e-4:
                        reason='closed_loop';break
        except (RuntimeError,ValueError,ArithmeticError,np.linalg.LinAlgError) as exc:
            reason=str(exc).splitlines()[0][:240]
        # Correct only after the tracing Problem has closed. Nested pyoomph
        # Problems can interfere with native assembly state at boundary solves.
        if boundary_guess is not None:
            try:
                arm.append(correct_event(base,axes,boundary_guess[0],kind,invader,boundary_guess[1]))
                reason='range_boundary'
            except (RuntimeError,ValueError,ArithmeticError,np.linalg.LinAlgError) as exc:
                reason='Boundary correction: '+str(exc).splitlines()[0][:200]
        arms.append(arm);notes.append(dict(kind=kind,community=seed['community'],invader=invader,direction=sign,reason=reason,points=len(arm),
            endpoint=[arm[-1]['u'],arm[-1]['v']] if arm else None))
        if reason=='closed_loop':return arm,notes
    return join_arms(arms,2),notes


def midpoint_ok(a,b,base,axes,tol=2e-5):
    """Independent numerical midpoint probe of an enlarged native segment.

    A failed probe requests a full native retrace at the original step cap.
    The probe is never exported as a native point or used to colour a region.
    """
    uva=np.array([a['u'],a['v']]);uvb=np.array([b['u'],b['v']]);delta=uvb-uva
    held=int(np.argmax(np.abs(delta)))
    if abs(delta[held])<1e-10:return False
    mid=(uva+uvb)/2
    y=np.expm1((np.log1p(state_of(a))+np.log1p(state_of(b)))/2)
    guess=dict(a,u=mid[0],v=mid[1],M=y[0],S=y[1],P=y[2])
    if len(y)==4: guess.update(D=y[3])
    try:
        test=precondition_event(base,axes,guess,a['kind'],a['invader'],1-held)
    except (ValueError,RuntimeError,ArithmeticError,np.linalg.LinAlgError):return False
    target=(_coverage_vector(a,2)+_coverage_vector(b,2))/2
    return np.linalg.norm(_coverage_vector(test,2)-target)<=tol


def trace_event(base,axes,seed,max_steps,checkpoint):
    factor=_session.step_factor if _session else 1.
    curve,notes=_trace_event(base,axes,seed,max_steps,checkpoint,factor)
    nominal=1/max(a.resolution for a in axes)
    if factor>1:
        for a,b in zip(curve[:-1],curve[1:]):
            if not (a.get('_adaptive_trial') or b.get('_adaptive_trial')):continue
            if np.linalg.norm(_coverage_vector(a,2)-_coverage_vector(b,2))<=nominal*1.05:continue
            if not midpoint_ok(a,b,base,axes):
                if _session:_session.stats['adaptive_fallbacks']+=1
                checkpoint('Adaptive chord check failed · retracing at original step cap')
                fixed,extra=_trace_event(base,axes,seed,max_steps,checkpoint,1.)
                notes.append(dict(kind=seed['kind'],community=seed['community'],reason='adaptive_midpoint_fallback'))
                notes.extend(extra);curve=fixed;break
    for row in curve:row.pop('_adaptive_trial',None)
    return curve,notes


def continue_2d(base,axes,discovery_points=17,transects=5,max_steps=1200,
                checkpoint=lambda _:None,discovery_refinement=5,branch_workers=1):
    events,notes,cache,curves,prepared=[],[],{},[],[]
    def process(guess,bounds):
        if event_covered(guess,curves,axes):
            if _session:_session.stats['covered_seeds']+=1
            return None
        checkpoint(f'Native {guess["kind"]} correction · {guess["community"]}')
        event=correct_event(base,axes,guess,guess['kind'],guess['invader'],guess['solved_axis'],bounds,prepared=True)
        curve,diagnostics=trace_event(base,axes,event,max_steps,checkpoint)
        notes.extend(diagnostics)
        if len(curve)>=2:curves.append(curve);return event
        # Leave the seed eligible for retry from a different transect.
        return None
    def lookup(coords):
        coords=tuple(round(float(t),14) for t in coords)
        if coords not in cache:cache[coords]=discover(base,axes,coords,grid_points=257)
        return cache[coords]
    for axis in (0,1):
        # Include edge-clustered held values as well as uniform transects.
        # Nutrient transitions often occupy only the low-inventory tail.
        held_values=discovery_coordinates(transects)
        # Wide nitrogen inventories concentrate important transitions at
        # the low-inventory end (observed in the supplied SIMP run).
        if axes[1-axis].name=='N_wc' and axes[1-axis].high-axes[1-axis].low>500:
            held_values=np.unique(np.r_[held_values,.025,.05,.075])
        for held in held_values:
            checkpoint(f'2D equilibrium overview · axis {axis+1} · slice {held:.3f}')
            samples=adaptive_samples(lookup,discovery_coordinates(discovery_points),axis,held,
                                     rounds=discovery_refinement,budget=48)
            def collect(guess,bounds):
                prepared.append((guess,bounds));return None
            found,failed=locate_events(base,axes,samples,axis,checkpoint,on_prepared=collect)
            notes.extend(failed)
    # Prefer central starts; keep alternate charts and retries when a trace fails.
    prepared.sort(key=lambda item:(item[0]['kind']=='fold',item[0]['kind']=='hopf',
                                   abs(item[0]['u']-.5)+abs(item[0]['v']-.5)))
    if branch_workers > 1 and len(prepared) > 1:
        reuse = _session.reuse if _session else False
        factor = _session.step_factor if _session else 1.
        def consume(item, result, already):
            event, curve, diagnostics, _ = result
            notes.extend(diagnostics)
            if event is not None and len(curve)>=2 and not already:
                curves.append(curve); events.append(event)
        _start_waves(prepared, branch_workers,
                     lambda item:(item[0]['kind'],item[0]['community'],item[0]['invader']),
                     lambda item:event_covered(item[0],curves,axes),
                     lambda item:('event',base,axes,item[0],item[1],max_steps,reuse,factor),
                     consume,checkpoint)
    else:
        for guess,bounds in prepared:
            try:
                event=process(guess,bounds)
                if event is not None:events.append(event)
            except (RuntimeError,ValueError,ArithmeticError,np.linalg.LinAlgError) as exc:
                notes.append(dict(kind=guess['kind'],community=guess['community'],invader=guess['invader'],
                                  solved_axis=guess['solved_axis'],seed_coordinates=[guess['u'],guess['v']],
                                  seed_biomass=list(map(float,state_of(guess))),reason=str(exc).splitlines()[0][:240]))
    return dict(H=base.H,curves=curves,events=events,diagnostics=notes,
                scan=[r for rows in cache.values() for r in rows])



def _native_start_task(task):
    kind, base, axes, seed, bounds, max_steps, reuse, factor = task
    with native_session(reuse=reuse, step_factor=factor) as stats:
        try:
            if kind == 'branch':
                path, notes = trace_branch(base, axes[0], seed, max_steps, lambda _: None)
                event = None
            else:
                event = correct_event(base, axes, seed, seed['kind'], seed['invader'],
                                      seed['solved_axis'], bounds, prepared=True)
                path, notes = trace_event(base, axes, event, max_steps, lambda _: None)
            return event, path, notes, dict(stats)
        except (RuntimeError, ValueError, ArithmeticError, np.linalg.LinAlgError) as exc:
            note = dict(community=seed['community'], reason=str(exc).splitlines()[0][:240])
            if kind == 'event':
                note.update(kind=seed['kind'], invader=seed['invader'], solved_axis=seed['solved_axis'],
                            seed_coordinates=[seed['u'],seed['v']], seed_biomass=list(map(float,state_of(seed))))
            return None, [], [note], dict(stats)


def _native_start_process(task, destination):
    import pickle
    from pathlib import Path
    target = Path(destination)
    result = _native_start_task(task)
    temp = target.with_suffix('.tmp')
    temp.write_bytes(pickle.dumps(result, protocol=pickle.HIGHEST_PROTOCOL))
    temp.replace(target)


def _start_waves(items, width, signature, is_covered, task_for, consume, checkpoint):
    """Bound speculative work. One start per branch/event family per wave.
    Other starts remain eligible when a trace misses a disconnected branch.
    Merge in submission order, rechecking coverage before adding a curve.
    Each native task is crash-isolated: a dead child cannot lose a pool future.
    """
    import multiprocessing as mp
    import pickle
    import time
    from pathlib import Path
    waiting = list(items)
    if not waiting: return
    width = min(max(1, int(width)), len(waiting))
    ctx = mp.get_context('spawn')
    with TemporaryDirectory(prefix='simp_native_starts_') as folder:
        counter = 0
        while waiting:
            from app.core.worker_tuning import select_start_wave
            wave, waiting, skipped = select_start_wave(waiting,width,signature,is_covered)
            if _session: _session.stats['covered_seeds'] += skipped
            if not wave: break
            active = []; results = []
            try:
                for item in wave:
                    task = task_for(item)
                    destination = Path(folder)/f'{counter}.pkl'; counter += 1
                    process = ctx.Process(target=_native_start_process,args=(task,str(destination)))
                    process.start(); active.append((item,task,process,destination))
                while any(process.is_alive() for _,_,process,_ in active):
                    checkpoint(f'Native parallel starts · {sum(p.is_alive() for _,_,p,_ in active)} active · {len(waiting)} candidates remaining')
                    time.sleep(.25)
                for item,task,process,destination in active:
                    process.join()
                    if process.exitcode == 0 and destination.is_file():
                        result = pickle.loads(destination.read_bytes())
                    else:
                        seed = task[3]
                        note = dict(community=seed['community'], reason=f'native_start_worker_exit_{process.exitcode}')
                        if task[0] == 'event': note.update(kind=seed['kind'],invader=seed['invader'],solved_axis=seed['solved_axis'],seed_coordinates=[seed['u'],seed['v']])
                        result = (None, [], [note], {})
                    results.append((item,result))
            finally:
                for _,_,process,_ in active:
                    if process.is_alive(): process.terminate()
                    process.join(timeout=3)
                    if process.is_alive(): process.kill(); process.join()
                    process.close()
            for item, result in results:
                if _session:
                    for key, value in result[3].items():
                        _session.stats[key] = _session.stats.get(key, 0) + value
                consume(item, result, is_covered(item))
