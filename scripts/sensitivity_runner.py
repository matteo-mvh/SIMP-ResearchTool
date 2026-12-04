"""Disk-backed LHS, bounded parallel equilibrium screening and streaming seeds.

Parallel workers use persistent, ordinary Python subprocesses. This avoids
multiprocessing's Windows spawn/venv handle handoff while preserving the same
solver, sampled parameters, and scientific output format.
"""
import csv
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from contextlib import redirect_stdout
from dataclasses import asdict
from pathlib import Path

import numpy as np

from model.shared_eqn import Parameters
from model.backend import get_backend
from model.sensitivity_config import parse_job
from app.core.control import load_args, StopRequested


ROOT = Path(__file__).resolve().parents[1]
BATCH_SIZE = 16


def lhs_file(path, n, ranges, seed):
    """Disk-backed LHS; jointly stratify admissible grazing response pairs."""
    from model.sensitivity_config import grazing_pairs

    keys = list(ranges)
    x = np.lib.format.open_memmap(
        path, mode='w+', dtype='float64', shape=(n, len(keys))
    )
    rng = np.random.default_rng(seed)
    joint = 'gamma' in ranges and 'beta' in ranges
    for j, key in enumerate(keys):
        if key in ('K_z','tau_D','k_D') or (joint and key in ('gamma', 'beta')):
            continue
        lo, hi = ranges[key]
        u = (rng.permutation(n) + rng.random(n)) / n
        x[:, j] = (
            lo + u * (hi - lo)
            if key not in ('gamma', 'beta')
            else np.minimum(hi, lo + np.floor(u * (hi - lo + 1)))
        )
    if joint:
        pairs = np.asarray(grazing_pairs(ranges), dtype=np.int64)
        u = (rng.permutation(n) + rng.random(n)) / n
        category = np.minimum(len(pairs)-1, np.floor(u * len(pairs)).astype(int))
        x[:, keys.index('gamma')] = pairs[category, 0]
        x[:, keys.index('beta')] = pairs[category, 1]
    for key, stream in (('K_z', 19231), ('tau_D', 19232), ('k_D', 19233)):
        if key not in ranges: continue
        lo,hi=ranges[key]
        optional=np.random.default_rng(np.random.SeedSequence([seed,stream]))
        u=(optional.permutation(n)+optional.random(n))/n
        x[:,keys.index(key)]=np.exp(np.log(lo)+u*(np.log(hi)-np.log(lo))) if key=='K_z' else lo+u*(hi-lo)
    x.flush()
    return x


def evaluate(index, values, grid):
    try:
        biological=values.copy()
        layers=biological.pop('n_layers',1)
        diffusivity=biological.pop('K_z',1e-4)
        p=Parameters(**biological)
        backend=get_backend(p,layers,diffusivity)
        options={'grid_points':grid} if not isinstance(grid,dict) else {'grid_points':grid['points'],'search_mode':grid['mode']}
        eq=backend.solve_equilibria(**options)
        cert=getattr(eq,'certification',None)
        requested_cert=isinstance(grid,dict) and grid['mode']=='certified'
        incomplete=requested_cert and (not cert or not cert.get('complete',False))
        stable = [e for e in eq if e.stability.classification == 'stable']
        marginal = sum(e.stability.classification == 'nonhyperbolic' for e in eq)
        # Two strict stable states prove detected bistability even with marginal extras.
        unresolved = not stable and (layers>1 or p.tau_D>0)
        status = 'marginal' if incomplete else ('ok' if (not marginal and not unresolved) or len(stable)>=2 else 'marginal')
        s = [e.biomass[1] for e in stable]
        delta = max(s) - min(s) if len(s) >= 2 else None
        states = [
            {
                'community': e.community,
                **{k:float(v) for k,v in backend.totals(e.biomass).items()
                   if k!='D_area' or p.tau_D or layers>1},
                'max_real_eigenvalue': e.stability.spectral_abscissa,
            }
            for e in stable
        ]
        return (
            index, values, status, int(len(stable) >= 2) if status == 'ok' else None,
            delta, len(stable), marginal, states, ('Certification unresolved: '+json.dumps(cert,sort_keys=True) if incomplete else ('No stable equilibrium found; attractor unresolved' if unresolved else ('Equilibrium coverage certified' if requested_cert else ''))),
        )
    except (ValueError, FloatingPointError, OverflowError, np.linalg.LinAlgError) as exc:
        return index, values, 'error', None, None, 0, 0, [], str(exc)


def batch_evaluate(batch, grid):
    if isinstance(grid,dict) and grid.get('recovery') is True:
        from scripts.seagrass_runner import evaluate_batch
        return evaluate_batch(batch,grid)
    return [evaluate(i, v, grid) for i, v in batch]


def _batch_worker_main():
    """Child mode: one JSON request and response per batch over stdio.

    stdout is reserved for the protocol; diagnostics go to the inherited stderr.
    No child writes to any run output file.
    """
    protocol = sys.stdout
    with redirect_stdout(sys.stderr):
        for line in sys.stdin:
            request = json.loads(line)
            results = batch_evaluate(request['batch'], request['grid'])
            protocol.write(json.dumps(results, ensure_ascii=True) + '\n')
            protocol.flush()
    return 0


class _BatchWorker:
    """One persistent solver subprocess; at most one outstanding batch."""

    def __init__(self, number):
        self.number = number
        executable = Path(sys.executable)
        if os.name == 'nt' and executable.name.lower() == 'pythonw.exe':
            executable = executable.with_name('python.exe')
        if not executable.is_file():
            raise RuntimeError(f'Sensitivity Python executable missing: {executable}')

        env = os.environ.copy()
        env.pop('__PYVENV_LAUNCHER__', None)
        env['PYTHONPATH'] = str(ROOT) + os.pathsep + env.get('PYTHONPATH', '')
        env['PYTHONIOENCODING'] = 'utf-8'
        env['PYTHONFAULTHANDLER'] = '1'
        # One numerical-library thread per independent solver process.
        for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
                    'BLIS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
            env[key] = '1'

        flags = subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0
        self.proc = subprocess.Popen(
            [str(executable), '-u', '-m', 'scripts.sensitivity_runner', '--batch-worker'],
            cwd=str(ROOT), env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=None, text=True, encoding='utf-8', bufsize=1,
            creationflags=flags,
        )
        print(f'Sensitivity worker {number}: PID {self.proc.pid}, Python {executable}',
              file=sys.stderr, flush=True)

    def exchange(self, batch, grid):
        try:
            self.proc.stdin.write(json.dumps({'batch': batch, 'grid': grid}) + '\n')
            self.proc.stdin.flush()
            line = self.proc.stdout.readline()
            if not line:
                raise EOFError('worker closed its result pipe')
            results = json.loads(line)
            if (not isinstance(results, list) or len(results) != len(batch)
                    or any(not isinstance(row, list) or len(row) != 9
                           for row in results)
                    or [row[0] for row in results] != [i for i, _ in batch]):
                raise ValueError('worker returned an invalid batch or sample indices')
            return results
        except (OSError, EOFError, ValueError) as exc:
            code = self.proc.poll()
            if code is None:
                try:
                    code = self.proc.wait(timeout=0.25)
                except subprocess.TimeoutExpired:
                    pass
            raise RuntimeError(
                f'Sensitivity worker {self.number} (PID {self.proc.pid}, '
                f'exit code {code}) failed for sample indices '
                f'{batch[0][0]}–{batch[-1][0]}: {exc}. See stderr.log.'
            ) from exc

    def abort(self):
        """Terminate the child before joining any thread blocked on its pipe."""
        if self.proc.poll() is not None:
            return
        if os.name == 'nt':
            # A Windows venv executable may be a redirector with a child process.
            # Kill its tree on cancellation so it cannot retain the pipe handles.
            try:
                subprocess.run(
                    ['taskkill', '/PID', str(self.proc.pid), '/T', '/F'],
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                    timeout=5, creationflags=subprocess.CREATE_NO_WINDOW,
                )
            except (OSError, subprocess.TimeoutExpired):
                pass
        if self.proc.poll() is None:
            try:
                self.proc.kill()
            except ProcessLookupError:
                pass
        self.proc.wait()

    def close(self):
        """Normal shutdown by EOF; also safe after an abort."""
        try:
            if self.proc.stdin is not None:
                try:
                    self.proc.stdin.close()
                except OSError:
                    pass
            try:
                self.proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.abort()
        finally:
            if self.proc.stdout is not None:
                self.proc.stdout.close()


def run_parallel(batches, grid, workers, record, checkpoint):
    """Evaluate bounded batches concurrently, with parent-only result writing.

    The thread pool only handles pipe I/O. All model calculations happen in
    independent Python processes, with no shared numerical state or GIL.
    """
    iterator = iter(batches)
    children = []
    pending = {}
    executor = ThreadPoolExecutor(max_workers=workers)
    finished_normally = False
    try:
        for number in range(1, workers + 1):
            checkpoint()
            batch = next(iterator, None)
            if batch is None:
                break
            child = _BatchWorker(number)
            children.append(child)
            pending[executor.submit(child.exchange, batch, grid)] = child

        while pending:
            finished, _ = wait(pending, timeout=0.3, return_when=FIRST_COMPLETED)
            checkpoint()
            for future in finished:
                child = pending.pop(future)
                record(future.result())
                batch = next(iterator, None)
                if batch is not None:
                    pending[executor.submit(child.exchange, batch, grid)] = child
        finished_normally = True
    finally:
        try:
            if not finished_normally:
                # Cancel running subprocesses first, then join the pipe threads.
                for child in children:
                    child.abort()
        finally:
            executor.shutdown(wait=True, cancel_futures=True)
            for child in children:
                child.close()


def run(values, ctx, job_id):
    ctx.checkpoint(0, 'Preparing LHS samples', force=True)
    base, ranges, v = parse_job(values)
    base = {**asdict(base),'n_layers':v['n_layers'],'K_z':v['K_z']}
    n = int(v['sample_count'])
    keys = list(ranges)
    x = lhs_file(ctx.folder / 'lhs.npy', n, ranges, int(v['random_seed']))
    outputs = np.lib.format.open_memmap(
        ctx.folder / 'metrics.npy', mode='w+', dtype='float64', shape=(n, 4)
    )
    # Columns: bistability, delta S, stable count, marginal count.
    outputs[:] = np.nan
    requested_workers = int(v['workers'])
    from app.core.worker_tuning import effective_workers
    batch_size=2 if v['n_layers']>1 else BATCH_SIZE
    workers = effective_workers(requested_workers, (n + batch_size - 1) // batch_size)
    grid = {'points':257 if v['accuracy']=='Fast' else 513,'mode':v['accuracy'].lower()}
    started = time.monotonic()
    done = errors = marginals = 0
    no_stable=0
    community_counts={}
    stable_combinations={}
    rng = np.random.default_rng(int(v['random_seed']) + 1)
    reservoir = rng.choice(n, size=min(n, 20000), replace=False).tolist()

    def batches():
        for start in range(0, n, batch_size):
            yield [
                (i, {**base, **dict(zip(keys, map(float, x[i])))})
                for i in range(start, min(n, start + batch_size))
            ]

    fields = [
        'seed_id', *base, 'metric__bistability', 'metric__delta_S',
        'metric__stable_count', 'metric__marginal_count', 'metric__solver_status',
    ]

    def checkpoint():
        ctx.checkpoint(85 * done / n, f'Equilibria {done:,}/{n:,} · {workers} workers')

    try:
        with (ctx.folder / 'seeds.csv').open('w', newline='', encoding='utf-8') as sf, \
             (ctx.folder / 'stable_states.jsonl').open('w', encoding='utf-8') as ef:
            writer = csv.DictWriter(sf, fieldnames=fields)
            writer.writeheader()

            def record(results):
                nonlocal done, errors, marginals, no_stable
                for i, p, status, b, delta, count, margin, states, error in results:
                    ident = f'S-{job_id}-{i + 1:09d}'
                    writer.writerow({
                        'seed_id': ident, **p, 'metric__bistability': b,
                        'metric__delta_S': delta, 'metric__stable_count': count,
                        'metric__marginal_count': margin, 'metric__solver_status': status,
                    })
                    ef.write(json.dumps({
                        'seed_id': ident, 'stable_states': states,
                        'status': status, 'error': error,
                    }) + '\n')
                    outputs[i] = [
                        np.nan if b is None else b,
                        np.nan if delta is None else delta, count, margin,
                    ]
                    if status!='error':
                        no_stable+=count==0
                        combination='+'.join(sorted(x['community'] for x in states)) or 'none found'
                        stable_combinations[combination]=stable_combinations.get(combination,0)+1
                        for c in set(x['community'] for x in states):
                            community_counts[c]=community_counts.get(c,0)+1
                    errors += status == 'error'
                    marginals += status == 'marginal'
                    done += 1
                if done%256 < len(results) or done==n:
                    sf.flush(); ef.flush(); outputs.flush()
                checkpoint()

            if workers == 1:
                for batch in batches():
                    checkpoint()
                    record(batch_evaluate(batch, grid))
            else:
                ctx.checkpoint(0, f'Starting {workers} sensitivity workers', force=True)
                run_parallel(batches(), grid, workers, record, checkpoint)
    finally:
        # Preserve partial indexed results if the run is stopped or fails.
        outputs.flush()

    if done != n:
        raise RuntimeError(f'Sensitivity finished with {done} of {n} samples')
    eligible = int(np.count_nonzero(np.isfinite(outputs[:, 0])))
    bistable = int(np.nansum(outputs[:, 0]))
    summary = {
        'sample_count': n, 'eligible_samples': eligible,
        'bistable_samples': bistable, 'solver_errors': errors,
        'marginal_samples': marginals, 'no_stable_equilibrium_samples':no_stable,
        'stable_community_sample_counts':community_counts,
        'stable_community_combinations':stable_combinations,
        'n_layers':v['n_layers'], 'K_z':v['K_z'], 'tau_D':v['tau_D'], 'k_D':v.get('k_D',0.),
        'random_seed':int(v['random_seed']), 'sampling_version':'paired_optional_dimensions_v1',
        'equilibrium_solver':('surface-shooting-v1/' if v['n_layers']>1 else 'parameter-dispatched-mixed/')+v['accuracy'].lower(),
        'certification_policy':'Incomplete interval coverage is marginal; detected roots remain exported.' if v['accuracy']=='Certified' else 'Finite search; no completeness certificate.',
        'bistability_probability': bistable / eligible if eligible else None,
        'bistability_fraction_bounds': [bistable / n, (bistable + errors + marginals) / n],
        'delta_S_definition': 'max(S) - min(S) among strictly stable equilibria, mmol N/m²; undefined otherwise',
        'sampling': 'Randomized LHS; K_z sampled uniformly in log space, tau_D, k_D and K_z use independent streams, grazing pairs jointly stratified; identical remaining ranges/order and sample count/seed match biological samples',
        'limitations': 'Detected equilibrium bistability only, no periodic orbit search. Finite root searches may miss roots, including layered multistart. Marginal/error and no-stable layered or detritus samples excluded. Bounds cover flagged samples only, not missed roots. Single detected stable state does not prove monostability.',
        'compute_seconds': time.monotonic() - started,
        'ranges': ranges, 'plot_sample_size': len(reservoir),
        'requested_workers': requested_workers, 'workers_used': workers,
        'parallel_backend': 'subprocess' if workers > 1 else 'serial',
    }
    ctx.checkpoint(85, 'Plotting sensitivity diagnostics', force=True)
    from scripts.sensitivity_plots import plot_results
    plot_results(x, outputs, keys, ranges, reservoir, summary, ctx, int(v['random_seed']))
    (ctx.folder / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    ctx.checkpoint(100, 'Completed LHS sensitivity', force=True)


def main():
    values, ctx, job = load_args()
    try:
        run(values, ctx, job['id'])
    except StopRequested:
        return 130
    return 0


if __name__ == '__main__':
    if sys.argv[1:] == ['--batch-worker']:
        raise SystemExit(_batch_worker_main())
    raise SystemExit(main())
