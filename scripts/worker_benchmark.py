"""Quick laptop calibration using the same subprocess and solver as grid jobs."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import asdict
from statistics import median
from time import perf_counter

from app.core.worker_tuning import cpu_limit, save_profile


def measure():
    from model.shared_eqn import Parameters, solve_equilibria
    from scripts.sensitivity_runner import _BatchWorker, batch_evaluate
    from scripts.phase_space import make_targets, init_worker, initial_grid, classify_seed

    p = Parameters()
    sample = asdict(p)

    def batch(n):
        return [(i, dict(sample, H=2 + i % 4)) for i in range(n)]

    def checked(rows):
        if any(row[2] == 'error' for row in rows):
            raise RuntimeError('Calibration equilibrium solve failed.')

    def timed(fn):
        t = perf_counter()
        fn()
        return perf_counter() - t

    checked(batch_evaluate(batch(4), 257))
    pilot = timed(lambda: checked(batch_evaluate(batch(8), 257)))
    # Aim for half a second per warm round on one worker.
    jobs = batch(max(4, min(256, round(4 / max(pilot, .001)))))
    serial = median(timed(lambda: checked(batch_evaluate(jobs, 257))) for _ in range(3))
    rows = [dict(workers=1, startup=0., rate=len(jobs) / serial)]
    limit = min(16, cpu_limit())
    for count in sorted({min(limit, n) for n in (2, 4, 6, 8, 12, 16)} - {1}):
        print(f'Testing {count} workers...', flush=True)
        with ExitStack() as stack:
            t = perf_counter()
            children = []
            for i in range(count):
                child = _BatchWorker(i)
                stack.callback(child.close)
                children.append(child)
            executor = stack.enter_context(ThreadPoolExecutor(max_workers=count))

            def round_trip(work):
                for result in executor.map(lambda c: c.exchange(work, 257), children):
                    checked(result)

            round_trip([(0, sample)])
            startup = perf_counter() - t
            elapsed = median(timed(lambda: round_trip(jobs)) for _ in range(3))
            rows.append(dict(workers=count, startup=startup, rate=count * len(jobs) / elapsed))

    targets = make_targets(p, solve_equilibria(p), None, None)
    init_worker(p, targets, 20000)
    trajectory = median(timed(lambda: classify_seed(seed, keep_path=False))
                        for seed in list(initial_grid(p, 100, 2))[::2])
    return dict(version=1, timings=rows, trajectory_seconds=trajectory)


if __name__ == '__main__':
    print('Timing single-worker solves...', flush=True)
    save_profile(measure())
