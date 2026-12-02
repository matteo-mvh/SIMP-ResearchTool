import multiprocessing as mp
import unittest
from unittest.mock import patch
import tkinter as tk

from app.core.worker_tuning import bind_defaults, recommend


class WorkerCalibrationTests(unittest.TestCase):
    profile = dict(trajectory_seconds=.2, timings=[
        dict(workers=1, startup=0, rate=100),
        dict(workers=2, startup=1, rate=195),
        dict(workers=4, startup=2, rate=200),
        dict(workers=8, startup=4, rate=160),
    ])

    def test_batch_size_startup_and_diminishing_returns(self):
        for samples, expected in ((16, 1), (64, 1), (100000, 2)):
            with self.subTest(samples=samples):
                self.assertEqual(recommend(self.profile, 'sensitivity',
                    dict(sample_count=samples, accuracy='Standard'), range(1, 9)), expected)

    def test_single_depth_and_override(self):
        interp = tk.Tcl()
        controls = {k: tk.StringVar(interp, value=v) for k, v in
                    dict(depth_count='1', cycle_strategy='off', depth_workers='2').items()}
        with patch('app.core.worker_tuning.load_profile', return_value=self.profile):
            bind_defaults('continuation_2d', controls, {'depth_workers': {'options': ['1','2','4']}})
        self.assertEqual(controls['depth_workers'].get(), '1')
        controls['cycle_strategy'].set('stable')
        self.assertEqual(controls['depth_workers'].get(), '2')
        controls['depth_workers'].set('4')
        controls['cycle_strategy'].set('off')
        self.assertEqual(controls['depth_workers'].get(), '4')

    def test_real_parallel_seed_results_match_serial(self):
        from model.shared_eqn import Parameters, solve_equilibria
        from scripts.continuation_runner import search_location
        p = Parameters()
        eq = solve_equilibria(p)
        def run(pool):
            attempts = []
            found = search_location(p, .5, eq, None, lambda msg: None, attempts.append, seed_pool=pool)
            return found is not None, [(a['kind'], a['reason']) for a in attempts]
        expected = run(None)
        self.assertTrue(expected[1])
        with mp.get_context('spawn').Pool(2) as pool:
            self.assertEqual(run((pool, 2)), expected)
