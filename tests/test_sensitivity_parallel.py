"""Regression tests for the real sensitivity subprocess transport."""
import os
import unittest
from dataclasses import asdict, replace

import numpy as np

from model.shared_eqn import Parameters
from scripts.sensitivity_runner import batch_evaluate, run_parallel
from app.core.control import StopRequested


class SensitivityParallelTests(unittest.TestCase):
    def assert_row_equal(self, expected, actual):
        self.assertEqual(list(expected[:4]), actual[:4])
        if expected[4] is None:
            self.assertIsNone(actual[4])
        else:
            np.testing.assert_allclose(actual[4], expected[4], rtol=1e-10, atol=1e-12)
        self.assertEqual(list(expected[5:7]), actual[5:7])
        self.assertEqual(expected[8], actual[8])
        self.assertEqual(len(expected[7]), len(actual[7]))
        # Equilibrium order is normally deterministic, but compare by community and biomass.
        key = lambda s: (s['community'], s['M'], s['S'], s['P_area'])
        for a, b in zip(sorted(expected[7], key=key), sorted(actual[7], key=key)):
            self.assertEqual(a['community'], b['community'])
            for name in ('M', 'S', 'P_area', 'N_area', 'max_real_eigenvalue'):
                np.testing.assert_allclose(b[name], a[name], rtol=1e-10, atol=1e-12)

    def test_serial_and_parallel_match(self):
        base = Parameters()
        # Eight independent batches also exercise all eight subprocesses.
        batches = [[(i, asdict(replace(base, N_wc=10.0 + 2.0 * i)))] for i in range(8)]
        expected = [row for batch in batches for row in batch_evaluate(batch, 257)]
        for workers in (2, 4, 8):
            if workers > (os.cpu_count() or 1):
                continue
            with self.subTest(workers=workers):
                actual = []
                run_parallel(iter(batches), 257, workers, actual.extend, lambda: None)
                actual.sort(key=lambda row: row[0])
                self.assertEqual(len(actual), len(expected))
                self.assertEqual([row[0] for row in actual], list(range(8)))
                for a, b in zip(expected, actual):
                    self.assert_row_equal(a, b)

    def test_failed_worker_is_reported_not_counted_as_solver_error(self):
        # An unknown parameter raises TypeError outside the expected numerical
        # error handler. The child should fail visibly instead of losing samples.
        bad = {**asdict(Parameters()), 'not_a_model_parameter': 1}
        with self.assertRaisesRegex(RuntimeError, 'Sensitivity worker'):
            run_parallel(iter([[(0, bad)]]), 257, 2, lambda rows: None, lambda: None)

    def test_stop_request_propagates_and_cleans_up(self):
        p = asdict(Parameters())
        calls = 0

        def checkpoint():
            nonlocal calls
            calls += 1
            if calls >= 2:
                raise StopRequested()

        with self.assertRaises(StopRequested):
            run_parallel(iter([[(0, p)], [(1, p)]]), 257, 2,
                         lambda rows: None, checkpoint)


if __name__ == '__main__':
    unittest.main()
