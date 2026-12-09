"""Ecological benchmarks for the reduced continuation worker and fast orbit search."""
import unittest
import numpy as np

from model.continuation_config import Axis
from model.reduced_continuation_2d import continue_2d
from model.shared_eqn import Parameters, continue_1d, locate_events_1d, solve_equilibria
from scripts.continuation_runner import search_location


class ReducedEventWorkflowTests(unittest.TestCase):
    # Independent reference: parametrize MSP by P, invert P growth for DIN,
    # inventory for M, and S growth for S, then recover g_M from M growth.
    # Fold: extremum of g_M(P). Hopf: a1*a2=a3 for the full ODE polynomial.
    cases = (
        ('fold', 25., .042697, .042715, .001, .042699334164),
        ('hopf', 80., .046, .05, .1, .047735086319),
    )

    def test_event_discovery_and_plane_cross_section(self):
        for kind, inventory, low, high, width, reference in self.cases:
            with self.subTest(kind=kind):
                p = Parameters(H=2., N_wc=inventory, g_P=0.,m_P=.45, m_SM=0.)
                axis = Axis('g_M', low, high, 32)
                data = continue_1d(p, axis, discovery_points=7, max_steps=400)
                found = []
                for path in data['paths']:
                    if path[0]['community'] == 'MSP':
                        events, _ = locate_events_1d(p, [axis], [[r] for r in path], 0)
                        found.extend(e['x'] for e in events if e['kind'] == kind)
                self.assertEqual(len(found), 1)
                self.assertAlmostEqual(found[0], reference, delta=5e-9)
                axes = [axis, Axis('N_wc', inventory-width, inventory+width, 16)]
                plane = continue_2d(p, axes, discovery_points=5, transects=3,
                                    max_steps=180, discovery_refinement=1)
                curves = [c for c in plane['curves']
                          if c[0]['kind'] == kind and c[0]['community'] == 'MSP']
                self.assertEqual(len(curves), 1)
                ys, xs = zip(*sorted((row['y'], row['x']) for row in curves[0]))
                np.testing.assert_allclose([ys[0], ys[-1]], [inventory-width, inventory+width])
                self.assertAlmostEqual(np.interp(inventory, ys, xs), reference, delta=5e-9)
                self.assertLess(max(row['residual'] for row in curves[0]), 1e-7)

    def test_cold_orbit_search_matches_independent_trajectory(self):
        p = Parameters(H=2., N_wc=80., g_P=0.,m_P=.45, m_SM=0., g_M=.049428859834320604)
        result = search_location(p, .5, solve_equilibria(p), None, lambda _: None, lambda _: None)
        self.assertIsNotNone(result)
        row = result['row']
        self.assertEqual(row['stability'], 'stable')
        # Late peak spacing and extrema from time integration with halved step.
        self.assertAlmostEqual(row['period'], 472.47, delta=.06)
        np.testing.assert_allclose([row['M_min'], row['M_max']], [24.25681, 54.03822], atol=.002)
        self.assertLess(row['closure_error'], 5e-6)
