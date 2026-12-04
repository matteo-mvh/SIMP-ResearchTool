import math
import unittest
import numpy as np
from model.shared_eqn import Parameters, resources, solve_equilibria
from model.resource_inspection import break_even, nutrient_diagnostics, light_diagnostics


class ResourceInspectionTests(unittest.TestCase):
    def test_break_even(self):
        n, status = break_even(.5, .2, 2.)
        self.assertAlmostEqual(n, 4/3)
        self.assertEqual(status, 'finite')
        self.assertEqual(break_even(.5, 0, 1)[0], 0)
        self.assertTrue(math.isinf(break_even(.2, .2, 1)[0]))
        self.assertTrue(math.isinf(break_even(0, .2, 1)[0]))
        self.assertIsNone(break_even(0, 0, 1)[0])

    def test_intrinsic_nstar_independent_of_state(self):
        p = Parameters(N_wc=100, alpha_G=.5, gamma=1, beta=2)
        first = nutrient_diagnostics((0., 0., 0.), p)[1]
        for y in ((9., 40., 3.), (2., 10., 8.), (0., 50., 0.2)):
            rows = nutrient_diagnostics(y, p)[1]
            for a, b in zip(first, rows):
                self.assertEqual(a.species, b.species)
                self.assertAlmostEqual(a.capacity, b.capacity)
                self.assertAlmostEqual(a.loss, b.loss)
                if a.nstar is None:
                    self.assertIsNone(b.nstar)
                else:
                    self.assertAlmostEqual(a.nstar, b.nstar)

    def test_current_n_still_comes_from_selected_state(self):
        p = Parameters(N_wc=100)
        y = (9., 40., 3.)
        n, rows = nutrient_diagnostics(y, p)
        self.assertAlmostEqual(n, resources(y, p)[1])
        for r in rows:
            self.assertAlmostEqual(r.growth(n), r.net_growth, places=12)

    def test_optical_budget(self):
        p = Parameters(N_wc=100)
        for y in ((9., 40., 3.), (0., 0., 0.), (0., 50., 2.)):
            d = light_diagnostics(y, p); s = d['stages']; light, _ = resources(y, p)
            np.testing.assert_allclose(d['light'], light)
            np.testing.assert_allclose([s[3].irradiance, s[5].irradiance, s[1].irradiance], light)
            for a, b in zip(s, s[1:]):
                self.assertAlmostEqual(a.irradiance - b.irradiance, sum(b.losses), places=10)
                self.assertTrue(all(v >= 0 for v in b.losses))
            self.assertAlmostEqual(p.I_0 - s[-1].irradiance, sum(sum(v.losses) for v in s), places=10)
            np.testing.assert_allclose(d['light'], p.I_0*np.exp(-d['optical_depths'].sum(axis=1)))
            self.assertTrue(np.all((d['fractions'] >= 0) & (d['fractions'] <= 1)))
            self.assertAlmostEqual(d['reference_fractions'][1], d['fractions'][1])

    def test_zero_irradiance(self):
        p = Parameters(I_0=0)
        d = light_diagnostics((0., 0., 0.), p)
        self.assertTrue(all(s.irradiance == 0 for s in d['stages']))
        self.assertTrue(np.all(d['fractions'] == 0))
        # The intrinsic comparison assumes light saturation even when actual PAR is zero.
        for r in nutrient_diagnostics((0., 0., 0.), p)[1]:
            self.assertAlmostEqual(r.nstar,r.half_saturation*r.loss/(r.capacity-r.loss))

    def test_resident_equilibria(self):
        for p in (Parameters(), Parameters(N_wc=100), Parameters(N_wc=100, alpha_G=1)):
            for eq in solve_equilibria(p):
                nutrient_diagnostics(eq.biomass, p)
                light_diagnostics(eq.biomass, p)

if __name__ == '__main__':
    unittest.main()
