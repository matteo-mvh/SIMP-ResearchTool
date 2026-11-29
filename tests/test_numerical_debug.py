"""Regression tests for log integration and remote debugging selection."""
import tempfile
from pathlib import Path
import unittest
import numpy as np
from scipy.integrate import solve_ivp
from model.shared_eqn import Parameters, rhs
from scripts.timeseries_runner import integrate
from app.core.debug_export import basin_point_files


class NumericalDebugTests(unittest.TestCase):
    def test_positive_and_exact_zero_faces(self):
        p=Parameters(N_wc=100.8,H=4.)
        for seed in ([30,75,30],[0,75,30],[30,0,0],[0,0,0]):
            t,y=integrate(p,seed,30.,61)
            self.assertTrue(np.isfinite(y).all())
            self.assertGreaterEqual(y.min(),-1e-5)
            np.testing.assert_allclose(y[0]+y[2]+y[3],p.N_wc)
            np.testing.assert_allclose(y[:3,0],seed,atol=1e-12)
            for j,x in enumerate(seed):
                if x==0:self.assertTrue(np.all(y[j]==0.))
        t,y=integrate(p,[30,75,30],30.,61)
        ref=solve_ivp(rhs,(0.,30.),[30.,75.,7.5],args=(p,),t_eval=t,rtol=1e-11,atol=1e-12)
        np.testing.assert_allclose(y[:3],ref.y*np.array([[1.],[1.],[4.]]),rtol=2e-5,atol=1e-7)

    def test_nested_debug(self):
        with tempfile.TemporaryDirectory() as tmp:
            source=Path(tmp); point=source/'points'/'H4'/'0004';point.mkdir(parents=True)
            (point/'summary.json').write_text('{}');(point/'basin_samples.csv').write_text('x\n1\n')
            (point/'ignored.bin').write_bytes(b'abc')
            selected,skipped=basin_point_files(source)
            self.assertEqual([p.name for p in selected],['summary.json','basin_samples.csv'])
            self.assertEqual(skipped,[])

    def test_problematic_initial_conditions(self):
        p=Parameters(N_wc=100.8,H=4.)
        for seed in ([30,75,30],[1,1,1],[1,1,80],[1,150,1],[80,1,5]):
            with self.subTest(seed=seed):
                t,y=integrate(p,seed,20000.,1001)
                self.assertEqual(t[-1],20000.)
                self.assertTrue(np.isfinite(y).all())
                self.assertGreaterEqual(y.min(),-1.1e-5)
