"""Regression tests for the six-loop basis and the installed shared solver."""
import tempfile
import unittest
from pathlib import Path
import numpy as np
from model.loop_analysis import analyse, loop_gains, polynomial, influences, ORDERS

class LoopMath(unittest.TestCase):
    def test_polynomial_and_derivatives(self):
        rng=np.random.default_rng(42)
        for _ in range(50):
            J=rng.normal(size=(3,3));J[2,1]=0
            l,z,mu=analyse(J)
            np.testing.assert_allclose(polynomial(l),np.poly(J),rtol=1e-10,atol=1e-10)
            # Euler identity: rescaling every Jacobian link scales a k-loop by s**k.
            np.testing.assert_allclose(mu@ORDERS,z,rtol=1e-7,atol=1e-8)
            for i,zz in enumerate(z):
                for j,L in enumerate(l):
                    if abs(L)<1e-12:continue
                    h=1e-5;lp=l.copy();lm=l.copy();lp[j]*=1+h;lm[j]*=1-h
                    plus=np.roots(polynomial(lp));minus=np.roots(polynomial(lm))
                    fd=(plus[np.argmin(abs(plus-zz))]-minus[np.argmin(abs(minus-zz))])/(2*h)
                    np.testing.assert_allclose(mu[i,j],fd,rtol=1e-4,atol=1e-8)
    def test_zero_and_repeated_roots(self):
        l,z,mu=analyse(np.diag([-1.,-2.,0.]))
        np.testing.assert_allclose(mu@ORDERS,z)
        self.assertTrue(np.all(mu[:,3:]==0))
        l,z,mu=analyse(np.diag([-1.,-1.,-2.]))
        self.assertTrue(np.isnan(mu[np.isclose(z,-1)]).all())
    def test_topology(self):
        J=np.eye(3);J[2,1]=.1
        with self.assertRaises(ValueError):loop_gains(J)

class SharedIntegration(unittest.TestCase):
    def test_real_model(self):
        from model.shared_eqn import Parameters
        from scripts.loop_analysis_runner import solve_point,assign_paths,export,plot
        from dataclasses import replace
        p=Parameters(tau_D=0,H=4)
        points=[(n,solve_point((replace(p,N_wc=n),'fast'))) for n in (1.,20.,50.)]
        self.assertTrue(all(rows for _,rows in points))
        paths=assign_paths(points)
        self.assertEqual(sum(map(len,paths)),sum(len(r) for _,r in points))
        for path in paths:
            for r in path:
                np.testing.assert_allclose(polynomial(r['gains']),np.poly(r['J']),rtol=1e-9,atol=1e-10)
        with tempfile.TemporaryDirectory() as d:
            folder=Path(d);export(folder,paths,4);plot(folder,paths,4,1,50,'All',False)
            from scripts.loop_analysis_plots import state_segments
            names = ['equilibrium_branches_H4'] + [f'loop_analysis_H4_{c}_{s}' for c,s in state_segments(paths)]
            self.assertFalse((folder/'figures'/'loop_analysis_H4.png').exists())
            for name in names:
                for ext in ('png','pdf'):self.assertTrue((folder/'figures'/f'{name}.{ext}').is_file())
            self.assertTrue((folder/'loop_analysis_H4.csv').is_file())
    def test_registration(self):
        from app.core.discovery import discover
        from model.loop_analysis_config import parse
        spec=discover()['loop_analysis']
        self.assertEqual(spec.form,'loop_analysis')
        values={k:v['default'] for k,v in spec.parameters.items()}
        values.update(tau_D=0,depth_count='1',depths='4',x_parameter='N_wc',x_min=1.,x_max=50.,x_resolution=3)
        parse(values)
        values['tau_D']=1
        with self.assertRaises(ValueError):parse(values)

if __name__=='__main__':unittest.main()
