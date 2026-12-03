import math
import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
from model.shared_eqn import Parameters, growth_derivative, per_capita
from model.periodic_math import msp_roots, orbit_exclusion
from scripts.continuation_runner import analytical_cycle_exclusion, log_jacobian, search_location
from scripts.log_integration import physical
from scripts.basin_fast import evaluate_context_batch


class SolverCoherenceTests(unittest.TestCase):
    def test_shared_exclusion(self):
        for p in (Parameters(), Parameters(g_M=0.), Parameters(N_wc=0.),
                  Parameters(k_M=0.,k_P=0.,m_SM=0.)):
            self.assertEqual(analytical_cycle_exclusion(p),orbit_exclusion(p))
        self.assertIsNotNone(orbit_exclusion(Parameters(g_M=0.)))

    def test_msp_only(self):
        roots=[SimpleNamespace(community=c,biomass=y) for c,y in
               [('MP',(1.,0.,1.)),('S',(0.,1.,0.)),('MSP',(1.,1.,1.))]]
        self.assertEqual(msp_roots(roots),roots[-1:])
        attempts=[]
        with patch('scripts.continuation_runner.trajectory_guess',side_effect=AssertionError('unexpected integration')):
            self.assertIsNone(search_location(Parameters(),0.,roots[:2],None,lambda _:None,attempts.append))
        self.assertEqual(attempts[0]['kind'],'not_searched_no_msp')

    def test_log_jacobian(self):
        p=Parameters(N_wc=100.); y=np.array([9.,40.,3.]); z=np.log(y); h=1e-5
        finite=np.column_stack([(per_capita(np.exp(z+h*d),p)-per_capita(np.exp(z-h*d),p))/(2*h) for d in np.eye(3)])
        np.testing.assert_allclose(log_jacobian(z,p),finite,rtol=2e-5,atol=2e-8)
        np.testing.assert_allclose(log_jacobian(z,p),growth_derivative(*y,p,np.exp)*y[None,:])
        tiny=np.array([-80.,z[1],z[2]])
        self.assertTrue(np.all(np.isfinite(log_jacobian(tiny,p))))

    def test_context_switch(self):
        p=Parameters(); q=replace(p,H=p.H+1.)
        with patch('scripts.basin_fast._CONTEXT_TOKEN',None), \
             patch('scripts.basin_fast.init_basin') as init, \
             patch('scripts.basin_fast.evaluate_batch',return_value=['ok']):
            a=('first',p,[],100.,'fast'); b=('second',q,[],100.,'reference')
            self.assertEqual(evaluate_context_batch(a,[]),['ok'])
            evaluate_context_batch(a,[]); evaluate_context_batch(b,[]); evaluate_context_batch(b,[])
            self.assertEqual(init.call_count,2)
            self.assertEqual(init.call_args.args,(q,[],100.,'reference'))

    def test_physical_tolerances(self):
        p=Parameters(N_wc=20.)
        y=np.array([20.+5e-7,1.,0.])
        self.assertTrue(physical(y,p)); self.assertFalse(physical(y,p,tolerance=1e-8))

if __name__=='__main__': unittest.main()
