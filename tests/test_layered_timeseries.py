import unittest
from dataclasses import replace
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize._numdiff import approx_derivative
from model.shared_eqn import Parameters
from model.backend import get_backend
from scripts.layered_timeseries import initial_state,coordinates,integrate_layered

class LayeredTimeSeriesTests(unittest.TestCase):
    def test_matches_full_dynamic_rhs(self):
        for tau in (0.,20.):
            p=replace(Parameters(),N_wc=500.,tau_D=tau); b=get_backend(p,5,1e-4)
            initial=[1.,1.,1.]+([2.] if tau else [])
            y0=initial_state(b,initial); z,decode,f,j=coordinates(b,y0)
            np.testing.assert_allclose(j(0,z),approx_derivative(lambda q:f(0,q),z),rtol=1e-4,atol=1e-5)
            t,a,pr,states,info=integrate_layered(p,initial,40.,81,5,1e-4)
            ref=solve_ivp(b.rhs,(0.,40.),y0,t_eval=t,method='Radau',jac=lambda t,y:b.jacobian(y),rtol=1e-10,atol=1e-12)
            self.assertTrue(ref.success)
            np.testing.assert_allclose(states,ref.y,rtol=2e-5,atol=1e-6)
            np.testing.assert_allclose(a[0]+a[2]+a[3]+(a[4] if tau else 0.),p.N_wc,atol=1e-8)
            self.assertGreaterEqual(pr['N'].min(),-1e-8)
            self.assertEqual(info['status'],'completed')
    def test_absence_and_long_transient(self):
        p=replace(Parameters(),N_wc=500.,tau_D=20.)
        t,a,pr,states,info=integrate_layered(p,[1.,0.,0.,0.],100.,41,5,1e-4)
        np.testing.assert_array_equal(a[1:3],0.)
        t,a,pr,states,info=integrate_layered(p,[1.,1.,1.,0.],2000.,1001,5,1e-4)
        self.assertTrue(np.all(np.isfinite(states)))
        self.assertGreaterEqual(pr['N'].min(),-1e-6)
        self.assertIn('interpretation',info)
    def test_job_validation(self):
        from model.timeseries_config import parse_job
        _,_,_,_,v=parse_job({'n_layers':5,'K_z':1e-4,'tau_D':20.,'N_wc':500.})
        self.assertEqual(v['n_layers'],5)
        for invalid in ({'n_layers':2.5},{'n_layers':41},{'K_z':0},{'n_layers':5,'scenario_enabled':True}):
            with self.assertRaises(ValueError): parse_job(invalid)
