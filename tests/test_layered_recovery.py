import json
import unittest
from unittest.mock import patch
import numpy as np
from scipy.integrate import solve_ivp
from model.shared_eqn import Parameters
from model.backend import get_backend
from model.inspection_orbits import _layered_log_integrate, search_orbits
from scripts.layered_timeseries import initial_state, integrate_layered

class LayeredRecoveryTests(unittest.TestCase):
    def test_report_numpy_integer(self):
        def wrapped(*args, **kwargs):
            sol=solve_ivp(*args, **kwargs)
            sol.nfev=np.int32(sol.nfev); sol.njev=np.int32(sol.njev)
            return sol
        p=Parameters(N_wc=500.,H=4.,tau_D=20.,alpha_G=1.)
        with patch('scripts.layered_timeseries.solve_ivp', side_effect=wrapped):
            t,a,pr,states,info=integrate_layered(p,[1.,1.,1.,0.],20.,21,5,1e-4,
                report=lambda t,a,info:json.dumps(info,allow_nan=False))
        self.assertEqual(info['status'],'completed')
        self.assertEqual(len(t),21)

    def test_reported_high_n_case(self):
        p=Parameters(N_wc=500.,H=4.,tau_D=20.,alpha_G=1.)
        b=get_backend(p,5,1e-4); roots=b.solve_equilibria()
        msp=[e for e in roots if e.community=='MSP' and e.stability.classification=='stable']
        self.assertTrue(msp, 'Missing low-phytoplankton stable MSP branch')
        e=min(msp,key=lambda e:abs(e.biomass[0]-320.2928))
        self.assertAlmostEqual(e.biomass[0],320.2927628,places=3)
        self.assertAlmostEqual(e.biomass[1],2.5335059,places=3)
        self.assertLess(np.max(np.abs(b.rhs(0.,e.biomass))),1e-8)
        t,a,pr,states,info=integrate_layered(p,[1.,1.,1.,0.],20000.,1001,5,1e-4,
                report=lambda t,a,info:json.dumps(info,allow_nan=False))
        self.assertEqual(info['status'],'completed')
        np.testing.assert_allclose(states[:,-1],e.biomass,rtol=2e-4,atol=2e-4)
        np.testing.assert_allclose(a[0]+a[2]+a[3]+a[4],p.N_wc,atol=1e-8)
        result=search_orbits(b,roots,wall_seconds=12.)
        self.assertGreater(result.attempts,0)
        # Do not infer the absence of all cycles from this finite search.

    def test_layered_orbit_log_restart(self):
        p=Parameters(N_wc=500.,H=4.,tau_D=20.,alpha_G=1.)
        b=get_backend(p,5,1e-4); y=initial_state(b,[1.,1.,1.,0.])
        sol,scale,restart=_layered_log_integrate(b,y,50.,None,float('inf'))
        end=sol.y[:,-1]*scale
        sol2,s2,restart2=_layered_log_integrate(b,end,50.,None,float('inf'),restart=restart)
        ref,rs,_=_layered_log_integrate(b,y,100.,None,float('inf'))
        np.testing.assert_allclose(sol2.y[:,-1]*s2,ref.y[:,-1]*rs,rtol=2e-5,atol=2e-7)
        np.testing.assert_allclose(sol2.sol(0.)*s2,end,rtol=1e-12,atol=1e-12)
        self.assertTrue(b.physical(sol2.y[:,-1]*s2))
