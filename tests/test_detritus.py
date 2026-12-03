"""Regression landmarks from pre-detritus SIMP and independent four-state checks."""
import unittest
from dataclasses import replace
import numpy as np
from scipy.integrate import solve_ivp
from model.shared_eqn import (Parameters, detritus_source, grazing, phyto_loss,
                              jacobian, resources, rhs, solve_equilibria)
from model.detritus import reconstruct
from scripts.timeseries_runner import integrate


class DetritusTests(unittest.TestCase):
    def test_instant_recycling_archived_cycle_and_equilibria(self):
        # Archived 1D nitrogen scan, pre-change three-state RHS. Frozen samples
        # at half and one period prevent a shared regression in both code paths.
        p=Parameters(N_wc=70.767707888,tau_D=0.)
        state=np.exp([3.904698865827917,4.419605090050801,1.5476656355432141])
        period=457.2363557822668
        sol=solve_ivp(rhs,(0,period),state,args=(p,),t_eval=[period/2,period],
                      rtol=1e-10,atol=1e-12)
        expected=[[51.3385525762,49.6351307812],[85.2244161140,83.0634763083],
                  [4.28033382869,4.70048473209]]
        np.testing.assert_allclose(sol.y,expected,rtol=1e-8)
        np.testing.assert_allclose(sol.y[:,-1],state,rtol=1e-6)
        roots=solve_equilibria(p)
        self.assertEqual([e.community for e in roots],['0','S','M','P','MS','MSP'])
        self.assertTrue(all(e.stability.classification=='unstable' for e in roots))
        np.testing.assert_allclose(roots[-1].biomass,[50.4844675907,84.1271683933,4.49104146185])
        self.assertEqual(jacobian(state,p).shape,(3,3))

    def test_budget_shading_and_jacobian(self):
        y=np.array([21.,45.,1.5,2.])
        for gamma,beta in [(0,1),(1,1),(1,2)]:
            for alpha in (0.,.5,1.):
                p=Parameters(tau_D=7,N_wc=120,gamma=gamma,beta=beta,alpha_G=alpha)
                M,S,P,D=y
                source=(p.m_M+grazing(S,p))*M/p.H+phyto_loss(P,p)*P
                self.assertAlmostEqual(rhs(0,y,p)[3],source-D/p.tau_D)
                old=replace(p,tau_D=0.)
                ref=resources([M,S,P+D],old)
                light,N=resources(y,p)
                np.testing.assert_allclose(light,ref[0])
                self.assertAlmostEqual(M+p.H*(P+D+N),p.N_wc)
                h=1e-5
                numeric=np.column_stack([(rhs(0,y+h*v,p)-rhs(0,y-h*v,p))/(2*h) for v in np.eye(4)])
                np.testing.assert_allclose(numeric,jacobian(y,p),atol=2e-9,rtol=1e-6)

    def test_scalar_reconstruction_and_full_equations(self):
        for alpha in (0.,.5,1.):
            p=Parameters(N_wc=160,g_M=.3,tau_D=7,alpha_G=alpha)
            trial=np.linspace(0,p.N_wc,29)
            for with_phyto in (False,True):
                vector=reconstruct(trial,with_phyto,p)
                scalar=np.array([reconstruct(x,with_phyto,p) for x in trial]).T
                np.testing.assert_allclose(vector,scalar,atol=1e-12)
            roots=solve_equilibria(p)
            self.assertIn('MSP',{e.community for e in roots})
            for e in roots:
                M,S,P,D=e.biomass
                self.assertAlmostEqual(D,p.tau_D*detritus_source(M,S,P,p))
                np.testing.assert_allclose(rhs(0,e.biomass,p),0,atol=2e-8)
                self.assertEqual(len(e.stability.eigenvalues),4)

    def test_zero_detritus_initial_state_and_invariant_face(self):
        p=Parameters(tau_D=5,N_wc=80)
        t,y=integrate(p,[15.,0.,6.,0.],35,40)
        sol=solve_ivp(rhs,(0.,35.),[15.,0.,6./p.H,0.],args=(p,),t_eval=t,rtol=1e-10,atol=1e-12)
        np.testing.assert_allclose(y[[0,1,2,4]],sol.y*np.array([1.,1.,p.H,p.H])[:,None],rtol=2e-6,atol=1e-7)
        np.testing.assert_allclose(y[0]+y[2]+y[3]+y[4],p.N_wc)
        self.assertGreater(y[4,1],0.)
        self.assertTrue(np.all(y[1]==0.))

    def test_four_state_cycle_returns_with_transverse_stability(self):
        from model.detritus_orbits import find_cycles
        p=Parameters(tau_D=.1,N_wc=80.)
        cycles=find_cycles(p,solve_equilibria(p))
        self.assertEqual(len(cycles),1)
        self.assertAlmostEqual(cycles[0]['period'],454.193,delta=.1)
        multipliers=sorted(abs(complex(*v)) for v in cycles[0]['floquet'])
        self.assertAlmostEqual(multipliers[-1],1.,delta=2e-4)
        self.assertLess(multipliers[-2],.75)
