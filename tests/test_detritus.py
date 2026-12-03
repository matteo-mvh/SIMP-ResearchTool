"""Regression landmarks from pre-detritus SIMP and independent four-state checks."""
import unittest
from dataclasses import replace
import numpy as np
from scipy.integrate import solve_ivp
from model.shared_eqn import (Parameters, detritus_source, grazing, phyto_loss,
                              jacobian, resources, rhs, solve_equilibria)
from model.detritus import _phyto_only, reconstruct_msp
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

    def test_budget_nonshading_and_jacobian(self):
        y=np.array([21.,45.,1.5,2.])
        for gamma,beta in [(0,1),(1,1),(1,2)]:
            for alpha in (0.,.5,1.):
                p=Parameters(tau_D=7,N_wc=120,gamma=gamma,beta=beta,alpha_G=alpha)
                M,S,P,D=y
                source=(p.m_M+grazing(S,p))*M/p.H+phyto_loss(P,p)*P
                self.assertAlmostEqual(rhs(0,y,p)[3],source-D/p.tau_D)
                old=replace(p,tau_D=0.)
                ref=resources([M,S,P],old)
                light,N=resources(y,p)
                np.testing.assert_allclose(light,ref[0])
                self.assertAlmostEqual(N,ref[1]-D)
                self.assertEqual(jacobian(y,p)[1,3],0.)
                self.assertAlmostEqual(M+p.H*(P+D+N),p.N_wc)
                h=1e-5
                numeric=np.column_stack([(rhs(0,y+h*v,p)-rhs(0,y-h*v,p))/(2*h) for v in np.eye(4)])
                np.testing.assert_allclose(numeric,jacobian(y,p),atol=2e-9,rtol=1e-6)

    def test_scalar_reconstruction_and_full_equations(self):
        for alpha in (0.,.5,1.):
            for k_M in (.002,.02):
                p=Parameters(N_wc=200,tau_D=5,alpha_G=alpha,k_M=k_M)
                roots=solve_equilibria(p)
                M0=next(e.biomass[0] for e in roots if e.community=='M')
                P0=_phyto_only(p)
                trial=np.linspace(0,P0,29)
                split=p.k_M*M0/2>1.
                for branch in range(3 if split else 1):
                    vector=reconstruct_msp(trial,P0,M0,p,branch,split)
                    scalar=np.array([reconstruct_msp(x,P0,M0,p,branch,split) for x in trial]).T
                    np.testing.assert_allclose(vector,scalar,atol=1e-9,rtol=1e-10)
                for e in roots:
                    M,S,P,D=e.biomass
                    self.assertAlmostEqual(D,p.tau_D*detritus_source(M,S,P,p))
                    np.testing.assert_allclose(rhs(0,e.biomass,p),0,atol=2e-8)
                    self.assertEqual(len(e.stability.eigenvalues),4)
        p=Parameters(N_wc=100,tau_D=1,alpha_G=1.)
        self.assertIn('MSP',{e.community for e in solve_equilibria(p)})

    def test_nonshading_p_only_benchmark_and_diagnostics(self):
        from model.resource_inspection import light_diagnostics
        from scripts.continuation_fluxes import evaluate_fluxes
        from model.shared_eqn import per_capita
        p=Parameters(N_wc=500.5,H=4.,tau_D=10.,alpha_G=1.)
        e=next(e for e in solve_equilibria(p) if e.community=='P')
        M,S,P,D=e.biomass
        np.testing.assert_allclose([P,D,e.nitrogen],[9.1456231929258,71.4867504660487,44.4926263410255],rtol=1e-9)
        light,N=resources(e.biomass,p)
        self.assertAlmostEqual(light[1],33.34266467352616,places=8)
        diag=light_diagnostics(e.biomass,p)
        self.assertEqual(diag['optical_depths'].shape,(3,4))
        flux=evaluate_fluxes([M,S,P],p,D)
        np.testing.assert_allclose(flux['I'][:,0],light)
        np.testing.assert_allclose(flux['N'][:,0],N)
        np.testing.assert_allclose(flux['net_rate'][:,0],per_capita(e.biomass,p),atol=1e-12)
        np.testing.assert_allclose(flux['atten_detritus'],0.)

    def test_small_positive_tau_converges_to_baseline(self):
        p=Parameters(N_wc=100.,alpha_G=1.)
        old=next(e for e in solve_equilibria(p) if e.community=='MSP')
        new=next(e for e in solve_equilibria(replace(p,tau_D=1e-5)) if e.community=='MSP')
        np.testing.assert_allclose(new.biomass[:3],old.biomass,atol=2e-3,rtol=3e-4)
        self.assertEqual(new.stability.classification,old.stability.classification)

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
        # The old 454.193-day benchmark included shading by D. Use a
        # small positive turnover with the new optical equations and verify
        # the existence, approximate period and transverse stability instead.
        p=Parameters(tau_D=.01,N_wc=80.)
        cycles=find_cycles(p,solve_equilibria(p))
        self.assertEqual(len(cycles),1)
        self.assertAlmostEqual(cycles[0]['period'],455.5,delta=5.)
        multipliers=sorted(abs(complex(*v)) for v in cycles[0]['floquet'])
        self.assertAlmostEqual(multipliers[-1],1.,delta=2e-4)
        self.assertLess(multipliers[-2],1.-2e-4)
