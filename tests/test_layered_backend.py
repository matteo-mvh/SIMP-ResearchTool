import unittest
from dataclasses import replace
import numpy as np
from scipy.optimize._numdiff import approx_derivative
from model.shared_eqn import Parameters,solve_equilibria,rhs,jacobian
from model.backend import get_backend


class LayeredTests(unittest.TestCase):
    def test_exact_mixed_paths(self):
        for tau in (0.,5.):
            p=replace(Parameters(),tau_D=tau); b=get_backend(p)
            expected=solve_equilibria(p); actual=b.solve_equilibria()
            self.assertEqual(expected,actual)
            for e in actual:
                np.testing.assert_array_equal(b.rhs(0,e.biomass),rhs(0,e.biomass,p))
                np.testing.assert_array_equal(b.jacobian(e.biomass),jacobian(e.biomass,p))

    def test_transport_jacobian_and_inventory(self):
        for tau in (0.,5.):
            p=replace(Parameters(),N_wc=100.,tau_D=tau)
            b=get_backend(p,5,1e-5)
            P=np.linspace(2.,1.,5); D=np.linspace(.3,.8,5) if tau else np.zeros(5)
            N=np.full(5,(p.N_wc-10.)/p.H-P.mean()-D.mean())
            y=b.pack(10.,20.,P,D,N)
            self.assertTrue(b.physical(y))
            np.testing.assert_allclose(b.A.sum(0),0,atol=1e-12)
            np.testing.assert_allclose(b.jacobian(y),approx_derivative(lambda z:b.rhs(0,z),y),rtol=2e-5,atol=2e-7)
            totals=b.totals(y); self.assertAlmostEqual(totals['M']+totals['P_area']+totals['D_area']+totals['N_area'],p.N_wc)
            S,DD,NN=b.reconstruct(10.,P,True)
            z=b.pack(10.,S,P,DD,NN)
            if tau: np.testing.assert_allclose(b.rhs(0,z)[b.D],0,atol=1e-10)
            T=NN+P+DD
            np.testing.assert_allclose(T,(p.N_wc-10.)/p.H,atol=1e-10)

    def test_layered_roots(self):
        for tau in (0.,5.):
            p=replace(Parameters(),N_wc=100.,tau_D=tau)
            b=get_backend(p,3,1e-4)
            roots=b.solve_equilibria(grid_points=33,refinement_levels=1)
            self.assertTrue(any(e.community=='0' for e in roots))
            self.assertTrue(any('P' in e.community for e in roots))
            self.assertTrue(any(e.stability.classification=='stable' for e in roots))
            for e in roots:
                self.assertTrue(b.physical(e.biomass))
                self.assertLessEqual(np.max(abs(b.rhs(0,e.biomass))),1e-8)
                self.assertEqual(len(e.stability.eigenvalues),b.n)

    def test_dark(self):
        b=get_backend(replace(Parameters(),I_0=0.,tau_D=5.),5,1e-4)
        self.assertEqual([e.community for e in b.solve_equilibria(grid_points=17,refinement_levels=0)],['0'])

    def test_inspection(self):
        from dataclasses import asdict
        from app.parameter_inspection import inspect_parameters
        rows=inspect_parameters(dict(asdict(Parameters()),n_layers=3,K_z=1e-4,w_D=0.))
        self.assertTrue(rows)
        self.assertTrue(all(len(e.biomass)==7 for e,_ in rows))

    def test_reduced_jacobian_and_vectorized_macro_scan(self):
        for tau in (0.,5.):
            p=replace(Parameters(),N_wc=100.,tau_D=tau,alpha_G=.5)
            b=get_backend(p,5,1e-4)
            for wm in (False,True):
                for ws in (False,True):
                    for scale in (1.,40.): # includes infeasible trial DIN
                        z=np.log(np.linspace(1.,2.,5)*scale)
                        if wm: z=np.r_[z,.1]
                        np.testing.assert_allclose(b.profile_residual(z,wm,ws,True),
                            approx_derivative(lambda q:b.profile_residual(q,wm,ws),z),rtol=1e-4,atol=1e-6)
            M=np.linspace(0,p.N_wc,71)
            for ws in (False,True):
                expected=[]
                for m in M:
                    S,D,N=b.reconstruct(m,np.zeros(5),ws)
                    GM,_,_=b.rates(m,S,np.zeros(5),N,trial=True)
                    from model.shared_eqn import grazing
                    expected.append(GM-p.m_M-grazing(S,p))
                np.testing.assert_allclose(b.macro_residual_grid(M,ws),expected,atol=1e-12)
