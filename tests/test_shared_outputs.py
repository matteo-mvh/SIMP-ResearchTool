"""Cross-check reductions against the unreduced dynamical equations."""
import unittest
from dataclasses import replace
from itertools import product

import numpy as np
from scipy.optimize import linear_sum_assignment, root
from model import shared_eqn as eq
from model.backend import LayerSettings
from model.layered import LayeredBackend
from model.resource_inspection import light_diagnostics
from scripts.continuation_fluxes import evaluate_fluxes


def spectrum_equal(actual, expected):
    assert len(actual)==len(expected)
    i,j=linear_sum_assignment(abs(actual[:,None]-expected[None,:]))
    np.testing.assert_allclose(actual[i],expected[j],rtol=3e-8,atol=2e-8)


class SharedOutputs(unittest.TestCase):
    def test_spectrum_and_analytic_jacobian(self):
        for L,tau,shade,feedback in product((1,4),(0.,5.),(0.,.04),(0.,.05)):
            b=eq.get_model(dict(n_layers=L,tau_D=tau,k_D=shade,g_M=feedback,N_wc=120.))
            for M,S,phy in product((0.,11.),(0.,31.),(0.,1.)):
                P=np.linspace(.8,2.,L)*phy
                D=np.linspace(.3,.8,L)*bool(tau)
                N=(120.-M)/4-P-D
                y=b.pack(M,S,P,D,N) if L>1 else np.r_[M,S,P,D if tau else []]
                J=b.jacobian(y)
                h=1e-5
                numeric=np.column_stack([(b.rhs(0,y+h*v)-b.rhs(0,y-h*v))/(2*h) for v in np.eye(b.n)])
                np.testing.assert_allclose(J,numeric,atol=2e-8,rtol=1e-6)
                spectrum_equal(eq.get_eigenvalues(b,y),np.linalg.eigvals(J))
                ids=np.r_[[M!=0,S!=0],np.full(L,phy!=0),np.ones(b.n-2-L,bool)]
                spectrum_equal(eq.get_eigenvalues(b,y,resident_only=True),np.linalg.eigvals(J[np.ix_(ids,ids)]))

    def test_three_grazing_laws_shaded_profile_derivative(self):
        for gamma,beta,alpha in ((0,1,0.),(1,1,.4),(1,2,1.)):
            b=eq.get_model(dict(n_layers=4,N_wc=160.,tau_D=3.,k_D=.02,gamma=gamma,beta=beta,alpha_G=alpha))
            z=np.r_[np.log([1.2,1.15,1.1,1.05]),.25]
            self.assertGreater(b.reconstruct(40.,np.exp(z[:4]),True)[0],0.)
            f=lambda v:b.profile_residual(v,True,True)
            J=b.profile_residual(z,True,True,True)
            h=1e-6
            P=np.exp(z[:4]); M=.25*b.p.N_wc
            S,D,N=b.reconstruct(M,P,True)
            budget=eq.get_light_budget(b,b.pack(M,S,P,D,N))
            ip,im,iss=b.light(M,S,P,D)
            np.testing.assert_allclose(budget['irradiance'],np.r_[im,iss,ip])
            depth=b.h*b.p.k_D*D
            np.testing.assert_allclose(budget['detritus'],np.r_[depth.sum(),depth.sum(),np.cumsum(depth)-depth/2])
            np.testing.assert_allclose(J,np.column_stack([(f(z+h*v)-f(z-h*v))/(2*h) for v in np.eye(5)]),
                                       rtol=2e-6,atol=2e-7)

    def test_single_volume_reference_and_optical_diagnostics(self):
        p=eq.Parameters(tau_D=3.,k_D=.04,N_wc=140.)
        y=np.array([17.,52.,2.,3.])
        volume=LayeredBackend(p,LayerSettings())
        np.testing.assert_allclose(eq.rhs(0.,y,p),volume.rhs(0.,y),atol=1e-14)
        np.testing.assert_allclose(eq.jacobian(y,p),volume.jacobian(y),atol=1e-14)
        unshaded=eq.resources(y,replace(p,k_D=0.))[0]
        optical=p.H*p.k_D*y[3]*np.array([1.,1.,.5])
        d=light_diagnostics(y,p)
        np.testing.assert_allclose(d['light']/unshaded,np.exp(-optical))
        np.testing.assert_allclose(d['optical_depths'][:,-1],optical)
        np.testing.assert_allclose(evaluate_fluxes(y[:3],p,y[3])['atten_detritus'][:,0],optical)

    def test_branch_reconstruction_and_full_budget(self):
        for L,tau,shade,kM,gM in ((1,0.,.1,.002,.05),(1,4.,0.,.002,.05),(1,4.,0.,0.,.05),
                                   (1,4.,.005,.002,.05),(3,4.,.005,.002,.05),(3,4.,.005,.002,0.)):
            b=eq.get_model(dict(n_layers=L,N_wc=90.,tau_D=tau,k_D=shade,k_M=kM,g_M=gM))
            roots=eq.get_equilibria(b,grid_points=65,refinement_levels=1)
            for e in roots:
                y=e.vectors.state
                for explicit in (True,False):
                    x=eq.get_branch_coordinates(b,e.community,y,explicit_macro=explicit)
                    r,state=eq.get_branch_residual(b,e.community,x,explicit_macro=explicit)
                    self.assertEqual(len(x),len(r))
                    np.testing.assert_allclose(r,0.,atol=1e-8)
                    np.testing.assert_allclose(state,y,atol=1e-7)
                np.testing.assert_allclose(b.rhs(0.,y),0.,atol=1e-8)
                self.assertAlmostEqual(e.vectors.areal[[0,2,3,4]].sum(),90.)
                self.assertEqual(len(e.vectors.layered),2+3*L)
                results=eq.get_persistence(b,y)
                self.assertEqual(results['full'].classification,e.stability.classification)
                for c,d in results['invasion'].items():
                    self.assertAlmostEqual(eq.get_event_residual(b,e.community,x,'invasion:'+c,
                                           explicit_macro=False)[-1],d)

    def test_shaded_roots_against_four_independent_equations(self):
        p=eq.Parameters(N_wc=85.,tau_D=2.,k_D=.003)
        roots=eq.get_equilibria(p)
        seen=set()
        rng=np.random.default_rng(42)
        for face in ('MP','MS','SP','MSP'):
            ids=[i for i,c in enumerate('MSP') if c in face]+[3]
            def field(q):
                if not np.isfinite(q).all(): return np.full(len(q),1e20)
                y=np.zeros(4); y[ids]=q
                return np.r_[eq.per_capita(y,p)[ids[:-1]],eq.rhs(0.,y,p)[3]]
            for _ in range(25):
                initial=rng.uniform(.1,.8,4)*[p.N_wc,125.,p.N_wc/p.H,3.]
                with np.errstate(over='ignore',invalid='ignore',divide='ignore'):
                    sol=root(field,initial[ids])
                if not sol.success or min(sol.x)<1e-5 or max(abs(field(sol.x)))>1e-8: continue
                y=np.zeros(4); y[ids]=sol.x
                if eq.resources(y,p)[1]<0.: continue
                seen.add(face)
                self.assertTrue(any(e.community==face and np.allclose(e.vectors.state,y,atol=1e-5) for e in roots))
        self.assertIn('MSP',seen)

    def test_parameter_only_call_and_archived_orbit(self):
        p=eq.Parameters(N_wc=70.767707888)
        for a,b in zip(eq.get_eigenvalues(p),eq.get_equilibria(p),strict=True):
            spectrum_equal(a,np.asarray(b.stability.eigenvalues))
        y=np.exp([3.904698865827917,4.419605090050801,1.5476656355432141])
        values=eq.get_floquet_multipliers(p,y,457.2363557822668)
        self.assertEqual(len(values),3)
        self.assertLess(min(abs(values-1.)),1e-5)
        self.assertIsNone(eq.get_orbit_exclusion(p,'MSP'))
        self.assertIsNotNone(eq.get_orbit_exclusion(p,'MP'))
        self.assertIsNone(eq.get_orbit_exclusion(replace(p,tau_D=3.),'MP'))
        self.assertIsNone(eq.get_orbit_exclusion(dict(n_layers=3),'MP'))
