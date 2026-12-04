"""Surface reduction checks; run against the installed repository."""
import unittest
from dataclasses import replace
import numpy as np
from model.backend import get_backend
from model.shared_eqn import Parameters, surface_residual, unique_phyto_profile, equilibrium_search_mode
from model.equilibrium_certificate import audit_surface, I, A

class SurfaceEquilibriumTests(unittest.TestCase):
    def test_mode_aliases(self):
        self.assertEqual([equilibrium_search_mode(x) for x in ('Standard','High','Certified')],['fast','thorough','certified'])
    def test_no_don_scalar_profile(self):
        p=Parameters(N_wc=80,H=4,alpha_G=1)
        b=get_backend(p,3,1e-3)
        for M in (0.,10.,30.):
            P=unique_phyto_profile(b,M)
            self.assertGreater(min(P),0)
            N=(p.N_wc-M)/p.H-P
            _,_,GP=b.rates(M,0.,P,N)
            from model.shared_eqn import phyto_loss
            np.testing.assert_allclose(P*(GP-phyto_loss(P,p))+b.A@P,0,atol=2e-8)
            residual,Q,D,NN,S=surface_residual(b,M,P[0],with_M=False)
            np.testing.assert_allclose(Q,P,rtol=1e-7,atol=1e-8)
            self.assertLess(abs(residual[0]),1e-7)
    def test_don_surface_equivalence(self):
        p=Parameters(N_wc=80,H=4,alpha_G=1,tau_D=4,k_D=.002)
        b=get_backend(p,3,1e-3)
        roots=b.solve_equilibria(search_mode='legacy',grid_points=33,refinement_levels=0)
        e=next(e for e in roots if e.community=='P')
        M,S,P,D,N=b.unpack(e.biomass)
        r,Q,E,NN,SS=surface_residual(b,M,P[0],D[0],with_M=False)
        np.testing.assert_allclose(Q,P,rtol=1e-6,atol=1e-7)
        np.testing.assert_allclose(E,D,rtol=1e-6,atol=1e-7)
        np.testing.assert_allclose(r,0,atol=1e-6)
        # Also audit bottom recycling on any discovered M-resident root.
        for e in roots:
            if 'M' not in e.community or 'P' not in e.community:continue
            M,S,P,D,N=b.unpack(e.biomass)
            r,Q,E,NN,SS=surface_residual(b,M,P[0],D[0],with_M=True,with_S='S' in e.community)
            np.testing.assert_allclose(r,0,atol=2e-6)
    def test_fast_roots_are_physical(self):
        p=Parameters(N_wc=80,H=4,alpha_G=1)
        b=get_backend(p,3,1e-3)
        roots=b.solve_equilibria(search_mode='fast',grid_points=33,refinement_levels=0)
        self.assertTrue(any(e.community=='P' for e in roots))
        for e in roots:
            self.assertTrue(b.physical(e.biomass))
            self.assertLessEqual(np.max(abs(b.rhs(0,e.biomass))),1e-8)
            t=b.totals(e.biomass)
            self.assertAlmostEqual(sum(t[k] for k in ('M','P_area','D_area','N_area')),p.N_wc,places=7)
    def test_weak_mixing_profile_fallback(self):
        b=get_backend(Parameters(N_wc=80,H=4,alpha_G=1),10,1e-6)
        P=unique_phyto_profile(b,10.)
        self.assertGreater(min(P),0.)
        self.assertLess(np.max(abs(b.rhs(0,b.pack(10.,0.,P,np.zeros(10),(80-10)/4-P))[b.P])),1e-8)
    def test_certification_dark_and_budget(self):
        b=get_backend(Parameters(I_0=0,tau_D=4),3,1e-4)
        r=b.solve_equilibria(search_mode='certified',grid_points=33,refinement_levels=0)
        self.assertEqual([e.community for e in r],['0'])
        self.assertTrue(r.certification['complete'])
        b=get_backend(Parameters(N_wc=80,alpha_G=1),3,1e-3)
        r=b.solve_equilibria(search_mode='legacy',grid_points=33,refinement_levels=0)
        self.assertFalse(audit_surface(b,r,max_boxes=0)['complete'])
    def test_certification_positive_p_root(self):
        p=Parameters(N_wc=20,mu_M=0,mu_S=0,kw=0,k_P=0,g_P=.05,alpha_G=0)
        b=get_backend(p,2,1e-3)
        r=b.solve_equilibria(search_mode='certified',grid_points=33,refinement_levels=0)
        self.assertTrue(r.certification['complete'])
        self.assertEqual(set(e.community for e in r),{'0','P'})
    def test_interval_enclosures(self):
        x=I(.1,.2); self.assertLessEqual(float((x*x).l),.01+1e-16)
        self.assertGreaterEqual(float((x*x).h),.04-1e-16)
        a=A(x,[I(1)]); y=(a*a).exp()
        self.assertLessEqual(float(y.g[0].l),.2*np.exp(.01)+1e-15)
        self.assertGreaterEqual(float(y.g[0].h),.4*np.exp(.04)-1e-15)

if __name__=='__main__':unittest.main()
