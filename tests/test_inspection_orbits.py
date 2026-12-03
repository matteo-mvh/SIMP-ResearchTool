import unittest
from types import SimpleNamespace
from threading import Event
import numpy as np
from model.inspection_orbits import verify_cycle, search_orbits, _integrate, _return_candidate, SearchStopped


class HopfBackend:
    """Shifted normal form, analytic attracting unit-radius orbit, optional invader."""
    def __init__(self,n=3,invader=-.5):
        self.n=n; self.invader=invader
        self.p=SimpleNamespace(N_wc=10.,H=1.,K_G_S=3.,tau_D=0.,I_0=1.)
    def rhs(self,t,y):
        x,z=y[:2]-2.; r=1.-x*x-z*z
        return np.r_[r*x-z,r*z+x,self.invader*y[2:]]
    def jacobian(self,y):
        x,z=y[:2]-2.; j=np.eye(self.n)*self.invader
        j[:2,:2]=[[1-3*x*x-z*z,-1-2*x*z],[1-2*x*z,1-x*x-3*z*z]];return j
    def physical(self,y,tol=1e-8): return bool(np.min(y)>=-tol and np.isfinite(y).all())
    def totals(self,y): return dict(M=y[0],S=y[1],P_area=y[2],N_area=0.,D_area=0.)


class OrbitTests(unittest.TestCase):
    def test_dense_and_sparse_floquet(self):
        for n in (3,7):
            b=HopfBackend(n); y=np.r_[3.,2.,np.zeros(n-2)]
            states,eig,err=verify_cycle(b,y,2*np.pi)
            self.assertLess(err,2e-6)
            self.assertLess(min(abs(eig-1)),1e-5)
            self.assertLess(min(abs(eig-np.exp(-np.pi))),1e-5)
    def test_transverse_invader_rejected(self):
        self.assertIsNone(verify_cycle(HopfBackend(invader=.1),[3.,2.,0.],2*np.pi))
    def test_fixed_point_rejected(self):
        self.assertIsNone(verify_cycle(HopfBackend(),[2.,2.,0.],2*np.pi))
    def test_recurrence(self):
        b=HopfBackend(); sol,scale=_integrate(b,[2.1,2.,0.],80.,None,float('inf'))
        candidate=_return_candidate(b,sol,scale,80.,2*np.pi)
        self.assertIsNotNone(candidate); self.assertAlmostEqual(candidate[1],2*np.pi,places=4)
    def test_search_and_cancel(self):
        b=HopfBackend(); e=SimpleNamespace(community='MS',biomass=(2.,2.,0.),stability=SimpleNamespace(classification='unstable'))
        r=search_orbits(b,[e],wall_seconds=10.)
        self.assertEqual(len(r.orbits),1); self.assertAlmostEqual(r.orbits[0].period,2*np.pi,places=4)
        cancel=Event();cancel.set()
        r=search_orbits(b,[e],cancel=cancel); self.assertEqual(r.status,'cancelled');self.assertEqual(r.attempts,0)
