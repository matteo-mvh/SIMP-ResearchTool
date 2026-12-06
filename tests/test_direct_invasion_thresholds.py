"""Direct invasion candidates: shared equations, backend dispatch, runner fallback."""
import unittest
from dataclasses import asdict, replace
import numpy as np
from model.shared_eqn import (Parameters, get_model, get_invasion_thresholds,
    get_invasion_rates, get_invasion_face_eigenvalues, seagrass_required_light,
    seagrass_loss, resource_expressions, light_factor, nutrient_factor, phyto_loss)
from model.seagrass_metrics import evaluate
from scripts.seagrass_runner import evaluate_task


class DirectInvasionTests(unittest.TestCase):
    def verify(self,p,key,event):
        v=asdict(p) if isinstance(p,Parameters) else dict(p)
        v[key]=event['value'];b=get_model(v);y=event['state']
        self.assertTrue(b.physical(y));self.assertLess(np.max(np.abs(b.rhs(0.,y))),1e-7)
        self.assertLess(abs(get_invasion_rates(b,y)['S']),1e-8)
        self.assertAlmostEqual(event['face_max'],max(get_invasion_face_eigenvalues(b,y).real),places=8)

    def test_mixed_P_and_DON(self):
        p=Parameters(mu_M=0.,H=4.,tau_D=0.,k_D=0.)
        events=[]
        for tau,kD in [(0.,0.),(10.,0.),(10.,.01)]:
            q=replace(p,tau_D=tau,k_D=kD)
            e=next(e for e in get_invasion_thresholds(q,bounds=(0,2000)) if e['community']=='P')
            self.verify(q,'N_wc',e);self.assertLess(e['face_max'],0);events.append(e)
        self.assertAlmostEqual(events[0]['state'][2],events[1]['state'][2],places=8)
        self.assertGreater(events[1]['value'],events[0]['value'])
        self.assertLess(events[2]['state'][2],events[1]['state'][2])

    def test_mixed_M(self):
        p=Parameters(mu_P=0.)
        e=next(e for e in get_invasion_thresholds(p,bounds=(0,2000)) if e['community']=='M')
        self.verify(p,'N_wc',e);self.assertLess(e['face_max'],0)
        for side,expected in [(.99,1),(1.01,0)]:
            self.assertEqual(evaluate({**asdict(p),'N_wc':side*e['value']},'Fast',1e-6)['invasion'],expected)

    def test_constructed_MP(self):
        # Construct a known neutral mixed state with both resident rates zero.
        p=Parameters();M,P,N=100.,5.,2.
        I0=seagrass_required_light(seagrass_loss(M,p),p)*np.exp(p.H*(p.kw+p.k_P*P)+p.k_M*M)
        p=replace(p,I_0=I0)
        I,_=resource_expressions(M,0.,P,p,np.exp)
        p=replace(p,mu_M=p.m_M/(light_factor(I[0],p.K_I_M)*nutrient_factor(N,p.K_N_M)),
            mu_P=phyto_loss(P,p)/(light_factor(I[2],p.K_I_P)*nutrient_factor(N,p.K_N_P)))
        expected=M+p.H*(P+N)
        events=get_invasion_thresholds(p,bounds=(0,1000))
        e=min((e for e in events if e['community']=='MP'),key=lambda e:abs(e['value']-expected))
        self.assertAlmostEqual(e['value'],expected,places=5);self.verify(p,'N_wc',e)

    def test_interference_mixed_and_layered(self):
        for n in (1,3):
            p={**asdict(Parameters(mu_P=0.,N_wc=100.,H=2.)), 'n_layers':n,'K_z':1e-4}
            e=next(e for e in get_invasion_thresholds(p,'m_SM',(0,.01)) if e['community']=='M')
            self.verify(p,'m_SM',e);self.assertLess(e['face_max'],0)
            self.assertEqual(get_invasion_thresholds(p,'g_M',(0,.2)),())

    def test_layered_nitrogen_event(self):
        p={**asdict(Parameters(mu_M=0.,H=2.)), 'n_layers':3,'K_z':1e-4}
        e=next(e for e in get_invasion_thresholds(p,'N_wc',(1,200)) if e['community']=='P')
        self.verify(p,'N_wc',e)
        self.assertEqual(e['method'],'branch_event')

    def test_runner_uses_direct_bracket(self):
        p=Parameters(mu_P=0.)
        e=next(e for e in get_invasion_thresholds(p,bounds=(0,2000)) if e['community']=='M')
        x=e['value'];task=dict(base=asdict(p),key='N_wc',xs=[.8*x,1.2*x],mode='Fast',minimum=1e-6,refine=5,kind='curve')
        payload=evaluate_task(0,task)[7]
        self.assertEqual(payload['direct_invasion_brackets'],1)
        t=payload['thresholds']['invasion']['transitions'][0]
        self.assertEqual(t['direction'],-1);self.assertLess(t['lo'],x);self.assertGreater(t['hi'],x)
        self.assertAlmostEqual((t['lo']+t['hi'])/2,x,places=6)
        self.assertIn('persistence',payload['thresholds'])

    def test_invalid_or_invariant(self):
        with self.assertRaises(ValueError):get_invasion_thresholds(Parameters(),bounds=(10,1))
        self.assertEqual(get_invasion_thresholds(Parameters(),'k_S',(0,.1)),())

if __name__=='__main__':unittest.main()
