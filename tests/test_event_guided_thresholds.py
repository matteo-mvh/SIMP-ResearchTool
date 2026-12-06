"""Regression tests for the event-guided installer (real API + synthetic profiles)."""
import unittest
from unittest.mock import patch
from dataclasses import asdict
import numpy as np
from model.shared_eqn import Parameters,get_model,get_persistence_thresholds
from model.seagrass_config import parse
from scripts.seagrass_runner import evaluate_task

class EventGuidedTests(unittest.TestCase):
    def task(self,**kw):
        return dict(base={**asdict(Parameters()),'n_layers':1,'K_z':1e-4},key='g_M',xs=np.linspace(0,.1,25).tolist(),mode='Fast',minimum=1e-6,refine=0,kind='curve',**kw)
    def test_constant_profile_reconstructs(self):
        with patch('scripts.seagrass_runner.evaluate',return_value=dict(invasion=0,persistence=1)) as f:
            r=evaluate_task(0,self.task())[7]
        self.assertEqual(f.call_count,5);self.assertEqual(r['reconstructed_points'],20)
        self.assertTrue(all(m['invasion']==0 and m['persistence']==1 for m in r['coarse']))
        self.assertEqual(r['thresholds']['invasion']['status'],'all_no')
    def test_full_scan_and_unknown_fallback(self):
        for method,unknown in [('Full scan',False),('Event guided',True)]:
            with patch('scripts.seagrass_runner.evaluate',return_value=dict(invasion=None if unknown else 0,persistence=1)) as f:
                r=evaluate_task(0,self.task(threshold_method=method))[7]
            self.assertEqual(f.call_count,25);self.assertEqual(r['reconstructed_points'],0)
    def test_real_mixed_profile_agrees_on_constant_case(self):
        t=self.task();t['base']['N_wc']=20.;t['base']['H']=2.
        a=evaluate_task(0,t)[7];b=evaluate_task(0,dict(t,threshold_method='Full scan'))[7]
        self.assertEqual([(m['invasion'],m['persistence']) for m in a['coarse']],[(m['invasion'],m['persistence']) for m in b['coarse']])
        self.assertLessEqual(a['solves'],b['solves'])
    def test_persistence_event_mixed_and_layered(self):
        # S-only light boundary at positive minimum. Analytic solution for I0.
        for layers in (1,3):
            p=Parameters(N_wc=0.,H=2.);v={**asdict(p),'n_layers':layers,'K_z':1e-4};b=get_model(v)
            seed=next(e for e in b.solve_equilibria(search_mode='fast') if e.community=='S')
            minimum=10.;expected=p.K_I_S*p.m_S/(p.mu_S-p.m_S)*np.exp(p.H*p.kw+p.k_S*minimum)
            r=get_persistence_thresholds(v,'I_0',(20.,p.I_0),seeds=[(p.I_0,'S',seed.biomass)],min_seagrass=minimum)
            self.assertTrue(any(e['event']=='minimum_S' and abs(e['value']-expected)<1e-4 for e in r),r)
    def test_creation_counts(self):
        v=dict(sample_count=2,scan_points=25,focal_axes='{"g_M":[0,0.1],"m_SM":[0,0.0001]}',context_axis='None',ranges='{}',workers=1,map_points=13)
        _,_,settings,_,_,_,estimate=parse('seagrass_interactions',v)
        self.assertEqual(settings['estimated_profiles'],14);self.assertEqual(estimate,70)
        self.assertEqual(settings['map_slices'],5)

if __name__=='__main__':unittest.main()
