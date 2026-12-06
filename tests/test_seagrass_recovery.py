"""Recovery job regression tests: real shared backend + integration smoke tests."""
import csv,json,tempfile,unittest
from pathlib import Path
from dataclasses import replace
from types import SimpleNamespace
import numpy as np
from model.shared_eqn import Parameters
from model.backend import get_backend
from model.seagrass_config import parse,FORMULATIONS,IDS
from model.seagrass_metrics import recovery_metrics,evaluate
from scripts.seagrass_runner import transition_summary,aggregate_threshold,probability,run,evaluate_task

class RecoveryTests(unittest.TestCase):
    def test_face_invasion_uses_resident_not_full_stability(self):
        # S=0 is attracting within the resident face, while S itself invades.
        e=SimpleNamespace(community='MP',biomass=(2.,0.,1.),stability=SimpleNamespace(classification='unstable'))
        s=SimpleNamespace(community='SP',biomass=(0.,4.,1.),stability=SimpleNamespace(classification='stable'))
        b=SimpleNamespace(jacobian=lambda y:np.diag([-1.,.1,-.2]),invasion=lambda y,c:(None,.1,None))
        r=recovery_metrics(b,[e,s]);self.assertEqual((r['invasion'],r['persistence']),(1,1))
        self.assertEqual(r['resident_count'],1)
    def test_mixed_residents_and_certification(self):
        es=[SimpleNamespace(community='MP',biomass=(i,0.,1.),stability=SimpleNamespace(classification='stable')) for i in (1.,2.)]
        b=SimpleNamespace(jacobian=lambda y:np.diag([-1.,-.1,-.2]),invasion=lambda y,c:(None,1.5-y[0],None))
        r=recovery_metrics(b,es);self.assertIsNone(r['invasion']);self.assertTrue(r['mixed_residents'])
        r=recovery_metrics(b,es,certified=True);self.assertIsNone(r['persistence']);self.assertTrue(r['certification_incomplete'])
    def test_grazing_feedback_independent_of_S_free_invasion(self):
        p=Parameters(N_wc=100.,H=2.)
        a=evaluate({**p.__dict__,'g_M':0.},'Fast',1e-6)
        b=evaluate({**p.__dict__,'g_M':.1},'Fast',1e-6)
        self.assertNotIn('error',a);self.assertNotIn('error',b)
        self.assertEqual(a['resident_count'],b['resident_count']);self.assertEqual(a['invasion'],b['invasion'])
        if a['lambda_min'] is not None:self.assertAlmostEqual(a['lambda_min'],b['lambda_min'],places=6)
    def test_layered_metrics_match_direct_stability(self):
        p=Parameters(N_wc=50.,H=2.);b=get_backend(p,3,1e-4);roots=b.solve_equilibria(grid_points=257,search_mode='fast')
        r=recovery_metrics(b,roots);self.assertEqual(r['persistence']==1,any('S' in e.community and e.stability.classification=='stable' and e.biomass[1]>=1e-6 for e in roots))
    def test_thresholds_and_probability(self):
        xs=[0,1,2,3]; f=lambda lo,hi,a,b,m:(lo,hi)
        d=lambda flags:transition_summary(xs,[{'invasion':x} for x in flags],'invasion',f)
        self.assertEqual(d([1,0,1,0])['status'],'multiple')
        self.assertEqual(d([1,None,0,0])['status'],'unresolved')
        self.assertEqual(d([1,1,1,1])['status'],'all_yes')
        self.assertEqual(d([0,0,0,0])['status'],'all_no')
        a=aggregate_threshold([{'invasion':d(x)} for x in ([1,1,0,0],[1,1,1,1],[1,None,0,0])],'invasion',-1)
        self.assertEqual((a['median'],a['n_single'],a['n_total'],a['n_all_yes'],a['n_unresolved']),(1.5,1,3,1,1))
        lo,hi=probability([[1,0],[0,np.nan],[np.nan,1]])
        np.testing.assert_allclose(lo,[1/3,1/3]);np.testing.assert_allclose(hi,[2/3,2/3])
    def test_config_and_discovery(self):
        from app.core.discovery import discover
        d=discover();self.assertTrue(set(IDS+('seagrass_restoration',))<=set(d))
        for k in IDS:self.assertEqual(d[k].form,'seagrass_recovery')
        *_,n=parse('seagrass_environment',dict(sample_count=2,scan_points=3,focal_axes='{"H":[1,2]}',context_axis='H',context_values='1,2',ranges='{}',workers=1));self.assertEqual(n,6)
        with self.assertRaises(ValueError):parse('seagrass_environment',dict(focal_axes='{"K_z":[0.000001,0.001]}'))
    def test_comparison_grid_and_fixed_environment(self):
        from model.seagrass_config import ENV,context_grid
        self.assertEqual(context_grid('2','8','.5'),[2+i*.5 for i in range(13)])
        self.assertEqual(context_grid('.1','.3','.1'),[.1,.2,.3])
        self.assertEqual(context_grid('4','4','1'),[4.])
        for args in [('0','10','0'),('0','1','.3'),('0','30','1'),('8','2','1'),('nan','8','1')]:
            with self.assertRaises(ValueError):context_grid(*args)
        base=dict(sample_count=2,scan_points=3,focal_axes='{"N_wc":[1,1000]}',context_axis='H',context_values='2, 4, 6, 8',ranges='{}',workers=1)
        _,r,_,_,contexts,_,total=parse('seagrass_environment',base)
        self.assertEqual(contexts,[2.,4.,6.,8.]);self.assertEqual(total,24);self.assertFalse(set(r)&set(ENV))
        for kind in IDS:
            values=dict(base,focal_axes='{"g_M":[0,0.1],"m_SM":[0,0.0001]}' if kind=='seagrass_interactions' else base['focal_axes'])
            for key in ENV:
                with self.assertRaisesRegex(ValueError,'Environmental variables cannot be background sampled'):
                    parse(kind,dict(values,ranges=json.dumps({key:[.1,1.]})))
        with self.assertRaisesRegex(ValueError,'multiple layers'):
            parse('seagrass_environment',dict(base,context_axis='K_z',context_values='0.0001,0.0002',n_layers=1))
        *_,contexts,forms,total=parse('seagrass_environment',dict(base,context_axis='K_z',context_values='0.0001,0.0002',n_layers=3))
        self.assertEqual(contexts,[.0001,.0002]);self.assertEqual(total,12)

    def test_three_jobs_export_paired_figures(self):
        from app.core.control import RunContext
        cases={'seagrass_environment':{'focal_axes':'{"N_wc":[10,30]}'},'seagrass_interactions':{'focal_axes':'{"g_M":[0,0.1],"m_SM":[0,0.0001]}','map_points':3},'seagrass_grazing':{'focal_axes':'{"N_wc":[10,30]}','formulations':json.dumps(list(FORMULATIONS)[:2])}}
        with tempfile.TemporaryDirectory() as tmp:
            for k,extra in cases.items():
                f=Path(tmp)/k;v=dict(sample_count=2,scan_points=3,refine_steps=0,context_axis='None',ranges='{}',workers=1,**extra)
                run(k,v,RunContext(f,k,v))
                for name in ('point_metrics.csv','threshold_brackets.csv','probability_bounds.csv','summary.json','background_samples.csv','joint_outcomes.csv'):self.assertTrue((f/name).is_file(),name)
                if k=='seagrass_interactions':
                    self.assertEqual({p.stem for p in (f/'figures').glob('*.png')},{'robustness_fixed_conditions','robustness_all_conditions','grazing_profiles_max_m_SM'})
                    self.assertEqual(json.loads((f/'summary.json').read_text())['threshold_profiles'],6)
                    self.assertEqual(json.loads((f/'summary.json').read_text())['actual_solves'],18)
                    self.assertFalse((f/'threshold_summary.csv').exists())
                else:
                    for name in ('threshold_summary.csv','paired_thresholds.csv','paired_hysteresis_summary.csv'):self.assertTrue((f/name).is_file(),name)
                    for pattern in ('threshold_*.pdf','probability_*.png','paired_width_*.png','paired_scatter_*.png','joint_bistability_*.png'):self.assertTrue(list((f/'figures').glob(pattern)),pattern)
                with (f/'point_metrics.csv').open() as stream:rows=list(csv.DictReader(stream))
                self.assertTrue(rows);self.assertIn('invasion',rows[0]);self.assertIn('persistence',rows[0]);self.assertFalse(any(r['error'] for r in rows))
                if k=='seagrass_grazing':self.assertEqual({r['formulation'] for r in rows},set(list(FORMULATIONS)[:2]))
    def test_persistent_worker_dispatch(self):
        from scripts.sensitivity_runner import run_parallel
        task=dict(base={**Parameters().__dict__,'n_layers':1,'K_z':1e-4},key='N_wc',xs=[10.,20.,30.],mode='Fast',minimum=1e-6,refine=0,kind='curve')
        expected=evaluate_task(0,task)[7];rows=[]
        run_parallel(iter([[(0,task)]]),{'recovery':True},1,rows.extend,lambda:None)
        self.assertEqual(rows[0][7],expected)

if __name__=='__main__':unittest.main()
