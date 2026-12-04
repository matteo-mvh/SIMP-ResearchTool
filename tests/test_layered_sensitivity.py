import json
import tempfile
import unittest
from pathlib import Path
from dataclasses import asdict
import numpy as np
from model.shared_eqn import Parameters
from model.backend import get_backend
from model.sensitivity_config import parse_job
from scripts.sensitivity_runner import lhs_file,evaluate,run_parallel
from app.core.storage import Repository
from app.core.discovery import discover

class LayeredSensitivityTests(unittest.TestCase):
    def test_log_lhs_and_matched_biology(self):
        with tempfile.TemporaryDirectory() as tmp:
            r={'kw':[.1,1.],'N_wc':[10,200],'gamma':[0,1],'beta':[1,2]}
            a=np.array(lhs_file(Path(tmp)/'a.npy',40,r,42),copy=True)
            rr={'tau_D':[1.,30.],**r,'K_z':[1e-6,1e-3]}
            b=np.array(lhs_file(Path(tmp)/'b.npy',40,rr,42),copy=True)
            for k in r: np.testing.assert_array_equal(a[:,list(r).index(k)],b[:,list(rr).index(k)])
            np.testing.assert_array_equal(np.sort(np.floor((np.log10(b[:,-1])+6)/3*40)),np.arange(40))
            del a,b

    def test_validation(self):
        with self.assertRaises(ValueError): parse_job({'ranges':'{"K_z":[1e-6,1e-3]}'})
        with self.assertRaises(ValueError): parse_job({'n_layers':3,'ranges':'{"K_z":[0,1e-3]}'})
        p,r,v=parse_job({'n_layers':5,'ranges':'{"K_z":[1e-6,1e-3],"tau_D":[1,30]}'})
        self.assertEqual(v['n_layers'],5)

    def test_layered_metrics_match_backend(self):
        p=Parameters(N_wc=500,H=4,tau_D=20,alpha_G=1)
        vals={**asdict(p),'n_layers':5,'K_z':1e-4}
        row=evaluate(0,vals,257)
        b=get_backend(p,5,1e-4)
        stable=[e for e in b.solve_equilibria() if e.stability.classification=='stable']
        self.assertTrue(stable)
        self.assertEqual(row[5],len(stable))
        for state,e in zip(row[7],stable):
            for k,v in b.totals(e.biomass).items(): self.assertAlmostEqual(state[k],v,places=7)
        self.assertAlmostEqual(sum(row[7][0][k] for k in ('M','P_area','D_area','N_area')),p.N_wc,places=7)
        actual=[]
        run_parallel(iter([[(0,vals)]]),257,1,actual.extend,lambda:None)
        self.assertEqual(actual[0][2:7],list(row[2:7]))

    def test_unresolved_not_negative(self):
        from unittest.mock import patch
        from types import SimpleNamespace
        vals={**asdict(Parameters()),'n_layers':3,'K_z':1e-4}
        with patch('scripts.sensitivity_runner.get_backend',return_value=SimpleNamespace(solve_equilibria=lambda **kw:[])):
            r=evaluate(0,vals,257)
            self.assertEqual(r[2],'marginal');self.assertIsNone(r[3])

    def test_configuration_seed_immediate_and_reusable(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); repo=Repository(root/'jobs.sqlite',root/'runs')
            spec=discover()['sensitivity']
            original=repo.create_job('Layered example',spec,{'n_layers':5,'K_z':1e-4,'random_seed':123,'sample_count':12,'ranges':'{"K_z":[1e-6,1e-3]}'})
            ident=original['id']; key='RUN-'+ident
            seed=repo.get_seed(key);self.assertIsNotNone(seed)
            saved=json.loads(seed['values_json']);self.assertEqual(saved['n_layers'],5)
            repo.rename_seed(key,'Keep name');repo.enqueue([ident]);repo.update_job(ident,status='running')
            child=repo.create_job('Repeat example',spec,{'sample_count':20},seed_id=key)
            pars=json.loads(child['config_json'])['parameters']
            self.assertEqual(pars['random_seed'],123);self.assertEqual(pars['n_layers'],5);self.assertEqual(pars['ranges'],saved['ranges'])
            self.assertEqual(pars['sample_count'],20)
            repo.update_job(ident,status='completed');repo.register_run_seed(ident);repo.register_run_seed(ident)
            self.assertEqual(repo.seed_count(ident),1);self.assertEqual(repo.get_seed(key)['seed_name'],'Keep name')
            self.assertEqual(json.loads(repo.get_seed(key)['metrics_json'])['origin'],'completed_run')
            repo.delete_draft([child['id']]);self.assertIsNone(repo.get_seed('RUN-'+child['id']))
