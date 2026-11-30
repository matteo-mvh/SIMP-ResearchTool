"""Non-native smoke tests; these do not replace scientific benchmarks."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase, mock
import json
import sys
import types
import numpy as np
from model.stable_attractors_2d import initial_locations, refinement_locations, analyze_stable_attractors_2d


class Stable2DTests(TestCase):
    def setUp(self):
        self.axes = [SimpleNamespace(resolution=100, physical=lambda u: u)]*2

    def test_coarse_coverage_and_hopf_offsets(self):
        data={'curves':[[dict(kind='hopf',community='MSP',u=.5,v=.2),
                         dict(kind='hopf',community='MSP',u=.5,v=.8)]]}
        points,deferred=initial_locations(data,self.axes,3,20)
        self.assertEqual(len(points),len(set(points)))
        self.assertTrue({(u,v) for u in (0.,.5,1.) for v in (0.,.5,1.)}.issubset(points))
        self.assertTrue(any(u<.5 and v not in (0,.5,1) for u,v in points))
        self.assertTrue(any(u>.5 and v not in (0,.5,1) for u,v in points))
        self.assertLessEqual(len(points),20)

    def test_refine_only_evidence(self):
        row=dict(uv=[.5,.5],stable_cycle_found=False,oscillatory_instability=False,
                 weak_oscillatory_damping=False,analytical_exclusion='')
        self.assertEqual(refinement_locations([row],3,0),[])
        row['weak_oscillatory_damping']=True
        self.assertEqual(len(refinement_locations([row],3,0)),4)
        row['analytical_exclusion']='negative upper bound'
        self.assertEqual(refinement_locations([row],3,0),[])

    def test_budget_and_verified_output(self):
        # Stub the expensive external solver calls; run the actual scheduler and exporter.
        from model import stable_attractors_2d as module
        eq=SimpleNamespace(community='MSP',biomass=(1,1,1),
            stability=SimpleNamespace(classification='stable',eigenvalues=[-.001+1j]))
        shared=types.ModuleType('model.shared_eqn');shared.solve_equilibria=lambda p:[eq]
        native=types.ModuleType('model.periodic_orbits');native.orbit_exclusion=lambda p:None
        runner=types.ModuleType('scripts.continuation_runner')
        runner.parameters_at=lambda base,axes,uv:SimpleNamespace(uv=uv)
        calls=[]
        def search(p,u,e,w,**kw):
            calls.append(p.uv);kw['record_attempt']({'kind':'manual','seconds':.01})
            if p.uv==(.5,.5):
                return dict(row=dict(status='verified_periodic',community='MSP',stability='stable',period=10),
                            seed=dict(log_state=[0,0,0],period=10))
            return None
        runner.search_location=search
        runner.write_json=lambda path,payload:path.write_text(json.dumps(payload,allow_nan=False))
        runner.write_csv=lambda path,rows:path.write_text(str(rows))
        with TemporaryDirectory() as folder, mock.patch.dict(sys.modules,{
                'model.shared_eqn':shared,'model.periodic_orbits':native,
                'scripts.continuation_runner':runner}), mock.patch.object(module,'hopf_guesses',return_value=[]):
            data={}; rows=analyze_stable_attractors_2d(data,SimpleNamespace(H=4),self.axes,
                dict(cycle_grid=3,cycle_budget=11,cycle_refinement=2),lambda _:None,folder)
            self.assertEqual(len(calls),11);self.assertEqual(len(set(calls)),11)
            self.assertEqual(len(rows),11);self.assertEqual(len(data['oscillations']),1)
            self.assertTrue(data['oscillations'][0]['coexistence_eq_and_cycle'])
            payload=json.loads((Path(folder)/'periodic_H4.json').read_text())
            self.assertEqual(payload['status'],'completed_with_unresolved_searches')
            self.assertTrue(payload['coverage']['limit_reached'])
            self.assertEqual(payload['coverage']['verified_periodic_locations'],1)
            self.assertEqual(payload['branches'],[])
