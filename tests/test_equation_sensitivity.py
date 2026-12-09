"""Equation-comparison tests; never change the original model."""
import unittest
from dataclasses import replace,asdict
from types import SimpleNamespace
from model.shared_eqn import Parameters,solve_equilibria
from model.equation_sensitivity_config import parse_job,make_variants
from scripts.equation_sensitivity_runner import assess,evaluate,intervals

class EquationSensitivityTests(unittest.TestCase):
    def test_variants(self):
        p=replace(Parameters(),gamma=1,beta=2); variants=make_variants(p);self.assertEqual(len(variants),3)
        self.assertEqual(variants[0][1],p)
        for _,v in variants:
            self.assertEqual({k:x for k,x in asdict(v).items() if k not in ('gamma','beta')},{k:x for k,x in asdict(p).items() if k not in ('gamma','beta')})
        self.assertGreater(len(make_variants(p, ablations=True)), 3)
    def test_same_eelgrass_not_hysteresis(self):
        def e(s,cls='stable'):
            return SimpleNamespace(biomass=(0,s,0),stability=SimpleNamespace(classification=cls))
        self.assertEqual(assess([e(0),e(0)],.001)['status'],'single_S')
        self.assertEqual(assess([e(0),e(10)],.001)['status'],'multiple_S')
        self.assertEqual(assess([e(0),e(10,'nonhyperbolic')],.001)['status'],'unresolved')
        self.assertEqual(assess([e(0,'unstable')],.001)['status'],'unresolved')
    def test_baseline_matches_direct_solver(self):
        for n in (20,80,200):
            p=replace(Parameters(),N_wc=n)
            row,states=evaluate((0,p,'branch',0,0,0,n,None,257,2,.001))
            expected=[e for e in solve_equilibria(p) if e.stability.classification=='stable']
            self.assertEqual(row['stable_count'],len(expected))
            self.assertEqual([s['S'] for s in states],[e.biomass[1] for e in expected])
            self.assertFalse(row['error'])
    def test_intervals(self):
        rows=[dict(i=i,x=i,status=s) for i,s in enumerate(['single_S','multiple_S','multiple_S','unresolved','multiple_S'])]
        a=intervals(rows);self.assertEqual(len(a),2);self.assertEqual(a[0]['sample_span'],1);self.assertEqual(a[0]['right_status'],'unresolved');self.assertEqual(a[1]['right_status'],'scan_limit')
    def test_invalid_axes(self):
        with self.assertRaises(ValueError):parse_job({'x_parameter':'H','y_parameter':'H'})
        with self.assertRaises(ValueError):parse_job({'include_ablations':True,'x_parameter':'g_M'})

if __name__=='__main__':unittest.main()
