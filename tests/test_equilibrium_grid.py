import unittest
from scripts.equilibrium_grid_runner import classify_result
from model.equilibrium_grid_config import parse_grid,job_schema

class GridTests(unittest.TestCase):
    def test_signatures(self):
        self.assertEqual(classify_result('ok',2,0,[{'community':'MSP'},{'community':'MSP'}]),('MSP+MSP','bistable'))
        self.assertEqual(classify_result('ok',1,0,[{'community':'S'}]),('S','monostable'))
        self.assertEqual(classify_result('ok',0,0,[]),('∅','no_stable_found'))
        self.assertEqual(classify_result('ok',2,1,[{'community':'S'},{'community':'M'}]),('?','marginal'))
        self.assertEqual(classify_result('error',0,0,[]),('?','error'))
    def test_schema(self):
        s=job_schema(); self.assertNotIn('cycle_strategy',s); self.assertNotIn('max_steps',s)
        _,depths,axes,v=parse_grid({'x_resolution':5,'y_resolution':7,'workers':'4'})
        self.assertEqual((axes[0].resolution,axes[1].resolution),(5,7))
        self.assertEqual(depths,(4.,)); self.assertEqual(v['workers'],'4')
        with self.assertRaises(ValueError): parse_grid({'y_parameter':'N_wc'})
if __name__=='__main__': unittest.main()
