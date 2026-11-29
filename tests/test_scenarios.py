import unittest
import numpy as np
from model.shared_eqn import Parameters, per_capita
from model.scenario_config import parse_scenario
from scripts.scenario_runner import run_scenario


def action(target,operation,value,**kwargs):
    return dict(name=target,target=target,operation=operation,value=value,mode='absolute',trigger='time',day=5.,shape='instant',ramp_days=10.,fate='recycle',**{}) | kwargs


class ScenarioTests(unittest.TestCase):
    def test_replant_from_zero_and_harvest(self):
        p=Parameters(N_wc=100.8,H=4.)
        actions=[action('S','add',20.),action('M','remove',50.,mode='relative',fate='export',day=10.)]
        t,y,ps,sides,events=run_scenario(p,[20,0,5],20.,21,actions)
        a=[i for i,s in enumerate(sides) if s=='after_action'];b=[i for i,s in enumerate(sides) if s=='before_action']
        self.assertEqual(len(a),2);self.assertEqual(y[1,b[0]],0.);self.assertAlmostEqual(y[1,a[0]],20.)
        self.assertAlmostEqual(y[0,a[1]],.5*y[0,b[1]])
        self.assertAlmostEqual(y[3,a[1]],y[3,b[1]])
        np.testing.assert_allclose(y[0]+y[2]+y[3],[q.N_wc for q in ps]);self.assertTrue(np.all(np.diff(t)>=0))
        self.assertEqual([e['status'] for e in events],['completed','completed'])

    def test_linear_parameter_ramp(self):
        p=Parameters();a=action('g_P','increase',50.,mode='relative',shape='linear',ramp_days=10.)
        t,y,ps,sides,events=run_scenario(p,[1,1,1],20.,21,[a]);g=np.array([q.g_P for q in ps])
        self.assertAlmostEqual(g[-1],.6);self.assertTrue(np.all(np.diff(g)>=-1e-12))
        self.assertAlmostEqual(g[np.where(t<=5.)[0][-1]],.4)
        self.assertAlmostEqual(g[np.where(t<=10.)[0][-1]],.5,places=10)
        self.assertAlmostEqual(events[0]['applied_change'],.2)
        np.testing.assert_allclose(y[0]+y[2]+y[3],p.N_wc)

    def test_equilibrium_trigger_and_untriggered(self):
        p=Parameters(I_0=0.)
        a=action('S','add',20.,trigger='equilibrium')
        t,y,ps,sides,events=run_scenario(p,[0,0,0],300.,31,[a])
        self.assertEqual(events[0]['start_day'],250.);self.assertEqual(events[0]['status'],'completed')
        t,y,ps,sides,events=run_scenario(p,[0,0,0],100.,11,[a])
        self.assertEqual(events[0]['status'],'not_triggered');self.assertTrue(np.all(y[:3]==0.))

    def test_nitrogen_reduction_rejects_nonphysical_inventory(self):
        with self.assertRaisesRegex(ValueError,'negative'):
            run_scenario(Parameters(N_wc=20.),[10,0,5],10.,11,[action('N_wc','set',0.,day=0.)])

    def test_config_disabled_and_validation(self):
        self.assertEqual(parse_scenario(dict(scenario_enabled=False)),[])
        with self.assertRaises(ValueError):parse_scenario(dict(scenario_enabled=True,scenario_actions=[],duration=10))
        with self.assertRaises(ValueError):parse_scenario(dict(scenario_enabled=True,scenario_actions=[action('H','increase',1)],duration=10))
        self.assertEqual(parse_scenario(dict(scenario_enabled=True,scenario_actions=[action('S','add',20)],duration=10))[0]['target'],'S')

if __name__=='__main__':unittest.main()
