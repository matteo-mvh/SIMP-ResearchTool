"""Regression tests for basin cycle discovery, independent of native pyoomph."""
import unittest
from unittest.mock import patch
from types import SimpleNamespace as NS
import numpy as np
from scripts import basin_cycle_discovery as mod


def cycle(offset=0.):
    t=np.linspace(0,2*np.pi,513)
    path=np.column_stack((2+offset+.2*np.cos(t),3+.3*np.sin(t),4+.4*np.cos(t)))
    return dict(row=dict(community='MSP',stability='stable'),
                seed=dict(period=10.,log_state=np.log(path[0]).tolist()),samples_area=path.tolist())


class BasinCycleDiscoveryTests(unittest.TestCase):
    def test_multiple_and_duplicate_cycles(self):
        p=NS(H=4.); targets=[]
        with patch('scripts.phase_space.make_targets',side_effect=lambda p,e,path,T:[dict(id='Verified cycle',kind='cycle',stable='stable')]):
            self.assertTrue(mod.accept_cycle(p,targets,cycle(),'pilot_0'))
            self.assertFalse(mod.accept_cycle(p,targets,cycle(),'pilot_1'))
            self.assertTrue(mod.accept_cycle(p,targets,cycle(2.),'pilot_2'))
            bad=cycle();bad['row']['stability']='unstable'
            self.assertFalse(mod.accept_cycle(p,targets,bad,'pilot_3'))
        self.assertEqual([x['id'] for x in targets],['Verified cycle','Verified cycle 2'])

    def test_recurrence_requires_four_peaks(self):
        t=np.linspace(0,5,500); z=np.vstack((0*t,0*t,np.cos(t)))
        sol=NS(t=t,y=z,sol=lambda x:np.array([np.zeros_like(x),np.zeros_like(x),np.cos(x)]))
        with patch('model.shared_eqn.growth_expressions',return_value=(0*t,0*t,-np.sin(t))):
            self.assertIsNone(mod.pilot_recurrence(sol,NS()))

    def test_recurrent_synthetic_segment(self):
        def dense(t):
            return np.array([.1*np.cos(t), .1*np.sin(t), .2*np.cos(t)])
        t=np.linspace(.1,40,1200)
        sol=NS(t=t,y=dense(t),sol=dense)
        with patch('model.shared_eqn.growth_expressions',return_value=(0*t,0*t,-np.sin(t))), \
             patch('scripts.phase_space.growth',side_effect=lambda z,p:np.array([0.,0.,-z[1]])):
            guess=mod.pilot_recurrence(sol,NS())
        self.assertIsNotNone(guess)
        self.assertTrue(guess['converged'])
        self.assertAlmostEqual(guess['period'],2*np.pi,places=7)

    def test_warm_seed_reverified(self):
        seed=cycle()['seed']; found=cycle()
        with patch('scripts.continuation_runner.correct_cycle',return_value=seed) as correct, \
             patch('scripts.continuation_runner.verify_cycle',return_value=found) as verify:
            self.assertIs(mod.verify_candidate(NS(),seed,lambda _:None,[],'warm'),found)
            correct.assert_called_once(); verify.assert_called_once()

    def test_failed_verification_never_accepted(self):
        with patch('scripts.continuation_runner.correct_cycle',return_value=None):
            self.assertIsNone(mod.verify_candidate(NS(),cycle()['seed'],lambda _:None,[],'pilot'))
