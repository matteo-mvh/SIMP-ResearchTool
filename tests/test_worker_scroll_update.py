import unittest
from unittest.mock import patch
from app.core import worker_tuning as w

class WorkerUpdateTests(unittest.TestCase):
    def setUp(self):
        self.profile = {'timings':[{'workers':1,'rate':10.,'startup':0.}, {'workers':2,'rate':18.,'startup':2.}, {'workers':4,'rate':32.,'startup':3.}], 'trajectory_seconds':1., 'trajectory_timings':[{'workers':1,'rate':1.,'startup':0.},{'workers':2,'rate':1.9,'startup':.5}]}
    def test_short_jobs(self):
        with patch.object(w,'cpu_limit',return_value=8):
            self.assertEqual(w.choose(self.profile,1,.1,range(1,9)),1)
            self.assertEqual(w.choose(self.profile,100,100.,range(1,9)),4)
    def test_trajectory_profile(self):
        with patch.object(w,'cpu_limit',return_value=8):
            self.assertEqual(w.choose(self.profile,100,100.,range(1,9),'trajectory'),2)
    def test_cpu_and_allocation(self):
        with patch.object(w,'cpu_limit',return_value=8):
            self.assertEqual(w.effective_workers(16,3),3)
            for d in (1,2,4):
                for b in range(1,17):
                    p,s=w.continuation_allocation(b,d)
                    self.assertLessEqual(p*s,min(8,b))
                    self.assertLessEqual(p,d)
            self.assertEqual(w.continuation_allocation(8,2),(2,4))
    def test_no_candidate(self):
        with patch.object(w,'cpu_limit',return_value=1):
            self.assertEqual(w.choose(self.profile,100,100.,{2,4}),1)
    def test_start_wave(self):
        items = [('M',1),('M',2),('S',1),('MSP',1),('P',1)]
        wave, rest, skipped = w.select_start_wave(items,2,lambda x:x[0],lambda x:x==('S',1))
        self.assertEqual(wave,[('M',1),('MSP',1)])
        self.assertEqual(rest,[('M',2),('P',1)])
        self.assertEqual(skipped,1)
        wave, rest, skipped = w.select_start_wave(rest,2,lambda x:x[0],lambda x:x[0]=='M')
        self.assertEqual(wave,[('P',1)])
        self.assertEqual(rest,[])
        self.assertEqual(skipped,1)
