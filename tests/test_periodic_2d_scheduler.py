"""Scheduler tests use synthetic searches, not concurrent LSODA threads."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
from unittest import TestCase, mock
from multiprocessing.pool import ThreadPool
from threading import Event
import json
from model import stable_attractors_2d as mod


def eq(q, community='MSP'):
    return NS(community=community, biomass=(1.,1.,1.),
              stability=NS(classification='stable', eigenvalues=[complex(q,1.)]))


class SchedulerTests(TestCase):
    def test_proxy_only_msp(self):
        self.assertAlmostEqual(mod.oscillation_priority([eq(-.2),eq(.1),eq(5,'MP')]),.1)
        self.assertIsNone(mod.oscillation_priority([eq(5,'MP')]))

    def run_scan(self, points, roots, search, pool=None, exclusion=lambda p:None):
        import scripts.continuation_runner as runner
        import model.shared_eqn as shared
        try:
            from model import periodic_math as screening
            screening.orbit_exclusion
        except AttributeError:
            from model import periodic_orbits as screening
        axes=[NS(resolution=10,physical=lambda x:x)]*2
        with TemporaryDirectory() as folder, \
             mock.patch.object(mod,'initial_locations',return_value=(points,[])), \
             mock.patch.object(mod,'hopf_guesses',return_value=[]), \
             mock.patch.object(shared,'solve_equilibria',side_effect=lambda p:roots[p.uv]), \
             mock.patch.object(screening,'orbit_exclusion',side_effect=exclusion), \
             mock.patch.object(runner,'parameters_at',side_effect=lambda b,a,uv:NS(uv=uv)), \
             mock.patch.object(runner,'search_location',side_effect=search):
            data={}; rows=mod.analyze_stable_attractors_2d(data,NS(H=4),axes,
                dict(cycle_grid=3,cycle_budget=len(points),cycle_refinement=0),lambda _:None,folder,seed_pool=pool)
            payload=json.loads((Path(folder)/'periodic_H4.json').read_text())
            return rows,payload

    def test_rank_and_warm_start(self):
        a,b,c=(0.,0.),(.5,.5),(.51,.5)
        calls=[]
        def search(p,u,e,w,**kwargs):
            calls.append((p.uv,w))
            if p.uv==b:
                return dict(row=dict(status='verified_periodic',community='MSP',stability='stable',period=10),
                            seed=dict(log_state=[0.,0.,0.],period=10.))
        rows,payload=self.run_scan([a,c,b],{a:[eq(-.8)],b:[eq(.5)],c:[eq(-2)]},search)
        self.assertEqual([x[0] for x in calls],[b,c,a])
        self.assertTrue(calls[1][1]['direct_shooting'])
        self.assertIsNone(calls[2][1])
        self.assertEqual(len(rows),3)

    def test_missing_msp_not_excluded(self):
        a,b,c=(0.,0.),(.5,.5),(1.,1.)
        calls=[]
        rows,payload=self.run_scan([a,b,c],{a:[eq(1,'MP')],b:[eq(-1)],c:[eq(-1)]},
            lambda p,*args,**kwargs:calls.append(p.uv),exclusion=lambda p:'bound' if p.uv==c else None)
        self.assertEqual(calls,[b])
        statuses={tuple(r['uv']):r['status'] for r in rows}
        self.assertEqual(statuses[a],'not_searched_no_msp')
        self.assertEqual(statuses[c],'analytically_excluded')
        self.assertEqual(payload['coverage']['msp_skipped_locations'],1)
        self.assertEqual(payload['coverage']['analytical_exclusions'],1)

    def test_rolling_queue_does_not_wait_for_slow_location(self):
        slow,fast1,fast2,fast3=(0.,0.),(.1,0.),(.2,0.),(.3,0.)
        points=[slow,fast1,fast2,fast3]; finished=Event(); observed=[]
        def search(p,u,e,w,**kwargs):
            if p.uv==slow:
                observed.append(finished.wait(3.))
            elif p.uv==fast3:
                finished.set()
            kwargs['record_attempt'](dict(kind='manual',seconds=0.))
        with ThreadPool(2) as pool:
            rows,payload=self.run_scan(points,{uv:[eq(4-i)] for i,uv in enumerate(points)},search,(pool,2))
        self.assertEqual(observed,[True])
        self.assertEqual(len(rows),len(points))
        self.assertEqual(payload['coverage']['completed_locations'],len(points))
        self.assertEqual(payload['coverage']['search_attempts'],len(points))
