import unittest
from unittest.mock import patch
import numpy as np

from model.continuation_config import Axis
from model.shared_eqn import Parameters, continue_1d, locate_events_1d
from scripts.stable_branch_plots import render, stable_tracks, plt


class StableNutrientPlots(unittest.TestCase):
    def dataset(self,p,axis):
        data=continue_1d(p,axis,discovery_points=7,max_steps=400)
        data['events']=[e for path in data['paths'] for e in
                        locate_events_1d(p,[axis],[[r] for r in path],0)[0]]
        return data

    def test_bistable_equilibria_remain_distinct(self):
        p=Parameters(H=2.,g_M=.042703,g_P=0.,m_P=.45,m_SM=0.)
        axis=Axis('N_wc',24.99,25.01,16)
        data=self.dataset(p,axis)
        tracks=stable_tracks(data['paths'],data['events'])
        self.assertCountEqual([[seg.face for seg in t] for t in tracks],[['MS'],['MSP']])
        names=[]
        def verify(fig,folder,name):
            names.append(name)
            self.assertFalse(any(ax.get_title() for ax in fig.axes))
            if name.startswith('stable_biomass'):
                self.assertEqual(len(fig.axes[0].lines),2)
            if name.startswith('stable_optical_depth'):
                for track,ax in zip(tracks,fig.axes):
                    flux_lines={l.get_label():l for l in ax.lines}
                    rows=track[0].rows
                    for species in 'PMS':
                        line=flux_lines[species+' depth']
                        for y,r in zip(line.get_ydata(),rows):
                            water=p.H*(p.kw+p.k_P*r['P'])
                            expected={'P':water/2,'M':water+p.k_M*r['M']/2,
                                      'S':water+p.k_M*r['M']+p.k_S*r['S']}
                            self.assertAlmostEqual(y,expected[species])
            plt.close(fig)
        with patch('scripts.stable_branch_plots.save',side_effect=verify):
            render(data,p,axis,'.')
        self.assertEqual(len(set(names)),7)

    def test_monostable_exchange_with_neutral_boundary_samples(self):
        # A terminating MSP arm can approach the corrected invasion with several
        # nonhyperbolic samples before the last mathematically positive root.
        def r(x,face,st,m):
            return dict(x=x,community=face,stability=st,M=m,S=10.,P=1.)
        event=dict(r(5.,'SP','nonhyperbolic',0.),kind='invasion',invader='M')
        paths=[[r(1,'SP','stable',0),r(4,'SP','stable',0),r(6,'SP','unstable',0)],
               [r(7,'MSP','stable',2),r(5.001,'MSP','stable',.001),
                r(5.0001,'MSP','nonhyperbolic',.0001),r(5.0000001,'MSP','nonhyperbolic',1e-7)]]
        tracks=stable_tracks(paths,[event])
        self.assertEqual([[s.face for s in t] for t in tracks],[['SP','MSP']])
        self.assertEqual(tracks[0][0].rows[-1]['x'],tracks[0][1].rows[0]['x'])
        # Without evidence of the bifurcation, leave the two traces separate.
        self.assertEqual(len(stable_tracks(paths,[])),2)
