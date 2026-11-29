"""Post-processing regression checks; no native continuation needed."""
import unittest
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
from model.shared_eqn import Parameters,per_capita,rhs,resources
from scripts.continuation_fluxes import evaluate_fluxes,cycle_flux_statistics,equilibrium_diagnostics


class FluxTests(unittest.TestCase):
    def test_exact_model_fluxes(self):
        p=Parameters(N_wc=100.8,H=4.)
        states=np.array([[10.,80.,0.,0.],[80.,20.,100.,0.],[5.,1.,0.,0.]])
        d=evaluate_fluxes(states,p)
        for j,y in enumerate(states.T):
            np.testing.assert_allclose(d['net_rate'][:,j],per_capita(y,p),atol=1e-14)
            np.testing.assert_allclose(d['net_flux'][:,j],rhs(0,y,p)*[1,1,p.H],atol=1e-13)
            np.testing.assert_allclose(p.I_0*np.exp(-d['atten_total'][:,j]),resources(y,p)[0])
        self.assertTrue(np.isnan(d['nutrient_factor'][1]).all())
        np.testing.assert_allclose(d['combined_factor'][1],d['light_factor'][1])
        self.assertTrue(np.all(d['mortality_flux']<=0));self.assertTrue(np.all(d['interaction_flux']<=0))

    def test_period_statistics(self):
        p=Parameters(N_wc=100.8,H=4.)
        t=np.linspace(0,2*np.pi,513);states=np.array([30+10*np.sin(t),80+15*np.cos(t),5+2*np.sin(t)])
        stats=cycle_flux_statistics(states,p)
        d=evaluate_fluxes(states,p)
        for j,r in enumerate(stats):
            self.assertAlmostEqual(r['net_flux_mean'],float(np.mean((d['net_flux'][j,:-1]+d['net_flux'][j,1:])*.5)))
            self.assertAlmostEqual(r['production_flux_max'],d['production_flux'][j].max())
            self.assertAlmostEqual(r['production_flux_min'],d['production_flux'][j].min())
        self.assertIsNone(stats[1]['nutrient_factor_mean'])

    def test_branch_order_and_parameter_reconstruction(self):
        p=Parameters(H=4.);axis=SimpleNamespace(name='N_wc')
        path=[dict(x=x,u=x/100,M=1.,S=2.,P=1.,community='MSP',stability='stable') for x in (30,50,40)]
        paths=equilibrium_diagnostics(dict(H=2.,paths=[path]),p,axis)
        self.assertEqual([r['x'] for r in paths[0] if r['species']=='M'],[30,50,40])
        self.assertEqual([r['N'] for r in paths[0] if r['species']=='M'],[13.5,23.5,18.5])
        self.assertEqual(paths[0][2]['biomass_area'],2.)

    def test_optical_depth_not_clipped(self):
        from scripts.continuation_fluxes import diagnostic_figure
        from scripts.continuation_plots import plt
        p=Parameters(N_wc=100.8,H=4.);axis=SimpleNamespace(name='N_wc',low=50.,high=100.)
        path=[dict(x=x,u=x/100,M=1.,S=80.,P=1.,community='MSP',stability='stable') for x in (50.,100.)]
        paths=equilibrium_diagnostics(dict(H=4.,paths=[path]),p,axis)
        def save(fig,folder,name):
            for i in (3,7,11):
                ax=fig.axes[i]
                self.assertGreaterEqual(ax.get_ylim()[1],max(max(line.get_ydata()) for line in ax.lines))
            plt.close(fig)
        with tempfile.TemporaryDirectory() as tmp,patch('scripts.continuation_plots.save',side_effect=save):
            diagnostic_figure(paths,None,'MSP',4.,axis,Path(tmp))

    def test_basin_plot_does_not_bridge_failed_nodes(self):
        from scripts.basin_scan_runner import plot,ORDER
        from scripts.continuation_plots import plt
        axis=SimpleNamespace(name='N_wc',low=1.,high=5.,resolution=4)
        records=[]
        for x in range(1,6):
            r=dict(H=4.,x=float(x),status='failed' if x==3 else 'completed',method='adaptive')
            r.update({c:0. for c in ORDER});r['M']=x/5;r['P']=1-x/5;records.append(r)
        seen=[]
        def save(fig,folder,name):
            seen.append(name)
            if name=='basin_volume_points':
                for line in fig.axes[0].lines:self.assertTrue(np.isnan(line.get_ydata()[2]))
            plt.close(fig)
        with tempfile.TemporaryDirectory() as tmp,patch('scripts.continuation_plots.save',side_effect=save):
            plot(Path(tmp),axis,[4.],records,191.)
        self.assertEqual(seen,['basin_volume_scan','basin_volume_points'])


if __name__=='__main__':unittest.main()
