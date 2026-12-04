"""Regression and timing checks against the frozen legacy equilibrium algorithm."""
import csv, io, time, unittest
from dataclasses import replace
import numpy as np
from model.shared_eqn import Parameters
from model.backend import get_backend
from model.layered import EQUILIBRIUM_SOLVER_VERSION

SAMPLES = 'mu_M,mu_S,mu_P,k_P,k_M,k_S,g_P,g_M,K_G_S,m_SM,N_wc,H,kw,tau_D\n0.3631952338235741,0.08076526792790847,0.9097248546781108,0.03545220266374749,0.001579698227487211,0.019231908199169506,0.7854897985742698,0.026825080335695046,288.5248853983458,6.125401429322746e-05,683.4777514685311,4.608721611038728,0.5716062356273781,3.6814545213794716\n0.549268534632473,0.09669579723115268,0.9668625305293281,0.036359052645722145,0.005864083776301227,0.01690917690393283,0.7499381611640605,0.01408963647423839,36.54568044023877,1.302853226677839e-05,193.9364772671263,5.223378778915837,0.4511745130513074,13.788166735635809\n0.19615091382888197,0.11850273483392434,0.968745890556326,0.04558507809388454,0.003267348647542333,0.0360466727541757,0.19656688357189755,0.09588647067607683,34.11896540043128,7.234917304808507e-05,417.0090900391699,7.656672567623518,0.3373707565720411,28.44195114327196\n0.253064257779252,0.11521771155425206,1.0935005911860372,0.04430233213650725,0.003842339531273013,0.022267914644125378,0.49843346018133194,0.03749002778129009,192.39960025067816,4.502521442891081e-05,749.2854593953157,6.965943758253067,0.5257333549404107,3.7228491427650416\n0.5096619847988254,0.1236597570209855,1.0479117730533165,0.02231278314195322,0.004482501585150552,0.027757904931875618,0.6080620163597177,0.09470084214247804,21.923344764879232,4.679628075440582e-05,408.5946278903471,5.248547842919907,0.2061362580428393,28.276276455246254\n0.3105440169385346,0.10884267648845597,0.983084206871877,0.023328075600267516,0.002207446728845627,0.032869453471556544,0.7591145419758936,0.06210722365757825,170.66537550988144,8.668966673576776e-05,523.7973622970723,2.365287614738488,0.4311483481945506,13.745794249839372\n0.4198760320287464,0.12075719264762336,1.0343115100986773,0.049498316052771676,0.005912440664024556,0.0032800640968291953,0.28229738888194644,0.007419553524760619,212.07981160610956,4.228189244208286e-05,300.43993287000035,2.6319125563395347,0.41103980300994725,23.340368242103473\n0.45360063483062085,0.0718355903357929,0.8805464238377306,0.0209620029131303,0.0024614512676278295,0.0050909941467237926,0.7914068562887548,0.09040667419853021,221.75365246642588,6.97646570573626e-05,434.27518186781884,2.4270117071528077,0.29285352221213756,19.03358845382767\n0.3249152188768289,0.07779975272739632,0.9634777019888658,0.048828609612751026,0.005579676242648563,0.004282081256642916,0.798676559136775,0.08616978178418694,186.447562001104,3.5548364344964835e-05,641.5260744158035,6.443154632894914,0.6318847110270615,20.45589122781958\n0.4658300162616844,0.07954436710300586,1.1629787812551977,0.0354274235990512,0.004744490278796379,0.03667124261396717,0.5921018858810769,0.01823078985861449,254.3614142077244,4.67116310054815e-05,376.7177950607787,4.1032191510636995,0.401966308627395,28.979120613153246\n'

def sample_parameters():
    return [Parameters(**{k:float(v) for k,v in row.items()},alpha_G=1.)
            for row in csv.DictReader(io.StringIO(SAMPLES))]

def matched(e, roots):
    return any(f.community==e.community and
               f.stability.classification==e.stability.classification and
               np.allclose(f.biomass,e.biomass,rtol=1e-5,atol=1e-5) for f in roots)

def compare(p,K=1e-4,layers=5):
    b=get_backend(p,layers,K)
    t=time.perf_counter(); old=b.solve_equilibria(search_mode='legacy'); legacy=time.perf_counter()-t
    t=time.perf_counter(); new=b.solve_equilibria(search_mode='fast'); fast=time.perf_counter()-t
    missing=[e.community for e in old if not matched(e,new)]
    extra=[e.community for e in new if not matched(e,old)]
    for e in new:
        assert b.physical(e.biomass), ('Nonphysical root',e.community)
        assert np.max(abs(b.rhs(0.,e.biomass)))<=1e-8, ('ODE residual',e.community)
        totals=b.totals(e.biomass)
        np.testing.assert_allclose(sum(totals[k] for k in ('M','P_area','D_area','N_area')),p.N_wc,atol=1e-8)
    print(f'N={p.N_wc:.2f} tau={p.tau_D:.2f} Kz={K:g}: old {legacy:.3f}s | fast {fast:.3f}s | missing {missing} | extra {extra}',flush=True)
    assert not missing, f'Fast search missed legacy roots: {missing}'
    return legacy,fast

class FastLayeredTests(unittest.TestCase):
    def test_run_e_regressions(self):
        samples=sample_parameters()
        for i in (0,2,6,9):
            with self.subTest(sample=i): compare(samples[i])
    def test_weak_mixing_and_no_detritus(self):
        p=sample_parameters()[4]
        compare(p,1e-6)
        compare(replace(p,tau_D=0.),1e-4)
    def test_high_n_recovery(self):
        b=get_backend(Parameters(N_wc=500,H=4,tau_D=20,alpha_G=1),5,1e-4)
        roots=b.solve_equilibria(search_mode='fast')
        e=next(e for e in roots if e.community=='MSP' and e.stability.classification=='stable')
        self.assertAlmostEqual(e.biomass[0],320.2927628,places=3)
        self.assertAlmostEqual(e.biomass[1],2.5335059,places=3)
    def test_thorough_contains_legacy(self):
        b=get_backend(sample_parameters()[1],3,1e-4)
        old=b.solve_equilibria(grid_points=33,refinement_levels=0,search_mode='legacy')
        new=b.solve_equilibria(grid_points=33,refinement_levels=0,search_mode='thorough')
        self.assertTrue(all(matched(e,new) for e in old))
    def test_dark(self):
        b=get_backend(Parameters(I_0=0,tau_D=20),5,1e-4)
        self.assertEqual([e.community for e in b.solve_equilibria()],['0'])

def benchmark():
    times=[compare(p) for p in sample_parameters()]
    a,b=np.sum(times,axis=0)
    print(f'Total legacy {a:.3f}s; fast {b:.3f}s; speedup {a/b:.2f}x',flush=True)

if __name__=='__main__': benchmark()
