"""Run settings for independent nitrogen-grid structural loop analysis."""
from dataclasses import asdict
import math
from model.shared_eqn import Parameters, phyto_loss
from model.parameter_metadata import parameter_schema
from model.user_defaults import apply_schema

COMMUNITIES = ('All','0','M','S','P','MS','MP','SP','MSP')


def job_schema():
    s=parameter_schema()
    s.update(depth_count=dict(type='choice',default='1',options=['1','2','4'],description='Number of depths'),
             depths=dict(type='string',default='4',description='Depths in metres'),
             x_parameter=dict(type='choice',default='N_wc',options=['N_wc'],description='Nitrogen inventory'),
             x_min=dict(type='float',default=1.,min=0,description='Minimum nitrogen inventory'),
             x_max=dict(type='float',default=200.,min=0,description='Maximum nitrogen inventory'),
             x_resolution=dict(type='integer',default=201,min=2,max=5001,description='Independent nitrogen samples including endpoints'),
             accuracy=dict(type='choice',default='Thorough',options=['Fast','Thorough'],description='Shared scalar root search accuracy'),
             workers=dict(type='choice',default='4',options=['1','2','4','6','8','12','16'],description='Independent equilibrium solver processes'),
             community=dict(type='choice',default='All',options=list(COMMUNITIES),description='Community displayed in loop plots; CSV always includes every state'),
             individual_plots=dict(type='choice',default='off',options=['off','on'],description='Also export each analysis panel separately'))
    return apply_schema(s)


def parse(values):
    s=job_schema(); v={k:values.get(k,m['default']) for k,m in s.items()}
    if float(values.get('n_layers',1))!=1 or float(v['tau_D'])!=0:
        raise ValueError('Six-loop analysis requires one mixed layer and tau_D = 0. No detritus or layered model.')
    depths=tuple(float(x.strip()) for x in str(v['depths']).split(',') if x.strip())
    if len(depths)!=int(v['depth_count']) or len(depths) not in (1,2,4) or len(set(depths))!=len(depths) or any(not math.isfinite(h) or h<=0 for h in depths):
        raise ValueError('Enter 1, 2 or 4 distinct positive depths matching Depth count')
    lo,hi=float(v['x_min']),float(v['x_max']); n=int(v['x_resolution'])
    if v['x_parameter']!='N_wc' or not math.isfinite(lo) or not math.isfinite(hi) or not 0<=lo<hi or not 2<=n<=5001:
        raise ValueError('Choose an increasing nonnegative N_wc range and 2–5001 points')
    for k in ('accuracy','workers','community','individual_plots'):
        if str(v[k]) not in s[k]['options']: raise ValueError(f'Invalid {k}')
    model={k:float(v[k]) for k in asdict(Parameters())}
    model.update(H=depths[0],N_wc=(lo+hi)/2)
    p=Parameters(**model)
    if min(p.k_S,p.m_S,p.m_M,phyto_loss(0,p))<=0:
        raise ValueError('Shared reduced solver requires positive k_S and background losses')
    return p,depths,lo,hi,n,v
