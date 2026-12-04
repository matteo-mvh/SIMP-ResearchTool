"""Independent equilibrium grid settings for the Control Center."""
from dataclasses import asdict, replace
from itertools import product
import math
from model.shared_eqn import Parameters, phyto_loss
from model.continuation_config import Axis, job_schema as continuation_schema
from model.parameter_metadata import parameter_schema, CONTINUATION_PARAMETERS


def job_schema():
    schema = parameter_schema()
    from model.timeseries_config import job_schema as time_schema
    column=time_schema()
    schema.update({k:column[k] for k in ("n_layers","K_z")})
    common = continuation_schema(2)
    for key in ('depth_count','depths','x_parameter','x_min','x_max','x_resolution',
                'y_parameter','y_min','y_max','y_resolution'):
        schema[key] = dict(common[key])
    for prefix in ('x','y'):
        schema[prefix+'_resolution'].update(default=201,min=2,max=2001,
            description='Number of independent grid points, including endpoints')
    schema['workers'] = dict(type='choice', default='4', options=['1','2','4','6','8','12','16'],
        description='Independent solver processes (also at a single depth)')
    schema['accuracy'] = dict(type='choice',default='Fast',options=['Fast','Thorough','Certified'],
         description='Equilibrium solver mode')
    return schema


def parse_grid(values):
    schema=job_schema()
    v={k:values.get(k,s['default']) for k,s in schema.items()}
    from model.shared_eqn import equilibrium_search_mode
    v['accuracy']=equilibrium_search_mode(v['accuracy']).title()
    from model.backend import LayerSettings
    settings=LayerSettings(v["n_layers"],float(v["K_z"]))
    v.update(n_layers=settings.n_layers,K_z=settings.K_z)
    depths=tuple(float(x.strip()) for x in str(v['depths']).split(',') if x.strip())
    if int(v['depth_count']) not in (1,2,4) or len(depths)!=int(v['depth_count']) or len(set(depths))!=len(depths) or any(not math.isfinite(h) or h<=0 for h in depths):
        raise ValueError('Enter 1, 2 or 4 distinct positive depths matching Depth count')
    axes=[]
    for prefix in ('x','y'):
        name=v[prefix+'_parameter']; lo=float(v[prefix+'_min']); hi=float(v[prefix+'_max']); n=int(v[prefix+'_resolution'])
        if name not in CONTINUATION_PARAMETERS or not math.isfinite(lo) or not math.isfinite(hi) or not 0<=lo<hi or not 2<=n<=2001:
            raise ValueError(f'Invalid {prefix.upper()} axis: choose a continuous parameter, increasing finite nonnegative range and 2–2001 points')
        if 'max' in schema[name] and hi>schema[name]['max']:
            raise ValueError(f'{name} exceeds its allowed maximum')
        axes.append(Axis(name,lo,hi,n))
    if axes[0].name==axes[1].name: raise ValueError('Choose distinct X and Y parameters')
    model={k:float(v[k]) for k in asdict(Parameters())}
    model.update({a.name:a.physical(.5) for a in axes}); model['H']=depths[0]
    base=Parameters(**model)
    for xy in product(*[(a.low,a.high) for a in axes]):
        trial=replace(base,**dict(zip([a.name for a in axes],xy)))
        if min(trial.k_S,trial.m_S,trial.m_M,phyto_loss(0,trial))<=0:
            raise ValueError('Grid includes a degenerate reduced-solver endpoint; choose positive losses and k_S')
    if str(v['workers']) not in schema['workers']['options'] or v['accuracy'] not in schema['accuracy']['options']:
        raise ValueError('Invalid workers or accuracy')
    return base,depths,axes,v
