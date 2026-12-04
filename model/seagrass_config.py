"""Configuration for matched seagrass equilibrium ensembles."""
import json, math
from dataclasses import asdict
from model.shared_eqn import Parameters
from model.sensitivity_config import job_schema as sensitivity_schema, parse_job as parse_sensitivity, suggested_range

IDS=('seagrass_environment','seagrass_interactions','seagrass_grazing')
ENV=('N_wc','kw','H','I_0','tau_D','K_z')
INTER=('g_M','m_SM','k_M','k_P','g_P','k_S','K_G_S','alpha_G','k_D')
FORMULATIONS={f'{p} P / {m} M':dict(alpha_G=a,gamma=g,beta=b)
              for p,a in [('Linear',0),('Quadratic',1)]
              for m,g,b in [('Linear',0,1),('Saturating',1,1),('Sigmoidal',1,2)]}
BOUNDS={'I_0':(50.,650.),'tau_D':(0.,30.),'k_D':(0.,.03)}
DIRECTION={'N_wc':-1,'kw':-1,'H':-1,'I_0':1}

def bounds(key):
    return BOUNDS.get(key) or suggested_range(key)

def job_schema(kind):
    s=sensitivity_schema(); s['sample_count']={**s['sample_count'],'default':64,'min':2,'max':20000}
    s['accuracy']={'type':'choice','default':'Fast','options':['Fast','Thorough','Certified'],'description':'Equilibrium solver mode (Certified requires surface-solver update)'}
    # Environmental controls are fixed by default unless explicitly included.
    r=json.loads(s['ranges']['default']); r={k:v for k,v in r.items() if k not in ENV and k not in ('gamma','beta')}
    if kind=='seagrass_grazing': r.pop('alpha_G',None)
    s['ranges']={**s['ranges'],'default':json.dumps(r)}
    choices=INTER if kind=='seagrass_interactions' else ENV
    active=('g_M','m_SM') if kind=='seagrass_interactions' else ('N_wc','kw','H') if kind=='seagrass_environment' else ('N_wc',)
    s.update(focal_axes=dict(type='string',default=json.dumps({k:list(bounds(k)) for k in active}),description='Selected focal parameter ranges'),
             context_axis=dict(type='choice',default='H',options=['H','N_wc','kw','I_0','None'],description='Conditioning variable'),
             context_values=dict(type='string',default='2, 4, 6, 8',description='Conditioning values (comma-separated)'),
             scan_points=dict(type='integer',default=17 if kind=='seagrass_grazing' else 25,min=3,max=301,description='Coarse points per focal range'),
             refine_steps=dict(type='integer',default=5,min=0,max=14,description='Boundary bisection steps'),
             min_seagrass=dict(type='float',default=1e-6,min=0,description='Minimum persistent S biomass (mmol N/m²)'),
             probability_curves=dict(type='boolean',default=True,description='Probability curves'),
             robustness_map=dict(type='boolean',default=kind=='seagrass_interactions',description='Two-interaction robustness map'),
             map_x=dict(type='choice',default='g_M',options=list(INTER),description='Map horizontal interaction'),
             map_y=dict(type='choice',default='m_SM',options=list(INTER),description='Map vertical interaction'),
             map_points=dict(type='integer',default=13,min=3,max=101,description='Map points per axis'),
             formulations=dict(type='string',default=json.dumps(list(FORMULATIONS)),description='Included grazing formulations'))
    return s

def parse(kind,values):
    schema=job_schema(kind); v={k:values.get(k,m['default']) for k,m in schema.items()}
    mode={'Standard':'Fast','High':'Thorough'}.get(str(v['accuracy']),str(v['accuracy']))
    if mode not in ('Fast','Thorough','Certified'):raise ValueError('Invalid solver mode')
    if mode=='Certified':
        from model import shared_eqn
        if not hasattr(shared_eqn,'EquilibriumSearchResult'):raise ValueError('Certified requires install_simp_surface_solver.py')
    v['accuracy']=mode
    axes=json.loads(v['focal_axes']); allowed=INTER if kind=='seagrass_interactions' else ENV
    if not isinstance(axes,dict) or not axes or any(k not in allowed for k in axes):raise ValueError('Select at least one valid focal parameter')
    n_layers=int(v['n_layers']); base=Parameters.from_mapping(v,allow_extra=True)
    def check(k,lo,hi):
        lo,hi=float(lo),float(hi)
        if not math.isfinite(lo) or not math.isfinite(hi) or not 0<=lo<hi:raise ValueError(f'{k}: require increasing finite bounds')
        if k=='K_z':
            if n_layers==1 or lo<=0:raise ValueError('K_z needs multiple layers and a positive lower bound')
        else:
            if k in ('H','k_S','K_G_S') and lo<=0:raise ValueError(f'{k} needs a positive lower bound')
            from dataclasses import replace
            for a in (lo,hi):replace(base,**{k:a})
        return lo,hi
    axes={k:check(k,*a) for k,a in axes.items()}
    context=v['context_axis']; raw=str(v['context_values']).strip()
    contexts=[float(x.strip()) for x in raw.split(',') if x.strip()] if context!='None' else [None]
    if context not in ('H','N_wc','kw','I_0','None') or not contexts or len(contexts)>30 or len(set(contexts))!=len(contexts):raise ValueError('Provide 1–30 distinct conditioning values')
    for c in contexts:
        if c is not None:
            from dataclasses import replace
            replace(base,**{context:c})
    # When H is the focal variable and H is the conditioning axis, use a
    # single unconditioned curve; never overwrite the swept parameter.
    r=json.loads(v['ranges']);
    if not isinstance(r,dict):raise ValueError('Background ranges must be a mapping')
    forms=json.loads(v['formulations']) if kind=='seagrass_grazing' else ['Current formulation']
    if not isinstance(forms,list) or not forms or len(forms)!=len(set(forms)) or (kind=='seagrass_grazing' and any(f not in FORMULATIONS for f in forms)):raise ValueError('Select valid grazing formulations')
    # Build one matched LHS for all selected runs. Focal/conditioning values
    # override that column only in the particular experiment where controlled.
    if kind=='seagrass_grazing':r={k:a for k,a in r.items() if k not in ('gamma','beta','alpha_G')}
    validation={**v,'ranges':json.dumps(r)}
    p,r,validated=parse_sensitivity(validation)
    v.update(n_layers=validated['n_layers'],K_z=validated['K_z'])
    for k in ('probability_curves','robustness_map'):
        v[k]=str(v[k]).lower() in ('true','1','yes')
    if kind!='seagrass_interactions':v['robustness_map']=False
    if v['robustness_map'] and (v['map_x']==v['map_y'] or v['map_x'] not in axes or v['map_y'] not in axes):raise ValueError('Map axes must be two distinct included interactions')
    for k in ('sample_count','scan_points','refine_steps','map_points','workers'):v[k]=int(v[k])
    if not 2<=v['sample_count']<=20000 or not 3<=v['scan_points']<=301 or not 3<=v['map_points']<=101 or not 0<=v['refine_steps']<=14:raise ValueError('Invalid sampling settings')
    v['min_seagrass']=float(v['min_seagrass'])
    if not math.isfinite(v['min_seagrass']) or v['min_seagrass']<0:raise ValueError('Invalid minimum seagrass biomass')
    total=v['sample_count']*len(forms)*(sum(1 if k==context else len(contexts) for k in axes)*v['scan_points']+(len(contexts)*v['map_points']**2 if v['robustness_map'] else 0))
    if total>2000000:raise ValueError(f'{total:,} coarse solves exceeds the 2,000,000 safety limit; reduce the run settings')
    return p,r,v,axes,contexts,forms,total
