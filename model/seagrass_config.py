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

# SIMP: explicit threshold and comparison controls
CONTEXT_RANGES = {
    'H': ('2', '8', '2'), 'N_wc': ('100', '1000', '100'),
    'kw': ('0.1', '1.0', '0.1'), 'I_0': ('100', '600', '100'),
    'tau_D': ('0', '30', '5'), 'K_z': ('0.0001', '0.001', '0.0001'),
}


def context_grid(minimum, maximum, delta):
    """Regular inclusive grid; use decimal input to avoid float drift."""
    from decimal import Decimal, InvalidOperation
    try:
        lo, hi, step = (Decimal(str(x).strip()) for x in (minimum, maximum, delta))
        if not all(x.is_finite() for x in (lo, hi, step)) or not 0 <= lo <= hi or step <= 0:
            raise ValueError('Require 0 <= minimum <= maximum and a positive step.')
        if hi-lo > 29*step:
            raise ValueError('Choose at most 30 comparison values; increase the step.')
        count = (hi-lo)/step
        if count != count.to_integral_value():
            raise ValueError('Maximum must equal minimum plus a whole number of steps.')
        values = [float(lo+i*step) for i in range(int(count)+1)]
        if not all(math.isfinite(x) for x in values) or len(set(values)) != len(values):
            raise ValueError('Comparison values must be finite and distinct.')
        return values
    except (InvalidOperation, OverflowError) as e:
        raise ValueError('Enter numeric minimum, maximum and step.') from e


# SIMP: relative background uncertainty, independent of sensitivity-study ranges.
BACKGROUND_PERCENT=20.0
FIXED_BACKGROUND=(*ENV,'gamma','beta')


def relative_range(key,baseline,percent):
    """Relative uncertainty, clipped at zero where the parameter permits zero."""
    baseline,percent=float(baseline),float(percent)
    if not math.isfinite(baseline) or not math.isfinite(percent) or baseline<0 or percent<0:
        raise ValueError(f'{key}: baseline and variation must be finite and nonnegative')
    if key in FIXED_BACKGROUND:
        if percent:raise ValueError(f'{key}: fixed background parameter')
        return None
    if not percent:return None
    if not baseline:raise ValueError(f'{key}: a zero baseline cannot have relative variation; set a positive baseline or 0%')
    lo,hi=max(0.0,baseline*(1-percent/100)),baseline*(1+percent/100)
    if not math.isfinite(hi) or lo>=hi:raise ValueError(f'{key}: variation must produce finite, distinct bounds')
    if key=='alpha_G' and hi>1:raise ValueError('alpha_G: choose a baseline and percentage with upper bound <= 1')
    if key in ('k_S','m_S','m_M','K_I_M','K_I_S','K_I_P','K_N_M','K_N_P','K_G_S','P_ref') and lo<=0:raise ValueError(f'{key}: lower bound must be positive')
    return [lo,hi]


def default_background_percent(key,baseline,kind):
    if key in (*FIXED_BACKGROUND,'alpha_G') or float(baseline)<=0:return 0.0
    return BACKGROUND_PERCENT


def bounds(key):
    return BOUNDS.get(key) or suggested_range(key)

def job_schema(kind):
    s=sensitivity_schema(); s['sample_count']={**s['sample_count'],'default':64,'min':2,'max':20000}
    s['accuracy']={'type':'choice','default':'Fast','options':['Fast','Thorough','Certified'],'description':'Equilibrium solver mode (Certified requires surface-solver update)'}
    # Environmental controls are never sampled in seagrass threshold ensembles.
    s['ranges']={**s['ranges'],'default':'{}','description':'Explicit background ranges generated from baseline ± percentage'}
    choices=INTER if kind=='seagrass_interactions' else ENV
    active=('g_M','m_SM') if kind=='seagrass_interactions' else ('N_wc','kw','H') if kind=='seagrass_environment' else ('N_wc',)
    s.update(focal_axes=dict(type='string',default=json.dumps({k:list(bounds(k)) for k in active}),description='Find critical values of these parameters'),
             context_axis=dict(type='choice',default='H',options=[*CONTEXT_RANGES,'None'],description='See how the critical value changes with'),
             context_values=dict(type='string',default='2, 4, 6, 8',description='Fixed comparison values (generated from min/max/step)'),
             threshold_method=dict(type='choice',default='Event guided',options=['Event guided','Full scan'],description='Threshold discovery (event guided uses sparse pilots; full scan evaluates every point)'),
             pilot_points=dict(type='integer',default=5,min=3,max=31,description='Initial equilibrium checks per profile (event guided)'),
             scan_points=dict(type='integer',default=17 if kind=='seagrass_grazing' else 25,min=3,max=301,description='Plot resolution / fallback scan points'),
             refine_steps=dict(type='integer',default=5,min=0,max=14,description='Boundary bisection steps'),
             min_seagrass=dict(type='float',default=1e-6,min=0,description='Minimum persistent S biomass (mmol N/m²)'),
             probability_curves=dict(type='boolean',default=True,description='Probability curves'),
             robustness_map=dict(type='boolean',default=kind=='seagrass_interactions',description='Two-interaction robustness map'),
             map_x=dict(type='choice',default='g_M',options=list(INTER),description='Map horizontal interaction'),
             map_y=dict(type='choice',default='m_SM',options=list(INTER),description='Map vertical interaction'),
             map_points=dict(type='integer',default=13,min=3,max=101,description='Map horizontal plot points'),
             map_slices=dict(type='integer',default=5,min=3,max=101,description='Map vertical threshold slices (each is a solver profile)'),
             formulations=dict(type='string',default=json.dumps(list(FORMULATIONS)),description='Included grazing formulations'))
    return s

def needs_nitrogen_reference(axes,context,contexts,base):
    if 'N_wc' not in axes or context in ('None','N_wc'):return False
    ref=float(base[context])
    return not any(c is not None and math.isclose(c,ref,rel_tol=1e-10,abs_tol=1e-12) for c in contexts)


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
    if kind=='seagrass_interactions':
        if not {'g_M','m_SM'}<=set(axes):raise ValueError('Interaction maps require both g_M and m_SM ranges')
        axes={k:axes[k] for k in ('g_M','m_SM')}
        v.update(focal_axes=json.dumps(axes),map_x='g_M',map_y='m_SM',robustness_map=True,probability_curves=False)
    context=v['context_axis']; raw=str(v['context_values']).strip()
    contexts=[float(x.strip()) for x in raw.split(',') if x.strip()] if context!='None' else [None]
    if context not in (*CONTEXT_RANGES,'None') or not contexts or len(contexts)>30 or len(set(contexts))!=len(contexts):raise ValueError('Provide 1–30 distinct comparison values')
    for c in contexts:
        if c is not None:
            if not math.isfinite(c) or c<0:raise ValueError('Comparison values must be finite and nonnegative')
            if context=='K_z':
                if n_layers==1 or c<=0:raise ValueError('K_z comparison requires multiple layers and positive diffusivity')
            else:
                from dataclasses import replace
                replace(base,**{context:c})
    # When H is the focal variable and H is the conditioning axis, use a
    # single unconditioned curve; never overwrite the swept parameter.
    r=json.loads(v['ranges']);
    if not isinstance(r,dict):raise ValueError('Background ranges must be a mapping')
    forbidden=sorted(set(r)&set(ENV))
    if forbidden:raise ValueError('Environmental variables cannot be background sampled: '+', '.join(forbidden)+'. Use fixed values, threshold sweeps or comparisons instead.')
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
    for k in ('sample_count','scan_points','refine_steps','map_points','map_slices','pilot_points','workers'):v[k]=int(v[k])
    if not 2<=v['sample_count']<=20000 or not 3<=v['scan_points']<=301 or not 3<=v['map_points']<=101 or not 0<=v['refine_steps']<=14:raise ValueError('Invalid sampling settings')
    v['min_seagrass']=float(v['min_seagrass'])
    if not math.isfinite(v['min_seagrass']) or v['min_seagrass']<0:raise ValueError('Invalid minimum seagrass biomass')
    if v['threshold_method'] not in ('Event guided','Full scan') or not 3<=v['pilot_points']<=31 or not 3<=v['map_slices']<=101:raise ValueError('Invalid threshold discovery settings')
    if mode=='Certified':v['threshold_method']='Full scan'
    # Old seeds retain their original x resolution; use at most map_points y slices.
    v['map_slices']=min(v['map_slices'],v['map_points'])
    curves=0 if kind=='seagrass_interactions' else v['sample_count']*len(forms)*(sum(1 if k==context else len(contexts) for k in axes)+int(needs_nitrogen_reference(axes,context,contexts,v)))
    maps=v['sample_count']*len(contexts)*v['map_slices'] if v['robustness_map'] else 0
    pilot=v['pilot_points'] if v['threshold_method']=='Event guided' else 10**9
    total=curves*min(pilot,v['scan_points'])+maps*min(pilot,v['map_points'])
    worst=curves*v['scan_points']+maps*v['map_points']
    v.update(estimated_profiles=curves+maps,estimated_curve_profiles=curves,estimated_map_profiles=maps,estimated_full_grid=worst)
    if worst>2000000:raise ValueError(f'{worst:,} fallback/plot grid points exceeds the 2,000,000 safety limit; reduce settings')
    return p,r,v,axes,contexts,forms,total
