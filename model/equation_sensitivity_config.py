"""Equation-structure comparison; ecological defaults are always shared."""
from dataclasses import asdict, replace
import math
import os
from model.shared_eqn import Parameters, phyto_loss
from model.parameter_metadata import parameter_schema

MESO = {(0,1): 'M linear', (1,1): 'M saturating', (1,2): 'M sigmoidal'}
AXES = tuple(k for k in asdict(Parameters()) if k not in ('gamma','beta','alpha_G','P_ref'))


def job_schema():
    schema = parameter_schema()
    def choice(default, options, desc):
        return dict(type='choice', default=default, options=list(options), description=desc)
    def number(default, low, high=None, integer=False, desc=''):
        return dict(type='integer' if integer else 'float', default=default, min=low,
                    description=desc, **({'max':high} if high is not None else {}))
    schema.update({
        'comparison': choice('One at a time', ['One at a time','Mesograzers only','Phytoplankton only','Full factorial'], 'Change equation shapes independently or in combination'),
        'alpha_values': dict(type='string',default='0, 0.5, 1',description='Comma-separated phytoplankton quadratic fractions; baseline always included'),
        'include_ablations': dict(type='boolean',default=False,description='Also compare removal of individual grazing, shading and interference mechanisms; baseline only'),
        'x_parameter': choice('N_wc',AXES,'Horizontal control parameter'),
        'x_min': number(0.,0.,desc='Horizontal minimum'),
        'x_max': number(200.,0.,desc='Horizontal maximum'),
        'branch_points': number(201,11,5001,True,'Number of samples for stable branch plots'),
        'branch_depths': dict(type='string',default='',description='Optional comma-separated depths for branches; blank uses model H. Ignored when x is H'),
        'map_enabled': dict(type='boolean',default=True,description='Calculate two-dimensional equilibrium bistability fields'),
        'y_parameter': choice('H',AXES,'Vertical control parameter for 2D fields'),
        'y_min': number(.5,0.,desc='Vertical minimum'),
        'y_max': number(8.,0.,desc='Vertical maximum'),
        'map_x_points': number(51,3,501,True,'Horizontal grid samples'),
        'map_y_points': number(51,3,501,True,'Vertical grid samples'),
        'workers': number(max(1,min(4,(os.cpu_count() or 2)-1)),1, max(1,os.cpu_count() or 1),True,'Parallel worker processes'),
        'root_grid_points': number(257,17,4097,True,'Shared scalar root discovery grid'),
        'root_refinement': number(2,0,5,True,'Shared scalar root refinement levels'),
        'S_difference_tol': number(1e-3,1e-12,desc='Minimum distinct stable eelgrass biomass difference (mmol N/m²)'),
    })
    for k in schema:
        if k not in asdict(Parameters()): schema[k].update(section='run',category='Equation comparison' if k in ('comparison','alpha_values','include_ablations') else 'Scan settings')
    from model.user_defaults import apply_schema
    return apply_schema(schema)


def boolean(v):
    if isinstance(v,bool): return v
    if str(v).strip().lower() in ('true','1','yes'):return True
    if str(v).strip().lower() in ('false','0','no'):return False
    raise ValueError('Expected boolean')


def make_variants(base, mode, alphas, ablations=False):
    """No ecology duplicated: variants are parameter replacements only."""
    m0=(base.gamma,base.beta); a0=base.alpha_G
    variants=[]; seen=set()
    def add(label, **overrides):
        p=replace(base,**overrides); key=tuple(asdict(p).values())
        if key not in seen:
            seen.add(key); variants.append((label,p))
    add('Baseline')
    def add_pair(pair,a):
        add(f'{MESO[pair]}, alpha={a:g}',gamma=pair[0],beta=pair[1],alpha_G=a)
    if mode in ('One at a time','Mesograzers only'):
        for pair in MESO: add_pair(pair,a0)
    if mode in ('One at a time','Phytoplankton only'):
        for a in alphas: add_pair(m0,a)
    if mode=='Full factorial':
        for pair in MESO:
            for a in sorted(set(alphas)|{a0}):add_pair(pair,a)
    if mode not in ('One at a time','Mesograzers only','Phytoplankton only','Full factorial'):
        raise ValueError('Unknown comparison mode')
    if ablations:
        for k,label in [('g_M','No mesograzer grazing'),('g_P','No P grazing'),('m_SM','No macroalgal interference'),('k_M','No macroalgal shading'),('k_P','No phytoplankton shading')]:
            add(label,**{k:0.})
    return variants


def parse_job(values):
    schema=job_schema(); v={k:s['default'] for k,s in schema.items()};v.update(values)
    for k,s in schema.items():
        t=s['type']; q=v[k]
        if t=='boolean':v[k]=boolean(q)
        elif t in ('integer','float'):
            n=float(q)
            if not math.isfinite(n) or (t=='integer' and not n.is_integer()):raise ValueError(f'{k}: invalid number')
            if n<s.get('min',-math.inf) or n>s.get('max',math.inf):raise ValueError(f'{k}: outside allowed range')
            v[k]=int(n) if t=='integer' else n
        elif t=='choice' and q not in s['options']:raise ValueError(f'{k}: invalid choice')
    base=Parameters.from_mapping(v,allow_extra=True)
    alphas=sorted(set(float(a.strip()) for a in str(v['alpha_values']).split(',') if a.strip()))
    if not alphas or len(alphas)>12 or any(not math.isfinite(a) or not 0<=a<=1 for a in alphas):raise ValueError('Provide 1–12 alpha values in [0,1]')
    variants=make_variants(base,v['comparison'],alphas,v['include_ablations'])
    x,y=v['x_parameter'],v['y_parameter']
    if v['map_enabled'] and x==y:raise ValueError('Choose different x and y axes')
    # Exclude axis/ablation collisions: otherwise the scan silently overrides the ablation.
    axes={x} | ({y} if v['map_enabled'] else set())
    if v['include_ablations'] and axes & {'g_M','g_P','m_SM','k_M','k_P'}:
        raise ValueError('Choose axes other than ablated coefficients, or disable ablations')
    depths=([base.H] if not str(v['branch_depths']).strip() else [float(s.strip()) for s in str(v['branch_depths']).split(',')])
    if x=='H':depths=[base.H]
    if not 1<=len(depths)<=8 or len(set(depths))!=len(depths) or any(not math.isfinite(h) or h<=0 for h in depths):raise ValueError('Choose 1–8 distinct positive depths')
    def check(p):
        if min(p.k_S,p.m_S,p.m_M,phyto_loss(0,p))<=0:raise ValueError('Scan reaches a degenerate shared equilibrium reduction; require positive k_S, m_S, m_M and P loss at zero')
    if not v['x_min']<v['x_max'] or (v['map_enabled'] and not v['y_min']<v['y_max']):raise ValueError('Axis minimum must be below maximum')
    for _,p in variants:
        for h in depths:
            for xx in (v['x_min'],v['x_max']):check(replace(p,**{'H':h,x:xx}))
        if v['map_enabled']:
            for xx in (v['x_min'],v['x_max']):
                for yy in (v['y_min'],v['y_max']):check(replace(p,**{x:xx,y:yy}))
    total=len(variants)*(len(depths)*v['branch_points']+(v['map_x_points']*v['map_y_points'] if v['map_enabled'] else 0))
    if total>1_000_000:raise ValueError('More than 1 million equilibrium solves; reduce grid or variants')
    return base,variants,depths,v,total
