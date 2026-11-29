"""Serializable intervention catalogue for SIMP time series."""
import json
import math
from dataclasses import fields
from model.shared_eqn import Parameters

CONTINUOUS = tuple(f.name for f in fields(Parameters) if f.name not in ('H','gamma','beta'))
CATALOGUE = {
    'Replant eelgrass': ('S','add','absolute',20.,'recycle'),
    'Harvest macroalgae': ('M','remove','relative',50.,'export'),
    'Remove macroalgae (recycle N)': ('M','remove','relative',50.,'recycle'),
    'Remove phytoplankton': ('P','remove','relative',50.,'export'),
    'Reduce nutrient inventory': ('N_wc','decrease','relative',20.,'recycle'),
    'Increase nutrient inventory': ('N_wc','increase','relative',20.,'recycle'),
    'Improve water clarity': ('kw','decrease','relative',20.,'recycle'),
    'Increase phytoplankton grazing': ('g_P','increase','relative',20.,'recycle'),
    'Change model parameter': ('I_0','increase','relative',20.,'recycle'),
    'Custom biomass intervention': ('S','add','absolute',20.,'recycle'),
}


def parse_scenario(values):
    enabled=str(values.get('scenario_enabled',False)).lower() in ('true','1','yes')
    if not enabled:return []
    raw=values.get('scenario_actions','[]')
    rows=json.loads(raw) if isinstance(raw,str) else raw
    if not isinstance(rows,list) or not 1<=len(rows)<=100:raise ValueError('Choose 1–100 scenario actions')
    clean=[]
    duration=float(values['duration'])
    for i,r in enumerate(rows,1):
        if not isinstance(r,dict):raise ValueError(f'Action {i}: expected object')
        target=str(r.get('target',''));operation=str(r.get('operation',''));mode=str(r.get('mode',''))
        trigger=str(r.get('trigger','time'));shape=str(r.get('shape','instant'));fate=str(r.get('fate','recycle'))
        if target not in (*'MSP',*CONTINUOUS):raise ValueError(f'Action {i}: invalid target')
        if operation not in (('add','remove','set') if target in 'MSP' else ('increase','decrease','set')):raise ValueError(f'Action {i}: invalid operation')
        if mode not in ('absolute','relative') or trigger not in ('time','equilibrium') or shape not in ('instant','linear','smooth') or fate not in ('export','recycle'):raise ValueError(f'Action {i}: invalid option')
        value=float(r['value']);day=float(r.get('day',0));ramp=0. if shape=='instant' else float(r.get('ramp_days',30))
        if not all(math.isfinite(x) and x>=0 for x in (value,day,ramp)) or (shape!='instant' and ramp<=0):raise ValueError(f'Action {i}: invalid amount or time')
        if trigger=='time' and day>duration:raise ValueError(f'Action {i}: scheduled after simulation ends')
        clean.append(dict(name=str(r.get('name',target)),target=target,operation=operation,mode=mode,value=value,trigger=trigger,day=day,shape=shape,ramp_days=ramp,fate=fate))
    return clean


def target_value(current,action):
    amount=action['value'] if action['mode']=='absolute' else current*action['value']/100.
    operation=action['operation']
    target=amount if operation=='set' else current+amount if operation in ('add','increase') else current-amount
    if target < -1e-10:raise ValueError(f"{action['name']}: requested target is negative")
    return max(0.,target)
