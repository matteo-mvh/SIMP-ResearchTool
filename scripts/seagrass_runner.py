"""Shared runner for the three enabled seagrass jobs; no duplicated biology."""
import csv,json,time
from dataclasses import asdict
from pathlib import Path
from collections import Counter,defaultdict
import numpy as np
from model.seagrass_config import parse,FORMULATIONS,DIRECTION,needs_nitrogen_reference
from model.seagrass_metrics import evaluate
from model.shared_eqn import Parameters, get_invasion_thresholds, get_persistence_thresholds, S_INVASION_INDEPENDENT
from scripts.sensitivity_runner import lhs_file,run_parallel
from app.core.worker_tuning import effective_workers


def axis_values(key,ends,n):
    return np.geomspace(*ends,n) if key=='K_z' else np.linspace(*ends,n)


def transition_summary(xs,metrics,metric,refine):
    """All resolved transitions, plus explicit unknown and range censoring."""
    flags=[m.get(metric) for m in metrics]; transitions=[]
    for i,(a,b) in enumerate(zip(flags,flags[1:])):
        if a is None or b is None or a==b:continue
        lo,hi=refine(float(xs[i]),float(xs[i+1]),a,b,metric)
        transitions.append(dict(lo=lo,hi=hi,direction=b-a))
    if None in flags: status='unresolved'
    elif len(transitions)>1:status='multiple'
    elif len(transitions)==1:status='single'
    elif all(x==1 for x in flags):status='all_yes'
    elif all(x==0 for x in flags):status='all_no'
    else:status='unresolved'
    return dict(status=status,transitions=transitions,first=flags[0],last=flags[-1])


def evaluate_task(index,task):
    """Sparse event-guided profiles with explicit point provenance and full-scan fallback.

    A finite set of branch seeds cannot exclude disconnected branches. Event
    guided is an approximate discovery method; Certified/Full scan retains the
    old pointwise method. Neither finite method proves global completeness.
    """
    base=task['base']; key=task['key']; xs=list(map(float,task['xs'])); mode=task['mode']; minimum=task['minimum']
    if len(xs)<2 or not np.isfinite(xs).all() or any(a>=b for a,b in zip(xs,xs[1:])):raise ValueError('Require increasing finite profile coordinates')
    cache={}; seeds={}; summaries={}; direct=0; fallback=0; event_calls=0; persist_direct=0
    is_curve=task['kind']=='curve'; full=mode=='Certified' or task.get('threshold_method','Event guided')=='Full scan'
    model=Parameters.from_mapping(base,allow_extra=True)
    prepared={**asdict(model),'n_layers':base.get('n_layers',1),'K_z':base.get('K_z',1e-4)}
    def at(x):
        x=float(x)
        if x not in cache:
            hints=[]; cache[x]=evaluate({**base,key:x},mode,minimum,seed_sink=hints)
            seeds[x]=hints
        return cache[x]
    def midpoint(lo,hi):return float(np.sqrt(lo*hi)) if key=='K_z' else (lo+hi)/2
    def hints(lo,hi,metric):
        return [(x,c,y) for x in (lo,hi) for c,y in seeds.get(x,()) if ('S' in c)==(metric=='persistence')]
    analytic=key=='m_SM' or (key=='N_wc' and prepared['n_layers']==1)
    all_candidates=None
    def invasion_candidates(lo,hi):
        nonlocal all_candidates,event_calls
        if key in S_INVASION_INDEPENDENT:return ()
        try:
            if analytic:
                if all_candidates is None:
                    event_calls+=1
                    left,right=xs[0],xs[-1]
                    all_candidates=get_invasion_thresholds(prepared,key,(left,right),seeds=hints(left,right,'invasion'),search_mode=mode.lower())
                return tuple(e for e in all_candidates if lo<e['value']<hi)
            event_calls+=1
            return get_invasion_thresholds(prepared,key,(lo,hi),seeds=hints(lo,hi,'invasion'),search_mode=mode.lower())
        except (ValueError,ArithmeticError,RuntimeError,np.linalg.LinAlgError):return ()
    def refine(lo,hi,a,b,metric):
        nonlocal direct,fallback,event_calls,persist_direct
        steps=task['refine']
        if not full and steps>=3:
            events=()
            if metric=='invasion':events=[e for e in invasion_candidates(lo,hi) if e['face_max'] < -1e-8]
            else:
                # Start only from the side with an observed stable positive-S equilibrium.
                x=lo if a==1 else hi
                hs=[(x,c,y) for c,y in seeds.get(x,()) if 'S' in c and y[1]>=minimum]
                # Largest S seeds first; no costly event work from absent S branches.
                hs.sort(key=lambda t:-t[2][1]); hs=hs[:3]
                if hs:
                    try:
                        event_calls+=1
                        events=get_persistence_thresholds(prepared,key,(lo,hi),seeds=hs,min_seagrass=minimum)
                    except (ValueError,ArithmeticError,RuntimeError,np.linalg.LinAlgError):events=()
            # Events may coincide across communities. Accept only one distinct
            # candidate and validate the actual aggregate metric on both sides.
            vals=[]
            for e in events:
                x=e['value']
                if lo<x<hi and not any(abs(x-v)<=1e-8*max(1.,abs(x)) for v in vals):vals.append(x)
            if len(vals)==1:
                x=vals[0]
                if key=='K_z':
                    l,u,z=np.log([lo,hi,x]);d=min(z-l,u-z,(u-l)/2**(steps+1));l,u=float(np.exp(z-d)),float(np.exp(z+d))
                else:
                    d=min(x-lo,hi-x,(hi-lo)/2**(steps+1));l,u=x-d,x+d
                if l<x<u and at(l).get(metric)==a and at(u).get(metric)==b:
                    if metric=='invasion':direct+=1
                    else:persist_direct+=1
                    return l,u
            fallback+=1
        for _ in range(steps):
            mid=midpoint(lo,hi);value=at(mid).get(metric)
            if value is None:break
            if value==a:lo=mid
            elif value==b:hi=mid
            else:break
        return lo,hi
    # Old seeds use the new default; small grids are cheaper to evaluate fully.
    pilot=max(3,int(task.get('pilot_points',5)))
    indices=range(len(xs)) if full or len(xs)<=pilot else sorted(set(np.rint(np.linspace(0,len(xs)-1,pilot)).astype(int)))
    anchors=sorted({xs[i] for i in indices}); [at(x) for x in anchors]
    if not full and len(anchors)<len(xs):
        # Cheap analytic S events may reveal a crossing missed by pilot points.
        # Probe either side using local plot spacing, never assume a neutral
        # event alone is a system-wide transition.
        if analytic and key not in S_INVASION_INDEPENDENT:
            for e in invasion_candidates(xs[0],xs[-1]):
                if e['face_max']>=-1e-8:continue
                x=e['value']; j=int(np.searchsorted(xs,x))
                for i in (j-1,j):
                    if 0<=i<len(xs):at(xs[i]);anchors.append(xs[i])
        anchors=sorted(set(anchors))
        # Ambiguous pilot classifications or opposite/multiple transitions are
        # not interpolated: return to pointwise discovery in those profiles.
        ambiguous=any(at(x).get(m) is None for x in anchors for m in ('invasion','persistence'))
        changes=[sum(at(a).get(m)!=at(b).get(m) for a,b in zip(anchors,anchors[1:])) for m in ('invasion','persistence')]
        if ambiguous or any(c>1 for c in changes):
            anchors=xs;[at(x) for x in anchors];fallback+=1
    # Map rows also get threshold events, so x resolution is independent of
    # equilibrium solve count. Reference curves reuse the same mechanism.
    for metric in ('invasion','persistence'):
        summaries[metric]=transition_summary(anchors,[at(x) for x in anchors],metric,refine)
    def infer(x,metric):
        s=summaries[metric]
        if s['status']=='unresolved':return None
        value=s['first']
        for t in s['transitions']:
            if t['lo']<=x<=t['hi']:return None
            if x>t['hi']:value=1 if t['direction']>0 else 0
        return value
    coarse=[]
    for x in xs:
        if x in cache:
            coarse.append({**cache[x],'point_source':'equilibrium'})
        elif full or any(s['status']=='unresolved' for s in summaries.values()):
            coarse.append({**at(x),'point_source':'equilibrium'})
        else:
            i,p=(infer(x,m) for m in ('invasion','persistence'))
            if i is None or p is None:coarse.append({**at(x),'point_source':'equilibrium'})
            else:coarse.append(dict(invasion=i,persistence=p,point_source='event_interval'))
    # If a late audit/plot point contradicts a reconstructed interval, do not
    # silently publish the old summary. Fall back to the full plotting grid.
    if len(anchors)<len(xs) and any(x in cache and infer(x,m) is not None and cache[x].get(m)!=infer(x,m)
                                    for x in xs for m in ('invasion','persistence')):
        fallback+=1;coarse=[{**at(x),'point_source':'equilibrium'} for x in xs]
        summaries={m:transition_summary(xs,coarse,m,refine) for m in ('invasion','persistence')}
    return index,{},'ok',None,None,0,0,{'coarse':coarse,'thresholds':summaries if is_curve else {},'solves':len(cache),
        'direct_invasion_brackets':direct,'direct_persistence_brackets':persist_direct,'invasion_fallbacks':fallback,
        'invasion_event_calls':event_calls,'reconstructed_points':sum(m['point_source']=='event_interval' for m in coarse)},''

def evaluate_batch(batch,grid):return [evaluate_task(i,v) for i,v in batch]


def aggregate_threshold(records,metric,direction):
    """Quantiles conditional on one resolved transition of chosen direction.

    Censored, nonmonotone and unresolved cases are never substituted by an
    endpoint. Report their fractions separately; retain every bracket in CSV.
    """
    chosen=[]; statuses=Counter()
    for rec in records:
        s=rec[metric]; status=s['status']
        if status=='single':
            t=s['transitions'][0]
            if t['direction']==direction:chosen.append((t['lo']+t['hi'])/2)
            else:status='opposite_direction'
        statuses[status]+=1
    quantiles=np.quantile(chosen,[.1,.5,.9]).tolist() if chosen else [None]*3
    return dict(q10=quantiles[0],median=quantiles[1],q90=quantiles[2],n_single=len(chosen),n_total=len(records),**{f'n_{k}':statuses[k] for k in ('all_yes','all_no','multiple','unresolved','opposite_direction')})


def probability(a):
    a=np.asarray(a,dtype=float); n=a.shape[0]
    yes=np.sum(a==1,axis=0); unknown=np.sum(~np.isfinite(a),axis=0)
    return yes/n,(yes+unknown)/n


def run(kind,values,ctx):
    p,r,v,axes,contexts,forms,estimate=parse(kind,values)
    folder=Path(ctx.folder);folder.mkdir(parents=True,exist_ok=True)
    n=v['sample_count']; start=time.monotonic(); ctx.checkpoint(0,'Preparing matched ensembles',force=True)
    # Stable column ordering; all scenarios share the same LHS rows.
    r=dict(sorted(r.items())); samples=np.asarray(lhs_file(folder/'lhs.npy',n,r,v['random_seed'])).copy()
    base={**asdict(p),'n_layers':v['n_layers'],'K_z':v['K_z']}
    sampled=[{**base,**dict(zip(r,map(float,row)))} for row in samples]
    with (folder/'background_samples.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=['sample',*base]);w.writeheader();w.writerows({'sample':i,**b} for i,b in enumerate(sampled))
    groups=[]
    if kind!='seagrass_interactions':
        for key,ends in axes.items():
            for c in ([None] if key==v['context_axis'] else contexts):
                for form in forms:
                    groups.append(dict(kind='curve',key=key,context=c,form=form,xs=axis_values(key,ends,v['scan_points']).tolist()))
    if needs_nitrogen_reference(axes,v['context_axis'],contexts,v):
        for form in forms:
            groups.append(dict(kind='reference',key='N_wc',context=None,form=form,xs=axis_values('N_wc',axes['N_wc'],v['scan_points']).tolist()))
    if v['robustness_map']:
        for c in contexts:
            groups.append(dict(kind='map',key=v['map_x'],ykey=v['map_y'],context=c,form=forms[0],xs=axis_values(v['map_x'],axes[v['map_x']],v['map_points']).tolist(),ys=axis_values(v['map_y'],axes[v['map_y']],v['map_slices']).tolist()))
    for g in groups:
        shape=(n,len(g['xs'])) if g['kind']!='map' else (n,len(g['ys']),len(g['xs']))
        g['results']=np.full((*shape,2),np.nan);g['thresholds']=[None]*n if g['kind']=='curve' else None
    taskspec=[]
    for gi,g in enumerate(groups):
        for i in range(n):
            for j in (range(len(g['ys'])) if g['kind']=='map' else [None]):taskspec.append((gi,i,j))
    def task(t):
        gi,i,j=taskspec[t];g=groups[gi]; b=sampled[i].copy()
        if g['context'] is not None:b[v['context_axis']]=g['context']
        b.update(FORMULATIONS.get(g['form'],{}))
        if j is not None:b[g['ykey']]=g['ys'][j]
        return dict(base=b,key=g['key'],xs=g['xs'],mode=v['accuracy'],minimum=v['min_seagrass'],refine=v['refine_steps'],kind=g['kind'],threshold_method=v['threshold_method'],pilot_points=v['pilot_points'])
    done=0;solves=0;errors=0; direct_brackets=0; persistence_brackets=0; invasion_fallbacks=0; event_calls=0; reconstructed=0; batch_size=1 if v['n_layers']>1 else 2
    workers=effective_workers(v['workers'],max(1,(len(taskspec)+batch_size-1)//batch_size))
    raw_fields=['group','sample','kind','focal','context_axis','context','formulation','x','y_axis','y','invasion','persistence','lambda_min','lambda_max','resident_count','residents','mixed_residents','marginal_resident','max_S','certification_incomplete','error','point_source']
    def checkpoint():ctx.checkpoint(85*done/len(taskspec),f'Threshold profiles {done:,}/{len(taskspec):,} · {solves:,} full solves · {event_calls:,} event calls · {reconstructed:,} inferred points · {workers} workers')
    with (folder/'point_metrics.csv').open('w',newline='',encoding='utf-8') as pf,(folder/'threshold_brackets.csv').open('w',newline='',encoding='utf-8') as tf:
        pw=csv.DictWriter(pf,fieldnames=raw_fields);pw.writeheader();tw=csv.DictWriter(tf,fieldnames=['group','sample','focal','context','formulation','metric','status','first','last','transitions']);tw.writeheader()
        def record(rows):
            nonlocal done,solves,errors,direct_brackets,persistence_brackets,invasion_fallbacks,event_calls,reconstructed
            for index,_,status,_,__,___,____,payload,error in rows:
                gi,i,j=taskspec[index];g=groups[gi];solves+=payload['solves']; done+=1
                direct_brackets+=payload.get('direct_invasion_brackets',0);invasion_fallbacks+=payload.get('invasion_fallbacks',0);event_calls+=payload.get('invasion_event_calls',0);persistence_brackets+=payload.get('direct_persistence_brackets',0);reconstructed+=payload.get('reconstructed_points',0)
                for k,m in enumerate(payload['coarse']):
                    errors+=bool(m.get('error'))
                    arr=[np.nan if m.get(x) is None else m[x] for x in ('invasion','persistence')]
                    if j is None:g['results'][i,k]=arr
                    else:g['results'][i,j,k]=arr
                    pw.writerow(dict(group=gi,sample=i,kind=g['kind'],focal=g['key'],context_axis=v['context_axis'],context=g['context'],formulation=g['form'],x=g['xs'][k],y_axis=g.get('ykey',''),y='' if j is None else g['ys'][j],**m))
                if g['kind']=='curve':
                    g['thresholds'][i]=payload['thresholds']
                    for metric,s in payload['thresholds'].items():tw.writerow(dict(group=gi,sample=i,focal=g['key'],context=g['context'],formulation=g['form'],metric=metric,**{**s,'transitions':json.dumps(s['transitions'])}))
            pf.flush();tf.flush();checkpoint()
        grid={'recovery':True}
        batches=([(i,task(i)) for i in range(start,min(start+batch_size,len(taskspec)))] for start in range(0,len(taskspec),batch_size))
        if workers==1:
            for batch in batches:checkpoint();record(evaluate_batch(batch,grid))
        else:run_parallel(batches,grid,workers,record,checkpoint)
    if done!=len(taskspec):raise RuntimeError('Incomplete seagrass analysis')
    ctx.checkpoint(85,'Plotting recovery and persistence',force=True)
    from scripts.seagrass_plots import render
    render(folder,kind,v,groups)
    from scripts.seagrass_paired import render as render_paired
    render_paired(folder,v)
    summary=dict(analysis=kind,background_samples=n,coarse_solves=estimate,actual_solves=solves,threshold_method=v['threshold_method'],pilot_points=v['pilot_points'],map_slices=v['map_slices'],threshold_profiles=len(taskspec),reconstructed_points=reconstructed,direct_persistence_brackets=persistence_brackets,direct_invasion_brackets=direct_brackets,invasion_fallbacks=invasion_fallbacks,invasion_event_calls=event_calls,point_errors=errors,workers=workers,solver_mode=v['accuracy'],focal_axes=axes,context_axis=v['context_axis'],context_values=contexts,formulations=forms,min_seagrass=v['min_seagrass'],compute_seconds=time.monotonic()-start,limitations='Equilibrium-only. Invasion requires all detected stable S-free residents to permit invasion; conflicting or marginal resident cases are unresolved. Persistence means detected stable S-containing equilibrium above minimum. Probability bounds reflect unresolved cases, not undetected roots or empirical probability. Legacy threshold tables are conditional; censored threshold and width tables cover all samples under the indicated single-transition direction assumption. Scan-limited figures do not estimate thresholds outside the scan. Event-guided profiles use sparse equilibrium pilots, local invasion/persistence events and validated brackets; point_source=event_interval denotes inferred Boolean outcomes, not solved biomass or eigenvalues. Legacy bistability_detected includes inferred and direct outcomes; bistability_inferred and bistability_direct split them explicitly. Ambiguous profiles fall back to the full plotting grid. Certified/Full scan uses pointwise discovery. Sparse pilots and local events can miss disconnected or narrow branches; probability bounds do not include this structural discovery uncertainty. No periodic attractors or basin probabilities.')
    (folder/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8');ctx.checkpoint(100,'Recovery and persistence completed',force=True)
