"""Bounded conflict-driven searches; trace new boundaries with the reduced event equations."""
from itertools import combinations
import numpy as np
from model import reduced_continuation_2d as native
from model.continuation_regions import analyze_regions, JOIN_TOL, SAMPLE_MARGIN


# One pixel of area on a 1000 x 1000 parameter map, slightly finer than
# the largest axes in the standard 270 dpi continuation figures.
MAP_PIXEL_AREA = 1.0 / 1000**2


def unresolved_area(dataset):
    return sum(r['polygon'].area for r in dataset['regions'] if r['label'] == '?')


def fingerprint(roots):
    return tuple(sorted((r['community'],r['stability']) for r in roots))


def conflict_segments(regions):
    """Use several spatially distinct conflict pairs, not just the nearest one."""
    pairs=[]
    for region in regions:
        if region['label']!='?':continue
        groups={}
        for s in region['samples']:
            groups.setdefault(s['signature'],{})[tuple(round(float(s[k]),12) for k in ('u','v'))]=s
        local=[]
        for aa,bb in combinations(groups.values(),2):
            # Bounded deterministic sample selection avoids quadratic growth.
            def subset(group):
                seq=list(group.values())
                if len(seq)<=48:return seq
                seq.sort(key=lambda s:(s['u'],s['v']))
                return [seq[i] for i in np.linspace(0,len(seq)-1,48,dtype=int)]
            a,b=subset(aa),subset(bb)
            choices=sorted(((x,y) for x in a for y in b),
                           key=lambda xy:(xy[0]['u']-xy[1]['u'])**2+(xy[0]['v']-xy[1]['v'])**2)
            chosen=[]
            for x,y in choices:
                mid=np.array([(x['u']+y['u'])/2,(x['v']+y['v'])/2])
                if any(np.linalg.norm(mid-m)<.005 for m in chosen):continue
                chosen.append(mid);local.append((len(chosen)-1,x,y))
                if len(chosen)>=4:break
        for rank,a,b in local:pairs.append((rank,-region['polygon'].area,a,b))
    pairs.sort(key=lambda r:r[:2]); emitted=set()
    for _,_,a,b in pairs:
        start=np.array([a['u'],a['v']]);end=np.array([b['u'],b['v']])
        for corner in (np.array([end[0],start[1]]),np.array([start[0],end[1]])):
            for lo,hi in ((start,corner),(corner,end)):
                if np.linalg.norm(hi-lo)<=1e-7:continue
                key=tuple(sorted((tuple(np.round(lo,10)),tuple(np.round(hi,10)))))
                if key in emitted:continue
                emitted.add(key);yield lo,hi,int(np.argmax(abs(hi-lo)))


def local_transect(start,end,axis,lookup,max_checks=40):
    """Bisect changes in root multiplicity/stability before native correction."""
    points={}
    def sample(t):
        if t not in points:points[t]=lookup(start+t*(end-start))
        return points[t]
    for t in np.linspace(0.,1.,9):sample(float(t))
    for _ in range(8):
        intervals=[(a,b) for a,b in zip(sorted(points)[:-1],sorted(points)[1:])
                   if fingerprint(points[a])!=fingerprint(points[b]) and abs((b-a)*(end[axis]-start[axis]))>1e-5]
        if not intervals:break
        for a,b in intervals:
            if len(points)>=max_checks:break
            sample((a+b)/2)
        if len(points)>=max_checks:break
    return [points[t] for t in sorted(points,key=lambda t:start[axis]+t*(end[axis]-start[axis]))]


def refine_regions(dataset,base,axes,samples,max_steps,checkpoint=lambda _:None,
                   max_rounds=3,searches_per_round=12,on_round=None):
    cache={};attempted=set();retried_ends=set();history=[]
    dataset.setdefault('events',[]);dataset.setdefault('diagnostics',[]);dataset.setdefault('scan',[])
    # Initial discovery already evaluated these complete equilibrium sets.
    # Reuse them for classification instead of solving them again.
    for row in dataset['scan']:
        key=tuple(round(float(row[k]),12) for k in ('u','v'))
        rows=cache.setdefault(key,[])
        if not any(r['community']==row['community'] and np.allclose(native.state_of(r),native.state_of(row),rtol=1e-8,atol=1e-8) for r in rows):
            rows.append(row)
    def lookup(uv):
        key=tuple(round(float(t),12) for t in uv)
        if key not in cache:cache[key]=native.discover(base,axes,key,grid_points=257)
        return cache[key]
    initial_keys=set(cache)
    def classify():
        return analyze_regions(dataset,base,axes,samples,checkpoint,lookup=lookup)
    def add_event(event,round_number,allow_extension=False):
        same=[c for c in dataset['curves'] if c and c[0]['kind']==event['kind']
              and c[0]['invader']==event['invader'] and c[0]['community']==event['community']]
        if not allow_extension and native.covered(event,same,axes,tolerance=JOIN_TOL/4,interior=True):return False
        curve,notes=native.trace_event(base,axes,event,max_steps*2 if allow_extension else max_steps,checkpoint,
                                     max_step_scale=.5 if allow_extension else 1.)
        dataset['diagnostics'].extend(dict(n,refinement_round=round_number) for n in notes)
        if len(curve)<2:return False
        # Retrying an endpoint is useful only if it actually extends coverage.
        if all(native.covered(r,same,axes,tolerance=JOIN_TOL/4) for r in curve):return False
        dataset['curves'].append(curve)
        dataset['events'].append(dict(event,refinement_round=round_number))
        return True
    # Re-solve a bounded set of minority-signature witnesses at higher
    # resolution. Preserve distinct previously verified roots, rather than
    # silently removing evidence of coexistence or changing stability labels.
    audited=set()
    def audit_conflicts():
        from model.continuation_junctions import refine_chords_at_witness
        pending=[]
        for region in sorted(dataset['regions'],key=lambda r:-r['polygon'].area):
            if region['label']!='?' or 'conflicting_samples' not in region['reasons']:continue
            groups={}
            for s in region['samples']:
                k=tuple(round(float(s[t]),12) for t in ('u','v'))
                groups.setdefault(s['signature'],{})[k]=s
            for sig,group in sorted(groups.items(),key=lambda kv:len(kv[1])):
                keys=sorted(group)
                for i in np.unique(np.linspace(0,len(keys)-1,min(4,len(keys)),dtype=int)):
                    if keys[i] not in audited:pending.append(keys[i])
        changed=False
        for k in dict.fromkeys(pending):
            if len(audited)>=32:break
            audited.add(k);checkpoint('Auditing conflicting equilibrium witness')
            chord_notes=refine_chords_at_witness(k,dataset['curves'],base,axes,JOIN_TOL)
            dataset['diagnostics'].extend(chord_notes)
            if any(n['reason']=='Verified local event chord refinement' for n in chord_notes):changed=True
            old=lookup(k)
            try:
                fresh=native.discover(base,axes,k,grid_points=1025)
            except (RuntimeError,ValueError,ArithmeticError,np.linalg.LinAlgError) as exc:
                dataset['diagnostics'].append(dict(reason='Conflict audit failed',u=k[0],v=k[1],detail=str(exc)[:160]));continue
            # Keep every distinct old root; use fresh classification for
            # matching states at exactly the same parameter coordinate.
            merged=list(fresh)
            for r in old:
                if not any(r['community']==q['community'] and np.allclose(native.state_of(r),native.state_of(q),rtol=1e-8,atol=1e-8) for q in merged):
                    merged.append(r)
            if fingerprint(old)!=fingerprint(merged):changed=True
            dataset['diagnostics'].append(dict(reason='Conflict witness audit',u=k[0],v=k[1],
                before=fingerprint(old),after=fingerprint(merged),grid_points=1025))
            cache[k]=merged
        return changed
    classify();stalled=0;stop_reason='round_limit' if max_rounds else 'refinement_disabled'
    for iteration in range(1,max_rounds+1):
        before=unresolved_area(dataset)
        if before <= MAP_PIXEL_AREA:
            stop_reason = 'below_map_resolution'
            break
        searches=0;added=0;insertions=0;checked_before=len(cache)
        if audit_conflicts():
            classify()
            audited_area = unresolved_area(dataset)
            if audited_area <= MAP_PIXEL_AREA:
                stop_reason = 'below_map_resolution'
                history.append(dict(round=iteration,local_searches=0,endpoint_retries=0,new_curves=0,new_checks=len(cache)-checked_before,unresolved_area_before=before,unresolved_area_after=audited_area))
                if on_round is not None:on_round(dataset,list(history))
                break
        for start,end,axis in conflict_segments(dataset['regions']):
            if searches>=searches_per_round:break
            key=tuple(sorted((tuple(np.round(start,10)),tuple(np.round(end,10)))))
            if key in attempted:continue
            attempted.add(key);searches+=1
            checkpoint(f'Refinement {iteration}/{max_rounds} · local search {searches}/{searches_per_round}')
            rows=local_transect(start,end,axis,lookup)
            def process(guess,bounds):
                nonlocal added,insertions
                # locate_events already returned a corrected, validated event.
                # add_event performs the stricter, family-specific coverage check.
                event=guess
                from model.continuation_junctions import insert_verified_point
                if insert_verified_point(event,dataset['curves'],JOIN_TOL):
                    insertions+=1
                    dataset['diagnostics'].append(dict(reason='Verified local event chord refinement',community=event['community'],kind=event['kind'],invader=event['invader'],u=event['u'],v=event['v'],refinement_round=iteration))
                    return event
                if add_event(event,iteration):added+=1;return event
                return None
            events,notes=native.locate_events(base,axes,rows,axis,checkpoint,max_attempts=24,on_prepared=process)
            dataset['diagnostics'].extend(dict(n,refinement_round=iteration,search=searches) for n in notes)
        # Retry a bounded number of genuinely dangling ends with an axis choice
        # aligned to the local tangent. Known junctions/presence limits are skipped.
        retries=0
        from shapely.geometry import Point,LineString
        old_curves=list(dataset['curves'])
        dangling=[n for n in dataset.get('geometry_diagnostics',[]) if n.get('action')=='dangling_endpoint' and n.get('stability_relevant')]
        for ci,curve in enumerate(old_curves):
            if retries>=4:break
            if len(curve)<3:continue
            for index,neighbor in ((0,2),(-1,-3)):
                if retries>=4:break
                end=curve[index];uv=np.array([end['u'],end['v']])
                if min(*uv,*(1-uv))<JOIN_TOL:continue
                if not any(tuple(n['family'])==(end['community'],end['kind'],end['invader']) and
                           np.linalg.norm(uv-[n['u'],n['v']])<JOIN_TOL for n in dangling):continue
                if float(end.get('max_real',0.))>1e-6:continue
                if min((end[c] for c in end['community'] if c in 'MSP'),default=float('inf'))<1e-6:continue
                key=(end['kind'],end['community'],end['invader'],*np.round(uv,6))
                if key in retried_ends:continue
                retried_ends.add(key);retries+=1
                tangent=uv-np.array([curve[neighbor]['u'],curve[neighbor]['v']])
                first_axis=1-int(np.argmax(abs(tangent)))
                # Try the alternate solved control if the first chart is singular.
                for solved_axis in (first_axis,1-first_axis):
                    seed=dict(curve[neighbor],solved_axis=solved_axis)
                    try:
                        event=native.correct_event(base,axes,seed,seed['kind'],seed['invader'],solved_axis)
                        if add_event(event,iteration,allow_extension=True):added+=1;break
                    except (RuntimeError,ValueError,ArithmeticError,np.linalg.LinAlgError) as exc:
                        dataset['diagnostics'].append(dict(refinement_round=iteration,reason='Endpoint retry: '+str(exc)[:200]))
        # Feed all local checks back into region classification, not only ones
        # selected by the next random region sampling pass.
        for region in dataset['regions']:
            from shapely.geometry import Point
            old={(s['u'],s['v']) for s in region['samples']}
            for uv,roots in cache.items():
                if uv not in old and region['polygon'].contains(Point(*uv)) and region['polygon'].boundary.distance(Point(*uv))>SAMPLE_MARGIN:
                    region['samples'].append(dict(u=uv[0],v=uv[1]))
        classify()
        after=unresolved_area(dataset)
        history.append(dict(round=iteration,local_searches=searches,endpoint_retries=retries,new_curves=added,new_curve_points=insertions,
                            new_checks=len(cache)-checked_before,unresolved_area_before=before,unresolved_area_after=after))
        if on_round is not None:on_round(dataset,list(history))
        if after <= MAP_PIXEL_AREA:
            stop_reason = 'below_map_resolution'
            break
        stalled=stalled+1 if not added and not insertions and after>=before-1e-8 else 0
        if not searches and not retries:
            stop_reason='no_new_candidates';break
        if stalled>=3:
            stop_reason='stalled';break
    dataset['refinement']=dict(rounds=history,equilibrium_checks=len(cache),
        stop_reason='resolved' if not any(r['label']=='?' for r in dataset['regions']) else stop_reason,
        unresolved_regions=sum(r['label']=='?' for r in dataset['regions']),
        unresolved_area=unresolved_area(dataset), map_pixel_area=MAP_PIXEL_AREA,
        geometry_actions=len(dataset.get('geometry_diagnostics',[])))
    dataset['scan']=[r for roots in cache.values() for r in roots]
    return dataset
