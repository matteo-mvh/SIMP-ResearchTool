"""Matched seagrass threshold and equilibrium coexistence post-processing."""
import argparse,csv,json,math
from collections import defaultdict,Counter
from pathlib import Path
import numpy as np

TOL=1e-8  # match model.seagrass_metrics.recovery_metrics
JOINT=('both_yes','persistence_only','both_no','invasion_only','unresolved')
JOINT_LABELS=('Invasion + persistence','Persistence only','Neither','Invasion only','Unresolved')
COLORS=('#308d72','#9467bd','#b8bec5','#d88a39','#e1e3e5')


def number(x):
    return None if x in ('',None) else float(x)


def read(folder,name):
    with (folder/name).open(encoding='utf-8-sig',newline='') as f:yield from csv.DictReader(f)


def write(folder,name,rows):
    if not rows:return
    with (folder/name).open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def pair(a,b):
    """Positive width = persistence possible under less favourable conditions."""
    out=dict(invasion_status=a['status'],persistence_status=b['status'],direction=None,
             invasion_lo=None,invasion_hi=None,persistence_lo=None,persistence_hi=None,
             invasion_mid=None,persistence_mid=None,width_lo=None,width_mid=None,width_hi=None,
             classification='not_paired')
    if a['status']!='single' or b['status']!='single':return out
    i,p=(json.loads(r['transitions']) for r in (a,b))
    if len(i)!=1 or len(p)!=1:raise ValueError('Single threshold must contain one bracket')
    i,p=i[0],p[0];d=int(i['direction'])
    if d!=int(p['direction']):out['classification']='opposite_direction';return out
    if d not in (-1,1):raise ValueError('Invalid transition direction')
    il,ih,pl,ph=map(float,(i['lo'],i['hi'],p['lo'],p['hi']))
    if not all(map(math.isfinite,(il,ih,pl,ph))) or il>ih or pl>ph:raise ValueError('Invalid threshold bracket')
    lo,hi=(pl-ih,ph-il) if d==-1 else (il-ph,ih-pl)
    im,pm=(il+ih)/2,(pl+ph)/2
    return dict(out,direction=d,invasion_lo=il,invasion_hi=ih,persistence_lo=pl,persistence_hi=ph,
                invasion_mid=im,persistence_mid=pm,width_lo=lo,width_mid=(lo+hi)/2,width_hi=hi,
                classification='positive' if lo>0 else 'negative' if hi<0 else 'overlap_zero')


def paired_rows(folder,n):
    matches={};out=[]
    for r in read(folder,'threshold_brackets.csv'):
        key=(r['group'],r['sample']);slot=matches.setdefault(key,{})
        if r['metric'] in slot:raise ValueError(f'Duplicate threshold record {key}')
        slot[r['metric']]=r
    groups=Counter()
    for (g,s),m in matches.items():
        if set(m)!={'invasion','persistence'}:raise ValueError(f'Missing paired metric {(g,s)}')
        a,b=m['invasion'],m['persistence'];fields=('focal','context','formulation')
        if any(a[k]!=b[k] for k in fields):raise ValueError(f'Mismatched metadata {(g,s)}')
        out.append(dict(group=g,sample=s,**{k:a[k] for k in fields},**pair(a,b)));groups[g]+=1
    if any(v!=n for v in groups.values()):raise ValueError('Incomplete threshold ensemble')
    return out


def classify(r):
    """A face-attracting resident with negative S invasion is full-space stable.
    A mixed-resident case may therefore contain detected bistability even if
    the aggregate invasion metric is unresolved. No claim of exhaustive roots.
    """
    i,p=number(r['invasion']),number(r['persistence']);lam=number(r['lambda_min'])
    if r.get('error'):return 'unresolved',False,True
    joint={(1,1):'both_yes',(0,1):'persistence_only',(0,0):'both_no',(1,0):'invasion_only'}.get((i,p),'unresolved')
    detected=p==1 and lam is not None and math.isfinite(lam) and lam < -TOL and int(r['resident_count'] or 0)>0
    inferred=r.get('point_source')=='event_interval' and i==0 and p==1
    detected=detected or inferred
    # Report diagnostic uncertainty separately from detected coexistence.
    unresolved=not detected and (joint=='unresolved' or r.get('certification_incomplete','').lower()=='true' or (p==1 and i==0))
    return joint,detected,unresolved


def joint_rows(folder,n):
    counts=defaultdict(Counter)
    for r in read(folder,'point_metrics.csv'):
        k=tuple(r[t] for t in ('group','kind','focal','context_axis','context','formulation','x','y_axis','y'))
        j,b,u=classify(r);c=counts[k];c[j]+=1;c['n']+=1;c['bistability_detected']+=b;c['bistability_unresolved']+=u;c['bistability_inferred']+=bool(b and r.get('point_source')=='event_interval');c['bistability_direct']+=bool(b and r.get('point_source')!='event_interval');c['event_interval_fraction']+=r.get('point_source')=='event_interval'
    out=[]
    for k,c in counts.items():
        if c['n']!=n:raise ValueError(f'Incomplete point ensemble at {k}: {c["n"]}/{n}')
        out.append(dict(zip(('group','kind','focal','context_axis','context','formulation','x','y_axis','y'),k),n=n,**{j:c[j]/n for j in (*JOINT,'bistability_detected','bistability_unresolved','bistability_inferred','bistability_direct','event_interval_fraction')}))
    return out


def context(r):return number(r['context'])


def sort_context(x):return -math.inf if x is None else x


def width_summary(rows):
    grouped=defaultdict(list)
    for r in rows:grouped[r['focal'],r['formulation'],context(r)].append(r)
    out=[]
    for (key,form,c),rr in grouped.items():
        for d in (-1,1):
            sel=[r for r in rr if r['direction']==d];n=len(rr)
            q=np.quantile([r['width_mid'] for r in sel],[.1,.5,.9]) if sel else [None]*3
            # Quantiles of interval endpoints bound the corresponding midpoint quantile.
            qlo=np.quantile([r['width_lo'] for r in sel],[.1,.5,.9]) if sel else [None]*3
            qhi=np.quantile([r['width_hi'] for r in sel],[.1,.5,.9]) if sel else [None]*3
            co=Counter(r['classification'] for r in sel)
            out.append(dict(focal=key,formulation=form,context=c,direction=d,n_total=n,n_paired=len(sel),
                            q10=q[0],median=q[1],q90=q[2],q10_lower=qlo[0],median_lower=qlo[1],q90_lower=qlo[2],q10_upper=qhi[0],median_upper=qhi[1],q90_upper=qhi[2],
                            n_positive=co['positive'],n_negative=co['negative'],n_overlap_zero=co['overlap_zero'],n_other_or_unpaired=n-len(sel)))
    return out


def axes_helpers():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from scripts.seagrass_plots import axis_label,save
    return plt,axis_label,save


def style(ax):
    ax.spines[['top','right']].set_visible(False);ax.grid(alpha=.15);ax.set_axisbelow(True)


def ctitle(v,c):return 'No additional comparison' if c is None else f'{v["context_axis"]} = {c:g}'


def widths(folder,v,rows,summary):
    plt,label,save=axes_helpers();from matplotlib.ticker import PercentFormatter
    groups=defaultdict(list)
    for r in summary:groups[r['focal'],r['formulation']].append(r)
    for idx,((key,form),rr) in enumerate(groups.items(),1):
        directions=[d for d in (-1,1) if any(r['direction']==d and r['n_paired'] for r in rr)] or [-1]
        fig,axs=plt.subplots(2,len(directions),figsize=(7.5*len(directions),7),squeeze=False,layout='constrained',gridspec_kw={'height_ratios':[2,1]})
        for j,d in enumerate(directions):
            ss=sorted((r for r in rr if r['direction']==d),key=lambda r:sort_context(r['context']));cs=[r['context'] for r in ss];x=np.arange(len(cs)) if None in cs else np.array(cs);ax,coverage=axs[:,j]
            for a in (ax,coverage):style(a)
            med=np.array([np.nan if r['median'] is None else r['median'] for r in ss]);qlo=np.array([np.nan if r['q10'] is None else r['q10'] for r in ss]);qhi=np.array([np.nan if r['q90'] is None else r['q90'] for r in ss]);ml=np.array([np.nan if r['median_lower'] is None else r['median_lower'] for r in ss]);mh=np.array([np.nan if r['median_upper'] is None else r['median_upper'] for r in ss])
            ax.axhline(0,color='#555555',ls=':',lw=1)
            if len(x)>1:
                ax.fill_between(x,qlo,qhi,color='#8f63b5',alpha=.25,label='10–90% of paired midpoint widths');ax.fill_between(x,ml,mh,color='#333333',alpha=.16,label='Median bracket uncertainty');ax.plot(x,med,'o-',color='#7047a0',lw=2,label='Median')
            elif np.isfinite(med[0]):
                ax.errorbar(x,med,yerr=[med-qlo,qhi-med],fmt='o',color='#7047a0',capsize=6,label='Median and 10–90%');ax.errorbar(x,med,yerr=[med-ml,mh-med],fmt='none',color='#333333',lw=4,label='Median bracket uncertainty')
            if not np.any(np.isfinite(med)):ax.text(.5,.55,'No comparable resolved pairs',transform=ax.transAxes,ha='center',fontweight='bold')
            else:ax.legend(frameon=False,fontsize=8)
            ax.set(title=('Loss' if d==-1 else 'Gain')+' with increasing parameter',ylabel='Signed width in '+label(key));ax.tick_params(labelbottom=False)
            bottom=np.zeros(len(x));bw=.65 if len(x)==1 else .78*min(np.diff(x))
            for k,name,color in [('n_positive','Positive, brackets separated','#7e55a6'),('n_overlap_zero','Brackets overlap zero','#b5a2c9'),('n_negative','Negative, brackets separated','#d78b55'),('n_other_or_unpaired','Other / unpaired','#dddddd')]:
                a=np.array([r[k]/r['n_total'] for r in ss]);coverage.bar(x,a,bottom=bottom,width=bw,color=color,label=name);bottom+=a
            coverage.set(ylim=(0,1),ylabel='All samples',xlabel='Comparison' if None in cs else label(v['context_axis']));coverage.yaxis.set_major_formatter(PercentFormatter(1));coverage.legend(frameon=False,fontsize=8,ncol=2,loc='upper center',bbox_to_anchor=(.5,-.17))
            if None in cs:coverage.set_xticks(x,['Unconditioned'])
        fig.suptitle(f'Paired hysteresis width | {label(key)}\n{form} · positive = persistence extends into less favourable conditions',fontweight='bold');save(fig,folder,f'paired_width_{key}_{idx:02d}')


def scatters(folder,v,rows):
    plt,label,save=axes_helpers();groups=defaultdict(list)
    for r in rows:groups[r['focal'],r['formulation']].append(r)
    for idx,((key,form),rr) in enumerate(groups.items(),1):
        cs=sorted({context(r) for r in rr},key=sort_context)
        for page in range(0,len(cs),6):
            cc=cs[page:page+6];nc=min(3,len(cc));nr=(len(cc)+nc-1)//nc
            fig,axs=plt.subplots(nr,nc,figsize=(4.8*nc,4.7*nr),squeeze=False,layout='constrained')
            for ax,c in zip(axs.flat,cc):
                group=[r for r in rr if context(r)==c];sel=[r for r in group if r['direction'] is not None];style(ax)
                if sel:
                    low=min(min(r['invasion_lo'],r['persistence_lo']) for r in sel);high=max(max(r['invasion_hi'],r['persistence_hi']) for r in sel)
                    if key=='K_z' and low>0:ax.set(xscale='log',yscale='log');low*=.85;high*=1.15
                    else:pad=max((high-low)*.06,abs(high)*.01,1e-12);low-=pad;high+=pad
                    ax.plot([low,high],[low,high],ls=':',color='#777777');ax.set(xlim=(low,high),ylim=(low,high),aspect='equal')
                    for d,marker in [(-1,'o'),(1,'^')]:
                        for k,color in [('positive','#7e55a6'),('negative','#d78b55'),('overlap_zero','#8394a3')]:
                            sub=[r for r in sel if r['direction']==d and r['classification']==k]
                            if sub:ax.scatter([r['invasion_mid'] for r in sub],[r['persistence_mid'] for r in sub],s=22,alpha=.72,c=color,marker=marker)
                else:ax.text(.5,.5,'No comparable resolved pairs',transform=ax.transAxes,ha='center')
                ax.set(title=f'{ctitle(v,c)} | {len(sel)}/{len(group)} paired',xlabel='Invasion threshold',ylabel='Persistence threshold')
            for a in list(axs.flat)[len(cc):]:a.set_visible(False)
            fig.suptitle(f'Paired thresholds | {label(key)}\n{form} · purple: positive; orange: negative; grey: bracket overlap · circles: loss; triangles: gain',fontsize=11,fontweight='bold');save(fig,folder,f'paired_scatter_{key}_{idx:02d}_{page//6+1:02d}')


def maps(folder,v,rows):
    plt,label,save=axes_helpers();from matplotlib.ticker import PercentFormatter
    groups=defaultdict(list)
    for r in rows:
        k=(r['kind'],r['focal'],r['formulation'],r['y_axis'],context(r) if r['kind']=='map' else None);groups[k].append(r)
    for idx,((kind,key,form,ykey,c),rr) in enumerate(groups.items(),1):
        xs=sorted({float(r['x']) for r in rr});ys=sorted({float(r['y']) for r in rr}) if kind=='map' else sorted({context(r) for r in rr},key=sort_context)
        lookup={(float(r['x']),float(r['y']) if kind=='map' else context(r)):r for r in rr}
        if len(lookup)!=len(rr):raise ValueError('Duplicate joint map coordinate')
        if len(ys)==1 and kind=='curve':
            fig,axs=plt.subplots(2,1,figsize=(8,6.6),sharex=True,layout='constrained');a,b=axs
            data=[[lookup[x,ys[0]][k] for x in xs] for k in JOINT];a.stackplot(xs,*data,labels=JOINT_LABELS,colors=COLORS,alpha=.9);a.legend(frameon=False,fontsize=8,ncol=2,loc='upper center',bbox_to_anchor=(.5,-.03));a.set_title('Joint invasion / persistence classification')
            det=np.array([lookup[x,ys[0]]['bistability_detected'] for x in xs]);u=np.array([lookup[x,ys[0]]['bistability_unresolved'] for x in xs]);b.fill_between(xs,det,det+u,color='#b5a2c9',alpha=.4,label='Additional unresolved cases');b.plot(xs,det,color='#7047a0',lw=2,label='Detected / inferred equilibrium bistability');b.legend(frameon=False,fontsize=9);b.set_xlabel(label(key));b.set_title('Coexistence of stable S-free and S-containing equilibria')
            for ax in axs:ax.set(ylim=(0,1),ylabel='Ensemble fraction');ax.yaxis.set_major_formatter(PercentFormatter(1));style(ax)
            if key=='K_z':b.set_xscale('log')
            fig.suptitle(f'{form} | {ctitle(v,ys[0])}',fontweight='bold')
        else:
            # Split off an unconditioned curve if one ever coexists with conditioned rows.
            if None in ys:raise ValueError('Cannot mix conditioned and unconditioned map coordinates')
            fig,axs=plt.subplots(2,3,figsize=(12,7),sharex=True,sharey=True,layout='constrained');fields=(*JOINT,'bistability_detected');titles=(*JOINT_LABELS,'Detected / inferred bistability')
            for ax,k,title in zip(axs.flat,fields,titles):
                arr=np.array([[lookup[x,y][k] if (x,y) in lookup else np.nan for x in xs] for y in ys]);im=ax.pcolormesh(xs,ys,arr,shading='auto',cmap='viridis',vmin=0,vmax=1);ax.set_title(title);ax.set_xlabel(label(key));ax.set_ylabel(label(ykey if kind=='map' else v['context_axis']))
                if key=='K_z':ax.set_xscale('log')
                if (ykey if kind=='map' else v['context_axis'])=='K_z':ax.set_yscale('log')
            fig.colorbar(im,ax=axs.ravel().tolist(),format=PercentFormatter(1),label='Fraction of all parameter sets');fig.suptitle(f'Joint outcomes and detected / inferred equilibrium bistability | {form}'+(f'\n{ctitle(v,c)}' if kind=='map' else ''),fontweight='bold')
        save(fig,folder,f'joint_bistability_{key}_{idx:02d}')


def render(folder,v):
    folder=Path(folder);n=int(v['sample_count']);figures=folder/'figures';figures.mkdir(exist_ok=True)
    # Map-only interaction runs have no threshold records. Preserve existing
    # joint classifier and all pointwise uncertainty information.
    with (folder/'threshold_brackets.csv').open(encoding='utf-8-sig',newline='') as f:
        has_curves=next(csv.DictReader(f),None) is not None
    if not has_curves and (folder/'probability_bounds.csv').exists():
        joint=joint_rows(folder,n)
        if joint and all(r['kind']=='map' for r in joint):
            write(folder,'joint_outcomes.csv',joint)
            from scripts.seagrass_interaction_maps import render as render_maps
            return render_maps(folder,v,joint)
    pairs=paired_rows(folder,n);summ=width_summary(pairs);joint=joint_rows(folder,n)
    write(folder,'paired_thresholds.csv',pairs);write(folder,'paired_hysteresis_summary.csv',summ);write(folder,'joint_outcomes.csv',joint)
    from scripts import seagrass_censored as censored
    brackets=list(read(folder,'threshold_brackets.csv'))
    samples,thresholds,widths_new=censored.build(brackets,joint,n)
    write(folder,'censored_thresholds.csv',samples)
    write(folder,'censored_threshold_summary.csv',thresholds)
    write(folder,'censored_width_summary.csv',widths_new)
    censored.threshold_plots(figures,v,thresholds)
    censored.width_plots(figures,v,widths_new)
    censored.scatter_plots(figures,v,samples)
    maps(figures,v,[r for r in joint if r['kind']!='reference'])
    censored.reference_fraction(figures,v,joint,list(read(folder,'probability_bounds.csv')))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('folder',type=Path);a=p.parse_args();render(a.folder,json.loads((a.folder/'config.json').read_text(encoding='utf-8-sig'))['parameters'])
