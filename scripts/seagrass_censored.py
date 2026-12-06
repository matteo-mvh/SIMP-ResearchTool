"""Range-restricted thresholds and full-threshold identification bounds.
A clipped threshold is an estimand on the tested interval, not an estimate of
an unobserved collapse point. Monotone direction is a working assumption.
"""
import json, math
from collections import defaultdict, Counter
from pathlib import Path
import numpy as np

DIRECTION={'N_wc':-1,'kw':-1,'H':-1,'I_0':1}
METRICS=('invasion','persistence')
COLORS=('#2878b5','#198754')


def interval(r,d,a,b):
    s=r['status']; unknown=(-math.inf,math.inf,a,b,'unknown')
    if s=='single':
        ts=json.loads(r['transitions'])
        if len(ts)!=1:raise ValueError('Invalid single threshold')
        t=ts[0]
        if int(t['direction'])!=d:return unknown
        lo,hi=float(t['lo']),float(t['hi'])
        if not a-1e-10*max(1,abs(a))<=lo<=hi<=b+1e-10*max(1,abs(b)):raise ValueError('Threshold outside scan')
        return lo,hi,max(a,lo),min(b,hi),'resolved'
    if s not in ('all_yes','all_no'):return unknown
    right=(s=='all_yes')==(d==-1)
    return (b,math.inf,b,b,'right_censored') if right else (-math.inf,a,a,a,'left_censored')


def width(i,p,d):
    # Never subtract like infinities: lower is finite/-inf, upper finite/+inf.
    if d==-1:return p[0]-i[1],p[1]-i[0],p[2]-i[3],p[3]-i[2]
    return i[0]-p[1],i[1]-p[0],i[2]-p[3],i[3]-p[2]


def quantiles(lo,hi):
    """Empirical inverse-CDF order statistics; valid for infinite endpoints."""
    lo,hi=sorted(lo),sorted(hi);n=len(lo)
    if n==0:raise ValueError('Empty ensemble')
    return {f'{q}_{side}':arr[max(0,math.ceil(p*n)-1)] for q,p in [('q10',.1),('median',.5),('q90',.9)] for side,arr in [('lo',lo),('hi',hi)]}


def bounds_from_points(rows):
    out={}
    for r in rows:
        if r['kind']!='curve':continue
        g=r['group'];x=float(r['x']);a,b=out.get(g,(x,x));out[g]=(min(a,x),max(b,x))
    return out


def build(brackets,joint,n):
    scans=bounds_from_points(joint);groups=defaultdict(dict);meta={}
    for r in brackets:
        g=r['group'];k=(r['sample'],r['metric'])
        if k in groups[g]:raise ValueError('Duplicate threshold row')
        groups[g][k]=r;meta[g]=r
    directions_by_form=defaultdict(set)
    for g,rr in groups.items():
        r=meta[g];key=r['focal'];form=r['formulation'];ds=directions_by_form[key,form]
        ds.update(int(t['direction']) for v in rr.values() if v['status']=='single' for t in json.loads(v['transitions']))
        if key in DIRECTION:ds.add(DIRECTION[key])
    samples=[];summary=[];widths=[]
    for g,rr in groups.items():
        ids=sorted({s for s,m in rr},key=int)
        if len(ids)!=n or len(rr)!=2*n:raise ValueError('Incomplete paired threshold ensemble')
        a,b=scans[g];r=meta[g];key=r['focal'];c=r['context'];form=r['formulation']
        directions=directions_by_form[key,form] or {-1,1} # both hypotheses if no direction detected
        for d in sorted(directions):
            base=dict(group=g,focal=key,context=c,formulation=form,direction=d,scan_min=a,scan_max=b,n_total=n)
            metrics={m:[] for m in METRICS};ww=[]
            for s in ids:
                i,p=(interval(rr[s,m],d,a,b) for m in METRICS)
                for m,z in zip(METRICS,(i,p)):metrics[m].append(z)
                w=width(i,p,d);ww.append(w)
                samples.append(dict(base,sample=s,invasion_status=i[4],persistence_status=p[4],invasion_full_lo=i[0],invasion_full_hi=i[1],invasion_scan_lo=i[2],invasion_scan_hi=i[3],persistence_full_lo=p[0],persistence_full_hi=p[1],persistence_scan_lo=p[2],persistence_scan_hi=p[3],width_full_lo=w[0],width_full_hi=w[1],width_scan_lo=w[2],width_scan_hi=w[3]))
            for m,zz in metrics.items():
                counts=Counter(z[4] for z in zz)
                summary.append(dict(base,metric=m,**{f'n_{k}':counts[k] for k in ('resolved','left_censored','right_censored','unknown')},**{f'full_{k}':v for k,v in quantiles([z[0] for z in zz],[z[1] for z in zz]).items()},**{f'scan_{k}':v for k,v in quantiles([z[2] for z in zz],[z[3] for z in zz]).items()}))
            widths.append(dict(base,**{f'full_{k}':v for k,v in quantiles([z[0] for z in ww],[z[1] for z in ww]).items()},**{f'scan_{k}':v for k,v in quantiles([z[2] for z in ww],[z[3] for z in ww]).items()},n_definite_positive=sum(z[0]>0 for z in ww),n_definite_negative=sum(z[1]<0 for z in ww),n_scan_positive=sum(z[2]>0 for z in ww),n_scan_negative=sum(z[3]<0 for z in ww),n_full_uncertain=sum(z[0]<=0<=z[1] for z in ww)))
    return samples,summary,widths


def helpers():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from scripts.seagrass_plots import axis_label,save
    return plt,axis_label,save


def cval(r):return None if r['context'] in ('',None) else float(r['context'])


def ordered(rr):return sorted(rr,key=lambda r:-math.inf if cval(r) is None else cval(r))


def xcoords(rr):
    cc=[cval(r) for r in rr];return np.arange(len(cc),dtype=float) if len(cc)==1 or None in cc else np.asarray(cc)


def tidy(ax):
    ax.spines[['top','right']].set_visible(False);ax.grid(axis='y',alpha=.16);ax.set_axisbelow(True)


def band(ax,x,rr,color,name,ls='-'):
    # Two median bounds rather than a made-up point estimate when unresolved.
    a,b,c,d=(np.asarray([r[k] for r in rr]) for k in ('scan_q10_lo','scan_q90_hi','scan_median_lo','scan_median_hi'))
    if len(x)==1:
        ax.plot([x[0],x[0]],[a[0],b[0]],color=color,lw=8,alpha=.22,solid_capstyle='butt')
        ax.plot([x[0],x[0]],[c[0],d[0]],color=color,lw=2.5,marker='_',ms=12,label=name)
    else:
        ax.fill_between(x,a,b,color=color,alpha=.16)
        ax.fill_between(x,c,d,color=color,alpha=.30)
        ax.plot(x,c,ls,color=color,lw=2,label=name)
        ax.plot(x,d,ls,color=color,lw=1,alpha=.75)


def compare_axes(ax,v,rr,label):
    if len(rr)==1:
        c=cval(rr[0]);ax.set_xticks([0],['Fixed conditions' if c is None else f'{v["context_axis"]} = {c:g}']);ax.set_xlim(-.5,.5)
    else:
        ax.set_xlabel(label(v['context_axis']))
        if v['context_axis']=='K_z':ax.set_xscale('log')
    tidy(ax)


def threshold_plots(folder,v,rows):
    plt,label,save=helpers();groups=defaultdict(list)
    for r in rows:groups[r['focal'],r['formulation']].append(r)
    for key in dict.fromkeys(k for k,f in groups):
        forms=[f for k,f in groups if k==key]
        for fi,form in enumerate(forms,1):
            rr=groups[key,form];dirs=sorted({r['direction'] for r in rr});fig,axs=plt.subplots(1,len(dirs),figsize=(7.1*len(dirs),4.4),squeeze=False,layout='constrained')
            for ax,d in zip(axs[0],dirs):
                both=[]
                for mi,m in enumerate(METRICS):
                    ss=ordered([r for r in rr if r['direction']==d and r['metric']==m]);x=xcoords(ss)
                    # Side-by-side when only one conditioning value.
                    if len(x)==1:x=x+(-.08 if mi==0 else .08)*max(abs(x[0]),1)
                    band(ax,x,ss,COLORS[mi],m.capitalize(),'-' if mi==0 else '--');both.append(ss)
                ss=both[0];a,b=ss[0]['scan_min'],ss[0]['scan_max']
                ax.axhline(a,color='.55',lw=.8,ls=':');ax.axhline(b,color='.55',lw=.8,ls=':',label='Scan limits')
                if key=='K_z':ax.set_yscale('log')
                else:ax.set_ylim(a-.04*(b-a),b+.04*(b-a))
                ax.set_ylabel('Scan-limited critical '+label(key));compare_axes(ax,v,ss,label)
                if len(dirs)>1:ax.text(.02,.98,'Loss' if d==-1 else 'Gain',transform=ax.transAxes,va='top',fontsize=9)
                if len(forms)>1:ax.text(.02,.03,form,transform=ax.transAxes,fontsize=8)
                from matplotlib.patches import Patch
                handles,labels=ax.get_legend_handles_labels();handles.append(Patch(facecolor='.5',alpha=.16,label='10–90% envelope'));ax.legend(handles=handles,frameon=False,fontsize=9,loc='best')
            save(fig,folder,'threshold_'+key+(f'_{fi:02d}' if len(forms)>1 else ''))


def width_plots(folder,v,rows):
    plt,label,save=helpers();groups=defaultdict(list)
    for r in rows:groups[r['focal'],r['formulation']].append(r)
    for idx,((key,form),rr) in enumerate(groups.items(),1):
        dirs=sorted({r['direction'] for r in rr});fig,axs=plt.subplots(1,len(dirs),figsize=(7.1*len(dirs),4.4),squeeze=False,layout='constrained')
        for ax,d in zip(axs[0],dirs):
            ss=ordered([r for r in rr if r['direction']==d]);x=xcoords(ss)
            band(ax,x,ss,'#8054a2','Median bounds')
            ax.axhline(0,color='.45',ls=':',lw=1);ax.set_ylabel('Scan-limited width: '+label(key));compare_axes(ax,v,ss,label)
            if len(dirs)>1:ax.text(.02,.98,'Loss' if d==-1 else 'Gain',transform=ax.transAxes,va='top',fontsize=9)
            if len(groups)>1:ax.text(.02,.03,form,transform=ax.transAxes,fontsize=8)
            from matplotlib.patches import Patch
            handles,_=ax.get_legend_handles_labels();handles.append(Patch(facecolor='#8054a2',alpha=.16,label='10–90% envelope'));ax.legend(handles=handles,frameon=False,fontsize=9)
        save(fig,folder,f'paired_width_{key}_{idx:02d}')


def scatter_plots(folder,v,rows):
    plt,label,save=helpers();groups=defaultdict(list)
    for r in rows:groups[r['focal'],r['formulation']].append(r)
    for idx,((key,form),rr) in enumerate(groups.items(),1):
        cs=sorted({cval(r) for r in rr},key=lambda c:-math.inf if c is None else c)
        for page in range(0,len(cs),6):
            cc=cs[page:page+6];nc=min(3,len(cc));nr=(len(cc)+nc-1)//nc
            fig,axs=plt.subplots(nr,nc,figsize=(4.5*nc,4.2*nr),squeeze=False,layout='constrained')
            for ax,c in zip(axs.flat,cc):
                sub=[r for r in rr if cval(r)==c];a,b=sub[0]['scan_min'],sub[0]['scan_max'];ax.plot([a,b],[a,b],':',color='.55');tidy(ax)
                for r in sub:
                    i,p=r['invasion_status'],r['persistence_status']
                    if 'unknown' in (i,p):continue
                    x=(r['invasion_scan_lo']+r['invasion_scan_hi'])/2;y=(r['persistence_scan_lo']+r['persistence_scan_hi'])/2
                    censor=i!='resolved' or p!='resolved';positive=r['width_full_lo']>0;negative=r['width_full_hi']<0
                    color='#8054a2' if positive else '#d28644' if negative else '#8193a2'
                    # Open markers are clipped/censored, not actual threshold points.
                    ax.scatter(x,y,s=24,marker='o' if r['direction']==-1 else '^',edgecolors=color,facecolors='none' if censor else color,alpha=.8,clip_on=False)
                if key=='K_z':ax.set(xscale='log',yscale='log',xlim=(a*.85,b*1.15),ylim=(a*.85,b*1.15))
                else:pad=(b-a)*.045;ax.set(xlim=(a-pad,b+pad),ylim=(a-pad,b+pad))
                ax.set_aspect('equal',adjustable='box');ax.set(xlabel='Invasion threshold',ylabel='Persistence threshold')
                if c is not None:ax.text(.04,.96,f'{v["context_axis"]} = {c:g}',transform=ax.transAxes,va='top',fontsize=9)
                ax.text(.96,.04,'Open = censored',transform=ax.transAxes,ha='right',fontsize=8,color='.35')
            for ax in list(axs.flat)[len(cc):]:ax.set_visible(False)
            save(fig,folder,f'paired_scatter_{key}_{idx:02d}_{page//6+1:02d}')


def reference_fraction(folder,v,joint,probrows):
    """Select an evaluated baseline profile; never interpolate depth or conditions."""
    from matplotlib.ticker import PercentFormatter
    plt,label,save=helpers();h=float(v['H']);axis=v['context_axis'];ref=float(v[axis]) if axis not in ('None','N_wc') else None
    # Legacy runs that sampled environmental controls cannot represent fixed reference conditions.
    if set(json.loads(v.get('ranges','{}')))&{'H','kw','I_0','tau_D','K_z','N_wc'}:
        if set(json.loads(v.get('ranges','{}')))&({'H','kw','I_0','tau_D','K_z'}-({axis} if axis!='None' else set())):
            print('Reference nitrogen plot skipped: legacy run sampled other environmental controls.');return
    eligible=[r for r in joint if r['focal']=='N_wc' and (r['kind']=='reference' or (r['kind']=='curve' and (axis in ('None','N_wc') and cval(r) is None or ref is not None and cval(r) is not None and math.isclose(cval(r),ref,rel_tol=1e-10,abs_tol=1e-12))))]
    forms=defaultdict(list)
    for r in eligible:forms[r['formulation']].append(r)
    if not forms:
        if any(r['focal']=='N_wc' for r in joint):print(f'No evaluated nitrogen profile at the configured reference conditions (H={h:g} m); no reference plot created.')
        return
    for idx,(form,rr) in enumerate(forms.items(),1):
        # Prefer dedicated reference only if present; never mix two profiles.
        rr=sorted([r for r in rr if r['kind']==('reference' if any(z['kind']=='reference' for z in rr) else 'curve')],key=lambda r:float(r['x']))
        x=np.array([float(r['x']) for r in rr]);fig,ax=plt.subplots(figsize=(7,4.2),layout='constrained')
        for mi,m in enumerate(METRICS):
            selected=sorted([p for p in probrows if p['kind']==rr[0]['kind'] and p['focal']=='N_wc' and p['formulation']==form and cval(p)==cval(rr[0]) and p['metric']==m],key=lambda p:float(p['x']))
            if len(selected)!=len(x) or not np.allclose([float(p['x']) for p in selected],x):raise ValueError('Reference probability grid mismatch')
            lo=np.array([float(p['lower']) for p in selected]);hi=np.array([float(p['upper']) for p in selected]);ax.fill_between(x,lo,hi,color=COLORS[mi],alpha=.18);ax.plot(x,lo,'-' if mi==0 else '--',color=COLORS[mi],lw=2.2,label=m.capitalize())
        ax.plot(x,[r['bistability_detected'] for r in rr],':',lw=2.2,color='#8054a2',label='Detected / inferred bistability');ax.set(xlabel=label('N_wc'),ylabel='Fraction of parameter sets',ylim=(0,1.02));ax.yaxis.set_major_formatter(PercentFormatter(1));tidy(ax);ax.legend(frameon=False);ax.text(.03,.04,f'H = {h:g} m'+(' | '+form if len(forms)>1 else ''),transform=ax.transAxes,fontsize=9)
        save(fig,folder,'reference_nitrogen_fraction'+(f'_{idx:02d}' if len(forms)>1 else ''))
