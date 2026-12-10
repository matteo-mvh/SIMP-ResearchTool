"""Diagnostics from already computed 1D equilibria and verified cycle samples.
No continuation, equilibrium search or time integration is performed here.
Fluxes use a common areal nitrogen basis; rates use d^-1.
"""
from dataclasses import replace
import csv
from pathlib import Path
import numpy as np
from model.shared_eqn import resource_expressions, detritus_resource_expressions, production_expressions, background_losses, interaction_losses, light_factor, nutrient_factor, growth_expressions, attenuation_components

SPECIES = ('M', 'S', 'P')
NAMES = ('Macroalgae', 'Eelgrass', 'Phytoplankton')
INTERACTION = ('Mesograzer grazing', 'Macroalgal mortality', 'Grazing closure')
KEYS = ('biomass_area', 'N', 'I', 'light_factor', 'nutrient_factor', 'combined_factor',
        'production_rate', 'mortality_rate', 'interaction_rate', 'net_rate',
        'production_flux', 'mortality_flux', 'interaction_flux', 'net_flux',
        'atten_water', 'atten_phyto', 'atten_macro', 'atten_seagrass', 'atten_total')


def evaluate_fluxes(states, p, detritus=0.):
    """Evaluate arrays in model order M,S,P (P volumetric); accepts (3,n).
    Losses are signed negative. Eelgrass has no modeled N limitation (NaN).
    Rates remain defined at zero biomass, where net rate is invasion growth.
    """
    y = np.asarray(states, dtype=float)
    if y.ndim == 1: y = y[:, None]
    if y.ndim != 2 or y.shape[0] != 3 or not np.isfinite(y).all():
        raise ValueError('Expected finite SIMP state array (3,n)')
    M,S,P = y
    light,N = detritus_resource_expressions(M,S,P,detritus,p,np.exp) if p.tau_D else resource_expressions(M,S,P,p,np.exp)
    I = np.asarray(light)
    L = light_factor(I,np.array([p.K_I_M,p.K_I_S,p.K_I_P])[:,None])
    F = np.array([nutrient_factor(N,p.K_N_M),np.full_like(N,np.nan),nutrient_factor(N,p.K_N_P)])
    combined = L * np.array([F[0],np.ones_like(N),F[2]])
    prod = np.asarray(production_expressions(I,N,p))
    mort = -np.broadcast_to(np.asarray(background_losses(p))[:,None],y.shape)
    inter = -np.asarray(interaction_losses(M,S,P,p))
    net = prod+mort+inter if p.tau_D else np.asarray(growth_expressions(M,S,P,p,np.exp))
    biomass = y*np.array([1.,1.,p.H])[:,None]
    water,phyto,macro,seagrass = attenuation_components(M,S,P,p)
    detrital_shade = np.array([[1.],[1.],[.5]])*(p.H*p.k_D*detritus) if p.tau_D else np.zeros_like(y)
    data = dict(zip(KEYS,(biomass,np.broadcast_to(N,y.shape),I,L,F,combined,
        prod,mort,inter,net,prod*biomass,mort*biomass,inter*biomass,net*biomass,
        water,phyto,macro,seagrass,water+phyto+macro+seagrass+detrital_shade)))
    if p.tau_D:
        data["atten_detritus"] = np.broadcast_to(detrital_shade,y.shape)
    return data


def cycle_flux_statistics(states,p):
    """Uniform samples from one verified period, including both endpoints.
    Trapezoidal time means; extrema are sampled approximations, not bounds.
    """
    if np.asarray(states).ndim != 2 or np.asarray(states).shape[1]<2:
        raise ValueError('Cycle must contain at least two time samples')
    data = evaluate_fluxes(states[:3],p,states[3] if p.tau_D else 0.)
    rows=[]
    for i,c in enumerate(SPECIES):
        row={'species':c}
        for key,values in data.items():
            a=values[i]
            if np.isnan(a).all():
                row.update({key+'_mean':None,key+'_min':None,key+'_max':None})
            else:
                if not np.isfinite(a).all():raise ValueError('Nonfinite cycle diagnostic '+key)
                row.update({key+'_mean':float(np.mean((a[:-1]+a[1:])*.5)),
                            key+'_min':float(a.min()),key+'_max':float(a.max())})
        rows.append(row)
    return rows


def write_csv(path,rows):
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with Path(path).open('w',encoding='utf-8',newline='') as f:
        if fields:
            w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)


def equilibrium_diagnostics(data,base,axis):
    """Preserve branch identity and arclength order, including at folds."""
    paths=[]
    for branch,path in enumerate(data['paths'],1):
        rows=[]
        for i,r in enumerate(path):
            p=replace(base,H=float(data['H']),**{axis.name:float(r['x'])})
            vals=evaluate_fluxes([r[c] for c in SPECIES],p,r.get('D',0.))
            for j,c in enumerate(SPECIES):
                row=dict(H=p.H,x=float(r['x']),u=float(r['u']),branch=branch,point=i,
                         community=r['community'],stability=r['stability'],species=c,
                         resident=c in r['community'])
                row.update({k:float(v[j,0]) if np.isfinite(v[j,0]) else None for k,v in vals.items()})
                rows.append(row)
        if rows:paths.append(rows)
    return paths


# Each panel uses only one species and one diagnostic family.
PROCESS_COLORS=('#258c58','#c43c39','#d97706','#303030')
LIMIT_COLORS=('#d97706','#347bb7','#258c58')
SHADE_COLORS=('#777777','#347bb7','#d97706','#258c58','#303030')


def panel_spec(i,j):
    if j in (0,1):
        suffix='flux' if j==0 else 'rate'
        return [(k+'_'+suffix,l,c) for k,l,c in zip(('production','mortality','interaction','net'),
            ('Production','Natural mortality',INTERACTION[i],'Net'),PROCESS_COLORS)]
    if j==2:
        return [(k,l,c) for k,l,c in zip(('light_factor','nutrient_factor','combined_factor'),
            ('Light','Nitrogen','Combined'),LIMIT_COLORS) if not (i==1 and k!='light_factor')]
    return [(k,l,c) for k,l,c in zip(('atten_water','atten_phyto','atten_macro','atten_seagrass','atten_total'),
        ('Water','Phytoplankton','Macroalgae','Eelgrass','Total'),SHADE_COLORS)
        if not (k=='atten_macro' and i==2 or k=='atten_seagrass' and i!=1)]


def diagnostic_figure(paths,cycle_rows,community,H,axis,folder):
    from scripts.continuation_plots import plt,save,axis_label,segments,STYLES
    from matplotlib.lines import Line2D
    periodic=cycle_rows is not None
    fig,axes=plt.subplots(3,4,figsize=(15,9),sharex=True,layout='constrained')
    titles=('Areal flux balance','Per-capita rates','Resource factors','Optical depth')
    units=('mmol N m$^{-2}$ d$^{-1}$','d$^{-1}$','Dimensionless','Dimensionless')
    for i,c in enumerate(SPECIES):
        for j,ax in enumerate(axes[i]):
            if i==0:ax.set_title(titles[j])
            if j==0:ax.set_ylabel(NAMES[i]+'\n'+units[j])
            else:ax.set_ylabel(units[j])
            if i==2:ax.set_xlabel(axis_label(axis, multiline=True))
            ax.set_xlim(axis.low,axis.high);ax.grid(alpha=.14)
            if j<=1:ax.axhline(0,color='.6',lw=.6,zorder=0)
            if j==2:ax.set_ylim(-.03,1.03)
            if not periodic and c not in community and j==0:
                ax.text(.5,.5,'Absent — zero flux',ha='center',va='center',transform=ax.transAxes,fontsize=9)
                continue
            if not periodic and c not in community and j==1:
                ax.text(.02,.98,'Net = invasion rate',transform=ax.transAxes,ha='left',va='top',fontsize=8)
            if i==1 and j==2:
                ax.text(.02,.03,'N limitation not modeled',transform=ax.transAxes,fontsize=8)
            spec=panel_spec(i,j)
            for key,label,color in spec:
                if periodic:
                    rs=[r for r in cycle_rows if r['species']==c and r.get(key+'_mean') is not None]
                    if rs:
                        x=[r['x'] for r in rs];mean=[r[key+'_mean'] for r in rs]
                        ax.vlines(x,[r[key+'_min'] for r in rs],[r[key+'_max'] for r in rs],color=color,alpha=.33,lw=.9)
                        ax.scatter(x,mean,color=color,s=10,zorder=3)
                else:
                    for path in paths:
                        rs=[r for r in path if r['species']==c]
                        for seg,stability in segments(rs):
                            ax.plot([r['x'] for r in seg],[r[key] for r in seg],color=color,ls=STYLES[stability],
                                    lw=1.5,marker='.' if len(seg)==1 else None,ms=4)
            if j==3:ax.set_ylim(bottom=0)
            ax.legend(handles=[Line2D([],[],color=color,lw=1.5,label=label) for _,label,color in spec],
                      loc='best',fontsize=7,frameon=False)
    fig.suptitle(f'SIMP flux diagnostics · {"Verified MSP cycles" if periodic else community+" equilibria"} · H = {H:g} m')
    if periodic:
        fig.supxlabel('Dots: period means; vertical ranges: sampled minima and maxima. Independent verified locations only.',fontsize=8)
    else:
        present_styles={r['stability'] for path in paths for r in path}
        fig.legend(handles=[Line2D([],[],color='black',ls=ls,label=s.title()) for s,ls in STYLES.items() if s in present_styles],
                   loc='outside lower center',ncol=3,frameon=False,fontsize=9)
    name=f'fluxes_{axis.name}_H{H:g}_{"periodic" if periodic else community}'
    save(fig,folder,name)
    return name


def write_diagnostics(data,base,axis,folder,checkpoint=lambda _:None, *, render=True):
    H=float(data['H']);folder=Path(folder);figures=folder/'figures'
    paths=equilibrium_diagnostics(data,base,axis)
    rows=[r for path in paths for r in path]
    write_csv(folder/f'equilibrium_fluxes_H{H:g}.csv',rows)
    cycles=[];missing=[]
    for r in data.get('stable_orbits',[]):
        stats=r.get('flux_statistics')
        if not stats:missing.append(float(r['x']));continue
        cycles.extend(dict(H=H,x=float(r['x']),u=float(r['u']),period=float(r['period']),**a) for a in stats)
    if cycles:write_csv(folder/f'cycle_fluxes_H{H:g}.csv',cycles)
    names=[]
    from scripts.continuation_plots import plt
    with plt.rc_context({'pdf.fonttype':42,'ps.fonttype':42,'font.size':9}):
        for c in (dict.fromkeys(path[0]['community'] for path in paths) if render else ()):
            checkpoint(f'H={H:g} m · Flux diagnostics · {c}')
            names.append(diagnostic_figure([path for path in paths if path[0]['community']==c],None,c,H,axis,figures))
        if cycles and render:
            checkpoint(f'H={H:g} m · Periodic flux diagnostics')
            names.append(diagnostic_figure([],cycles,'MSP',H,axis,figures))
    return dict(equilibrium_rows=len(rows),cycle_rows=len(cycles),missing_cycle_flux_locations=missing,
                figures=names,flux_basis='areal, signed losses; P multiplied by H',
                cycle_summary='trapezoidal mean and sampled extrema; no additional integration')
