"""Time integration of the full conservative layered SIMP backend."""
import numpy as np
from scipy.integrate import solve_ivp
from scipy.signal import find_peaks
from scipy.optimize._numdiff import approx_derivative
from model.backend import get_backend
from model.shared_eqn import grazing, phyto_loss, seagrass_loss


def initial_state(b, initial):
    M,S,P = map(float,initial[:3]); D=float(initial[3]) if len(initial)>3 else 0.
    if min(M,S,P,D)<0 or M+P+D>b.p.N_wc or (D and not b.det):
        raise ValueError('Invalid initial areal nitrogen inventory')
    # All initial suspended and dissolved pools start uniformly distributed.
    return b.pack(M,S,np.full(b.L,P/b.p.H),np.full(b.L,D/b.p.H),
                  np.full(b.L,(b.p.N_wc-M-P-D)/b.p.H))


def coordinates(b,y0):
    """Log positive living populations, linear scaled organic and dissolved pools.

    Entire absent phytoplankton group stays absent; no artificial reseeding.
    Compute log growth directly so rare living biomass can recover even after
    underflow in the physical concentration used by the resource equations.
    """
    live=np.arange(2+b.L); active=live[y0[live]>0]
    linear=np.arange(2+b.L,b.n); ids=np.r_[active,linear]
    scale=np.maximum(1.,np.abs(y0[linear])); k=len(active)
    z0=np.r_[np.log(y0[active]),y0[linear]/scale]
    def decode(z):
        z=np.asarray(z); y=np.zeros((b.n,)+z.shape[1:]); y[active]=np.exp(z[:k]); y[linear]=z[k:]*scale.reshape((-1,)+(1,)*(z.ndim-1)); return y
    def field(t,z):
        y=decode(z); M,S,P,D,N=b.unpack(y); GM,GS,GP=b.rates(M,S,P,N,D=D)
        LM=b.p.m_M+grazing(S,b.p); LP=phyto_loss(P,b.p)
        rates=np.r_[GM-LM,GS-seagrass_loss(M,b.p),GP-LP]
        if y0[b.P].any():
            # Uniform positive initial P => every layer has a log coordinate.
            q=z[:k][-b.L:]; delta=np.diff(q)
            with np.errstate(over='raise',invalid='raise'):
                rates[3:]+=b.a*np.expm1(-delta)
                rates[2:-1]+=b.a*np.expm1(delta)
        dd,dn=b.pool_derivatives(M,P,D,N,GM,GP,LM,LP)
        return np.r_[rates[active],np.r_[dd,dn[:-1]]/scale]
    def jac(t,z):
        y=decode(z)
        # At extremely small biomass, the quotient form loses precision;
        # differentiate the log-field directly instead.
        if np.any(y[active]<1e-120):
            return approx_derivative(lambda q:field(t,q),z,method='3-point')
        J=b.jacobian(y)[np.ix_(ids,ids)]
        f=b.rhs(t,y)[active]; factors=np.r_[y[active],scale]
        J=J*factors[None,:]/factors[:,None]
        J[np.arange(k),np.arange(k)]-=f/y[active]
        # Cancellation in a rare population's diagonal is avoided by the
        # direct field fallback above.
        return J
    return z0,decode,field,jac


def area_profiles(b,states):
    h=b.h; M,S=states[:2]; P=states[b.P]; D=states[b.D] if b.det else np.zeros_like(P)
    N=np.vstack([states[b.N],(b.p.N_wc-M)/h-P.sum(0)-D.sum(0)-states[b.N].sum(0)])
    opt=h*(b.p.kw+b.p.k_P*P+b.p.k_D*D); I=b.p.I_0*np.exp(-np.cumsum(opt,axis=0)+opt/2)
    bed=b.p.I_0*np.exp(-opt.sum(0)); IM=bed*np.exp(-b.p.k_M*M/2); IS=bed*np.exp(-b.p.k_M*M-b.p.k_S*S)
    area=np.vstack([M,S,h*P.sum(0),h*N.sum(0)]+([h*D.sum(0)] if b.det else []))
    return area,dict(P=P,D=D,N=N,I=I,bed=bed,IM=IM,IS=IS)


def tail_diagnostics(b,t,states,area):
    # This is descriptive only, not a Floquet test or an attractor classifier.
    k=max(0,len(t)//2); tail=states[:,k:]; scale=np.maximum(1.,np.max(np.abs(tail),axis=1)); amp=np.ptp(tail,axis=1)/scale
    j=int(np.argmax(amp)); residual=float(np.max(np.abs(b.rhs(float(t[-1]),states[:,-1]))/scale))
    result=dict(tail_start_day=float(t[k]),tail_relative_amplitude=float(amp[j]),tail_max_component=b.state_names[j],last_scaled_rhs=residual)
    if len(t)-k>=8 and amp[j]>1e-5:
        peaks,_=find_peaks(tail[j],prominence=.05*np.ptp(tail[j]))
        if len(peaks)>=3:
            periods=np.diff(t[k+peaks]); n=min(5,len(peaks)); returns=tail[:,peaks[-n:]]
            result.update(peak_count=int(len(peaks)),median_peak_interval_days=float(np.median(periods)),
                          relative_peak_interval_spread=float(np.ptp(periods)/np.median(periods)),
                          full_state_peak_spread=float(np.max(np.ptp(returns,axis=1)/scale)))
    result['interpretation']='Near-stationary tail; stability not established' if residual<1e-7 and amp[j]<1e-5 else ('Repeated peaks; inspect recurrence, not a verified orbit' if 'peak_count' in result else 'Non-stationary or unresolved tail')
    return result


def integrate_layered(p,initial,duration,samples,n_layers,K_z,checkpoint=lambda f:None,*,report=None):
    b=get_backend(p,n_layers,K_z); y0=initial_state(b,initial)
    z,decode,field,jac=coordinates(b,y0); t=np.linspace(0,duration,samples)
    blocks=[y0[:,None]]; last=0; records=[]
    tol=1e-8*max(1.,p.N_wc/p.H)
    def snapshot(status):
        states=np.concatenate(blocks,axis=1); area,profiles=area_profiles(b,states)
        info=dict(status=status,backend='layered',n_layers=b.L,K_z=K_z,last_valid_day=float(t[last]),
                  coordinates='log living biomass; scaled linear detritus and DIN; final DIN from conservation',
                  min_DIN=float(profiles['N'].min()),min_detritus=float(profiles['D'].min()),
                  last_state_area=area[:,-1].tolist(),state_names=list(b.state_names),
                  last_full_state=states[:,-1].tolist(),segments=records)
        if status=='completed': info.update(tail_diagnostics(b,t[:last+1],states,area))
        if report: report(t[:last+1],area,info)
        return area,profiles,states,info
    snapshot('running')
    # Keep cancellation/progress responsive; don't restart at every sample.
    n_chunks=min(samples-1,max(1,int(np.ceil(duration/400))))
    for end in np.unique(np.linspace(0,samples-1,n_chunks+1,dtype=int)[1:]):
        checkpoint(last/(samples-1)); accepted=None; messages=[]
        for method,rtol,atol,step in [('LSODA',2e-8,2e-10,5.),('BDF',2e-9,2e-11,1.)]:
            try:
                sol=solve_ivp(field,(t[last],t[end]),z,method=method,jac=jac,rtol=rtol,atol=atol,max_step=step,dense_output=True)
                if not sol.success: raise ArithmeticError(sol.message)
                # Audit internal accepted steps as well as requested output samples.
                saved=decode(sol.sol(t[last+1:end+1])); internal=decode(sol.y)
                for data in (internal,saved):
                    _,prof=area_profiles(b,data)
                    if not np.all(np.isfinite(data)) or min(data.min(),prof['N'].min(),prof['D'].min()) < -tol:
                        raise ArithmeticError('Nonphysical concentration during integration')
                accepted=(sol,saved); messages.append(dict(method=method,status='ok',nfev=int(sol.nfev),njev=int(sol.njev))); break
            except (ArithmeticError,ValueError,FloatingPointError,np.linalg.LinAlgError,RuntimeError) as exc:
                messages.append(dict(method=method,status='failed',message=str(exc)))
        records.append(dict(start=float(t[last]),end=float(t[end]),attempts=messages))
        if accepted is None:
            snapshot('failed'); raise RuntimeError(f'Layered integration failed after day {t[last]:g}: {messages[-1]["message"]}')
        sol,saved=accepted; z=sol.y[:,-1]; blocks.append(saved); last=end
        if last==samples-1 or len(records)%5==0: snapshot('running')
    area,profiles,states,info=snapshot('completed'); checkpoint(1.)
    return t,area,profiles,states,info


def export_layered(folder,h,t,profiles,states,p,settings):
    from scripts.continuation_plots import plt,save
    b=get_backend(p,settings.n_layers,settings.K_z)
    # Full profiles, not depth-averaged flux approximations. Long-form CSV is
    # convenient for inspecting a particular layer or reconstructing a restart.
    keys=['P','N','I']+(['D'] if b.det else [])
    columns=[np.repeat(t,b.L),np.tile(np.arange(1,b.L+1),len(t)),np.tile(b.depth,len(t))]
    columns += [profiles[key].T.ravel() for key in keys]
    np.savetxt(folder/f'timeseries_profiles_H{h:g}.csv',np.column_stack(columns),delimiter=',',comments='',header='time_days,layer,depth_m,'+','.join(keys))
    np.savetxt(folder/f'timeseries_benthic_light_H{h:g}.csv',np.column_stack([t,profiles['bed'],profiles['IM'],profiles['IS']]),delimiter=',',comments='',header='time_days,I_bed,I_M,I_S')
    np.savez_compressed(folder/f'timeseries_full_state_H{h:g}.npz',time_days=t,state=states,state_names=b.state_names,depth=b.depth)
    fig,axes=plt.subplots(len(keys),1,figsize=(10,2.4*len(keys)),sharex=True,layout='constrained')
    for ax,key in zip(axes,keys):
        mesh=ax.pcolormesh(t,b.depth,profiles[key],shading='auto',cmap={'P':'Greens','N':'Blues','D':'copper','I':'viridis'}[key],rasterized=True)
        ax.set_ylim(h,0); ax.set_ylabel('Depth (m)'); ax.set_title({'P':'Phytoplankton','N':'Dissolved nitrogen','D':'Organic nitrogen','I':'Irradiance'}[key],loc='left')
        fig.colorbar(mesh,ax=ax,label='µmol photons m⁻² s⁻¹' if key=='I' else 'mmol N m⁻³')
    axes[-1].set_xlabel('Time (days)'); fig.suptitle(f'Layered SIMP · H={h:g} m · {b.L} layers')
    save(fig,folder/'figures',f'timeseries_profiles_H{h:g}')
    fig,ax=plt.subplots(figsize=(8,3.8),layout='constrained')
    for key,color,label in [('bed','#C69B36','Seabed'),('IM','#A37B27','Macroalgae'),('IS','#16803F','Seagrass')]: ax.plot(t,profiles[key],label=label,color=color)
    ax.set(xlabel='Time (days)',ylabel='Irradiance (µmol photons m⁻² s⁻¹)',title=f'Benthic light · H={h:g} m'); ax.legend(frameon=False); ax.grid(alpha=.2)
    save(fig,folder/'figures',f'timeseries_benthic_light_H{h:g}')
    # Separate late-time detail and logarithmic living biomass: very rare
    # populations are otherwise invisible on the same axis as blooms.
    area,_=area_profiles(b,states); k=len(t)*3//4
    fig,axes=plt.subplots(2,1,figsize=(10,6),layout='constrained')
    colors={'M':'#A37B27','S':'#16803F','P':'#2877A1','N':'#637384','D':'#A66D55'}
    for i,key in enumerate('MSPND' if b.det else 'MSPN'):
        axes[0].plot(t[k:],area[i,k:],color=colors[key],label=key)
        if key in 'MSP' and np.any(area[i]>0):
            axes[1].plot(t,np.where(area[i]>0,area[i],np.nan),color=colors[key],label=key)
    axes[0].set(title='Last quarter of simulation',ylabel='mmol N/m²')
    axes[1].set(title='Living biomass (log scale)',yscale='log',ylabel='mmol N/m²')
    for ax in axes:
        ax.set_xlabel('Time (days)'); ax.grid(alpha=.2); ax.legend(frameon=False)
    save(fig,folder/'figures',f'timeseries_tail_H{h:g}')
