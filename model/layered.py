"""Conservative finite-volume SIMP. Depth increases downwards; time in days.

State: M,S,P[0:L],D[0:L] (if enabled),N[0:L-1]. Last DIN from inventory.
Organic N attenuates light with its own coefficient k_D.
All dissolved and suspended pools share the same turbulent diffusivity.
"""
import numpy as np
from scipy.linalg import solve_banded, eigvalsh_tridiagonal
from scipy.optimize import least_squares, root, brentq
from model.shared_eqn import (Equilibrium, classify_stability, production_rate,
    light_limited_rate, phyto_loss, grazing, grazing_derivative,
    grazing_P_derivative, seagrass_loss, shaded_seagrass, scalar_roots)


EQUILIBRIUM_SOLVER_VERSION = "surface-shooting-v1"


class LayeredBackend:
    def __init__(self, p, settings):
        self.p, self.settings = p, settings
        self.L = L = settings.n_layers
        self.h = h = p.H/L
        self.det = bool(p.tau_D)
        self.n = 2*L+1+L*self.det
        self.P = slice(2, 2+L)
        self.D = slice(2+L, 2+2*L) if self.det else slice(2+L, 2+L)
        self.N = slice(2+L+L*self.det, self.n)
        self.a = a = 86400*settings.K_z/h**2
        self.A = np.zeros((1,1)) if L==1 else np.diag(np.r_[-a, np.full(L-2,-2*a), -a]) + np.diag(np.full(L-1,a),1) + np.diag(np.full(L-1,a),-1)
        if self.det:
            B = np.eye(L)/p.tau_D-self.A
            band = np.zeros((3,L)); band[0,1:] = np.diag(B,1); band[1] = np.diag(B); band[2,:-1] = np.diag(B,-1)
            # Precompute the small Green matrix once; L<=40. Each reconstruction
            # uses a matrix-vector product, not an inverse inside the iteration.
            self.green = np.array([[p.tau_D]]) if L==1 else solve_banded((1,1),band,np.eye(L))
        self.depth = (np.arange(L)+.5)*h
        self.lower = np.tril(np.ones((L,L)),-1)+.5*np.eye(L)
        self.state_names = ('M','S')+tuple(f'P{i+1}' for i in range(L))+(tuple(f'D{i+1}' for i in range(L)) if self.det else ())+tuple(f'N{i+1}' for i in range(L-1))

    def unpack(self,y):
        y=np.asarray(y,dtype=float)
        if y.shape != (self.n,): raise ValueError('Invalid layered state shape')
        M,S=y[:2]; P=y[self.P]; D=y[self.D] if self.det else np.zeros(self.L)
        N=np.r_[y[self.N],(self.p.N_wc-M)/self.h-P.sum()-D.sum()-y[self.N].sum()]
        return M,S,P,D,N

    def pack(self,M,S,P,D,N):
        return np.r_[M,S,P,D if self.det else [],N[:-1]]

    def light(self,M,S,P,D=0.):
        p=self.p; opt=self.h*(p.kw+p.k_P*P+p.k_D*D)
        I=p.I_0*np.exp(-np.cumsum(opt)+opt/2)
        bed=p.I_0*np.exp(-opt.sum())
        return I,bed*np.exp(-p.k_M*M/2),bed*np.exp(-p.k_M*M-p.k_S*S)

    def rates(self,M,S,P,N,trial=False,*,D=0.):
        p=self.p; I,IM,IS=self.light(M,S,P,D)
        # Only the root-search extension clips negative trial DIN. The ODE does not.
        if trial: N=np.maximum(N,0.)
        GM=production_rate(p.mu_M,IM,p.K_I_M,N[-1],p.K_N_M)
        GS=light_limited_rate(p.mu_S,IS,p.K_I_S)
        GP=production_rate(p.mu_P,I,p.K_I_P,N,p.K_N_P)
        return GM,GS,GP

    def rhs(self,t,y):
        p=self.p; M,S,P,D,N=self.unpack(y); GM,GS,GP=self.rates(M,S,P,N,D=D)
        LM=p.m_M+grazing(S,p); LP=phyto_loss(P,p)
        dm=M*(GM-LM); ds=S*(GS-seagrass_loss(M,p))
        dp=P*(GP-LP)+self.A@P
        dd,dn=self.pool_derivatives(M,P,D,N,GM,GP,LM,LP)
        return np.r_[dm,ds,dp,dd,dn[:-1]]

    def pool_derivatives(self,M,P,D,N,GM,GP,LM,LP):
        """Organic and dissolved N rates using the already evaluated producer rates."""
        p=self.p
        dn=self.A@N-P*GP
        dn[-1]-=M*GM/self.h
        if self.det:
            dd=P*LP-D/p.tau_D+self.A@D
            dd[-1]+=M*LM/self.h
            dn+=D/p.tau_D
        else:
            dd=np.empty(0); dn+=P*LP; dn[-1]+=M*LM/self.h
        return dd,dn

    def jacobian(self,y):
        """Analytic derivatives in independent conservative coordinates."""
        p=self.p; L=self.L; n=self.n; M,S,P,D,N=self.unpack(y)
        E=np.eye(n); dM,dS=E[:2]; dP=E[self.P]; dD=E[self.D] if self.det else np.zeros((L,n))
        dN=np.vstack([E[self.N],-dM/self.h-dP.sum(0)-dD.sum(0)-E[self.N].sum(0)])
        I,IM,IS=self.light(M,S,P,D)
        dopt=self.h*(p.k_P*dP+p.k_D*dD); dlogI=-(self.lower@dopt); dbed=-dopt.sum(0)
        def deriv(mu,I,KI,N,KN,dlog,dnit):
            I=np.atleast_1d(I); N=np.atleast_1d(N)
            return mu*((KI*I/(KI+I)**2*N/(KN+N))[:,None]*np.atleast_2d(dlog)+(I/(KI+I)*KN/(KN+N)**2)[:,None]*np.atleast_2d(dnit))
        dGM=deriv(p.mu_M,IM,p.K_I_M,N[-1],p.K_N_M,dbed-p.k_M*dM/2,dN[-1])[0]
        dGS=p.mu_S*p.K_I_S*IS/(p.K_I_S+IS)**2*(dbed-p.k_M*dM-p.k_S*dS)
        dGP=deriv(p.mu_P,I,p.K_I_P,N,p.K_N_P,dlogI,dN)
        GM,GS,GP=self.rates(M,S,P,N,D=D); LM=p.m_M+grazing(S,p); LP=phyto_loss(P,p)
        dLM=grazing_derivative(S,p)*dS; dLP=grazing_P_derivative(p)*dP
        jM=(GM-LM)*dM+M*(dGM-dLM); jS=(GS-seagrass_loss(M,p))*dS+S*(dGS-p.m_SM*dM)
        loss=LP[:,None]*dP+P[:,None]*dLP
        uptake=GP[:,None]*dP+P[:,None]*dGP
        jP=uptake-loss+self.A@dP; jN=self.A@dN-uptake
        jN[-1]-=(GM*dM+M*dGM)/self.h
        if self.det:
            jD=loss-dD/p.tau_D+self.A@dD; jD[-1]+=(LM*dM+M*dLM)/self.h
            jN+=dD/p.tau_D
        else:
            jD=np.empty((0,n)); jN+=loss; jN[-1]+=(LM*dM+M*dLM)/self.h
        return np.vstack([jM,jS,jP,jD,jN[:-1]])

    def physical(self,y,tol=1e-8):
        M,S,P,D,N=self.unpack(y)
        return bool(np.all(np.isfinite(y)) and np.min(np.r_[M,S,P,D,N])>=-tol)

    def totals(self,y):
        M,S,P,D,N=self.unpack(y)
        return dict(M=M,S=S,P_area=self.h*P.sum(),D_area=self.h*D.sum(),N_area=self.h*N.sum())

    def profiles(self,y):
        M,S,P,D,N=self.unpack(y); I,IM,IS=self.light(M,S,P,D)
        return dict(depth=self.depth.copy(),P=P.copy(),D=D.copy(),N=N.copy(),I=I,IM=IM,IS=IS)

    def invasion(self,y,community):
        p=self.p; M,S,P,D,N=self.unpack(y); GM,GS,GP=self.rates(M,S,P,N,D=D)
        rateP=None if 'P' in community else float(eigvalsh_tridiagonal(np.diag(self.A)+GP-phyto_loss(0.,p),np.full(self.L-1,self.a),select='i',select_range=(self.L-1,self.L-1))[0])
        return (None if 'M' in community else float(GM-p.m_M-grazing(S,p)),None if 'S' in community else float(GS-seagrass_loss(M,p)),rateP)

    def seagrass(self,M,P):
        p=self.p; loss=seagrass_loss(M,p)
        if not 0<loss<p.mu_S or p.k_S<=0 or p.I_0<=0: return 0.
        required=p.K_I_S*loss/(p.mu_S-loss)
        raw=(np.log(p.I_0/required)-p.kw*p.H-p.k_P*self.h*P.sum()-p.k_M*M)/p.k_S
        if self.det and p.k_D:
            return shaded_seagrass(raw,M,np.mean(P*phyto_loss(P,p)),p)
        return max(0.,raw)

    def reconstruct(self,M,P,with_S):
        """At equilibrium reconstruct S, D, DIN from M and the full P profile.

        Use actual macroalgal loss at trial states (so S is reconstructed first).
        At accepted roots this equals production. Equal mixing implies
        N+P+D=(N_wc-M)/H. No D/N nonlinear unknowns remain.
        """
        p=self.p; S=self.seagrass(M,P) if with_S else 0.
        if self.det:
            source=P*phyto_loss(P,p); source[-1]+=M*(p.m_M+grazing(S,p))/self.h
            D=self.green@source
        else:
            D=np.zeros(self.L)
        N=(p.N_wc-M)/p.H-P-D
        return S,D,N

    def profile_residual(self,z,with_M,with_S,derivative=False):
        """Reduced profile residual and exact piecewise Jacobian in search coordinates."""
        p=self.p; L=self.L; P=np.exp(z[:L]); M=p.N_wc*z[-1] if with_M else 0.
        S,D,N=self.reconstruct(M,P,with_S)
        GM,_,GP=self.rates(M,S,P,N,trial=True,D=D); LP=phyto_loss(P,p)
        mixing=self.A@P; fp=GP-LP+mixing/P
        r=np.r_[fp,GM-p.m_M-grazing(S,p)] if with_M else fp
        scale=max(1.,p.N_wc/p.H)
        if not derivative: return np.r_[r,np.minimum(N,0.)/scale]
        # z=(log P, M/N_wc); derivative of analytical S, D and DIN.
        n=L+int(with_M); dP=np.zeros((L,n)); dP[:,:L]=np.diag(P)
        dM=np.zeros(n)
        if with_M: dM[-1]=p.N_wc
        dS=np.zeros(n); loss=seagrass_loss(M,p)
        if with_S and S>0:
            dS=(-p.k_P*self.h*dP.sum(0)-(p.k_M+p.m_SM*(1/loss+1/(p.mu_S-loss)))*dM)/p.k_S
        if self.det and p.k_D and with_S and S>0:
            factor=p.k_D*p.tau_D/p.k_S
            dloss=(LP+P*grazing_P_derivative(p))@dP*self.h+(p.m_M+grazing(S,p))*dM
            dS=(dS-factor*dloss)/(1+factor*M*grazing_derivative(S,p))
        dLM=grazing_derivative(S,p)*dS
        dLP=grazing_P_derivative(p)*dP
        dN=-dP-dM/p.H
        dopt=self.h*p.k_P*dP
        if self.det:
            dsource=LP[:,None]*dP+P[:,None]*dLP
            dsource[-1]+=((p.m_M+grazing(S,p))*dM+M*dLM)/self.h
            dD=self.green@dsource
            dN-=dD
            dopt+=self.h*p.k_D*dD
        I,IM,_=self.light(M,S,P,D); Nc=np.maximum(N,0.)
        dNc=dN*(N>0)[:,None]
        dlogI=-(self.lower@dopt)
        dGP=p.mu_P*((p.K_I_P*I/(p.K_I_P+I)**2*Nc/(p.K_N_P+Nc))[:,None]*dlogI+(I/(p.K_I_P+I)*p.K_N_P/(p.K_N_P+Nc)**2)[:,None]*dNc)
        dFP=dGP-dLP+(self.A@dP)/P[:,None]-mixing[:,None]*dP/P[:,None]**2
        if with_M:
            dlogM=-dopt.sum(0)-p.k_M*dM/2
            nn=Nc[-1]
            dGM=p.mu_M*(p.K_I_M*IM/(p.K_I_M+IM)**2*nn/(p.K_N_M+nn)*dlogM+IM/(p.K_I_M+IM)*p.K_N_M/(p.K_N_M+nn)**2*dNc[-1])
            dFP=np.vstack([dFP,dGM-dLM])
        return np.vstack([dFP,dN*(N<0)[:,None]/scale])

    def macro_residual_grid(self,M,with_S):
        """Vectorised P-free search; only bottom detritus is needed here."""
        p=self.p; M=np.asarray(M,dtype=float); S=np.zeros_like(M)
        if with_S and p.I_0>0:
            loss=seagrass_loss(M,p); valid=(loss>0)&(loss<p.mu_S)
            with np.errstate(divide='ignore',invalid='ignore'):
                raw=(np.log(p.I_0*(p.mu_S-loss)/(p.K_I_S*loss))-p.kw*p.H-p.k_M*M)/p.k_S
            S=np.where(valid&np.isfinite(raw),np.maximum(raw,0.),0.)
        if self.det and p.k_D and with_S:
            S=shaded_seagrass(S,M,0.,p)
        LM=p.m_M+grazing(S,p); N=(p.N_wc-M)/p.H
        if self.det: N=N-self.green[-1,-1]*M*LM/self.h
        IM=p.I_0*np.exp(-p.kw*p.H-p.k_M*M/2-p.k_D*p.tau_D*M*LM)
        return production_rate(p.mu_M,IM,p.K_I_M,np.maximum(N,0.),p.K_N_M)-LM

    def _feasible_seed(self,M,P,with_S):
        """Use local DIN inventory, including reconstructed organic N, to scale seeds."""
        p=self.p; C=p.N_wc/p.H; P=np.asarray(P,dtype=float)
        q=grazing_P_derivative(p); loss=phyto_loss(0.,p)
        cap=C if q<=0 else min(C,max(1e-12,(p.mu_P-loss)/q))
        if self.det:
            g=float(np.min(np.diag(self.green))); b=1+g*loss; a=g*q
            cap=min(cap,2*C/(b+np.sqrt(b*b+4*a*C)))
            M=min(M,.999*p.N_wc/(1+p.H*self.green[-1,-1]*p.m_M/self.h))
        P=np.minimum(P,cap*.999)
        for _ in range(10):
            _,_,N=self.reconstruct(M,P,with_S)
            if N.min()>=0.: break
            M*=.75; P*=.75
        return M,np.maximum(P,1e-12)

    def _fast_root(self,z,with_M,with_S,low,high):
        """Square per-capita root search, then audit the full physical residual."""
        n=len(z)
        def fun(x):
            q=np.clip(x,low,high)
            return self.profile_residual(q,with_M,with_S)[:n]+(x-q)*10.
        def jac(x):
            q=np.clip(x,low,high); outside=(x<low)|(x>high)
            J=self.profile_residual(q,with_M,with_S,True)[:n].copy()
            J[:,outside]=0.; J[np.diag_indices(n)]+=10.*outside
            return J
        fit=root(fun,z,jac=jac,method='hybr',options={'xtol':1e-10,'maxfev':65,'factor':1.})
        x=fit.x
        if np.any(x<low) or np.any(x>high) or not np.all(np.isfinite(x)): return None
        if np.max(np.abs(self.profile_residual(x,with_M,with_S)))>2e-10:return None
        return x

    def solve_equilibria(self,grid_points=257,refinement_levels=2,growth_tol=1e-8,ode_tol=1e-8,biomass_tol=1e-8,eigenvalue_tol=1e-8,search_mode=None,**unused):
        """Surface reduction, with conservative full-profile fallback and audit."""
        from model.shared_eqn import surface_candidates,equilibrium_search_mode,EquilibriumSearchResult
        mode=equilibrium_search_mode(search_mode or ('thorough' if grid_points>=513 else 'fast'))
        kw=dict(grid_points=grid_points,refinement_levels=refinement_levels,growth_tol=growth_tol,ode_tol=ode_tol,biomass_tol=biomass_tol,eigenvalue_tol=eigenvalue_tol)
        if mode=='legacy': return self._solve_profile_equilibria(**kw,search_mode='legacy')
        if self.L==1:
            out=self._solve_profile_equilibria(**kw,search_mode='thorough' if mode!='fast' else 'fast')
        else:
            # Keep original P-free solver and exact acceptance, but avoid the
            # expensive P-resident multistart when scalar shooting succeeds.
            try: candidates,failed=surface_candidates(self,'fast' if mode=='fast' else 'thorough')
            except (ArithmeticError,ValueError,RuntimeError,np.linalg.LinAlgError): candidates,failed=[],True
            out=self._solve_profile_equilibria(**kw,search_mode='fast',surface_candidates_only=candidates)
            # A rejected P-only candidate or lack of a stable root triggers
            # the full solver. DON is deliberately cross-checked in v1.
            p_proposed=any(c[0]=='P' for c in candidates)
            p_accepted=any(e.community=='P' for e in out)
            # Thorough/Certified always audit with all original bounded starts.
            if failed or (p_proposed and not p_accepted) or mode!='fast' or not any(e.stability.classification=='stable' for e in out):
                audit=self._solve_profile_equilibria(**kw,search_mode='fast' if mode=='fast' else 'thorough')
                for e in audit:
                    if not any(e.community==f.community and np.allclose(e.biomass,f.biomass,atol=biomass_tol,rtol=1e-7) for f in out):out.append(e)
        certification=None
        if mode=='certified':
            from model.equilibrium_certificate import audit_surface
            certification=audit_surface(self,out)
        return EquilibriumSearchResult(out,certification=certification,mode=mode)

    def _solve_profile_equilibria(self,grid_points=257,refinement_levels=2,growth_tol=1e-8,ode_tol=1e-8,biomass_tol=1e-8,eigenvalue_tol=1e-8,search_mode=None,surface_candidates_only=None,**unused):
        """Exact scalar M-only faces and hybrid multistart P-resident solves.

        Standard uses fast hybrid roots and targeted bounded retries; Thorough
        also retains the original bounded starts. Legacy is for reproducible
        comparisons. Finite searches do not certify every disconnected branch.
        Every accepted state passes the original full ODE and stability checks.
        """
        p=self.p; L=self.L; zero=np.zeros(L); out=[]
        mode=search_mode or ('thorough' if grid_points>=513 else 'fast')
        if mode not in ('fast','thorough','legacy'): raise ValueError('Unknown layered search mode')
        mixed=[]
        if p.k_S<=0 or p.m_S<=0 or p.m_M<=0 or p.m_P+p.g_P<=0:
            raise ValueError('Layered equilibrium search requires positive loss and seagrass shading parameters')
        def accept(label,M,P,with_S):
            S,D,N=self.reconstruct(M,P,with_S); y=self.pack(M,S,P,D,N)
            if ('M' in label and M<=biomass_tol) or (with_S and S<=biomass_tol) or ('P' in label and np.min(P)<=biomass_tol) or not self.physical(y,biomass_tol): return
            if np.max(np.abs(self.rhs(0,y)))>ode_tol: return
            GM,GS,GP=self.rates(M,S,P,N,D=D)
            active=[]
            if 'M' in label: active.append(GM-p.m_M-grazing(S,p))
            if with_S: active.append(GS-seagrass_loss(M,p))
            if 'P' in label: active.extend(GP-phyto_loss(P,p)+(self.A@P)/P)
            residual=float(np.max(np.abs(self.rhs(0,y))))
            growth=float(np.max(np.abs(active),initial=0.))
            if growth>growth_tol or any(e.community==label and np.allclose(y,e.biomass,atol=biomass_tol,rtol=1e-7) for e in out): return
            stab=classify_stability(y,self,eigenvalue_tol=eigenvalue_tol)
            out.append(Equilibrium(label,tuple(y),float(N.mean()),stab,residual,growth))
        accept('0',0.,zero,False); accept('S',0.,zero,True)
        if p.N_wc<=0: return out
        # Exact necessary growth bounds: at equilibrium all local DIN <= N_wc/H.
        C=p.N_wc/p.H
        maxM=production_rate(p.mu_M,p.I_0*np.exp(-p.kw*p.H),p.K_I_M,C,p.K_N_M)
        possible_M=maxM>p.m_M
        possible_S=light_limited_rate(p.mu_S,p.I_0*np.exp(-p.kw*p.H),p.K_I_S)>p.m_S
        if possible_M:
            for with_S in (False,True):
                if with_S and not possible_S: continue
                if with_S and p.g_M==0:
                    for e in tuple(out):
                        if e.community=='M': accept('MS',e.biomass[0],zero,True)
                    continue
                def residual(M): return float(self.macro_residual_grid(M,with_S))
                if not with_S:
                    candidates=[brentq(residual,0.,p.N_wc,xtol=1e-13)]
                else:
                    candidates=scalar_roots(residual,0.,p.N_wc,grid_points=grid_points,refinement_levels=refinement_levels,
                                            grid_evaluator=lambda x:self.macro_residual_grid(x,True))
                for M in candidates:
                    accept('MS' if with_S else 'M',M,zero,with_S)
        # The empty-column linear invasion operator bounds every P-resident
        # equilibrium from above (less light and DIN, nondecreasing grazing).
        I,_,_=self.light(0.,0.,zero)
        upper=production_rate(p.mu_P,I,p.K_I_P,C,p.K_N_P)-phyto_loss(0.,p)
        p_bound=(upper[0] if L==1 else eigvalsh_tridiagonal(self.A.diagonal()+upper,np.full(L-1,self.a),select='i',select_range=(L-1,L-1))[0])
        if p_bound<=0.: return out
        if surface_candidates_only is not None:
            for label,M,P,with_S in surface_candidates_only:
                accept(label,M,P,with_S)
            return out
        # Unknowns: log local P, and normalized M if resident. Positive P avoids
        # the trivial extinction root. Negative trial DIN is penalized separately.
        cap=max(p.N_wc/self.h,1e-10); loglo=np.log(max(1e-14,biomass_tol*0.01)); loghi=np.log(cap)
        if loghi<=loglo: return out
        if mode!='legacy':
            # Mixed-box roots are cheap proposals, not evidence that layered
            # branches exist or that the remaining branches are absent.
            from model.shared_eqn import solve_equilibria as mixed_solve
            from dataclasses import replace
            proposal=replace(p,k_D=0.) if L==1 else p
            try: mixed=mixed_solve(proposal,grid_points=129,refinement_levels=1)
            except (ArithmeticError,ValueError,np.linalg.LinAlgError,NotImplementedError): pass
        def solve_face(with_M,with_S,seeds):
            label=('M' if with_M else '')+('S' if with_S else '')+'P'
            low=np.r_[np.full(L,loglo),0.] if with_M else np.full(L,loglo)
            high=np.r_[np.full(L,loghi),1.] if with_M else np.full(L,loghi)
            def decode(z): return (p.N_wc*z[-1] if with_M else 0.),np.exp(z[:L])
            def fun(z): return self.profile_residual(z,with_M,with_S)
            def jac(z): return self.profile_residual(z,with_M,with_S,derivative=True)
            def encode(M,P):
                z=np.log(np.clip(P,np.exp(loglo+1e-7),np.exp(loghi-1e-7)))
                return np.r_[z,np.clip(M/p.N_wc,1e-7,1-1e-7)] if with_M else z
            def bounded(z):
                fit=least_squares(fun,z,jac=jac,bounds=(low,high),xtol=2e-11,ftol=2e-11,gtol=2e-11,max_nfev=160)
                M,P=decode(fit.x); accept(label,M,P,with_S)
            if mode=='legacy':
                for M,P in seeds:
                    try: bounded(encode(M,P))
                    except (FloatingPointError,ValueError,np.linalg.LinAlgError): continue
                return
            preferred=[(e.biomass[0],np.full(L,e.biomass[2])) for e in mixed if e.community==label]
            if with_M:
                preferred.extend((e.biomass[0]*m,np.full(L,max(1e-10,c*f)))
                    for e in out if e.community==('MS' if with_S else 'M') for m,f in ((.98,.005),(.85,.03)))
                preferred.extend((e.biomass[0],self.unpack(e.biomass)[2])
                    for e in out if with_S and e.community=='MP')
            # For each M, estimate P near the actual nitrogen-limited manifold,
            # not at an arbitrary fraction of total nitrogen.
            if with_M:
                resident=[e.biomass[0] for e in out if e.community==('MS' if with_S else 'M')]
                for capM in resident:
                    for frac in (.15,.45,.75,.9):
                        M=capM*frac; shape=np.ones(L)
                        if self.reconstruct(M,shape*1e-12,with_S)[2].min()<=0: continue
                        lo,hi=0.,c
                        for _ in range(22):
                            mid=(lo+hi)/2
                            if self.reconstruct(M,shape*mid,with_S)[2].min()>max(.02,.002*c):lo=mid
                            else:hi=mid
                        preferred.append((M,shape*lo))
            guesses=[]
            for M,P in preferred+list(seeds):
                q=encode(*self._feasible_seed(M,P,with_S))
                if not any(np.max(abs(q-old))<1e-4 for old in guesses):guesses.append(q)
            failed=[]
            for q in guesses:
                try:
                    x=self._fast_root(q,with_M,with_S,low,high)
                    if x is None: failed.append(q); continue
                    M,P=decode(x); accept(label,M,P,with_S)
                    if not any(e.community==label for e in out): failed.append(q)
                except (FloatingPointError,ValueError,np.linalg.LinAlgError): failed.append(q)
            retry=[encode(M,P) for M,P in seeds] if mode=='thorough' else []
            if mode=='fast' and not any(e.community==label for e in out):
                retry=sorted(failed,key=lambda q:np.linalg.norm(fun(q)))[:3]
            for q in retry:
                try: bounded(q)
                except (FloatingPointError,ValueError,np.linalg.LinAlgError): continue
        # Surface-weighted, uniform and bottom-weighted seeds. P-only solutions
        # are reused as seeds for coexistence; mixed roots supplement the search.
        shapes=[np.ones(L),np.exp(-2*self.depth/p.H),np.exp(2*self.depth/p.H)]
        shapes=[s/s.mean() for s in shapes]
        c=p.N_wc/p.H
        seeds=[(0.,c*f*s) for f in (.03,.3,.75) for s in shapes]
        if L==1:
            def phyto_residual(value):
                P=np.array([value]); S,D,N=self.reconstruct(0.,P,False)
                return self.rates(0.,S,P,N,trial=True,D=D)[2][0]-phyto_loss(value,p)
            P0=brentq(phyto_residual,0.,c,xtol=1e-14)
            accept('P',0.,np.array([P0]),False)
        else:
            solve_face(False,False,seeds)
        phyto=[self.unpack(e.biomass)[2].copy() for e in out if e.community=='P']
        for P in phyto: accept('SP',0.,P,True)
        if not possible_M:
            if mode=='fast' and not any(e.stability.classification=='stable' for e in out):
                return self._solve_profile_equilibria(grid_points=grid_points,refinement_levels=refinement_levels,
                    growth_tol=growth_tol,ode_tol=ode_tol,biomass_tol=biomass_tol,
                    eigenvalue_tol=eigenvalue_tol,search_mode='thorough')
            return out
        for with_S in (False,True):
            if with_S and not possible_S: continue
            if with_S and p.g_M==0:
                for e in tuple(out):
                    if e.community=='MP': accept('MSP',e.biomass[0],self.unpack(e.biomass)[2],True)
                continue
            seeds=[(p.N_wc*m,c*(1-m)*f*s) for m in (.05,.3,.65,.9) for f in (.1,.6) for s in shapes[:2]]
            seeds.extend((p.N_wc*m,P*(1-m)) for P in phyto for m in (.05,.35,.75))
            # Slow recycling can store most available N in D, leaving P far
            # below the original trial fractions. Add low-P coexistence seeds
            # before expensive high-P trials; retain the old coverage.
            if self.det:
                seeds=[(p.N_wc*m,np.full(L,c*(1-m)*f))
                       for m in (.65,.5,.8) for f in (.08,.035)]+seeds
            solve_face(True,with_S,seeds)
        if mode=='fast' and not any(e.stability.classification=='stable' for e in out):
            audit=self._solve_profile_equilibria(grid_points=grid_points,refinement_levels=refinement_levels,
                growth_tol=growth_tol,ode_tol=ode_tol,biomass_tol=biomass_tol,
                eigenvalue_tol=eigenvalue_tol,search_mode='legacy')
            for e in audit:
                if not any(e.community==f.community and np.allclose(e.biomass,f.biomass,atol=biomass_tol,rtol=1e-7) for f in out):
                    out.append(e)
        return out
