"""Conservative finite-volume SIMP. Depth increases downwards; time in days.

State: M,S,P[0:L],D[0:L] (if enabled),N[0:L-1]. Last DIN from inventory.
Organic N is optically inactive, as in the frozen mixed model. Sinking stops
at the bed (bottom-layer retention, not sediment burial).
"""
import numpy as np
from scipy.linalg import solve_banded, eigvalsh_tridiagonal
from scipy.optimize import least_squares
from model.shared_eqn import (Equilibrium, classify_stability, production_rate,
    light_limited_rate, phyto_loss, grazing, grazing_derivative,
    grazing_P_derivative, seagrass_loss, scalar_roots)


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
        self.b = b = settings.w_D/h if self.det else 0.
        self.A = np.diag(np.r_[-a, np.full(L-2,-2*a), -a]) + np.diag(np.full(L-1,a),1) + np.diag(np.full(L-1,a),-1)
        self.AD = self.A.copy()
        for i in range(L-1):
            self.AD[i,i] -= b
            self.AD[i+1,i] += b
        if self.det:
            B = np.eye(L)/p.tau_D-self.AD
            band = np.zeros((3,L)); band[0,1:] = np.diag(B,1); band[1] = np.diag(B); band[2,:-1] = np.diag(B,-1)
            # Precompute the small Green matrix once; L<=40. Each reconstruction
            # uses a matrix-vector product, not an inverse inside the iteration.
            self.green = solve_banded((1,1),band,np.eye(L))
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

    def light(self,M,S,P):
        p=self.p; opt=self.h*(p.kw+p.k_P*P)
        I=p.I_0*np.exp(-np.cumsum(opt)+opt/2)
        bed=p.I_0*np.exp(-opt.sum())
        return I,bed*np.exp(-p.k_M*M/2),bed*np.exp(-p.k_M*M-p.k_S*S)

    def rates(self,M,S,P,N,trial=False):
        p=self.p; I,IM,IS=self.light(M,S,P)
        # Only the root-search extension clips negative trial DIN. The ODE does not.
        if trial: N=np.maximum(N,0.)
        GM=production_rate(p.mu_M,IM,p.K_I_M,N[-1],p.K_N_M)
        GS=light_limited_rate(p.mu_S,IS,p.K_I_S)
        GP=production_rate(p.mu_P,I,p.K_I_P,N,p.K_N_P)
        return GM,GS,GP

    def rhs(self,t,y):
        p=self.p; M,S,P,D,N=self.unpack(y); GM,GS,GP=self.rates(M,S,P,N)
        LM=p.m_M+grazing(S,p); LP=phyto_loss(P,p)
        dm=M*(GM-LM); ds=S*(GS-seagrass_loss(M,p))
        dp=P*(GP-LP)+self.A@P
        dn=self.A@N-P*GP
        dn[-1]-=M*GM/self.h
        if self.det:
            dd=P*LP-D/p.tau_D+self.AD@D
            dd[-1]+=M*LM/self.h
            dn+=D/p.tau_D
        else:
            dd=np.empty(0); dn+=P*LP; dn[-1]+=M*LM/self.h
        return np.r_[dm,ds,dp,dd,dn[:-1]]

    def jacobian(self,y):
        """Analytic derivatives in independent conservative coordinates."""
        p=self.p; L=self.L; n=self.n; M,S,P,D,N=self.unpack(y)
        E=np.eye(n); dM,dS=E[:2]; dP=E[self.P]; dD=E[self.D] if self.det else np.zeros((L,n))
        dN=np.vstack([E[self.N],-dM/self.h-dP.sum(0)-dD.sum(0)-E[self.N].sum(0)])
        I,IM,IS=self.light(M,S,P)
        dlogI=-self.h*p.k_P*(self.lower@dP); dbed=-self.h*p.k_P*dP.sum(0)
        def deriv(mu,I,KI,N,KN,dlog,dnit):
            I=np.atleast_1d(I); N=np.atleast_1d(N)
            return mu*((KI*I/(KI+I)**2*N/(KN+N))[:,None]*np.atleast_2d(dlog)+(I/(KI+I)*KN/(KN+N)**2)[:,None]*np.atleast_2d(dnit))
        dGM=deriv(p.mu_M,IM,p.K_I_M,N[-1],p.K_N_M,dbed-p.k_M*dM/2,dN[-1])[0]
        dGS=p.mu_S*p.K_I_S*IS/(p.K_I_S+IS)**2*(dbed-p.k_M*dM-p.k_S*dS)
        dGP=deriv(p.mu_P,I,p.K_I_P,N,p.K_N_P,dlogI,dN)
        GM,GS,GP=self.rates(M,S,P,N); LM=p.m_M+grazing(S,p); LP=phyto_loss(P,p)
        dLM=grazing_derivative(S,p)*dS; dLP=grazing_P_derivative(p)*dP
        jM=(GM-LM)*dM+M*(dGM-dLM); jS=(GS-seagrass_loss(M,p))*dS+S*(dGS-p.m_SM*dM)
        loss=LP[:,None]*dP+P[:,None]*dLP
        uptake=GP[:,None]*dP+P[:,None]*dGP
        jP=uptake-loss+self.A@dP; jN=self.A@dN-uptake
        jN[-1]-=(GM*dM+M*dGM)/self.h
        if self.det:
            jD=loss-dD/p.tau_D+self.AD@dD; jD[-1]+=(LM*dM+M*dLM)/self.h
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
        M,S,P,D,N=self.unpack(y); I,IM,IS=self.light(M,S,P)
        return dict(depth=self.depth.copy(),P=P.copy(),D=D.copy(),N=N.copy(),I=I,IM=IM,IS=IS)

    def invasion(self,y,community):
        p=self.p; M,S,P,D,N=self.unpack(y); GM,GS,GP=self.rates(M,S,P,N)
        rateP=None if 'P' in community else float(eigvalsh_tridiagonal(np.diag(self.A)+GP-phyto_loss(0.,p),np.full(self.L-1,self.a),select='i',select_range=(self.L-1,self.L-1))[0])
        return (None if 'M' in community else float(GM-p.m_M-grazing(S,p)),None if 'S' in community else float(GS-seagrass_loss(M,p)),rateP)

    def seagrass(self,M,P):
        p=self.p; loss=seagrass_loss(M,p)
        if not 0<loss<p.mu_S or p.k_S<=0 or p.I_0<=0: return 0.
        required=p.K_I_S*loss/(p.mu_S-loss)
        return max(0.,(np.log(p.I_0/required)-p.kw*p.H-p.k_P*self.h*P.sum()-p.k_M*M)/p.k_S)

    def reconstruct(self,M,P,with_S):
        """At equilibrium reconstruct S, D, DIN from M and the full P profile.

        Use actual macroalgal loss at trial states (so S is reconstructed first).
        At accepted roots this equals production. Flux balance gives the exact
        sinking-induced total-N gradient. No D/N nonlinear unknowns remain.
        """
        p=self.p; S=self.seagrass(M,P) if with_S else 0.
        if self.det:
            source=P*phyto_loss(P,p); source[-1]+=M*(p.m_M+grazing(S,p))/self.h
            D=self.green@source
            c=np.r_[0.,np.cumsum(D[:-1])]*self.b/self.a
        else:
            D=np.zeros(self.L); c=D
        N=(p.N_wc-M)/p.H+c-c.mean()-P-D
        return S,D,N

    def solve_equilibria(self,grid_points=257,refinement_levels=2,growth_tol=1e-8,ode_tol=1e-8,biomass_tol=1e-8,eigenvalue_tol=1e-8,**unused):
        """Scalar M-only faces; deterministic multistart P-resident solves.

        Not a certified all-root search. Strong gradients/near folds can hide
        disconnected branches. Every accepted state passes full ODE checks.
        """
        p=self.p; L=self.L; zero=np.zeros(L); out=[]
        if p.k_S<=0 or p.m_S<=0 or p.m_M<=0 or p.m_P+p.g_P<=0:
            raise ValueError('Layered equilibrium search requires positive loss and seagrass shading parameters')
        def accept(label,M,P,with_S):
            S,D,N=self.reconstruct(M,P,with_S); y=self.pack(M,S,P,D,N)
            if ('M' in label and M<=biomass_tol) or (with_S and S<=biomass_tol) or ('P' in label and np.min(P)<=biomass_tol) or not self.physical(y,biomass_tol): return
            if np.max(np.abs(self.rhs(0,y)))>ode_tol: return
            GM,GS,GP=self.rates(M,S,P,N)
            active=[]
            if 'M' in label: active.append(GM-p.m_M-grazing(S,p))
            if with_S: active.append(GS-seagrass_loss(M,p))
            if 'P' in label: active.extend(GP-phyto_loss(P,p)+(self.A@P)/P)
            residual=float(np.max(np.abs(self.rhs(0,y))))
            growth=float(np.max(np.abs(active),initial=0.))
            if growth>growth_tol or any(e.community==label and np.allclose(y,e.biomass,atol=biomass_tol,rtol=1e-7) for e in out): return
            stab=classify_stability(y,p,eigenvalue_tol=eigenvalue_tol,matrix=self.jacobian(y))
            out.append(Equilibrium(label,tuple(y),float(N.mean()),stab,residual,growth))
        accept('0',0.,zero,False); accept('S',0.,zero,True)
        if p.N_wc<=0: return out
        for with_S in (False,True):
            def residual(M):
                S,D,N=self.reconstruct(M,zero,with_S)
                GM,_,_=self.rates(M,S,zero,N,trial=True)
                return GM-p.m_M-grazing(S,p)
            for M in scalar_roots(residual,0.,p.N_wc,grid_points=grid_points,refinement_levels=refinement_levels):
                accept('MS' if with_S else 'M',M,zero,with_S)
        if p.I_0<=0 or p.mu_P<=0: return out
        # Unknowns: log local P, and normalized M if resident. Positive P avoids
        # the trivial extinction root. Negative trial DIN is penalized separately.
        cap=max(p.N_wc/self.h,1e-10); loglo=np.log(max(1e-14,biomass_tol*0.01)); loghi=np.log(cap)
        if loghi<=loglo: return out
        def solve_face(with_M,with_S,seeds):
            label=('M' if with_M else '')+('S' if with_S else '')+'P'
            low=np.r_[np.full(L,loglo),0.] if with_M else np.full(L,loglo)
            high=np.r_[np.full(L,loghi),1.] if with_M else np.full(L,loghi)
            def decode(z): return (p.N_wc*z[-1] if with_M else 0.),np.exp(z[:L])
            def fun(z):
                M,P=decode(z); S,D,N=self.reconstruct(M,P,with_S); GM,_,GP=self.rates(M,S,P,N,trial=True)
                fp=GP-phyto_loss(P,p)+self.A@P/P
                r=np.r_[fp,GM-p.m_M-grazing(S,p)] if with_M else fp
                # The physical extension cannot accept negative DIN.
                return np.r_[r,np.minimum(N,0.)/max(1.,p.N_wc/p.H)]
            for M,P in seeds:
                z=np.log(np.clip(P,np.exp(loglo+1e-7),np.exp(loghi-1e-7)))
                if with_M: z=np.r_[z,np.clip(M/p.N_wc,1e-7,1-1e-7)]
                try:
                    fit=least_squares(fun,z,bounds=(low,high),xtol=2e-11,ftol=2e-11,gtol=2e-11,max_nfev=160)
                    M,P=decode(fit.x); accept(label,M,P,with_S)
                except (FloatingPointError,ValueError,np.linalg.LinAlgError): continue
        # Surface-weighted, uniform and bottom-weighted seeds. P-only solutions
        # are reused as seeds for coexistence; mixed roots supplement the search.
        shapes=[np.ones(L),np.exp(-2*self.depth/p.H),np.exp(2*self.depth/p.H)]
        shapes=[s/s.mean() for s in shapes]
        c=p.N_wc/p.H
        seeds=[(0.,c*f*s) for f in (.03,.3,.75) for s in shapes]
        solve_face(False,False,seeds)
        phyto=[self.unpack(e.biomass)[2].copy() for e in out if e.community=='P']
        for P in phyto: accept('SP',0.,P,True)
        for with_S in (False,True):
            seeds=[(p.N_wc*m,c*(1-m)*f*s) for m in (.05,.3,.65,.9) for f in (.1,.6) for s in shapes[:2]]
            seeds.extend((p.N_wc*m,P*(1-m)) for P in phyto for m in (.05,.35,.75))
            solve_face(True,with_S,seeds)
        return out
