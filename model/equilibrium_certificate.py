"""Bounded interval/Krawczyk audit for surface-coordinate equilibria.

Uses directed Decimal interval arithmetic (no optional dependency). Certifies
isolated equilibrium coverage, NOT orbital attractors or rigorous eigenvalues.
Any singularity, boundary ambiguity, or budget exhaustion stays unresolved.
"""
from decimal import Decimal, localcontext, ROUND_FLOOR, ROUND_CEILING, ROUND_HALF_EVEN, DecimalException
import numpy as np

PREC=34

def dec(x):
    return x if isinstance(x,Decimal) else Decimal.from_float(float(x))

def rounded(op,rounding):
    with localcontext() as c:
        c.prec=PREC; c.rounding=rounding
        return op()

class I:
    def __init__(self,l,h=None): self.l=dec(l); self.h=self.l if h is None else dec(h)
    @staticmethod
    def as_i(x): return x if isinstance(x,I) else I(x)
    def __add__(self,o):
        if isinstance(o,A): return NotImplemented
        o=I.as_i(o); return I(rounded(lambda:self.l+o.l,ROUND_FLOOR),rounded(lambda:self.h+o.h,ROUND_CEILING))
    __radd__=__add__
    def __neg__(self): return I(self.h.copy_negate(),self.l.copy_negate())
    def __sub__(self,o): return self+-I.as_i(o) if not isinstance(o,A) else NotImplemented
    def __rsub__(self,o): return I.as_i(o)+-self
    def __mul__(self,o):
        if isinstance(o,A): return NotImplemented
        o=I.as_i(o); pairs=[(x,y) for x in (self.l,self.h) for y in (o.l,o.h)]
        return I(rounded(lambda:min(x*y for x,y in pairs),ROUND_FLOOR),rounded(lambda:max(x*y for x,y in pairs),ROUND_CEILING))
    __rmul__=__mul__
    def __truediv__(self,o):
        if isinstance(o,A): return NotImplemented
        o=I.as_i(o)
        if o.l<=0<=o.h: raise ArithmeticError('Interval crosses denominator zero')
        return self*I(rounded(lambda:1/o.h,ROUND_FLOOR),rounded(lambda:1/o.l,ROUND_CEILING))
    def __rtruediv__(self,o): return I.as_i(o)/self
    def exp(self):
        with localcontext() as c:
            c.prec=PREC; c.rounding=ROUND_HALF_EVEN
            return I(self.l.exp().next_minus(),self.h.exp().next_plus())
    def log(self):
        if self.l<=0: raise ArithmeticError('Interval log crosses zero')
        with localcontext() as c:
            c.prec=PREC; c.rounding=ROUND_HALF_EVEN
            return I(self.l.ln().next_minus(),self.h.ln().next_plus())
    def absmax(self): return max(self.l.copy_abs(),self.h.copy_abs())
    def mid(self): return rounded(lambda:(self.l+self.h)/2,ROUND_HALF_EVEN)
    def width(self): return rounded(lambda:self.h-self.l,ROUND_CEILING)
    def excludes_zero(self): return self.l>0 or self.h<0
    def interior(self,o): return o.l<self.l<=self.h<o.h
    def disjoint(self,o): return self.h<o.l or self.l>o.h

class A:
    """Interval forward automatic differentiation."""
    def __init__(self,v,g): self.v=I.as_i(v);self.g=g
    def coerce(self,o): return o if isinstance(o,A) else A(o,[I(0)]*len(self.g))
    def __add__(self,o):
        o=self.coerce(o); return A(self.v+o.v,[a+b for a,b in zip(self.g,o.g)])
    __radd__=__add__
    def __neg__(self): return A(-self.v,[-x for x in self.g])
    def __sub__(self,o): return self+-self.coerce(o)
    def __rsub__(self,o): return self.coerce(o)+-self
    def __mul__(self,o):
        o=self.coerce(o);return A(self.v*o.v,[a*o.v+b*self.v for a,b in zip(self.g,o.g)])
    __rmul__=__mul__
    def __truediv__(self,o):
        o=self.coerce(o);v=self.v/o.v;return A(v,[(a-v*b)/o.v for a,b in zip(self.g,o.g)])
    def __rtruediv__(self,o): return self.coerce(o)/self
    def exp(self):
        v=self.v.exp();return A(v,[v*a for a in self.g])
    def log(self): return A(self.v.log(),[a/self.v for a in self.g])

class Excluded(Exception): pass


def _face(b,box,with_M,with_S,with_P):
    """Enclose exact normalized shooting residual; exclude only proven infeasibility.

    Return interval residuals and necessary positivity constraints. P is
    normalized by P1 to remove the extinction manifold from its equation.
    """
    p=b.p; n=len(box); z=[A(x,[I(int(i==j)) for j in range(n)]) for i,x in enumerate(box)]
    zero=A(0,[I(0)]*n); one=zero+1; j=0
    # Scale with exact parameter intervals (not rounded derived float products).
    C0=I(p.N_wc)/I(p.H)
    M=z[j]*p.N_wc if with_M else zero; j+=int(with_M)
    P1=z[j]*C0 if with_P else zero; j+=int(with_P)
    D1=z[j]*C0 if p.tau_D else zero
    C=(p.N_wc-M)/p.H; h=I(p.H)/b.L; a=I(86400)*b.settings.K_z/(h*h); u0=u=one if with_P else zero; d0=d=D1
    optical=zero; constraints=[]
    if with_M: constraints.append(M)
    if with_P: constraints.append(P1)
    if p.tau_D: constraints.append(D1)
    def check(v):
        if v.v.h<0: raise Excluded()
        constraints.append(v)
    def prod(mu,light,KI,N,KN): return mu*light/(KI+light)*N/(KN+N)
    for i in range(b.L):
        if with_P: check(u)
        P=P1*u; N=C-P-d
        check(P);check(d);check(N)
        op=h*(p.kw+p.k_P*P+p.k_D*d)
        light=p.I_0*(-optical-op/2).exp();optical=optical+op
        loss=p.m_P+p.g_P*(1-I(p.alpha_G)+p.alpha_G*P/p.P_ref)
        fp=a*(u0-u)+u*(prod(p.mu_P,light,p.K_I_P,N,p.K_N_P)-loss) if with_P else zero
        fd=a*(d0-d)+P*loss-d/p.tau_D if p.tau_D else zero
        if i<b.L-1:
            u0,u=u,u-fp/a
            if p.tau_D:d0,d=d,d-fd/a
    S=zero
    if with_S:
        loss=p.m_S+p.m_SM*M
        if (p.mu_S-loss).v.h<=0 or p.I_0<=0: raise Excluded()
        S=((p.I_0*(p.mu_S-loss)/(p.K_I_S*loss)).log()-optical-p.k_M*M)/p.k_S
        check(S)
    x=S/p.K_G_S; xb=x if p.beta==1 else x*x
    LM=p.m_M+I(p.g_M)*(1+I(p.gamma))*xb/(2*(1+p.gamma*xb))
    IM=p.I_0*(-optical-p.k_M*M/2).exp()
    fm=prod(p.mu_M,IM,p.K_I_M,N,p.K_N_M)-LM
    f=[]
    if with_P:f.append(fp)
    if p.tau_D:f.append(fd+M*LM/h)
    if with_M:f.append(fm)
    # Strict feasibility for resident pools; nonresident zeros are harmless.
    required=[]
    if with_M:required.append(M)
    if with_P:required.append(P1)
    if with_S:required.append(S)
    # N>0 and D>0 for positive resident states is a sufficient (not necessary)
    # condition; exact extinction/zero-N boundaries remain unresolved.
    return f,constraints,required


def _krawczyk(b,box,face,f):
    n=len(box); mid=[I(x.mid()) for x in box]
    try:
        B=np.linalg.inv(np.array([[float(g.mid()) for g in row.g] for row in f]))
        if not np.isfinite(B).all():return None,False
        fm,_,_=_face(b,mid,*face)
        R=[[I(int(i==j))-sum((I(B[i,k])*f[k].g[j] for k in range(n)),I(0)) for j in range(n)] for i in range(n)]
        K=[mid[i]-sum((I(B[i,k])*fm[k].v for k in range(n)),I(0))+sum((R[i][j]*(box[j]-mid[j]) for j in range(n)),I(0)) for i in range(n)]
        norm=max(rounded(lambda:sum((r.absmax() for r in row),Decimal(0)),ROUND_CEILING) for row in R)
        return K,norm<1
    except (ArithmeticError,DecimalException,Excluded,ValueError,np.linalg.LinAlgError,OverflowError):return None,False


def audit_surface(b,roots,*,max_boxes=400):
    """Certified coverage if every face box is excluded or uniquely isolated.

    Includes all eight faces, analytic 0/S faces, and explicit boundary checks.
    We only claim coverage if each isolated physical root matches exactly one
    of the original full-RHS-verified numerical roots. No hidden fallback to
    'certified' on budget exhaustion. Budget is per face.
    """
    p=b.p
    if min(p.k_S,p.m_S,p.m_M,p.m_P+p.g_P*(1-p.alpha_G))<=0:
        return dict(complete=False,reason='Degenerate loss or self-shading',faces={})
    # The 0 and S faces are analytic; check that a tiny positive S root has
    # not been removed by numerical biomass tolerance.
    labels=[e.community for e in roots]
    analytic=labels.count('0')==1
    if p.I_0<=0 or p.mu_S<=p.m_S:
        analytic &= labels.count('S')==0
    else:
        raw=((I(p.I_0)*(I(p.mu_S)-p.m_S)/(I(p.K_I_S)*p.m_S)).log()-I(p.H)*p.kw)/p.k_S
        if raw.l>0: analytic &= labels.count('S')==1
        elif raw.h<=0: analytic &= labels.count('S')==0
        else: analytic=False
    if p.N_wc==0:
        return dict(complete=bool(analytic),reason='Zero water-column N; analytic 0/S faces' if analytic else 'Analytic boundary unresolved',faces={})
    C=p.N_wc/p.H; results={}; all_complete=bool(analytic)
    # Conservative empty-column maximum growth bounds (no shading required).
    Cmax=I(p.N_wc)/p.H
    pmax=I(p.mu_P)*p.I_0/(I(p.K_I_P)+p.I_0)*Cmax/(I(p.K_N_P)+Cmax)-I(p.m_P)-I(p.g_P)*(1-I(p.alpha_G))
    mmax=I(p.mu_M)*p.I_0/(I(p.K_I_M)+p.I_0)*Cmax/(I(p.K_N_M)+Cmax)-I(p.m_M)
    smax=I(p.mu_S)*p.I_0/(I(p.K_I_S)+p.I_0)-I(p.m_S)
    for with_M,with_S,with_P in ((1,0,0),(1,1,0),(0,0,1),(0,1,1),(1,0,1),(1,1,1)):
        face=(bool(with_M),bool(with_S),bool(with_P)); label=''.join(c for c,v in zip('MSP',face) if v)
        expected=[]
        for e in roots:
            if e.community!=label:continue
            M,S,P,D,N=b.unpack(e.biomass)
            expected.append(([M/p.N_wc] if with_M else [])+([P[0]/C] if with_P else [])+([D[0]/C] if p.tau_D else []))
        if (with_M and mmax.h<0) or (with_P and pmax.h<0) or (with_S and smax.h<0):
            complete=not expected; results[label]=dict(complete=complete,boxes=0,unresolved_boxes=0,isolated_roots=0,detected_roots=len(expected));all_complete &= complete;continue
        dim=int(with_M)+int(with_P)+int(bool(p.tau_D)); stack=[[I(0,1) for _ in range(dim)]]; seen=0; isolated=set(); unresolved=0
        while stack and seen<max_boxes:
            box=stack.pop();seen+=1
            try:
                f,cons,required=_face(b,box,*face)
                if any(x.v.excludes_zero() for x in f):continue
                K,contract=_krawczyk(b,box,face,f)
                if K is not None:
                    if any(x.disjoint(y) for x,y in zip(K,box)):continue
                    if contract and all(x.interior(y) for x,y in zip(K,box)):
                        # Strict resident positivity and all physical constraints
                        # over K ensure the enclosed root is actually feasible.
                        try:
                            _,kc,kr=_face(b,K,*face)
                            if all(x.v.l>=0 for x in kc) and all(x.v.l>0 for x in kr):
                                hits=[i for i,x in enumerate(expected) if all(float(q.l)-1e-10<=t<=float(q.h)+1e-10 for q,t in zip(box,x))]
                                if len(hits)==1 and hits[0] not in isolated:
                                    isolated.add(hits[0]);continue
                        except (ArithmeticError,DecimalException,Excluded,OverflowError):pass
            except Excluded:continue
            except (ArithmeticError,DecimalException,OverflowError):pass
            j=max(range(dim),key=lambda j:box[j].width())
            if box[j].width()<Decimal('1e-12'):
                unresolved+=1;continue
            # Avoid splitting exactly at common roots (e.g. 0.5).
            q=rounded(lambda:box[j].l+(box[j].h-box[j].l)*Decimal('0.473'),ROUND_HALF_EVEN)
            a=list(box);d=list(box);a[j]=I(box[j].l,q);d[j]=I(q,box[j].h);stack.extend((a,d))
        unresolved+=len(stack)
        complete=unresolved==0 and len(isolated)==len(expected)
        results[label]=dict(complete=complete,boxes=seen,unresolved_boxes=unresolved,isolated_roots=len(isolated),detected_roots=len(expected))
        all_complete &= complete
    return dict(complete=bool(all_complete),reason='All face domains isolated or excluded' if all_complete else 'Interval audit incomplete (budget, boundary, conditioning or unmatched root)',faces=results)
