"""Fast exact SIMP log-coordinate kernels; SciPy LSODA remains the integrator."""
from __future__ import annotations
import math
import numpy as np
from scipy.integrate import solve_ivp
from model.shared_eqn import per_capita, jacobian
from scripts.phase_space import init_worker, classify_seed

from collections import namedtuple
from dataclasses import fields
from model import shared_eqn as eq

KEYS = tuple(f.name for f in fields(eq.Parameters))
KernelParameters = namedtuple('KernelParameters', KEYS)


def coefficients(p):
    return KernelParameters(*(float(getattr(p,k)) for k in KEYS))


def scalar_rhs(z, p):
    M,S,P=math.exp(z[0]),math.exp(z[1]),math.exp(z[2])
    return np.array(eq.growth_expressions(M,S,P,p,np.exp))


def scalar_jac(z, p):
    M,S,P=math.exp(z[0]),math.exp(z[1]),math.exp(z[2])
    DF=eq.growth_derivative(M,S,P,p,np.exp)
    return DF*np.array([M,S,P])


# Optional acceleration. No fastmath, no changed precision or equations.
try:
    from numba import njit
    from numba.extending import register_jitable
    for name in ('nutrient_inventory','water_column_attenuation','resource_expressions','grazing',
                 'grazing_derivative','grazing_P','grazing_P_derivative',
                 'light_limited_rate','production_rate','production_expressions','background_losses','macroalgal_interference',
                 'interaction_losses','growth_expressions','growth_derivative'):
        register_jitable(getattr(eq,name))
    compiled_rhs=njit(cache=False)(scalar_rhs)
    compiled_jac=njit(cache=False)(scalar_jac)
except Exception:
    compiled_rhs=compiled_jac=None


def make_kernel(p, prefer_compiled=True):
    a=coefficients(p)
    f,j=scalar_rhs,scalar_jac
    backend='scalar_lsoda'
    if prefer_compiled and compiled_rhs is not None:
        try:
            z=np.log([max(p.N_wc/4,1e-10),1.,max(p.N_wc/(4*p.H),1e-10)])
            compiled_rhs(z,a);compiled_jac(z,a)
            f,j=compiled_rhs,compiled_jac
            backend='numba_lsoda'
        except Exception as exc:
            print('Numba unavailable; using scalar LSODA:',exc,flush=True)
    # Guard against changes to the authoritative shared equations. Check both
    # RHS and analytical log Jacobian at feasible and very small states.
    rng=np.random.default_rng(917)
    for q in rng.uniform(.001,.98,(16,3)):
        m=p.N_wc*q[0]; phy=(p.N_wc-m)*q[1]/p.H
        y=np.array([max(m,1e-20),max(q[2]*200,1e-20),max(phy,1e-20)])
        z=np.log(y);y=np.exp(z)
        F=per_capita(y,p)
        J=(jacobian(y,p)-np.diag(F))*y[None,:]/y[:,None]
        np.testing.assert_allclose(f(z,a),F,rtol=2e-11,atol=2e-12)
        np.testing.assert_allclose(j(z,a),J,rtol=2e-10,atol=2e-11)
    return f,j,a,backend


_CONTEXT=None


def init_basin(p,targets,days,mode):
    global _CONTEXT
    init_worker(p,targets,days,extension_days=max(days,100000.))
    _CONTEXT=make_kernel(p) if mode!='reference' else None


def evaluate_basin(item):
    i,state=item
    if _CONTEXT is None:
        row=classify_seed((tuple(state),0,0),keep_path=False)
        backend='reference_lsoda'
    else:
        f,j,a,backend=_CONTEXT
        def field(t,z):return f(z,a)
        def integrate(fun,span,z,**kwargs):
            return solve_ivp(fun,span,z,jac=lambda t,y:j(y,a),**kwargs)
        try:
            row=classify_seed((tuple(state),0,0),keep_path=False,field=field,solver=integrate)
        except (ValueError, ArithmeticError, RuntimeError, np.linalg.LinAlgError):
            row=classify_seed((tuple(state),0,0),keep_path=False)
            backend='reference_fallback'
        if row['label']==-1 and row['reason'] not in ('integration horizon reached','ambiguous attractor assignment'):
            # Retry numerical failures with the unchanged reference solver.
            reference=classify_seed((tuple(state),0,0),keep_path=False)
            if reference['label']>=0:
                row=reference;backend='reference_fallback'
    row.pop('path',None);row.pop('s_layer',None);row.pop('p_layer',None)
    row['backend']=backend+('_retry' if row.get('retries',0) else '')
    return i,row


def evaluate_batch(items):
    return [evaluate_basin(item) for item in items]


class BasinPool:
    """Reuse workers and compiled kernels across all octree refinement stages."""
    def __init__(self,p,targets,days,workers,mode,checkpoint):
        from concurrent.futures import ProcessPoolExecutor
        self.start=__import__('time').monotonic();self.done=0;self.workers=workers
        self.checkpoint=checkpoint;self.pool=None
        if workers==1:init_basin(p,targets,days,mode)
        else:self.pool=ProcessPoolExecutor(max_workers=workers,initializer=init_basin,initargs=(p,targets,days,mode))

    def __enter__(self):return self
    def __exit__(self,*exc):
        if self.pool:self.pool.shutdown(wait=True,cancel_futures=True)

    def evaluate(self,states,stage):
        from concurrent.futures import wait,FIRST_COMPLETED
        import time
        n=len(states);out=[None]*n
        # Small batches reduce IPC, without assigning all hard trajectories to one worker.
        size=max(1,min(8,n//max(1,4*self.workers)))
        batches=[list(enumerate(states[i:i+size],i)) for i in range(0,n,size)]
        def progress():self.checkpoint(self.done,stage,time.monotonic()-self.start)
        if self.pool is None:
            for batch in batches:
                progress()
                for i,row in evaluate_batch(batch):out[i]=row;self.done+=1
        else:
            pending=set();next_batch=0
            try:
                while next_batch<len(batches) or pending:
                    progress()
                    while next_batch<len(batches) and len(pending)<2*self.workers:
                        pending.add(self.pool.submit(evaluate_batch,batches[next_batch]));next_batch+=1
                    ready,pending=wait(pending,timeout=.4,return_when=FIRST_COMPLETED)
                    for future in ready:
                        for i,row in future.result():out[i]=row;self.done+=1
            finally:
                for f in pending:f.cancel()
        progress();return out
