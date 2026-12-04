"""Numerically guarded integration of the unchanged SIMP per-capita equations."""
from __future__ import annotations
import numpy as np
from scipy.integrate import solve_ivp
from model.shared_eqn import per_capita, detritus_source


def physical(y, p, *, tolerance=1e-7):
    y = np.asarray(y)
    if y.shape[0] != (4 if p.tau_D else 3):
        return False
    detritus = y[3] if p.tau_D else 0.
    return (np.isfinite(y).all() and np.min(y) >= 0 and
            np.max(y[0] + p.H*(y[2]+detritus) - p.N_wc) <= tolerance*max(1.,p.N_wc))


def decode(z, active):
    """Do not floor rare populations or introduce absent species."""
    z = np.asarray(z)
    y = np.zeros((len(active),) + z.shape[1:])
    with np.errstate(over='raise', invalid='raise', under='ignore'):
        if len(active) == 4:
            y[:3][active[:3]] = np.exp(z[:-1])
            y[3] = z[-1]
        else:
            y[active] = np.exp(z)
    return y


def field_for(p, active):
    def field(t,z):
        y = decode(z,active)
        with np.errstate(over='raise', invalid='raise', divide='raise'):
            if p.tau_D:
                f = np.r_[per_capita(y,p)[active[:3]], detritus_source(*y[:3],p)-y[3]/p.tau_D]
            else:
                f = per_capita(y,p)[active]
        if not np.all(np.isfinite(f)):
            raise ValueError('Nonfinite log-coordinate derivative')
        return f
    return field


def integrate_segment(p, z, span, *, active=None, field=None, solver=None,
                      rtol=2e-8, atol=2e-10, audit_times=None, max_step=np.inf):
    """Retry from the same last accepted state; never clip the solution.

    An optional fast solver is tried first. Retries use the authoritative RHS
    with smaller steps and stricter tolerances. Only physical accepted nodes
    and a dense-output check are admitted. Returns (solution, attempt records).
    """
    active = np.ones(3,dtype=bool) if active is None else np.asarray(active,dtype=bool)
    reference = field_for(p,active)
    attempts = []
    grid = np.linspace(*span,33)
    if audit_times is not None:
        grid = np.unique(np.r_[grid,audit_times])
    for i,step in enumerate((max_step,min(max_step,10.),min(max_step,2.))):
        f = (field or reference) if i==0 else reference
        solve = (solver or solve_ivp) if i==0 else solve_ivp
        info = dict(attempt=i+1, method='LSODA', max_step=None if np.isinf(step) else float(step),
                    rtol=rtol/(10**i), atol=atol/(10**i))
        try:
            sol = solve(f,span,z,method='LSODA',rtol=info['rtol'],atol=info['atol'],
                        dense_output=True,max_step=step)
            info.update(success=bool(sol.success),message=str(sol.message),
                        reached=float(sol.t[-1]),nfev=int(sol.nfev))
            if sol.success and physical(decode(sol.y,active),p) and physical(decode(sol.sol(grid),active),p):
                info['accepted']=True; attempts.append(info)
                return sol,attempts
            info['accepted']=False
            if sol.success: info['message']='Accepted nodes or dense output left physical domain'
        except (ValueError,RuntimeError,ArithmeticError,np.linalg.LinAlgError) as exc:
            info.update(success=False,accepted=False,message=f'{type(exc).__name__}: {exc}')
        attempts.append(info)
    return None,attempts
