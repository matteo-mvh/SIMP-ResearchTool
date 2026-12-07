"""Independent loop gains and exact simple-eigenvalue LEEA for mixed MSP."""
import numpy as np
from scipy.optimize import linear_sum_assignment

LOOPS = ('M self', 'S self', 'P self', 'M–S', 'M–P', 'M–P–S')
ORDERS = np.array([1, 1, 1, 2, 2, 3])


def loop_gains(J):
    """Row = affected variable, column = source; state order M,S,P."""
    J = np.asarray(J, dtype=float)
    if J.shape != (3, 3) or not np.isfinite(J).all():
        raise ValueError('LEEA requires a finite mixed three-state Jacobian')
    if J[2, 1] != 0:
        raise ValueError('Unsupported topology: S directly affects P; six-loop basis invalid')
    return np.array([J[0,0], J[1,1], J[2,2], J[0,1]*J[1,0],
                     J[0,2]*J[2,0], J[0,1]*J[1,2]*J[2,0]])


def polynomial(l):
    a,b,c,d,e,f = l
    return np.array([1, -a-b-c, a*b+a*c+b*c-d-e, -a*b*c+d*c+e*b-f])


def influences(l, eig, *, repeated_tol=1e-7):
    """Rows: eigenmodes; columns: loops. Undefined repeated-root derivatives -> NaN."""
    a,b,c,d,e,f = l
    eig = np.asarray(eig, dtype=complex)
    out = np.full((len(eig), 6), complex(np.nan,np.nan))
    scale = max(np.max(np.abs(eig)), np.max(np.abs(l[:3])), 1e-12)
    for i,z in enumerate(eig):
        if any(abs(z-w) <= repeated_tol*scale for j,w in enumerate(eig) if j!=i):
            continue
        A,B,C = z-a,z-b,z-c
        den = B*C+A*C+A*B-d-e
        if abs(den) <= 64*np.finfo(float).eps*scale**2:
            continue
        out[i] = l*np.array([B*C,A*C-e,A*B-d,C,B,1])/den
    return out


def order_modes(eig, previous=None):
    """Track modes by minimum total complex-plane distance along sampled branches."""
    eig = np.asarray(eig, dtype=complex)
    if previous is None:
        return eig[np.lexsort((-eig.imag,-eig.real))]
    i,j = linear_sum_assignment(abs(np.asarray(previous)[:,None]-eig[None,:]))
    return eig[j[np.argsort(i)]]


def analyse(J, previous=None):
    l = loop_gains(J)
    eig = order_modes(np.linalg.eigvals(J), previous)
    mu = influences(l,eig)
    return l,eig,mu
