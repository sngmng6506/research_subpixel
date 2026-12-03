import json, math
from pathlib import Path
import numpy as np
import scipy
from scipy.special import ndtr
from scipy.optimize import brentq, linprog

# Frozen diagnostic: seed 176, 100 feasible equal-bin mass configurations,
# independent LP on partition containing analytic switches, nine quantile levels.
# No camera data; Gaussian known blur, deterministic bounded readout error.
checks=0
max_lp=0.; max_violation=0.
def check(b):
    global checks
    assert b
    checks+=1

def profiles(rho, masses):
    k=len(masses); m=1-rho; M=1+rho
    left=[]; right=[]
    for j,s in enumerate(masses):
        a=j/k; b=(j+1)/k; h=b-a
        ell=(s-m*h)/(M-m) if rho else 0.
        assert -1e-12<=ell<=h+1e-12
        ell=np.clip(ell,0,h)
        left.extend([(a,a+ell,M),(a+ell,b,m)])
        right.extend([(a,b-ell,m),(b-ell,b,M)])
    return left,right

def primitive(v):
    return v*ndtr(v)+np.exp(-v*v/2)/np.sqrt(2*np.pi)
def integral(a,b,x,sig):
    if sig==0: return np.clip(x-a,0,b-a)
    return sig*(primitive((x-a)/sig)-primitive((x-b)/sig))
def cdf(prof,x,sig):
    return sum(w*integral(a,b,x,sig) for a,b,w in prof)
def quantile(prof,z,sig):
    if z<=0: return -np.inf
    if z>=1: return np.inf
    return brentq(lambda x:cdf(prof,x,sig)-z,-1-12*sig,2+12*sig,xtol=1e-13)
def interval(left,right,z,sig,eps=0):
    # Clip physical location domain to [0,1]; infeasible if lo>hi.
    return max(0.,quantile(left,z-eps,sig)),min(1.,quantile(right,z+eps,sig))

def run():
    global max_lp,max_violation
    rng=np.random.default_rng(176)
    for i in range(100):
        k=int(rng.integers(1,6)); rho=float(rng.uniform(.01,.8)); m=1-rho; M=1+rho
        v=rng.uniform(-1,1,k); v-=v.mean(); v/=max(1.,np.max(np.abs(v)))
        masses=(1+rho*v)/k
        left,right=profiles(rho,masses)
        x=float(rng.uniform(0,1)); sig=float(np.exp(rng.uniform(np.log(.015),np.log(.7))))
        # LP of all constant responses on exact-switch refinement. No approximation
        # of the integral for these profiles; independent optimality check within partition.
        cuts=np.unique([q for p in (left,right) for a,b,w in p for q in (a,b)])
        a=cuts[:-1]; b=cuts[1:]; h=b-a
        A=np.zeros((k,len(h))); A[np.minimum(k-1,np.floor((a+b)/2*k).astype(int)),np.arange(len(h))]=h
        costs=integral(a,b,x,sig)
        lo=linprog(costs,A_eq=A,b_eq=masses,bounds=(m,M),method='highs',options={'dual_feasibility_tolerance':1e-10,'primal_feasibility_tolerance':1e-10})
        hi=linprog(-costs,A_eq=A,b_eq=masses,bounds=(m,M),method='highs',options={'dual_feasibility_tolerance':1e-10,'primal_feasibility_tolerance':1e-10})
        check(lo.success and hi.success)
        d=max(abs(lo.fun-cdf(right,x,sig)),abs(-hi.fun-cdf(left,x,sig)))
        max_lp=max(max_lp,float(d)); check(d<1e-9)
        bound=rho/(1+rho) if k==1 else rho/k
        for z in np.linspace(.1,.9,9):
            gap0=quantile(right,z,0)-quantile(left,z,0)
            gap=quantile(right,z,sig)-quantile(left,z,sig)
            max_violation=max(max_violation,float(gap-bound))
            check(-1e-10<=gap0<=bound+1e-10)
            check(-1e-10<=gap<=bound+1e-10)
        alpha=float(rng.uniform()); z=alpha*cdf(left,x,sig)+(1-alpha)*cdf(right,x,sig)
        L,U=interval(left,right,z,sig)
        check(L-1e-10<=x<=U+1e-10)
    # Symmetric mass anchors. Evaluate conditional radius at readout .5, not global max.
    rows=[]
    for sig in (0.,.01,.1,.25,.5,1.,5.,50.):
        for k in (1,2,4):
            l,r=profiles(.05,np.ones(k)/k)
            L,U=interval(l,r,.5,sig); Ln,Un=interval(l,r,.5,sig,.005)
            check(0<=L<=.5<=U<=1)
            check(Ln<=L and U<=Un)
            rows.append(dict(sigma=sig,segments=k,noiseless_radius=(U-L)/2,noise_radius=(Un-Ln)/2))
    # rho=0 and broad blur make endpoints observationally compatible under noise
    l,r=profiles(0,[1.]); L,U=interval(l,r,.5,50.,.005)
    check(L==0 and U==1)
    out=dict(seed=176,checks=checks,lp_solves=200,max_lp_error=max_lp,max_quantile_bound_violation=max_violation,rows=rows,numpy=np.__version__,scipy=scipy.__version__)
    p=Path(__file__).with_suffix('.json'); p.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    print(json.dumps(out,indent=2))
if __name__=='__main__': run()
