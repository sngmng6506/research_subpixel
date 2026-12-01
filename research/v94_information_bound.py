"""Numerical checks of shared linear representation Fisher-information bound."""
import json
from pathlib import Path
import numpy as np

def residual(g,H):
    U,s,_=np.linalg.svd(H,full_matrices=False)
    # Absolute floor: projected nuisance may vanish up to floating-point roundoff.
    U=U[:,s>1e-12*max(1.,float(s.max(initial=0.)))]
    return g-U@(U.T@g)

def fraction(B,g,H):
    e=residual(g,H)
    return np.linalg.norm(residual(B.T@g,B.T@H))**2/np.dot(e,e)

def run():
    rng=np.random.default_rng(941); d=24; J=12; ks=[1,2,4,8,12,24]
    data=[]; checks=0
    # Each environment has an orthogonal efficient tangent and common nuisance.
    Q=np.linalg.qr(rng.normal(size=(d,d)))[0]; H=Q[:,J:J+3]; G=Q[:,:J]+H@rng.normal(size=(3,J))
    for k in ks:
        B=Q[:,:k] if k<=J else np.c_[Q[:,:J],Q[:,J:k]]
        v=np.array([fraction(B,G[:,j],H) for j in range(J)])
        # Balanced Fourier/Hadamard not needed: bound is on average, attained by selecting directions.
        assert abs(v.mean()-min(k/J,1))<1e-10; checks+=1
        data.append(dict(k=k,mean=float(v.mean()),worst=float(v.min()),bound=min(k/J,1)))
    # General random environments: projection upper bound, exact preservation by including efficient direction.
    max_violation=0.; max_exact_error=0.; strict=0
    for _ in range(300):
        g=rng.normal(size=d); H=rng.normal(size=(d,3)); e=residual(g,H); e/=np.linalg.norm(e)
        k=int(rng.integers(1,d)); B=np.linalg.qr(rng.normal(size=(d,k)))[0]
        eta=fraction(B,g,H); upper=np.linalg.norm(B.T@e)**2
        max_violation=max(max_violation,eta-upper); assert eta<=upper+1e-10; strict+=int(upper-eta>1e-8); checks+=1
        C=np.linalg.qr(np.c_[e,rng.normal(size=(d,k-1))])[0]; err=abs(fraction(C,g,H)-1); max_exact_error=max(max_exact_error,err); assert err<1e-10; checks+=1
    report=dict(seed=941,dimension=d,orthogonal_environments=J,orthogonal=data,random_trials=300,strict_inequality_count=strict,max_upper_bound_violation=max_violation,max_exact_preservation_error=max_exact_error,assertion_groups=checks)
    Path(__file__).with_suffix('.json').write_text(json.dumps(report,indent=2)); print(json.dumps(report,indent=2))
if __name__=='__main__':run()
