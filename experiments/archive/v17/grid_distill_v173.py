"""Finite population checks, not neural training or physical experiments."""
import json, numpy as np
from pathlib import Path
rng=np.random.default_rng(173)
checks=0; maxdiff=0.
for _ in range(200):
    # joint finite distribution over fine atom i and coordinate class k
    n=12; g=np.arange(n)//3; x=np.linspace(0,1,5)
    p=rng.dirichlet(np.ones(n*len(x))).reshape(n,-1)
    w=p.sum(1); wc=np.bincount(g,weights=w)
    pf=p/w[:,None]; pc=np.stack([p[g==j].sum(0)/wc[j] for j in range(4)])
    mf=pf@x; mc=pc@x; a,b,lam=np.exp(rng.uniform(-3,3,3))
    # independent normal equation assembly from weighted residual design
    H=np.zeros((n+4,n+4)); rhs=np.zeros(n+4)
    for i,j in enumerate(g):
        H[i,i]+=w[i]*(a+lam); H[n+j,n+j]+=w[i]*(b+lam)
        H[i,n+j]-=w[i]*lam; H[n+j,i]-=w[i]*lam
        rhs[i]=a*w[i]*mf[i]; rhs[n+j]+=b*w[i]*mf[i]
    sol=np.linalg.solve(H,rhs)
    fine=mc[g]+a/(a+lam)*(mf-mc[g]); coarse=mc
    err=np.max(np.abs(sol-np.r_[fine,coarse])); maxdiff=max(maxdiff,float(err)); assert err<1e-10; checks+=1
    D=np.sum(w*(mf-mc[g])**2)
    risk=lambda v: np.sum(p*(x[None,:]-v[:,None])**2)
    assert abs(risk(fine)-risk(mf)-(lam/(a+lam))**2*D)<1e-12; checks+=1
    assert abs(risk(mc[g])-risk(mf)-D)<1e-12; checks+=1
    pooled=np.stack([(w[g==j,None]*pf[g==j]).sum(0)/wc[j] for j in range(4)])
    assert np.max(np.abs(pooled-pc))<1e-12; checks+=1
# two locations, exact fine, no coarse info; tolerance < .25
lams=[0,.25,1,4,9]; rows=[{'lambda':v,'fine_mse':.0625*(v/(1+v))**2,'fine_abs_error':.25*v/(1+v),'coarse_mse':.0625} for v in lams]
# teacher confidence weighting: x=.25 or .75 equally likely; w=1,3
weighted=(.25+3*.75)/4
assert weighted==.625; checks+=1
# nonnested: C reveals X, teacher constant marginal mean
assert .0625==((.25-.5)**2+(.75-.5)**2)/2; checks+=1
report={'checks':checks,'max_normal_equation_error':maxdiff,'seed':173,'numpy':np.__version__,'rows':rows,'weighted_student':weighted}
Path(__file__).with_suffix('.json').write_text(json.dumps(report,indent=2)+'\n'); print(json.dumps(report,indent=2))
