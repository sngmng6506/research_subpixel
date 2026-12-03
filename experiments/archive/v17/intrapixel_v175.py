"""Arithmetic checks for ideal bounded intra-pixel response, no camera data."""
import json, pathlib, hashlib
import numpy as np
from scipy.optimize import linprog
import scipy

OUT=pathlib.Path(__file__).with_suffix('.json')
def interval(h,s,t,rho):
    m,M=1-rho,1+rho
    return max(t/M,h-(s-t)/m), min(t/m,h-(s-t)/M)

def lp_interval(h,masses,i,rho):
    m,M=1-rho,1+rho
    c=np.zeros(len(masses));c[i]=1
    bounds=[(z/M,z/m) for z in masses]
    lo=linprog(c,A_eq=[np.ones(len(c))],b_eq=[h],bounds=bounds,method='highs')
    hi=linprog(-c,A_eq=[np.ones(len(c))],b_eq=[h],bounds=bounds,method='highs')
    assert lo.success and hi.success
    return lo.fun,-hi.fun

def main():
    rng=np.random.default_rng(175); checks=0; maxerr=0.; worst=[]
    for _ in range(200):
        rho=rng.uniform(.001,.95);h=rng.uniform(.05,1.)
        lengths=h*rng.dirichlet(np.ones(3)); masses=lengths*rng.uniform(1-rho,1+rho,3);s=sum(masses)
        for parts,i,t in [(np.array([masses[0],sum(masses[1:])]),0,masses[0]),(masses,1,masses[1])]:
            L,H=interval(h,s,t,rho);l,u=lp_interval(h,parts,i,rho)
            err=max(abs(L-l),abs(H-u));maxerr=max(maxerr,err)
            assert err<1e-9;checks+=1
            assert L-1e-12<=lengths[i]<=H+1e-12;checks+=1
            assert H-L<=h*rho+1e-12;checks+=1
    for rho in [.01,.025,.05,.1,.2,.5,.9]:
        L,H=interval(1,1,.5,rho)
        assert abs((H-L)/2-rho/(2*(1+rho)))<1e-12;checks+=1
        # two possible response functions with identical flat-field and half cumulative mass
        for x in [L,H]:
            w=np.array([.5/x,.5/(1-x)])
            assert min(w)>=1-rho-1e-12 and max(w)<=1+rho+1e-12 and abs(w@np.array([x,1-x])-1)<1e-12;checks+=1
        for K in [2,4,8,16]:
            h=1/K;s=h*(1-rho*rho);t=s/2
            L,H=interval(h,s,t,rho)
            assert abs((H-L)/2-rho*h/2)<1e-12;checks+=1
            outside=(1-s)/(1-h)
            assert 1-rho-1e-12<=outside<=1+rho+1e-12;checks+=1
            for x in [L,H]:
                w=np.array([t/x,(s-t)/(h-x),outside])
                assert min(w)>=1-rho-1e-12 and max(w)<=1+rho+1e-12 and abs(w@np.array([x,h-x,1-h])-1)<1e-12;checks+=1
        worst.append(dict(rho=rho,flat_only=rho/(2*(1+rho)),K2=rho/4,K4=rho/8,K8=rho/16))
    result=dict(checks=checks,lp_pairs=400,random_cases=200,seed=175,max_lp_endpoint_error=maxerr,table=worst,numpy=np.__version__,scipy=scipy.__version__)
    OUT.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n');print(json.dumps(result,indent=2))
if __name__=='__main__':main()
