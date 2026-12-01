"""Spatial Lipschitz interval propagation using v90 grid score inversion.
All positions are sensor pixels; shift/drift units are displacement pixels.
"""
import json, hashlib
from pathlib import Path
import numpy as np
from scipy.stats import norm
import v90_fiducial as base
DX=base.DX; L=.0025; TOL=.05; N=512
POS=np.array([-16.,-4.,4.,16.]); SEEDS=[911,912,913]
LAYOUTS={'far1':[0],'near1':[1],'far2':[0,3],'near2':[1,2],'all4':[0,1,2,3]}
CONDITIONS={'low':(.015,[.015]*4,False),'standard':(.05,[.05]*4,False),'weak_near':(.015,[.015,.05,.05,.015],False),'hidden_bump':(.015,[.015]*4,True)}
def interval(lo,hi,p):
    dist=L*abs(p[:,None]-p[None,:]); valid=np.all(lo[:,:,None]<=hi[:,None,:]+dist+1e-12,axis=(1,2))
    a=np.max(lo-L*abs(p),axis=1); b=np.min(hi+L*abs(p),axis=1)
    assert np.all(~valid|(a<=b+1e-12))
    return a,b,valid

def render_pair(rng,shift,sig):
    A=(rng.normal(size=(N,24))+1j*rng.normal(size=(N,24)))*base.J**(-.9)*np.sinc(base.J/base.N)*np.exp(-.5*.8**2*base.K**2)
    return base.render(A,np.zeros(N)),base.render(A,shift)+rng.normal(0,sig,(N,base.N))

def run():
    rows=[]; checks=0
    for seed in SEEDS:
        rng=np.random.default_rng(seed)
        for kind,(tsig,msig,bump) in CONDITIONS.items():
            u=rng.integers(-60,61,N)*DX; c=rng.integers(-32,33,N)*DX
            near_l=c+rng.integers(-4,5,N)*DX; near_r=c+rng.integers(-4,5,N)*DX
            far_l=near_l+rng.integers(-12,13,N)*DX; far_r=near_r+rng.integers(-12,13,N)*DX
            field=np.stack([far_l,near_l,near_r,far_r],axis=1)
            target_c=c+(rng.choice([-1,1],N)*.06 if bump else 0)
            if not bump:
                pp=np.r_[POS,0]; vv=np.c_[field,target_c]; assert np.all(abs(vv[:,:,None]-vv[:,None,:])<=L*abs(pp[:,None]-pp[None,:])+1e-12)
            shifts=[u+target_c,*field.T]; sigs=[tsig,*msig]; pairs=[render_pair(rng,s,sig) for s,sig in zip(shifts,sigs)]
            cache={}
            for name,ids in LAYOUTS.items():
                k=len(ids); active=[0]+[i+1 for i in ids]; p=POS[ids]
                for i in active:
                    if (k,i) not in cache:
                        base.Z=norm.ppf(1-.05/(2*(k+1)))
                        z,lo,hi,valid,fs=base.register(*pairs[i],sigs[i]); ix=np.rint(shifts[i]/DX).astype(int)+200
                        cache[k,i]=(z,lo,hi,valid,fs[np.arange(N),ix])
                z,tl,th,tv,tc=cache[k,0]; rr=[cache[k,i] for i in active[1:]]
                lo=np.stack([r[1] for r in rr],axis=1); hi=np.stack([r[2] for r in rr],axis=1)
                a,b,fv=interval(lo,hi,p); valid=tv&fv&np.all([r[3] for r in rr],axis=0)
                l=tl-b; h=th-a; est=(l+h)/2
                cover=valid&(l<=u+1e-12)&(h>=u-1e-12); accept=valid&((h-l)/2<=TOL+1e-12); fail=abs(est-u)>TOL+1e-12
                joint=tc&np.all([r[4] for r in rr],axis=0)
                if not bump:
                    assert np.all(~joint|cover); checks+=1
                # Endpoint sharpness: extend exact target a or b via lower cones on all nodes.
                # Intervals and all Lipschitz constraints must be feasible for each endpoint.
                for endpoint in [a,b]:
                    pp=np.r_[p,0.]; ll=np.c_[lo,endpoint]; hh=np.c_[hi,endpoint]
                    ext=np.max(ll[:,None,:]-L*abs(pp[:,None]-pp[None,:]),axis=2)
                    assert np.all(~valid[:,None]|((ext>=ll-1e-12)&(ext<=hh+1e-12)))
                    assert np.all(~valid[:,None,None]|(abs(ext[:,:,None]-ext[:,None,:])<=L*abs(pp[:,None]-pp[None,:])+1e-12))
                    checks+=1
                rows.append(dict(seed=seed,kind=kind,layout=name,n=N,valid=int(valid.sum()),covered=int(cover.sum()),accepted=int(accept.sum()),accepted_failed=int((accept&fail).sum()),joint=int(joint.sum()),mae_valid=float(abs(est-u)[valid].mean()),width_valid=float((h-l)[valid].mean())))
    means={}
    for kind in CONDITIONS:
        means[kind]={}
        for name in LAYOUTS:
            rs=[r for r in rows if r['kind']==kind and r['layout']==name]; v={key:sum(r[key] for r in rs) for key in ['n','valid','covered','accepted','accepted_failed','joint']}
            for key in ['mae_valid','width_valid']:v[key]=sum(r[key]*r['valid'] for r in rs)/v['valid']
            means[kind][name]=v
    out=dict(settings=dict(L=L,tolerance=TOL,positions=POS.tolist(),seeds=SEEDS,n=N,layouts=LAYOUTS,conditions=CONDITIONS,alpha=.05,grid=DX),checks=checks,rows=rows,means=means,sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),dependency_sha256=hashlib.sha256(Path(base.__file__).read_bytes()).hexdigest())
    Path(__file__).with_suffix('.json').write_text(json.dumps(out,indent=2)); print(json.dumps(means,indent=2));print('checks',checks)
if __name__=='__main__':run()
