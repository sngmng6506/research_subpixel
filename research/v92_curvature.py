"""Two-anchor interpolation certificates; controlled synthetic image pairs."""
import json, hashlib
from pathlib import Path
import numpy as np
from scipy.stats import norm
import v90_fiducial as base
L=.00625; M=.0003125; TOL=.05; N=512; DX=base.DX
POS=np.array([-16.,-4.,4.,16.]); SEEDS=[921,922,923]
LAYOUTS={'near':(1,2),'far':(0,3),'extrap':(0,1)}
CONDS={'low':.015,'standard':.05,'steep_affine':.015,'hidden_bump':.015}
def hull(lo,hi,p):
    w=np.array([p[1],-p[0]])/(p[1]-p[0]); err=M*abs(p[0]*p[1])/2
    cl=np.sum(np.where(w>=0,lo,hi)*w,axis=1)-err
    ch=np.sum(np.where(w>=0,hi,lo)*w,axis=1)+err
    ll=np.max(lo-L*abs(p),axis=1); lh=np.min(hi+L*abs(p),axis=1)
    lv=(lo[:,0]<=hi[:,1]+L*(p[1]-p[0])+1e-12)&(lo[:,1]<=hi[:,0]+L*(p[1]-p[0])+1e-12)
    return {'lip':(ll,lh,lv),'curvature':(cl,ch,np.ones(len(lo),bool)),'intersection':(np.maximum(ll,cl),np.minimum(lh,ch),lv)}
def pair(rng,shift,sig):
    A=(rng.normal(size=(N,24))+1j*rng.normal(size=(N,24)))*base.J**(-.9)*np.sinc(base.J/base.N)*np.exp(-.5*.8**2*base.K**2)
    return base.render(A,np.zeros(N)),base.render(A,shift)+rng.normal(0,sig,(N,base.N))
def run():
    rows=[]; checks=0
    base.Z=norm.ppf(1-.05/6)
    for seed in SEEDS:
        rng=np.random.default_rng(seed)
        for kind,sig in CONDS.items():
            u=rng.integers(-60,61,N)*DX; c=rng.integers(-32,33,N)*DX
            s=rng.integers(-2,3,N)*.000625; k=rng.integers(-1,2,N)*M
            if kind=='steep_affine': s=rng.choice([-1,1],N)*.0075; k[:]=0
            field=c[:,None]+s[:,None]*POS+.5*k[:,None]*POS**2
            target=c+(rng.choice([-1,1],N)*.06 if kind=='hidden_bump' else 0)
            if kind in ('low','standard'):
                assert np.all(abs(s)+16*abs(k)<=L+1e-12)
            shifts=[u+target,*field.T]; cache=[]
            for shift in shifts:
                ix=np.rint(shift/DX).astype(int)+200
                assert np.max(abs(base.GRID[ix]-shift))<1e-12
                z,lo,hi,ok,fs=base.register(*pair(rng,shift,sig),sig)
                cache.append((lo,hi,ok,fs[np.arange(N),ix]))
            tl,th,tv,tc=cache[0]
            for layout,ids in LAYOUTS.items():
                p=POS[list(ids)]; r=[cache[i+1] for i in ids]
                lo=np.stack([a[0] for a in r],1); hi=np.stack([a[1] for a in r],1)
                joint=tc&r[0][3]&r[1][3]; obs=tv&r[0][2]&r[1][2]
                # exact-anchor bound sharpness: quadratic +/- M/2 (x-a)(x-b)
                for sign in (-1,1):
                    anchor=np.zeros((1,2)); h=hull(anchor,anchor,p)['curvature']
                    val=sign*M*p[0]*p[1]/2
                    assert abs(val-h[0 if val<0 else 1][0])<1e-12
                    checks+=1
                for method,(a,b,v) in hull(lo,hi,p).items():
                    valid=obs&v&(a<=b+1e-12); l=tl-b; h=th-a; est=(l+h)/2
                    cover=valid&(l<=u+1e-12)&(h>=u-1e-12); accept=valid&((h-l)/2<=TOL+1e-12); fail=abs(est-u)>TOL+1e-12
                    if kind in ('low','standard') or (kind=='steep_affine' and method=='curvature'):
                        assert np.all(~joint|cover); checks+=1
                    rows.append(dict(seed=seed,kind=kind,layout=layout,method=method,n=N,valid=int(valid.sum()),covered=int(cover.sum()),accepted=int(accept.sum()),accepted_failed=int((accept&fail).sum()),radius_sum=float(((h-l)/2)[valid].sum()),abs_error_sum=float(abs(est-u)[valid].sum())))
    means={}
    for kind in CONDS:
        means[kind]={}
        for layout in LAYOUTS:
            means[kind][layout]={}
            for method in ('lip','curvature','intersection'):
                rr=[r for r in rows if (r['kind'],r['layout'],r['method'])==(kind,layout,method)]
                out={k:sum(r[k] for r in rr) for k in ('n','valid','covered','accepted','accepted_failed')}
                out.update(radius=sum(r['radius_sum'] for r in rr)/out['valid'] if out['valid'] else None,mae=sum(r['abs_error_sum'] for r in rr)/out['valid'] if out['valid'] else None)
                means[kind][layout][method]=out
    report=dict(settings=dict(L=L,M=M,tolerance=TOL,positions=POS.tolist(),seeds=SEEDS,n=N,layouts=LAYOUTS,conditions=CONDS,alpha=.05,grid=DX),checks=checks,rows=rows,means=means,sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),dependency_sha256=hashlib.sha256(Path(base.__file__).read_bytes()).hexdigest())
    Path(__file__).with_suffix('.json').write_text(json.dumps(report,indent=2));print(json.dumps(means,indent=2));print('checks',checks)
if __name__=='__main__':run()
