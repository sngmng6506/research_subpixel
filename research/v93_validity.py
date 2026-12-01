"""Invisible physics shift: paired image worlds, conformal and fixed-rule audit."""
import json, hashlib
from pathlib import Path
import numpy as np
from scipy.stats import norm, beta
import v90_fiducial as base
import v92_curvature as curv
SEEDS=[931,932,933]; TOL=.05; ALPHA=.05; DX=base.DX
RATES=[0.,.01,.05,.2,1.]; BUDGETS=[16,64,128,299]
def generate(rng,n):
    # All effective and physical shifts on grid; paired worlds remain within ±.15.
    u=rng.integers(-36,37,n)*DX; c=rng.integers(-32,33,n)*DX
    s=rng.integers(-2,3,n)*.000625; k=rng.integers(-1,2,n)*curv.M
    p=np.array([-4.,4.]); field=c[:,None]+s[:,None]*p+.5*k[:,None]*p*p
    assert np.all(abs(s)+16*abs(k)<=curv.L+1e-12)
    base.Z=norm.ppf(1-ALPHA/6); out=[]
    for shift in [u+c,*field.T]:
        A=(rng.normal(size=(n,24))+1j*rng.normal(size=(n,24)))*base.J**(-.9)*np.sinc(base.J/base.N)*np.exp(-.5*.8**2*base.K**2)
        r=base.render(A,np.zeros(n)); t=base.render(A,shift)+rng.normal(0,.015,(n,base.N))
        z,lo,hi,ok,_=base.register(r,t,.015); out.append((lo,hi,ok))
    lo=np.stack([a[0] for a in out[1:]],1); hi=np.stack([a[1] for a in out[1:]],1)
    a,b,_=curv.hull(lo,hi,p)['curvature']; l=out[0][0]-b; h=out[0][1]-a
    assert np.all([a[2] for a in out]); mid=(l+h)/2; rad=(h-l)/2; assert np.all(rad>0)
    sign=rng.choice([-1,1],n); uniform=rng.random(n)
    for sg in [-1,1]:
        uu=u+sg*.06; cc=c-sg*.06
        assert np.all(abs(uu)<=.15+1e-12) and np.allclose(uu+cc,u+c,atol=1e-14,rtol=0)
    return dict(u=u,mid=mid,rad=rad,sign=sign,uniform=uniform)
def truth(d,rate): return d['u']+.06*d['sign']*(d['uniform']<rate)
def qhat(d,rate):
    scores=abs(d['mid']-truth(d,rate))/d['rad']; k=int(np.ceil((len(scores)+1)*(1-ALPHA)))
    return float(np.sort(scores)[k-1]) if k<=len(scores) else float('inf')
def metric(d,rate,q):
    err=abs(d['mid']-truth(d,rate)); radius=q*d['rad']; ac=radius<=TOL+1e-12
    return dict(n=len(err),covered=int((err<=radius+1e-12).sum()),accepted=int(ac.sum()),accepted_failed=int((ac&(err>TOL+1e-12)).sum()),mae=float(err.mean()),mean_radius=float(radius.mean()))
def upper(k,n): return 1. if k==n else float(beta.ppf(.95,k+1,n-k))
def run():
    rows=[]; audits=[]; checks=0
    for seed in SEEDS:
        rng=np.random.default_rng(seed); cal=generate(rng,512); audit=generate(rng,512); test=generate(rng,1024)
        qs=qhat(cal,0.); ac=test['rad']<=TOL+1e-12
        # Symmetric hidden worlds share the exact same observation and acceptance.
        ep=abs(test['mid']-(test['u']+.06)); em=abs(test['mid']-(test['u']-.06))
        assert np.all((ep>TOL)|(em>TOL)); checks+=1
        for rate in RATES:
            qt=qhat(cal,rate)
            for name,q in [('physics',1.),('source_conformal',qs),('target_conformal',qt)]:
                rows.append(dict(seed=seed,rate=rate,method=name,q=q,**metric(test,rate,q)))
            # audit frozen physical rule; first n accepted iid examples, fixed budgets.
            err=abs(audit['mid']-truth(audit,rate)); ids=np.flatnonzero(audit['rad']<=TOL+1e-12)
            for n in BUDGETS:
                assert len(ids)>=n
                k=int((err[ids[:n]]>TOL+1e-12).sum()); audits.append(dict(seed=seed,rate=rate,n=n,failures=k,upper95=upper(k,n)))
            assert metric(test,rate,1.)['accepted']==int(ac.sum()); checks+=1
    means={}
    for rate in RATES:
        means[str(rate)]={}
        for name in ['physics','source_conformal','target_conformal']:
            rr=[r for r in rows if r['rate']==rate and r['method']==name]; m={k:sum(r[k] for r in rr) for k in ['n','covered','accepted','accepted_failed']}
            m.update(q_mean=float(np.mean([r['q'] for r in rr])),mae=float(np.mean([r['mae'] for r in rr])),mean_radius=float(np.mean([r['mean_radius'] for r in rr])))
            means[str(rate)][name]=m
    report=dict(settings=dict(seeds=SEEDS,cal=512,audit=512,test=1024,hidden_shift=.06,rates=RATES,budgets=BUDGETS,tolerance=TOL,alpha=ALPHA),checks=checks,rows=rows,means=means,audits=audits,zero_failure_upper={str(n):upper(0,n) for n in BUDGETS},sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    Path(__file__).with_suffix('.json').write_text(json.dumps(report,indent=2));print(json.dumps(means,indent=2));print('audit n299',[(a['seed'],a['rate'],a['failures'],round(a['upper95'],5)) for a in audits if a['n']==299]);print('checks',checks)
if __name__=='__main__':run()
