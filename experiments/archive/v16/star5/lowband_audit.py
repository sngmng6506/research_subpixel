"""Frozen before scoring: N=65, central 49 rows, bands .15/.30/.50,
rectangular/Hann windows, common phase correlation objective/search. Analytic
continuous two-tone samples, on/off DFT grid, 24 phases, 3 signed shifts,
no noise or paired iid .01 Gaussian. Sample16 endpoint command calibration.
No OTF measured; lowband is not certified alias-free on real data.
"""
import argparse, json, hashlib
from pathlib import Path
import numpy as np
from scipy.optimize import minimize_scalar
from sample16_frozen import load
R=Path(__file__).parent; N=65; F=np.fft.rfftfreq(N); G=np.linspace(-1.25,1.25,51); TOL=.1/8.3
BANDS=(.15,.30,.50); WINDOWS=('rect','hann'); SEED=161
ARCH=R.parent/'files'/'2D-Challenge 1.0-20261201T080516Z-1-001.zip'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def fit(a,b,w,band):
    win=np.ones(N) if w=='rect' else np.hanning(N)
    a=np.atleast_2d(a);b=np.atleast_2d(b)
    assert a.shape==b.shape and a.shape[-1]==N
    m=(F>0)&(F<=band); f=F[m]
    # Remove row DC before windowing; avoid windowed DC leakage from mean.
    A=np.fft.rfft((a-a.mean(-1,keepdims=True))*win,axis=-1)[:,m]
    B=np.fft.rfft((b-b.mean(-1,keepdims=True))*win,axis=-1)[:,m]
    if np.linalg.norm(A)<1e-10 or np.linalg.norm(B)<1e-10:return None
    C=np.sum(A.conj()*B,axis=0); scale=np.linalg.norm(A)*np.linalg.norm(B)
    C=C/scale
    def loss(d):return -float(np.real(C@np.exp(2j*np.pi*f*d)))
    vals=-np.real(np.exp(2j*np.pi*G[:,None]*f)@C);i=int(vals.argmin())
    if i in (0,len(G)-1):return None
    opt=minimize_scalar(loss,bounds=(G[i-1],G[i+1]),method='bounded',options={'xatol':1e-11})
    return float(opt.x) if opt.success else None

def metric(e):
    e=np.array(e,float);v=np.isfinite(e);a=abs(e[v]);return dict(n=len(e),valid=int(v.sum()),success=int(sum(a<=TOL)),rmse=float(np.sqrt(np.mean(a*a))) if len(a) else None,mae=float(a.mean()) if len(a) else None)
def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);args=p.parse_args();assert not args.out.exists()
    assert sha(ARCH)=='99ae69b06dd7a679d49cda75f3307f6edb8cd4fcb07aba91463c2fd341e53267'
    assert sha(R/'sample16_frozen.py')=='79b231327a5cff1b2522a124d7c9bc2f91c3ba9531d9141ab4f0217e9733ef3f'
    assert sha(R/'otf_alias_budget.py')=='0596ce00f32f607b2b8558872ffd16cf8e74c60750b80e9e1561ce75b85f3377'
    rng=np.random.default_rng(SEED);x=np.arange(N); checks=0
    for d in (-.63,0,.37):
        a=np.cos(2*np.pi*8/N*x+.4);b=np.cos(2*np.pi*8/N*(x-d)+.4)
        for band in BANDS:
            assert abs(fit(a,b,'rect',band)-d)<1e-6;checks+=1
    for w in WINDOWS:
        for band in BANDS:assert fit(np.ones(N),np.ones(N),w,band) is None;checks+=1
    # Independent bounded-error phase feasible set: construct exact witnesses.
    for _ in range(100):
        f=rng.uniform(.01,.49);d=rng.uniform(-.5,.5);m=np.exp(-2j*np.pi*f*d);c=rng.normal()+1j*rng.normal();et,er=.02,.01
        e1=er*rng.random()*np.exp(2j*np.pi*rng.random());e2=et*rng.random()*np.exp(2j*np.pi*rng.random());co=c+e1;to=m*c+e2
        assert abs(to-m*co)<=er+et+1e-12;checks+=1
        cstar=co+np.conj(m)*(to-m*co)*er/(er+et)
        assert abs(cstar-co)<=er+1e-12 and abs(m*cstar-to)<=et+1e-12;checks+=1
    methods=[(w,b) for w in WINDOWS for b in BANDS];scores={f'{w}_{b}':{} for w,b in methods}
    phases=rng.uniform(0,2*np.pi,(24,2)); ds=(-.7,.2,.6); noises=rng.normal(0,.01,(24,3,2,N))
    for off in (0,.37):
        freqs=np.array([8+off,40+off])/N
        for noise in (False,True):
            errors={k:[] for k in scores}
            for i,phi in enumerate(phases):
                def signal(d):return .5+.12*np.cos(2*np.pi*freqs[0]*(x-d)+phi[0])+.12*np.cos(2*np.pi*freqs[1]*(x-d)+phi[1])
                for j,d in enumerate(ds):
                    a,b=signal(0),signal(d)
                    if noise:a=a+noises[i,j,0];b=b+noises[i,j,1]
                    for w,band in methods:
                        u=fit(a,b,w,band);errors[f'{w}_{band}'].append(None if u is None else u-d)
            for k,e in errors.items():scores[k][f'off{off}_noise{int(noise)}']=metric(e)
    im,truth,_=load(ARCH);h,w=im.shape[1:];coords=[(y,x) for y in (h//4,h//2,3*h//4) for x in (w//4,w//2,3*w//4)]
    patches=np.stack([im[:,y-24:y+25,x-32:x+33] for y,x in coords],axis=1).astype(float)
    for w,band in methods:
        k=f'{w}_{band}';z=np.array([[fit(a,b,w,band) for a,b in zip(patches[0],ts)] for ts in patches[1:]],float)
        assert np.isfinite(z).all();avg=z.mean(1);scale=float(truth[-1]/avg[-1]);pred=scale*avg
        scores[k]['stage']=metric(pred[1:9]-truth[2:10]);scores[k]['stage_scale']=scale;scores[k]['stage_patch_estimates']=z.tolist();scores[k]['stage_raw']=avg.tolist()
    out=dict(checks=checks,seed=SEED,scores=scores,source_sha256=sha(Path(__file__)),archive_sha256=sha(ARCH),numpy=np.__version__,scope=__doc__);args.out.write_text(json.dumps(out,indent=2,allow_nan=False));print('checks',checks)
    for k,v in scores.items():print(k, {a:b for a,b in v.items() if isinstance(b,dict)})
if __name__=='__main__':main()
