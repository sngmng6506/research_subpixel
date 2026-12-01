"""Controlled periodic image registration with a stationary fiducial.
Grid-valued truth, known clean references and known noise. Score-test inversion.
"""
import json, hashlib
from pathlib import Path
import numpy as np
from scipy.stats import norm
N=64; X=np.arange(N); J=np.arange(1,25); K=2*np.pi*J/N
DX=.0025; GRID=np.arange(-200,201)*DX
E=np.exp(-1j*K[:,None]*GRID[None,:]); S=.05; D=.015; C=.12; TOL=.05
Z=norm.ppf(1-.025/2); SEEDS=[901,902,903]; NS=1024

def render(A,u):
    return (A[:,None,:]*np.exp(1j*(X[None,:]-u[:,None])[:,:,None]*K)).real.sum(-1)

def register(r,t,sig):
    R=np.fft.fft(r,axis=1,norm='ortho')[:,1:25]; T=np.fft.fft(t,axis=1,norm='ortho')[:,1:25]
    cross=2*T.conj()*R
    corr=(cross@E).real
    deriv=(cross*(-1j*K)@E).real
    gn=np.sqrt(2*np.sum(abs(R*K)**2,axis=1))
    feasible=abs(deriv)<=Z*sig*gn[:,None]
    # Grid true parameter passes a pointwise exact normal test at 97.5%.
    ok=feasible.any(1); lo=GRID[np.argmax(feasible,axis=1)]; hi=GRID[len(GRID)-1-np.argmax(feasible[:,::-1],axis=1)]
    return GRID[np.argmax(corr,axis=1)],lo,hi,ok,feasible

def metric(est,lo,hi,valid,u):
    cover=valid&(lo<=u+1e-12)&(hi>=u-1e-12)
    accept=valid&(np.maximum(est-lo,hi-est)<=TOL+1e-12)
    fail=abs(est-u)>TOL+1e-12
    return dict(n=len(u),valid=int(valid.sum()),covered=int(cover.sum()),accepted=int(accept.sum()),failed=int(fail.sum()),accepted_failed=int((accept&fail).sum()),mae=float(abs(est-u).mean()),width=float(np.mean((hi-lo)[valid])) if valid.any() else None)

def run():
    rows=[]
    for seed in SEEDS:
        rng=np.random.default_rng(seed)
        for kind,dmax,tsig,msig in [('shared',0,.05,.05),('bounded',6,.05,.05),('weak_monitor',6,.05,.15),('unmodeled_differential',32,.05,.05),('low_noise_bounded',6,.015,.015),('low_noise_unmodeled',32,.015,.015)]:
            n=NS; u=rng.integers(-60,61,n)*DX; c=rng.integers(-48,49,n)*DX; d=rng.integers(-dmax,dmax+1,n)*DX
            A=[(rng.normal(size=(n,24))+1j*rng.normal(size=(n,24)))*J**(-.9)*np.sinc(J/N)*np.exp(-.5*.8**2*K*K) for _ in range(2)]
            r,t=render(A[0],np.zeros(n)),render(A[0],u+c+d)+rng.normal(0,tsig,(n,N))
            rf,tf=render(A[1],np.zeros(n)),render(A[1],c)+rng.normal(0,msig,(n,N))
            z,L,U,v,fs=register(r,t,tsig); f,Lf,Uf,vf,ff=register(rf,tf,msig)
            ti=np.rint((u+c+d)/DX).astype(int)+200; fi=np.rint(c/DX).astype(int)+200
            tc=fs[np.arange(n),ti]; fc=ff[np.arange(n),fi]
            # Intersection with known |c|<=C; no bounds on physical u exploited.
            a=np.maximum(Lf,-C); b=np.minimum(Uf,C); valid=v&vf&(a<=b+1e-12)
            l=L-b-D; h=U-a+D; mid=np.where(valid,(l+h)/2,z-f)
            l0=L-C-D; h0=U+C+D
            row=dict(seed=seed,kind=kind,target_sigma=tsig,monitor_sigma=msig,dmax=dmax*DX,target_score_coverage=int(tc.sum()),monitor_score_coverage=int(fc.sum()),joint_score_coverage=int((tc&fc).sum()),metrics={})
            row['metrics']['naive']=metric(z,L,U,v,u)
            row['metrics']['bounded_single']=metric((l0+h0)/2,l0,h0,v,u)
            row['metrics']['dual_difference']=metric(z-f,l,h,valid,u)
            row['metrics']['dual_midpoint']=metric(mid,l,h,valid,u)
            if dmax<=6:
                assert np.all((~(tc&fc))|(valid&(l<=u+1e-12)&(h>=u-1e-12)))
                assert np.all((~tc)|(v&(l0<=u+1e-12)&(h0>=u-1e-12)))
            # A point-estimate ambiguity remains even if c and target effective shift are exact.
            assert np.max(abs((u+c+d)-c-u-d))<1e-12
            rows.append(row)
    means={}
    for k in dict.fromkeys(r['kind'] for r in rows):
        rr=[r for r in rows if r['kind']==k]; out={}
        for m in rr[0]['metrics']:
            vals=[r['metrics'][m] for r in rr]; a={key:sum(v[key] for v in vals) for key in ['n','valid','covered','accepted','failed','accepted_failed']}
            a.update(mae=float(np.mean([v['mae'] for v in vals])),width=sum(v['width']*v['valid'] for v in vals)/sum(v['valid'] for v in vals),accepted_risk=a['accepted_failed']/a['accepted'] if a['accepted'] else None)
            out[m]=a
        means[k]=dict(target_score_coverage=sum(r['target_score_coverage'] for r in rr),monitor_score_coverage=sum(r['monitor_score_coverage'] for r in rr),joint_score_coverage=sum(r['joint_score_coverage'] for r in rr),metrics=out)
    report=dict(settings=dict(grid_step=DX,grid=[float(GRID[0]),float(GRID[-1])],seeds=SEEDS,n_per_seed=NS,default_sigma=S,D=D,C=C,tolerance=TOL,pointwise_alpha=.025,threshold=float(Z),known_clean_reference=True,secondary_low_noise_conditions=True,invalid_midpoint_fallback='raw difference'),rows=rows,means=means,sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    Path(__file__).with_suffix('.json').write_text(json.dumps(report,indent=2)); print(json.dumps(means,indent=2))
if __name__=='__main__':run()
