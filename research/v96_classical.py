"""Frozen classical benchmark; see CLASSICAL_PROTOCOL_V96.md."""
import json, hashlib
from pathlib import Path
import numpy as np
import v95_generator as gen
KS=[1,2,4,8,16]; D=gen.N**2
F=2*np.pi*np.fft.fftfreq(gen.N); X,Y=np.meshgrid(F,F); S=np.exp(-.5*.35**2*(X*X+Y*Y))
REG=2*gen.SIGMA**2/(np.array([.45,.1,.1,.08])**2/3)
def reference(r):
    a=np.fft.fft2(r)*S
    def deriv(i,j):
        v=(1j*X)**i*(1j*Y)**j
        if i%2:v[:,gen.N//2]=0
        if j%2:v[gen.N//2,:]=0
        return np.fft.ifft2(a*v).real.ravel()
    g=-deriv(1,0); h=np.stack([deriv(0,0),np.ones(D),(deriv(2,0)+deriv(0,2))/2],axis=1)
    return np.column_stack([g,h]),[deriv(i,n-i) for n in range(1,7) for i in range(n,-1,-1)]
def basis(seq):
    q=[]
    for v in seq:
        a=v.copy()
        for _ in range(2):
            for p in q:a-=p*np.dot(p,a)
        if np.linalg.norm(a)>1e-10*max(1,np.linalg.norm(v)):q.append(a/np.linalg.norm(a))
        if len(q)==16:break
    assert len(q)==16
    B=np.stack(q,axis=1);assert np.max(abs(B.T@B-np.eye(16)))<1e-10
    return B
def learn():
    R=[]; V=[]
    for p,s,o,seed,n in gen.SPLIT:
        if p!='train':continue
        rng=np.random.default_rng(seed)
        for _ in range(n):
            a=gen.generate(rng,s,o);R.append((a['target']-a['reference']).ravel());j=a['oracle_derivatives'];v=gen.residual(j[:,0],j[:,1:]);V.append(v/np.linalg.norm(v))
    R=np.array(R);V=np.array(V);R-=R.mean(0)
    return {k:np.linalg.eigh(m.T@m)[1][:,-16:][:,::-1] for k,m in [('pca',R),('spectral',V)]}
def predict(A,d):return float(np.clip(np.linalg.solve(A.T@A+np.diag(REG),A.T@d)[0],-.45,.45))
def run():
    fixed=learn();cells=[];rows=[];checks=0
    for p,s,o,seed,n in gen.SPLIT:
        if p=='train':continue
        rng=np.random.default_rng(seed);vals={}
        for i in range(n):
            a=gen.generate(rng,s,o);j=a['oracle_derivatives'];v=gen.residual(j[:,0],j[:,1:]);raw=v@v;assert raw>0
            A,extra=reference(a['reference']);d=(a['target']-a['reference']).ravel();h=A[:,1:];e=gen.residual(A[:,0],h)
            Bs={**fixed,'gradient':basis([A[:,0],*h.T,*extra]),'physics':basis([e,*h.T,*extra])}
            def record(m,k,eta,est):
                err=abs(est-a['u']) if est is not None else None
                vals.setdefault((m,k),[]).append((eta,err));rows.append(dict(partition=p,scene=s,optics=o,seed=seed,index=i,method=m,k=k,eta=eta,error=err))
            for m,B in Bs.items():
                for k in KS:
                    C=B[:,:k];cj=C.T@j;cv=gen.residual(cj[:,0],cj[:,1:]);eta=float(cv@cv/raw);upper=np.linalg.norm(C.T@v)**2/raw
                    assert eta<=upper+1e-10 and upper<=1+1e-10;checks+=1
                    record(m,k,eta,predict(C.T@A,C.T@d))
            oracle=(v/np.linalg.norm(v))[:,None];oj=oracle.T@j;ov=gen.residual(oj[:,0],oj[:,1:]);assert abs(float(ov@ov/raw)-1)<1e-10;checks+=1
            record('oracle',1,1.,None);record('full',D,1.,predict(A,d))
        for (m,k),vv in vals.items():
            eta=np.array([v[0] for v in vv]);err=np.array([v[1] for v in vv],dtype=float)
            cells.append(dict(partition=p,scene=s,optics=o,seed=seed,n=n,method=m,k=k,fi_mean=float(eta.mean()),fi_p05=float(np.quantile(eta,.05)),mae=float(err.mean()) if m!='oracle' else None,p95=float(np.quantile(err,.95)) if m!='oracle' else None,failure=float(np.mean(err>.05)) if m!='oracle' else None))
        print(p,s,o,n,flush=True)
    gate={}
    for o in ['line','disk']:
        c=[v for v in cells if v['partition']=='optical' and v['optics']==o and v['k']==4];f=max(v['fi_mean'] for v in c if v['method'] in fixed);a=max(v['fi_mean'] for v in c if v['method'] in ('gradient','physics'));gate[o]=dict(fixed=f,adaptive=a,gap=a-f,pass_gate=a-f>=.1)
    report=dict(generator_sha256=hashlib.sha256(Path(gen.__file__).read_bytes()).hexdigest(),sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),train=1024,scored=2304,checks=checks,gate=gate,cells=cells,rows=rows)
    Path(__file__).with_suffix('.json').write_text(json.dumps(report,indent=2));print(json.dumps(gate,indent=2))
if __name__=='__main__':run()
