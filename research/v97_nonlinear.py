"""Frozen finite-shift diagnostic, see NONLINEAR_PROTOCOL_V97.md."""
import json, hashlib
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
import v95_generator as gen
import v96_classical as prev
N=gen.N; D=N*N; X,Y=prev.X,prev.Y; K2=X*X+Y*Y
LOW=np.array([-.45,.9,-.1,-.08]); HIGH=np.array([.45,1.1,.1,.08]); KS=[4,8,16,D]

def fit(r,t,B,p0):
    R=np.fft.fft2(r); d=t.ravel()
    if B is not None:d=B.T@d
    def model(p,jac=False):
        u,a,b,v=p; c=R*np.exp(-1j*X*u-.5*K2*v); m=np.fft.ifft2(c).real.ravel()
        if not jac:
            z=a*m+b;return (z if B is None else B.T@z)-d
        J=np.column_stack([a*np.fft.ifft2(-1j*X*c).real.ravel(),m,np.ones(D),a*np.fft.ifft2(-.5*K2*c).real.ravel()])
        return J if B is None else B.T@J
    sol=least_squares(model,p0,jac=lambda p:model(p,True),bounds=(LOW,HIGH),max_nfev=50,ftol=1e-9,xtol=1e-9,gtol=1e-9)
    return sol.x,sol.success,sol.nfev

def run():
    rows=[];checks=0
    for i,(s,o) in enumerate((s,o) for s in ('gaussian','blobs') for o in ('isotropic','anisotropic','line','disk')):
        rng=np.random.default_rng(97101+i)
        for j in range(128):
            a=gen.generate(rng,s,o);r,t,u=a['reference'],a['target'],a['u'];A,extra=prev.reference(r); B=prev.basis([A[:,0],*A[:,1:].T,*extra]); d=(t-r).ravel();theta=np.linalg.solve(A.T@A+np.diag(prev.REG),A.T@d);p0=np.clip(theta+[0,1,0,0],LOW+1e-9,HIGH-1e-9)
            row=dict(scene=s,optics=o,seed=97101+i,index=j,u=u,local=float(np.clip(theta[0],-.45,.45)),fits={},chord={}); R=np.fft.fft2(r)
            chord=(np.fft.ifft2(R*np.exp(-1j*X*.45)).real-r).ravel(); denom=chord@chord
            last=1.
            for k in KS:
                C=B[:,:k] if k<D else None; p,ok,n=fit(r,t,C,p0); assert np.isfinite(p).all() and np.all(p>=LOW-1e-10) and np.all(p<=HIGH+1e-10);checks+=1
                row['fits'][str(k)]=dict(u=float(p[0]),ok=bool(ok),nfev=n)
                q=0. if C is None else float(np.linalg.norm(chord-C@(C.T@chord))**2/denom);assert q<=last+1e-10;last=q;checks+=1;row['chord'][str(k)]=q
            rows.append(row)
        print(s,o,flush=True)
    cells=[]
    for s,o in dict.fromkeys((r['scene'],r['optics']) for r in rows):
        rr=[r for r in rows if (r['scene'],r['optics'])==(s,o)]
        for m in ['local',*map(str,KS)]:
            e=np.array([abs((r['local'] if m=='local' else r['fits'][m]['u'])-r['u']) for r in rr]); cells.append(dict(scene=s,optics=o,method=m,n=len(rr),mae=float(e.mean()),p95=float(np.quantile(e,.95)),fail=int((e>.05).sum()),success=None if m=='local' else sum(r['fits'][m]['ok'] for r in rr),chord_loss=None if m=='local' else float(np.mean([r['chord'][m] for r in rr]))))
    report=dict(n=len(rows),checks=checks,cells=cells,rows=rows,sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()); Path(__file__).with_suffix('.json').write_text(json.dumps(report,indent=2));print(json.dumps(cells,indent=2))
if __name__=='__main__':run()
