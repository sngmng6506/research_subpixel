"""Frozen synthetic decision-risk diagnostic. Gaussian latent textures; no real noise calibration."""
import numpy as np, json, hashlib, argparse
from pathlib import Path
from scipy.ndimage import spline_filter1d,map_coordinates
from scipy.linalg import helmert
from scipy.special import logsumexp
N=65; ROI=np.arange(8,57); G=np.linspace(0,1,201); Q=48; TAU=.1/8.3; SEED=168; REPS=512
NOISE=(.02,.10); BASE=[3,5,8,11,16]; ALT=[4,6,9,13,19]; AMP=np.array([.09,.065,.045,.03,.02]);
METHODS=('ssd','profile','midpoint','half_ssd','bayes_narrow_uniform','bayes_broad_uniform','bayes_narrow_center','tolerance_narrow_uniform','tolerance_broad_uniform')
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def features(freq,amp):
 x=np.arange(N)[:,None]*np.array(freq)[None,:]*2*np.pi/N
 return np.concatenate([np.cos(x)*amp,np.sin(x)*amp],axis=1)/np.sqrt(2)
def main():
 p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);o=p.parse_args().out;assert not o.exists()
 for name,h in [('profile_likelihood_v167.py','2e418b7896e92488a10e86cbc58dacf0e481c009cb34f22bc767ceb141399c88'),('profile_likelihood_v167.json','9a8cc4acd90980d402620f4a359c54c8d4b37866c702887cbb7b151e15c4d25d')]: assert sha(Path(__file__).parent/name)==h
 rng=np.random.default_rng(SEED);cf=spline_filter1d(np.eye(N),axis=0,order=3,mode='mirror');A=np.array([np.column_stack([map_coordinates(cf[:,j],[ROI+s],order=3,prefilter=False,mode='mirror') for j in range(N)]) for s in G]);U=helmert(len(ROI),full=False);B=U@A
 F0=features(BASE,AMP); F1=features(ALT,AMP); Fb=features(np.arange(1,21),np.repeat(np.linalg.norm(AMP)/np.sqrt(20),20)); checks=0
 assert np.max(abs(U@U.T-np.eye(Q)))<1e-12;checks+=1
 assert np.max(abs(A[0]-np.eye(N)[ROI]))<1e-12;checks+=1
 assert np.max(abs(A[-1]-np.eye(N)[ROI+1]))<1e-12;checks+=1
 mask=(abs(G[:,None]-G[None,:])<=TAU+1e-14).astype(float)
 # continuous action for tolerance: include midpoint of each pair of adjacent grid nodes;
 # all possible interval subsets are represented by centers at grid or half-grid for this uniform grid.
 acts=np.linspace(0,1,401); hit=(abs(acts[:,None]-G[None,:])<=TAU+1e-14).astype(float)
 # exact candidate events for arbitrary continuous action: endpoints of each interval plus midpoint of successive endpoints
 ev=np.unique(np.clip(np.r_[0,1,G-TAU,G+TAU],0,1)); acts=np.unique(np.r_[ev,(ev[1:]+ev[:-1])/2]);hit=(abs(acts[:,None]-G[None,:])<=TAU+1e-14).astype(float)
 logcenter=-.5*((G-.5)/.12)**2
 summary={}; rows=[]
 for sd in NOISE:
  C=sd**2*(np.eye(Q)[None]+B@B.transpose(0,2,1));W=np.linalg.inv(C)
  assert np.max(abs(W@C-np.eye(Q)))<1e-10;checks+=1
  prep={}
  for label,F in [('narrow',F0),('broad',Fb)]:
   K=F@F.T; V=K+sd**2*np.eye(N); M=np.linalg.solve(V,K).T; P=K-K@np.linalg.solve(V,K); P=(P+P.T)/2
   cov=sd**2*np.eye(Q)[None]+B@P@B.transpose(0,2,1); inv=np.linalg.inv(cov);sgn,ld=np.linalg.slogdet(cov);assert (sgn>0).all();checks+=1
   assert np.max(abs(inv@cov-np.eye(Q)))<1e-10;checks+=1
   # conditional vs joint Gaussian likelihood difference (constant t likelihood)
   for i in (0,100,200):
    t=rng.normal(size=N);r=rng.normal(size=Q);b=B[i]; joint=np.block([[V,K@b.T],[b@K,b@K@b.T+sd**2*np.eye(Q)]]); y=np.r_[t,r];v=r-b@M@t
    j=y@np.linalg.solve(joint,y)+np.linalg.slogdet(joint)[1];cond=t@np.linalg.solve(V,t)+np.linalg.slogdet(V)[1]+v@inv[i]@v+ld[i]
    assert abs(j-cond)<1e-7;checks+=1
   prep[label]=(M,inv,ld)
  # paired same coefficient/noise/index draws across two texture families and shift laws
  u=rng.random(REPS); ix0=np.minimum((u*len(G)).astype(int),200); edges=np.r_[np.arange(0,21),np.arange(180,201)];ix1=edges[np.minimum((u*len(edges)).astype(int),len(edges)-1)]
  z=rng.normal(size=(F0.shape[1],REPS));er=sd*rng.normal(size=(Q,REPS));et=sd*rng.normal(size=(N,REPS))
  for family,F in [('matched',F0),('shifted_spectrum',F1)]:
   f=F@z;t=f+et; means={k:p[0]@t for k,p in prep.items()}
   for dist,ix in [('uniform',ix0),('edge',ix1)]:
    truth=G[ix]; r=np.einsum('nqi,in->qn',B[ix],f) if False else np.einsum('nqi,ni->qn',B[ix],f.T);r+=er
    raw=np.empty((len(G),REPS));prof=raw.copy();logs={k:raw.copy() for k in prep}
    for i,b in enumerate(B):
     v=r-b@t;raw[i]=np.sum(v*v,axis=0);prof[i]=np.sum(v*(W[i]@v),axis=0)
     for k,(M,inv,ld) in prep.items():
      v=r-b@means[k];logs[k][i]=-.5*(np.sum(v*(inv[i]@v),axis=0)+ld[i])
    def posterior(l):return np.exp(l-logsumexp(l,axis=0))
    pn=posterior(logs['narrow']);pb=posterior(logs['broad']);pc=posterior(logs['narrow']+logcenter[:,None]);
    for pp in (pn,pb,pc):assert np.max(abs(pp.sum(0)-1))<1e-12;checks+=1
    ssd=G[raw.argmin(0)]; profile=G[prof.argmin(0)];massn=hit@pn;massb=hit@pb;an=massn.argmax(0);ab=massb.argmax(0)
    preds=[ssd,profile,np.full(REPS,.5),.5*ssd+.25,G@pn,G@pb,G@pc,acts[an],acts[ab]]
    def stat(a):
     e=a-truth;return dict(rmse=float(np.sqrt(np.mean(e**2))),success=int((abs(e)<=TAU+1e-14).sum()),mae=float(np.mean(abs(e))))
    key=f'{family}_{dist}_{sd}';s={m:stat(a) for m,a in zip(METHODS,preds)};s['max_posterior_mass_narrow_mean']=float(massn.max(0).mean());accept=massn.max(0)>=.9;s['accept_90']=int(accept.sum());s['accepted_success']=int((accept&(abs(acts[an]-truth)<=TAU+1e-14)).sum());summary[key]=s
    for j in range(REPS):rows.append([key,float(truth[j]),*[float(a[j]) for a in preds],float(massn[an[j],j])])
    print(key,[(m,round(s[m]['rmse'],4),s[m]['success']) for m in METHODS],s['accept_90'],flush=True)
 o.write_text(json.dumps(dict(seed=SEED,numpy=np.__version__,checks=checks,reps=REPS,tolerance=TAU,methods=METHODS,summary=summary,rows=rows,source_sha256=sha(__file__)),indent=2,allow_nan=False));print('checks',checks)
if __name__=='__main__':main()
