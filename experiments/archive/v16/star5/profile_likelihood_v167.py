"""Fixed 65-sample target/49-sample reference ROI, four estimators, seed167.
Matched cubic and independently sampled tones; known Gaussian noise."""
import numpy as np, json, hashlib, argparse
from pathlib import Path
from scipy.ndimage import spline_filter1d,map_coordinates
from scipy.linalg import helmert
N=65; ROI=np.arange(8,57); L=len(ROI); G=np.linspace(0,1,201); TOL=.1/8.3
METHODS=('ssd','trace','zncc','profile'); SHIFTS=(.1,.3,.5,.7,.9); REPS=64; K=6
NOISE=((.02,.02),(.1,.1),(.02,.1)); SEED=167
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
 p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);o=p.parse_args().out;assert not o.exists()
 for fn,h in [('noise_interpolation_v166.py','eda5d2431977e78d8c3be830d4b04db0b93fd8e61a43d1b1d6915c10898b34e0'),('noise_interpolation_v166.json','ce60fb3e4fd72013fdc2410310fed002bd0d0cd0266277954d0f7c7b9c7d5ff8')]:assert sha(Path(__file__).parent/fn)==h
 rng=np.random.default_rng(SEED); cf=spline_filter1d(np.eye(N),axis=0,order=3,mode='mirror'); A=np.array([np.column_stack([map_coordinates(cf[:,j],[ROI+s],order=3,prefilter=False,mode='mirror') for j in range(N)]) for s in G]);U=helmert(L,full=False); B=U@A;q=L-1;checks=0
 assert np.max(abs(U@U.T-np.eye(q)))<1e-12;checks+=1
 assert np.max(abs(U@np.ones(L)))<1e-12;checks+=1
 for i in (0,200):assert np.max(abs(A[i]-np.eye(N)[ROI+int(G[i])]))<1e-12;checks+=1
 BB=B@B.transpose(0,2,1); tr=np.trace(BB,axis1=1,axis2=2); freq=np.array([3,5,8,11,16]);amps=np.array([.09,.065,.045,.03,.02]);ph=rng.uniform(0,2*np.pi,(K,len(freq)))
 def f(x,k):return np.cos(2*np.pi*np.asarray(x)[:,None]*freq/N+ph[k])@amps
 summary={}; records=[]
 for sr,st in NOISE:
  C=sr**2*np.eye(q)[None]+st**2*BB; W=np.linalg.inv(C);assert np.max(abs(W@C-np.eye(q)))<1e-10;checks+=1
  for i in (0,20,100,180,200):
   b=B[i];M=np.vstack([b/sr,np.eye(N)/st]);r=rng.normal(size=q);t=rng.normal(size=N);y=np.r_[r/sr,t/st];z=np.linalg.lstsq(M,y,rcond=None)[0];v=r-b@t
   assert abs(np.sum((M@z-y)**2)-v@W[i]@v)<1e-7;checks+=1
   assert abs(np.trace(W[i]@C[i])-q)<1e-10;checks+=1
  data=[]
  for k in range(K):
   for d in SHIFTS:
    ix=int(round(d/.005));t0=f(np.arange(N)-d,k);er=sr*rng.normal(size=(q,REPS));et=st*rng.normal(size=(N,REPS));tt=t0[:,None]+et
    data.append((k,d,tt,(B[ix]@t0)[:,None]+er,(U@f(ROI,k))[:,None]+er,t0))
  t=np.concatenate([x[2] for x in data],axis=1);truth=np.repeat([x[1] for x in data],REPS)
  for regime,j in [('matched',3),('continuous',4)]:
   r=np.concatenate([x[j] for x in data],axis=1);nr=np.linalg.norm(r,axis=0);scores=np.empty((4,len(G),len(truth)))
   for i,b in enumerate(B):
    a=b@t;v=r-a;raw=np.sum(v*v,axis=0);scores[0,i]=raw;scores[1,i]=raw-sr**2*q-st**2*tr[i];scores[2,i]=-np.sum(a*r,axis=0)/(nr*np.linalg.norm(a,axis=0));scores[3,i]=np.sum(v*(W[i]@v),axis=0)
   assert np.isfinite(scores).all();checks+=1
   sel=scores.argmin(1);err=G[sel]-truth;key=f'{regime}_{sr}_{st}'
   def stats(e,k):return dict(n=len(e),rmse=float(np.sqrt(np.mean(e**2))),mae=float(np.mean(abs(e))),success=int((abs(e)<=TOL).sum()),boundary=int(((k==0)|(k==200)).sum()))
   summary[key]={m:stats(err[i],sel[i]) for i,m in enumerate(METHODS)}
   for h,(k,d,*_) in enumerate(data):
    sl=slice(h*REPS,(h+1)*REPS);records.append(dict(regime=regime,sigma_ref=sr,sigma_target=st,texture=k,truth=d,methods={m:{**stats(err[i,sl],sel[i,sl]),'mean_error':float(err[i,sl].mean())} for i,m in enumerate(METHODS)}))
   if regime=='matched':
    for k,d,_,_,_,t0 in data:
     ix=int(round(d/.005));v=B@t0-B[ix]@t0;expected=q+np.einsum('gi,gij,gj->g',v,W,v);assert abs(expected[ix]-q)<1e-10 and np.min(expected)>=q-1e-10;checks+=1
   print(key,summary[key],flush=True)
 o.write_text(json.dumps(dict(seed=SEED,numpy=np.__version__,checks=checks,grid_step=.005,noise=NOISE,frequencies=freq.tolist(),amplitudes=amps.tolist(),phases=ph.tolist(),summary=summary,records=records,source_sha256=sha(__file__)),indent=2,allow_nan=False));print('checks',checks)
if __name__=='__main__':main()
